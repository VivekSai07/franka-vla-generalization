"""The pilot's contact sheet (C7): 24 rendered gate episodes, 8 per disturbance type, for the user's approval before collection.

Modes, one per process, `python -m experiments.gen_g2_data.sheet <mode> --out DIR`:
  select  --rows DIR                    choose the 24 episodes (`select`, the rule below) and write `DIR/manifest.json`
  render  --shard k --shards n          (robosuite image) re-run this worker's episodes WITH rendering, the same draw as the gate attempt
                                        (`plan.attempt_draw(attempt, 0)`), and write `strip_<index>.png` and `strip_<index>.json`
  compose                               stack the strips into `sheet_drop.png`, `sheet_move.png`, `sheet_noise.png` (8 episodes each)
Pillow is used for the PNGs (present in both images).

Selection rule (deterministic; it never looks at an outcome beyond the two rules below), per disturbance type, over that type's gate rows
sorted by `index`:
  1. up to 2 failed rows (`admitted` false: any expert failure, `no_loss`, `not_fired`, `infeasible_pose`), lowest index first (`failed`);
  2. `drop` only: rows with `toppled` true, lowest index first, until 4 such rows are chosen counting any chosen in step 1 (`lying`);
  3. the rest, up to 8, by a fixed stride over the not yet chosen rows (m of them, k still needed): the i-th is at position
     `i * m // k + m // (2 * k)` (`stride`).
Fewer than 8 rows in a type: all of them. The chosen episodes are listed in index order within each type.

Each strip is six key frames of the main camera (`observation.images.image`, shown at half resolution): start, the disturbance (a `drop`'s
forced open, a `move`'s teleport, a `noise` episode's first burst), the re-plan (the first recovery's `replan_tick`; for noise the tick after
the first burst, where the expert re-anchors), mid-recovery (half way from the re-plan to the carry, or to the last frame if no carry), the
carry (the first `move`-phase tick after the last re-plan) and the last frame. A tick the episode never had is shown as a blank tile.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import gate
from experiments.gen_g2_data import plan as p

PER_KIND = 8
MAX_FAILED = 2
MAX_LYING = 4
LABELS = ("start", "fire", "replan", "mid_recovery", "carry", "final")
TILE = 256
BAND = 34
LABEL_BAND = 22
MISSING_RGB = (205, 205, 205)
RULE = __doc__.split("Selection rule", 1)[1].split("Each strip", 1)[0].strip()


def _stride(pool, need):
    m = len(pool)
    if need >= m:
        return list(pool)
    return [pool[i * m // need + m // (2 * need)] for i in range(need)]


def select(rows):
    """The 24 episodes of the contact sheet: [{index, identity, layout_id, kind, object, why}] by kind, then index (see the module doc)."""
    out = []
    for kind in p.KINDS:
        own = sorted((r for r in rows if r["kind"] == kind), key=lambda r: r["index"])
        chosen = {}
        for r in [r for r in own if not r["admitted"]][:MAX_FAILED]:
            chosen[r["index"]] = (r, "failed")
        if kind == "drop":
            lying = [r for r in own if r["toppled"]]
            have = sum(bool(r["toppled"]) for r, _ in chosen.values())
            for r in [r for r in lying if r["index"] not in chosen][:max(0, MAX_LYING - have)]:
                chosen[r["index"]] = (r, "lying")
        rest = [r for r in own if r["index"] not in chosen]
        for r in _stride(rest, PER_KIND - len(chosen)):
            chosen[r["index"]] = (r, "stride")
        out += [{"index": r["index"], "identity": r["identity"], "layout_id": r["layout_id"], "kind": kind, "object": r["object"], "why": why}
                for r, why in (chosen[i] for i in sorted(chosen))]
    return out


def key_ticks(kind, n, events, recovery_log, phases, bursts):
    """[{label, tick, source}] for LABELS; a tick the episode did not have (or that lies outside it) is None."""
    def inside(tick):
        return None if tick is None or not 0 <= int(tick) < n else int(tick)

    fire, fire_source = next((e["tick"] for e in events if e["kind"] in ("force_open", "teleport")), None), "event"
    replan, replan_source = None, None
    if kind == "noise" and bursts:
        fire, fire_source = bursts[0][0], "first burst"
        replan, replan_source = bursts[0][0] + bursts[0][1], "first burst end (re-anchor)"
    if recovery_log:
        entry = recovery_log[0]
        replan, replan_source = entry.get("replan_tick", entry.get("tick")), "recovery_log"
    after = max((e.get("replan_tick", e.get("tick", 0)) for e in recovery_log), default=0)
    carry = next((t for t in range(max(0, int(after)), min(n, len(phases))) if phases[t] == "move"), None)
    replan = inside(replan)
    mid = None if replan is None else (replan + (carry if carry is not None and carry > replan else n - 1)) // 2
    found = {"start": (inside(0), "first"), "fire": (inside(fire), fire_source), "replan": (replan, replan_source),
             "mid_recovery": (inside(mid), "half way from the re-plan to the carry"),
             "carry": (carry, "move phase after the last replan"), "final": (inside(n - 1), "last")}
    return [{"label": label, "tick": found[label][0], "source": found[label][1]} for label in LABELS]


def caption(row):
    outcome = "success" if row["admitted"] else f"{row['reason']} (expert: {row['expert_reason']})"
    return (f"#{row['index']} {row['layout_id']} | {row['kind']} | {row['object']} | {outcome} | toppled={'yes' if row['toppled'] else 'no'} "
            f"| recoveries={row.get('recoveries', 0)}")


# --- images ------------------------------------------------------------------------------------------------

def _font(size):
    from PIL import ImageFont
    return ImageFont.load_default(size=size)


def make_strip(tiles, keys, text):
    """One episode as a PIL image: a caption band, a label band and six tiles of TILE x TILE (None: a blank tile)."""
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (len(LABELS) * TILE, BAND + LABEL_BAND + TILE), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((6, 8), text, fill=(0, 0, 0), font=_font(16))
    for k, (tile, key) in enumerate(zip(tiles, keys)):
        x, y = k * TILE, BAND + LABEL_BAND
        label = f"{key['label']} t={key['tick']}" if key["tick"] is not None else f"{key['label']} (none)"
        draw.text((x + 4, BAND + 3), label, fill=(0, 0, 0), font=_font(14))
        if tile is None:
            draw.rectangle((x, y, x + TILE - 1, y + TILE - 1), fill=MISSING_RGB)
            draw.text((x + 8, y + 8), "n/a", fill=(60, 60, 60), font=_font(16))
        else:
            image.paste(Image.fromarray(np.ascontiguousarray(tile)), (x, y))
    return image


def compose(strips, path):
    """The strips stacked top to bottom into one PNG; refuses to overwrite."""
    from PIL import Image
    path = Path(path)
    if path.exists():
        raise SystemExit(f"No overwrite: {path}")
    sheet = Image.new("RGB", (max(s.width for s in strips), sum(s.height for s in strips)), (255, 255, 255))
    top = 0
    for strip in strips:
        sheet.paste(strip, (0, top))
        top += strip.height
    sheet.save(path)


# --- rendering (robosuite image) -----------------------------------------------------------------------------

def render_episode(attempt, row):
    """Re-run one gate attempt with rendering; return (strip image, record) where record holds the ticks and whether it reproduced the row."""
    from experiments.gen_g2_data.episode import run_attempt
    from experiments.gen_g2_data.record import jsonable
    from experiments.props_scene import constants as c
    tiles = []

    def sink(frame, trace):
        tiles.append(np.ascontiguousarray(frame["observation.images.image"][::2, ::2]))

    result = run_attempt(attempt, p.attempt_draw(attempt, 0), sink, render=True)
    n = len(tiles)
    phases = [c.PHASE_NAMES[int(t["phase_index"])] for t in result["trace"]]
    bursts = (result.get("disturbance") or {}).get("noise_bursts", [])
    keys = key_ticks(attempt["kind"], n, jsonable(result["events"]), jsonable(result["recovery_log"]), phases, bursts)
    strip = make_strip([None if k["tick"] is None else tiles[k["tick"]] for k in keys], keys,
                       caption({**row, "recoveries": result["recoveries"], "toppled": result["toppled"]}))
    record = {"index": row["index"], "identity": row["identity"], "frames": n, "expert_reason": result["reason"],
              "recoveries": int(result["recoveries"]), "toppled": bool(result["toppled"]), "key_ticks": keys,
              "reproduces_gate_row": bool(n == row["frames"] and result["reason"] == row["expert_reason"]
                                          and bool(result["toppled"]) == bool(row["toppled"]))}
    return strip, record


def _write_new(path, value):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"No overwrite: {path}")
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("select", "render", "compose"):
        sp = sub.add_parser(name)
        sp.add_argument("--out", required=True)
        if name == "select":
            sp.add_argument("--rows", required=True)
        if name == "render":
            sp.add_argument("--shard", type=int, required=True)
            sp.add_argument("--shards", type=int, required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    if args.mode == "select":
        rows, hashes = gate.load_rows(args.rows)
        gate.check_rows(rows, p.build()["gate_attempts"])
        chosen = select(rows)
        _write_new(out / "manifest.json", {"rule": RULE, "row_files_sha256": hashes, "plan_sha256": p.digest(p.build()), "episodes": chosen,
                                           "rows": {str(c["index"]): next(r for r in rows if r["index"] == c["index"]) for c in chosen}})
        print(f"G2 SHEET selected {len(chosen)}: " + ", ".join(f"{c['kind']}#{c['index']}:{c['why']}" for c in chosen))
        return
    manifest = json.loads((out / "manifest.json").read_text())
    if args.mode == "render":
        from experiments.gen_g2_data.record import _require_pinned_runtime
        _require_pinned_runtime()
        attempts = {a["identity"]: a for a in p.build()["gate_attempts"]}
        for entry in manifest["episodes"][args.shard::args.shards]:
            strip_path = out / f"strip_{entry['index']:03d}.png"
            if strip_path.exists():
                raise SystemExit(f"No overwrite: {strip_path}")
            strip, record = render_episode(attempts[entry["identity"]], manifest["rows"][str(entry["index"])])
            strip.save(strip_path)
            _write_new(out / f"strip_{entry['index']:03d}.json", {**entry, **record})
            print(f"G2 SHEET rendered {entry['identity']} reproduces={record['reproduces_gate_row']} frames={record['frames']}", flush=True)
    else:
        from PIL import Image
        for kind in p.KINDS:
            strips = [Image.open(out / f"strip_{e['index']:03d}.png") for e in manifest["episodes"] if e["kind"] == kind]
            compose(strips, out / f"sheet_{kind}.png")
            print(f"G2 SHEET composed sheet_{kind}.png ({len(strips)} episodes)")


if __name__ == "__main__":
    main()
