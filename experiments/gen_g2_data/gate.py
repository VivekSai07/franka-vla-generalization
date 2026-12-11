"""The pilot gate (C7): the five bars over the first-attempt gate rows, the noise deviation, determinism and the gate record.

`record.gate_shard` writes one JSONL row per gate attempt (unrendered, first attempt). This module reads them. Everything but the three
simulator modes is pure (no robosuite import): `verdict`, `noise_stats`, `compare_determinism`, `build_record`, `report`.

Bars, fixed here and never read from an argument (the plan's pinned C7; a failure is a decision for the user, not a threshold to move):
  per disturbance type  success >= 95% over feasible attempts          (drop 96, move 96: at most 4 failures; noise 48: at most 2)
  per object            success >= 90% pooled over the three types     (40 per object)
  per height quintile   success >= 90%                                 (48 per quintile)
  noise success         >= 95%
  noise deviation       median over all bursts of the burst's maximum hand deviation from the sigma = 0 run of the same draw >= 0.01 m
Definitions pinned before any run: success is the row's `expert_success`; the denominator is the rows whose `feasible` is true (only
`infeasible_pose` rows leave it; `not_fired` and `no_loss` rows stay in under their `expert_success`); counts of not_fired, no_loss and
infeasible_pose per kind and per object, and admitted / feasible, are reported beside every bar and are never a bar. Rates are compared
in exact integers: `count * 100 >= bar_pct * denominator`. The topple share (U1) is the share of `drop` rows with `toppled`; it is
reported with whether it is under 0.25 and nothing acts on it here.

Noise deviation: for each burst occupying ticks [s, s + length) of the noisy run, the largest 3-D distance, over those ticks, between the
finger midpoint (`expert.finger_midpoint`) of the noisy run and of the sigma = 0 run of the same draw (same scene, seed, home jitter and
noise stream; only sigma is 0, which still draws the same numbers, so the bursts start on the same ticks) at the same tick. The hand is
computed by forward kinematics from the recorded `qpos` of each tick, which is the observation before that tick's command, so a burst's
first tick shows no deviation yet and the last command's effect shows one tick after the burst; that tick is NOT in the bar's window,
but `median_next_tick` (the same maximum with one more tick) is reported beside it, never as a bar. Ticks beyond the shorter run are
ignored; a burst left with no tick to compare counts as 0.0 and is reported in `unmeasured`.

Determinism: 8 gate attempts, picked by `determinism_attempts` (the rule is in its docstring), each run twice in two separate processes;
`attempt_digest` is a sha256 over the labels, applied commands, qpos, ctrl and props_pose of every tick, the frame count, the expert's
reason and the events (floats as exact bytes). "byte-equal" only if all 8 digests match.

Modes, one per process, `python -m experiments.gen_g2_data.gate <mode>`:
  noise-deviation --out DIR --shard k --shards n   (robosuite image) this worker's noise attempts, each run with sigma and with 0
  determinism --out FILE                           (robosuite image) the 8 attempts' digests
  compare A B [--out FILE]                         two determinism files
  report --rows DIR --noise DIR --det-a F --det-b F --commit HASH --out FILE   the gate record
"""
import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import contract
from experiments.gen_g2_data import plan as p

PER_KIND_PCT = 95
PER_OBJECT_PCT = 90
PER_QUINTILE_PCT = 90
NOISE_SUCCESS_PCT = 95
NOISE_MEDIAN_DEV_M = 0.01
U1_TOPPLE_SHARE = 0.25
BARS = {"per_kind_pct": PER_KIND_PCT, "per_object_pct": PER_OBJECT_PCT, "per_quintile_pct": PER_QUINTILE_PCT,
        "noise_success_pct": NOISE_SUCCESS_PCT, "noise_median_max_dev_m": NOISE_MEDIAN_DEV_M, "u1_topple_share": U1_TOPPLE_SHARE}
DETERMINISM_COUNTS = {"drop": 3, "move": 3, "noise": 2}
ROW_FIELDS = ("index", "identity", "kind", "params", "object", "quintile", "admitted", "reason", "expert_success", "feasible", "toppled")
REPORTED = ("not_fired", "no_loss")


def meets(count, denominator, pct):
    """`count / denominator >= pct / 100` in exact integers; false for an empty denominator."""
    return int(denominator) > 0 and int(count) * 100 >= int(pct) * int(denominator)


# --- the five bars ---------------------------------------------------------------------------------

def _tally(rows):
    feasible = [r for r in rows if r["feasible"]]
    return {"attempts": len(rows), "feasible": len(feasible), "success": sum(bool(r["expert_success"]) for r in feasible),
            "failures": sum(not r["expert_success"] for r in feasible), "admitted": sum(bool(r["admitted"]) for r in rows),
            "not_fired": sum(r["reason"] == "not_fired" for r in rows), "no_loss": sum(r["reason"] == "no_loss" for r in rows),
            "infeasible": len(rows) - len(feasible)}


def _bar(rows, pct):
    out = _tally(rows)
    out.update(bar_pct=pct, rate=out["success"] / out["feasible"] if out["feasible"] else None,
               **{"pass": meets(out["success"], out["feasible"], pct)})
    return out


def _check(rows):
    for r in rows:
        missing = [k for k in ROW_FIELDS if k not in r]
        if missing:
            raise ValueError(f"gate row {r.get('identity')!r} lacks {missing}")
        if r["kind"] not in p.KINDS:
            raise ValueError(f"gate row {r['identity']!r} has kind {r['kind']!r}; expected one of {p.KINDS}")


def noise_stats(entries):
    """Not a bar: the numbers behind the noise-deviation bar. `entries` are `noise_entry` dicts."""
    devs = [d for e in entries for d in e["dev"]]
    firsts = [e["dev"][0] for e in entries if e["dev"]]
    later = [d for e in entries for d in e.get("dev_next_tick", [])]
    return {"episodes": len(entries), "bursts": len(devs), "median": statistics.median(devs) if devs else None,
            "median_first_bursts": statistics.median(firsts) if firsts else None, "min": min(devs) if devs else None,
            "median_next_tick": statistics.median(later) if later else None,
            "max": max(devs) if devs else None, "unmeasured_bursts": sum(int(e["unmeasured"]) for e in entries),
            "timing_differs": [e["identity"] for e in entries if not e["timing_equal"]],
            "lengths_differ": [e["identity"] for e in entries if not e["lengths_equal"]]}


def verdict(rows, noise=None):
    """Every bar with its counts; `noise` is the list of `noise_entry` dicts (without it the noise-deviation bar is unmeasured and fails).

    Keys: `per_kind`, `per_object`, `per_quintile` (tables of tallies), `noise_success`, `noise_median_max_dev_m` (the five bars, each with
    `pass`), `infeasible`, `not_fired` (totals), `topple_share` (float, drop rows), `topple`, `counts` (not_fired, no_loss, infeasible per
    kind and per object), `yield` (admitted / feasible), `passed` (all five bars, with all three types, all quintiles and every planned
    object present)."""
    rows = list(rows)
    _check(rows)
    by = lambda key, values: {v: [r for r in rows if str(r[key]) == str(v)] for v in values}
    kinds = by("kind", p.KINDS)
    objects = by("object", sorted({r["object"] for r in rows}))
    quintiles = by("quintile", range(p.QUINTILES))
    per_kind = {k: _bar(v, PER_KIND_PCT) for k, v in kinds.items()}
    per_object = {k: _bar(v, PER_OBJECT_PCT) for k, v in objects.items()}
    per_quintile = {str(k): _bar(v, PER_QUINTILE_PCT) for k, v in quintiles.items()}
    noise_success = _bar(kinds["noise"], NOISE_SUCCESS_PCT)
    if noise:
        stats = noise_stats(noise)
        deviation = {**stats, "measured": True, "bar_m": NOISE_MEDIAN_DEV_M,
                     "pass": stats["median"] is not None and stats["median"] >= NOISE_MEDIAN_DEV_M}
    else:
        deviation = {"measured": False, "bar_m": NOISE_MEDIAN_DEV_M, "median": None, "pass": False}
    drops = kinds["drop"]
    toppled = sum(bool(r["toppled"]) for r in drops)
    share = toppled / len(drops) if drops else None
    counts = {name: {"total": sum(r["reason"] == name for r in rows), "by_kind": {k: _tally(v)[name] for k, v in kinds.items()},
                     "by_object": {k: _tally(v)[name] for k, v in objects.items()}} for name in REPORTED}
    counts["infeasible"] = {"total": sum(not r["feasible"] for r in rows), "by_kind": {k: _tally(v)["infeasible"] for k, v in kinds.items()},
                            "by_object": {k: _tally(v)["infeasible"] for k, v in objects.items()}}

    def rate(group):
        t = _tally(group)
        return {"admitted": t["admitted"], "feasible": t["feasible"], "rate": t["admitted"] / t["feasible"] if t["feasible"] else None}

    def fires(group):
        ticks = [int(r["fire_tick"]) for r in group if r.get("fire_tick") is not None]
        return {"fired": len(ticks), "at_tick_0": sum(t == 0 for t in ticks), "min": min(ticks, default=None),
                "median": statistics.median(ticks) if ticks else None, "max": max(ticks, default=None)}

    out = {"per_kind": per_kind, "per_object": per_object, "per_quintile": per_quintile, "noise_success": noise_success,
           "noise_median_max_dev_m": deviation, "infeasible": counts["infeasible"]["total"], "not_fired": counts["not_fired"]["total"],
           "topple_share": share,
           "topple": {"toppled": toppled, "drop_rows": len(drops), "u1_threshold": U1_TOPPLE_SHARE,
                      "below_u1_threshold": share is not None and share < U1_TOPPLE_SHARE},
           "counts": counts, "yield": {"all": rate(rows), **{k: rate(v) for k, v in kinds.items()}},
           "fire_ticks": {k: fires(v) for k, v in kinds.items()}}
    bars = [*per_kind.values(), *per_object.values(), *per_quintile.values(), noise_success, deviation]
    out["passed"] = bool(all(b["pass"] for b in bars) and len(per_kind) == 3 and len(per_quintile) == p.QUINTILES
                         and set(p.OBJECTS) <= set(per_object))
    return out


# --- rows ---------------------------------------------------------------------------------------------

def _sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_rows(directory):
    """(rows sorted by index, {file name: sha256}) of every `gate_*.jsonl` in `directory`."""
    files = sorted(Path(directory).glob("gate_*.jsonl"))
    if not files:
        raise ValueError(f"no gate_*.jsonl in {directory}")
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["index"]), {f.name: _sha256_file(f) for f in files}


def check_rows(rows, attempts):
    """Raises ValueError unless `rows` are exactly one row per planned gate attempt, with the planned index, kind, object, quintile and params."""
    seen = Counter(r["identity"] for r in rows)
    twice = sorted(i for i, n in seen.items() if n > 1)
    if twice:
        raise ValueError(f"gate rows twice: {twice[:5]}")
    planned = {a["identity"]: a for a in attempts}
    missing = sorted(set(planned) - set(seen))
    extra = sorted(set(seen) - set(planned))
    if missing or extra:
        raise ValueError(f"gate rows missing {len(missing)} ({missing[:3]}), unplanned {len(extra)} ({extra[:3]})")
    for r in rows:
        a = planned[r["identity"]]
        if r["index"] != a["episode_index"] or any(r.get(key) != a[key] for key in ("kind", "object", "quintile", "params", "layout_id")):
            raise ValueError(f"gate row {r['identity']!r} differs from the plan; rows from another plan")


# --- noise deviation ------------------------------------------------------------------------------------

def burst_deviations(hand_noisy, hand_clean, bursts, extra=0):
    """Per burst `[start, length]`: the largest 3-D distance between the two hand paths over ticks [start, start + length) that exist
    in both; None if no tick of the burst exists in both. `extra` ticks after the burst are included only for the reported (never
    barred) sensitivity `dev_next_tick`: the observation of a tick precedes that tick's command, so the last command's effect shows
    one tick after the burst."""
    noisy, clean = np.asarray(hand_noisy, dtype=float), np.asarray(hand_clean, dtype=float)
    n = min(len(noisy), len(clean))
    out = []
    for start, length in bursts:
        start, stop = int(start), min(int(start) + int(length) + int(extra), n)
        out.append(float(np.max(np.linalg.norm(noisy[start:stop] - clean[start:stop], axis=1))) if stop > start else None)
    return out


def noise_entry(attempt, hand_noisy, hand_clean, bursts, bursts_clean):
    devs = burst_deviations(hand_noisy, hand_clean, bursts)
    dev = [0.0 if d is None else d for d in devs]
    return {"identity": attempt["identity"], "index": attempt["episode_index"], "sigma": attempt["params"]["sigma"],
            "bursts": [list(b) for b in bursts], "bursts_clean": [list(b) for b in bursts_clean], "dev": dev,
            "dev_next_tick": [0.0 if d is None else d for d in burst_deviations(hand_noisy, hand_clean, bursts, extra=1)],
            "first_dev": dev[0] if dev else None, "unmeasured": sum(d is None for d in devs),
            "timing_equal": [list(b) for b in bursts] == [list(b) for b in bursts_clean],
            "lengths_equal": len(hand_noisy) == len(hand_clean), "frames_noisy": len(hand_noisy), "frames_clean": len(hand_clean)}


def hand_path(model, qpos):
    """The finger midpoint at every recorded tick, by forward kinematics from the tick's `qpos` (robosuite image)."""
    import mujoco
    from experiments.gen_g2_data.expert import finger_midpoint
    data = mujoco.MjData(model)
    out = []
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        out.append(finger_midpoint(model, data).copy())
    return np.asarray(out)


def _run(attempt):
    from experiments.gen_g2_data.episode import run_attempt
    return run_attempt(attempt, p.attempt_draw(attempt, 0), lambda frame, trace: None, render=False)


def noise_pair(attempt):
    """(the planned run, the run of the same draw with sigma = 0) of one noise attempt (robosuite image)."""
    return _run(attempt), _run({**attempt, "params": {**attempt["params"], "sigma": 0.0}})


def entry_of_pair(attempt, noisy, clean):
    paths = [hand_path(r["model"], [t["qpos"] for t in r["trace"]]) for r in (noisy, clean)]
    return noise_entry(attempt, paths[0], paths[1], noisy["disturbance"]["noise_bursts"], clean["disturbance"]["noise_bursts"])


def run_noise_pair(attempt):
    """`noise_entry` of one noise attempt: the planned run against the sigma = 0 run of the same draw (robosuite image)."""
    return entry_of_pair(attempt, *noise_pair(attempt))


# --- determinism ------------------------------------------------------------------------------------------

def determinism_attempts(attempts):
    """Eight gate attempts, 3 `drop`, 3 `move`, 2 `noise`: within each kind's attempts (in plan order, n of them) and for c picks, pick i
    (0-based) is at position `i * n // c + n // (2 * c)`: evenly spaced, centred in its stretch (96, 3: 16, 48, 80; 48, 2: 12, 36)."""
    out = []
    for kind, c in DETERMINISM_COUNTS.items():
        own = [a for a in attempts if a["kind"] == kind]
        n = len(own)
        out += [own[i * n // c + n // (2 * c)] for i in range(c)]
    return out


def canonical(value):
    """JSON-safe, order-independent form with floats as exact hex and arrays as dtype, shape and bytes."""
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [canonical(v) for v in value]
    if isinstance(value, np.ndarray):
        return {"nd": [str(value.dtype), list(value.shape), np.ascontiguousarray(value).tobytes().hex()]}
    if isinstance(value, np.generic):
        return canonical(value.item())
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return {"f": value.hex()}
    raise TypeError(f"cannot canonicalise {type(value).__name__}")


def attempt_digest(result):
    """sha256 over labels, applied, qpos, ctrl, props_pose per tick, the frame count, the expert reason and the events. An attempt with
    no frames (a disturbance that fired at tick 0 and was refused on every redraw: reason `not_fired`) hashes each empty trace key as its
    name and an `empty` marker; its frame count of 0 and its reason and events still separate it from every other attempt."""
    hasher = hashlib.sha256()

    def put(name, array):
        array = np.ascontiguousarray(array)
        hasher.update(json.dumps([name, str(array.dtype), list(array.shape)]).encode())
        hasher.update(array.tobytes())

    for key in ("labels", "applied"):
        put(key, np.asarray(result[key]))
    for key in ("qpos", "ctrl", "props_pose"):
        if result["trace"]:
            put(key, np.stack([np.asarray(t[key]) for t in result["trace"]]))
        else:
            hasher.update(json.dumps([key, "empty", [0]]).encode())
    hasher.update(json.dumps(["frames", int(result["frames"]), "reason", str(result["reason"])]).encode())
    hasher.update(json.dumps(canonical(result["events"]), sort_keys=True, separators=(",", ":")).encode())
    return hasher.hexdigest()


def run_determinism(attempts):
    """{"attempts": [{identity, index, digest, frames, reason}], "pid", "time"}: this process's digests of `determinism_attempts`."""
    import os
    out = []
    for a in determinism_attempts(attempts):
        result = _run(a)
        out.append({"identity": a["identity"], "index": a["episode_index"], "kind": a["kind"], "digest": attempt_digest(result),
                    "frames": int(result["frames"]), "reason": result["reason"]})
        print(f"G2 DETERMINISM {a['identity']} {out[-1]['digest'][:16]} frames={out[-1]['frames']}", flush=True)
    return {"attempts": out, "pid": os.getpid(), "time": time.time()}


def load_determinism(first, second, planned):
    """The two determinism files as dicts. Raises ValueError if the files are byte-identical (the same file or a copy proves nothing) or if
    either does not hold exactly the `planned` attempts (`determinism_attempts` of the plan), identity and kind, in order."""
    if _sha256_file(first) == _sha256_file(second):
        raise ValueError(f"determinism files {first} and {second} are identical (sha256); one run compared with itself proves nothing")
    want = [(a["identity"], a["kind"]) for a in planned]
    out = []
    for path in (first, second):
        data = json.loads(Path(path).read_text())
        got = [(x.get("identity"), x.get("kind")) for x in data["attempts"]]
        if got != want:
            raise ValueError(f"determinism file {path} does not hold the planned {len(want)} attempts in order (identity, kind): "
                             f"holds {got[:3]}..., planned {want[:3]}...")
        out.append(data)
    return out


def compare_determinism(first, second):
    """"byte-equal" only if both runs are the same 8 attempts and every digest matches."""
    a, b = first["attempts"], second["attempts"]
    same_set = [x["identity"] for x in a] == [x["identity"] for x in b] and len(a) == sum(DETERMINISM_COUNTS.values())
    differs = [x["identity"] for x, y in zip(a, b) if x["digest"] != y["digest"]] if same_set else [x["identity"] for x in a]
    return {"verdict": "byte-equal" if same_set and not differs else "differs", "attempts": len(a), "attempts_second": len(b),
            "equal": len(a) - len(differs) if same_set else 0, "differs": differs, "same_attempts": same_set,
            "pids": [first.get("pid"), second.get("pid")]}


# --- record -------------------------------------------------------------------------------------------------

def load_noise(directory):
    files = sorted(Path(directory).glob("noisedev_*.json"))
    entries = [e for f in files for e in json.loads(f.read_text())["entries"]]
    return sorted(entries, key=lambda e: e["index"]), {f.name: _sha256_file(f) for f in files}


def build_record(rows_dir, noise_dir, det_a, det_b, commit, provenance=contract.provenance):
    plan = p.build()
    rows, row_hashes = load_rows(rows_dir)
    check_rows(rows, plan["gate_attempts"])
    entries, noise_hashes = load_noise(noise_dir)
    planned_noise = sorted(a["identity"] for a in plan["gate_attempts"] if a["kind"] == "noise")
    if sorted(e["identity"] for e in entries) != planned_noise:
        raise ValueError(f"noise files must hold each of the {len(planned_noise)} noise attempts once; hold {len(entries)}")
    determinism = compare_determinism(*load_determinism(det_a, det_b, determinism_attempts(plan["gate_attempts"])))
    result = verdict(rows, entries)
    return {"commit": commit, "plan_sha256": p.digest(plan), "plan_pinned_sha256": p.PLAN_SHA256, "heights": p.HEIGHTS,
            "provenance_sha256": hashlib.sha256(json.dumps(provenance(), sort_keys=True).encode()).hexdigest(),
            "bars": dict(BARS), "row_files_sha256": row_hashes, "noise_files_sha256": noise_hashes,
            "determinism_files_sha256": {Path(f).name: _sha256_file(f) for f in (det_a, det_b)},
            "verdict": result, "noise_entries": entries, "determinism": determinism,
            "gate_passed": bool(result["passed"] and determinism["verdict"] == "byte-equal" and p.digest(plan) == p.PLAN_SHA256)}


def write_record(path, record):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"No overwrite: {path}")
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def summary_lines(record):
    v = record["verdict"]
    lines = [f"per_kind: " + ", ".join(f"{k} {t['success']}/{t['feasible']} {'PASS' if t['pass'] else 'FAIL'}" for k, t in v["per_kind"].items()),
             "per_object: " + ", ".join(f"{k} {t['success']}/{t['feasible']} {'PASS' if t['pass'] else 'FAIL'}" for k, t in v["per_object"].items()),
             "per_quintile: " + ", ".join(f"{k} {t['success']}/{t['feasible']} {'PASS' if t['pass'] else 'FAIL'}" for k, t in v["per_quintile"].items()),
             f"noise_success: {v['noise_success']['success']}/{v['noise_success']['feasible']} {'PASS' if v['noise_success']['pass'] else 'FAIL'}"]
    d = v["noise_median_max_dev_m"]
    lines.append(f"noise_median_max_dev_m: median {d['median']} over {d.get('bursts')} bursts (bar {d['bar_m']}) {'PASS' if d['pass'] else 'FAIL'}; "
                 f"first bursts {d.get('median_first_bursts')}, with the next tick {d.get('median_next_tick')} (not bars)")
    t = v["topple"]
    lines += [f"topple_share: {t['toppled']}/{t['drop_rows']} = {v['topple_share']} below_u1_threshold={t['below_u1_threshold']}",
              f"infeasible={v['infeasible']} not_fired={v['not_fired']} no_loss={v['counts']['no_loss']['total']} yield={v['yield']['all']}",
              "fire_ticks: " + ", ".join(f"{k} {f}" for k, f in v["fire_ticks"].items()),
              f"determinism: {record['determinism']['verdict']} ({record['determinism']['equal']}/{record['determinism']['attempts']})",
              f"bars_passed={v['passed']} gate_passed={record['gate_passed']}"]
    return lines


# --- CLI ----------------------------------------------------------------------------------------------------

def _write_new(path, value):
    path = Path(path)
    if path.exists():
        raise SystemExit(f"No overwrite: {path}")
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    nd = sub.add_parser("noise-deviation")
    nd.add_argument("--out", required=True)
    nd.add_argument("--shard", type=int, required=True)
    nd.add_argument("--shards", type=int, required=True)
    det = sub.add_parser("determinism")
    det.add_argument("--out", required=True)
    cmp_ = sub.add_parser("compare")
    cmp_.add_argument("first")
    cmp_.add_argument("second")
    cmp_.add_argument("--out")
    rep = sub.add_parser("report")
    rep.add_argument("--rows", required=True)
    rep.add_argument("--noise", required=True)
    rep.add_argument("--det-a", required=True)
    rep.add_argument("--det-b", required=True)
    rep.add_argument("--commit", required=True)
    rep.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.mode in ("noise-deviation", "determinism"):
        from experiments.gen_g2_data.record import _require_pinned_runtime
        _require_pinned_runtime()
    if args.mode == "noise-deviation":
        attempts = [a for a in p.build()["gate_attempts"] if a["kind"] == "noise"][args.shard::args.shards]
        path = Path(args.out) / f"noisedev_{args.shard:02d}.json"
        if path.exists():
            raise SystemExit(f"No overwrite: {path}")
        entries = []
        for a in attempts:
            entries.append(run_noise_pair(a))
            print(f"G2 NOISEDEV {a['identity']} bursts={len(entries[-1]['dev'])} median={statistics.median(entries[-1]['dev']) if entries[-1]['dev'] else None} "
                  f"timing_equal={entries[-1]['timing_equal']}", flush=True)
        _write_new(path, {"entries": entries})
    elif args.mode == "determinism":
        _write_new(args.out, run_determinism(p.build()["gate_attempts"]))
    elif args.mode == "compare":
        out = compare_determinism(*load_determinism(args.first, args.second, determinism_attempts(p.build()["gate_attempts"])))
        print(json.dumps(out, indent=2))
        if args.out:
            _write_new(args.out, out)
    else:
        record = build_record(args.rows, args.noise, args.det_a, args.det_b, args.commit)
        write_record(args.out, record)
        print("\n".join(summary_lines(record)))
        print(f"G2 GATE RECORD {args.out}")


if __name__ == "__main__":
    main()
