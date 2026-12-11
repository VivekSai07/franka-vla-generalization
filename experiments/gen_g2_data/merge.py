"""Merge the G2 shards into one LeRobot dataset, prove it equals the shards, then validate and seal. A fork of G1's `merge.py`.

`lerobot.datasets.aggregate.aggregate_datasets` (LeRobot 0.4.4) with file size 0 writes one data and one video file per episode: videos
are copied byte for byte, data parquet is rewritten with shifted `episode_index` / `index` / `task_index`, statistics are re-aggregated
from the shards'. `verify` checks every merged episode against its shard episode: length (episodes differ in length; nothing here
assumes one), task string, every data column (the labels, the state, the timestamps and frame indices, and the per-frame flags
`forced_open`, `noise_burst`, `recovery_index`, each with its dtype; the three index columns checked as shifted), each video file's
sha256 and its timestamps. The per-episode `episodes/` and `signals/` files are hard-linked under their plan-slot names (shards hold
contiguous slot blocks, so shard order is slot order), which needs the shards and the merged root on one mount.

Everything is refused before a byte is written unless every shard is complete and is what the plan of record and the current source
say it is (`check_shards`). Steps, each a mode of the CLI (`python -m experiments.gen_g2_data.merge MODE --run NAME ...`):
  merge     check, aggregate, verify, link, write the merged journal / plan / provenance / substitutions / merge.json; then validate and seal
            (`--no-seal` stops before validating)
  verify    re-prove an existing merged root against its shards (read only)
  validate  `validate.validate_dataset` on an existing merged root (read only)
  seal      validate, write validation.json and rejections.json, write seal.json (refuses a sealed root)
The merged root is `<contract.OUTPUT>/<run>`; the repo id is `gen_g2_data`.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import contract
from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data.record import (
    FLAG_FEATURES, REJECTION_BUDGET, _require_pinned_runtime, _write_json, read_journal, shard_root, substitutions_of,
)
from experiments.gen_g2_data.validate import rejection_report, seal, validate_dataset

MERGED_REPO_ID = "gen_g2_data"
VIDEO_KEYS = ("observation.images.image", "observation.images.image2")
DATA_PATH = "data/chunk-{chunk:03d}/file-{file:03d}.parquet"
VIDEO_PATH = "videos/{key}/chunk-{chunk:03d}/file-{file:03d}.mp4"
LINKED = ("episodes", "signals")
INDEX_COLUMNS = ("episode_index", "index", "task_index")
RUN_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _episodes(dataset_root):
    import pyarrow.parquet as pq
    rows = []
    for path in sorted((Path(dataset_root) / "meta/episodes").rglob("*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    return sorted(rows, key=lambda e: e["episode_index"])


def _tasks(dataset_root):
    import pandas as pd
    table = pd.read_parquet(Path(dataset_root) / "meta/tasks.parquet")
    return {int(i): name for name, i in zip(table.index, table["task_index"])}


def _data(dataset_root, episode):
    import pandas as pd
    path = Path(dataset_root) / DATA_PATH.format(chunk=episode["data/chunk_index"], file=episode["data/file_index"])
    frame = pd.read_parquet(path)
    return frame[frame["episode_index"] == episode["episode_index"]].reset_index(drop=True)


def _same_column(a, b):
    """Equal values, shape and dtype (a flag column must stay bool and `recovery_index` int64)."""
    x, y = np.stack(a.to_numpy()), np.stack(b.to_numpy())
    return x.dtype == y.dtype and x.shape == y.shape and np.array_equal(x, y)


def verify(shard_dataset_roots, merged_root):
    """Every merged episode equals its shard episode; raises on the first difference, returns a summary."""
    merged = _episodes(merged_root)
    merged_tasks = _tasks(merged_root)
    expected = [(k, e) for k, root in enumerate(shard_dataset_roots) for e in _episodes(root)]
    if [e["episode_index"] for e in merged] != list(range(len(expected))):
        raise ValueError(f"merged holds {len(merged)} episodes, shards hold {len(expected)}")
    merged_features = json.loads((Path(merged_root) / "meta/info.json").read_text())["features"]
    for k, root in enumerate(shard_dataset_roots):
        if json.loads((Path(root) / "meta/info.json").read_text())["features"] != merged_features:
            raise ValueError(f"merged features differ from shard {k}'s")
    frames = 0
    for i, (m, (k, s)) in enumerate(zip(merged, expected)):
        root = shard_dataset_roots[k]
        if m["length"] != s["length"] or list(m["tasks"]) != list(s["tasks"]):
            raise ValueError(f"episode {i}: length or task differs from shard {k} episode {s['episode_index']}")
        md, sd = _data(merged_root, m), _data(root, s)
        if len(md) != m["length"] or len(sd) != s["length"]:
            raise ValueError(f"episode {i}: data rows differ from the episode length")
        if set(md.columns) != set(sd.columns) or not set(FLAG_FEATURES) <= set(md.columns):
            raise ValueError(f"episode {i}: data columns differ from shard {k}, or a per-frame flag is missing")
        for column in sd.columns:
            if column not in INDEX_COLUMNS and not _same_column(md[column], sd[column]):
                raise ValueError(f"episode {i}: column {column} differs from shard {k}")
        shard_tasks = _tasks(root)
        if [merged_tasks[t] for t in md["task_index"]] != [shard_tasks[t] for t in sd["task_index"]]:
            raise ValueError(f"episode {i}: task strings differ from shard {k}")
        if (md["episode_index"] != i).any() or not np.array_equal(md["index"].to_numpy(), np.arange(frames, frames + len(md))):
            raise ValueError(f"episode {i}: episode_index/index not contiguous after the merge")
        if (m["dataset_from_index"], m["dataset_to_index"]) != (frames, frames + len(md)):
            raise ValueError(f"episode {i}: dataset_from_index/dataset_to_index do not span its frames")
        for key in VIDEO_KEYS:
            mv = Path(merged_root) / VIDEO_PATH.format(key=key, chunk=m[f"videos/{key}/chunk_index"], file=m[f"videos/{key}/file_index"])
            sv = Path(root) / VIDEO_PATH.format(key=key, chunk=s[f"videos/{key}/chunk_index"], file=s[f"videos/{key}/file_index"])
            if _sha256(mv) != _sha256(sv):
                raise ValueError(f"episode {i}: video {key} bytes differ from shard {k}")
            for t in ("from_timestamp", "to_timestamp"):
                if m[f"videos/{key}/{t}"] != s[f"videos/{key}/{t}"]:
                    raise ValueError(f"episode {i}: video {key} {t} differs from shard {k}")
        frames += len(md)
    info = json.loads((Path(merged_root) / "meta/info.json").read_text())
    if info["total_episodes"] != len(merged) or info["total_frames"] != frames:
        raise ValueError("merged info.json totals differ from the episodes")
    return {"episodes": len(merged), "frames": frames, "shards": len(shard_dataset_roots),
            "videos_verified": len(merged) * len(VIDEO_KEYS)}


def aggregate(shard_dataset_roots, merged_root):
    from lerobot.datasets.aggregate import aggregate_datasets
    aggregate_datasets(repo_ids=[f"gen_g2_shard_{k:02d}" for k in range(len(shard_dataset_roots))],
                       aggr_repo_id=MERGED_REPO_ID, roots=[Path(r) for r in shard_dataset_roots],
                       aggr_root=Path(merged_root), data_files_size_in_mb=0, video_files_size_in_mb=0)


def link_recorded_files(roots, out):
    """Hard-link every shard's `episodes/` and `signals/` files into `out`; a name present twice is an error."""
    for folder in LINKED:
        (Path(out) / folder).mkdir()
        for root in roots:
            for npz in sorted((Path(root) / folder).glob("*.npz")):
                target = Path(out) / folder / npz.name
                if target.exists():
                    raise ValueError(f"{folder}/{npz.name} is in two shards")
                os.link(npz, target)


def out_path(run, root=contract.ROOT):
    """`<root>/<contract.OUTPUT>/<run>`; a run name is one plain path component that cannot be mistaken for a shard or gate folder."""
    if not RUN_NAME.fullmatch(run) or run.startswith(("shard_", "gate_")) or run.endswith("_shards"):
        raise SystemExit(f"Not a run name: {run!r}")
    return Path(root) / contract.OUTPUT / run


def _read_json(path):
    return json.loads(Path(path).read_text())


def check_shards(shards_dir, shards, plan, provenance, slots_of=p.shard_slots, budget=REJECTION_BUDGET):
    """Refuse (SystemExit) unless every shard is complete and is the shard of this plan and source; returns its roots and the merged
    journal (every shard's lines, in shard order, which is slot order)."""
    total = len(plan["episodes"])
    plan_of_record = json.loads(json.dumps(plan))
    roots, journal, admitted_all = [], [], []
    for k in range(shards):
        root = shard_root(shards_dir, k)
        if not root.is_dir():
            raise SystemExit(f"{root.name}: missing")
        if not (root / "done.json").exists():
            raise SystemExit(f"{root.name}: done.json missing, the shard is not finished")
        if _read_json(root / "plan.json") != plan_of_record:
            raise SystemExit(f"{root.name}: plan.json differs from the plan of record")
        if _read_json(root / "provenance.json") != provenance:
            raise SystemExit(f"{root.name}: provenance differs from the current source")
        slots = slots_of(k, shards, total)
        if _read_json(root / "slots.json") != slots:
            raise SystemExit(f"{root.name}: slots.json is not shard {k}'s slot block")
        lines = read_journal(root / "journal.jsonl")
        if any(j["slot"] not in slots for j in lines):
            raise SystemExit(f"{root.name}: the journal holds a slot outside this shard")
        admitted = [j for j in lines if j["admitted"]]
        if [j["slot"] for j in admitted] != slots:
            raise SystemExit(f"{root.name}: the journal's admitted slots are not exactly this shard's slots")
        rejected = len(lines) - len(admitted)
        if rejected > budget:
            raise SystemExit(f"{root.name}: {rejected} rejected attempts exceed the budget of {budget}")
        done = _read_json(root / "done.json")
        if (done.get("admitted"), done.get("rejected"), done.get("slots")) != (len(slots), rejected, [slots[0], slots[-1]]):
            raise SystemExit(f"{root.name}: done.json's admitted/rejected counts or slots differ from the journal "
                             f"({len(slots)}/{rejected}); done.json says {done}")
        if _read_json(root / "substitutions.json") != substitutions_of(lines):
            raise SystemExit(f"{root.name}: substitutions.json differs from the journal")
        if [e["length"] for e in _episodes(root / "dataset")] != [int(j["frames"]) for j in admitted]:
            raise SystemExit(f"{root.name}: the dataset's episode lengths differ from the journal's frame counts")
        roots.append(root)
        journal += lines
        admitted_all += [j["slot"] for j in admitted]
    if admitted_all != list(range(total)):
        raise SystemExit("The shards' admitted slots do not partition the plan's slots")
    return roots, journal


def check_disk(roots, out, min_free=contract.MIN_FREE_BYTES):
    """The merge copies every video, so the merged root is about the size of the shards' datasets; the floor holds afterwards."""
    need = sum(q.stat().st_size for root in roots for q in (root / "dataset").rglob("*") if q.is_file())
    anchor = Path(out)
    while not anchor.exists():
        anchor = anchor.parent
    free = shutil.disk_usage(anchor).free
    if free - need < min_free:
        raise SystemExit(f"Only {free / 1024**3:.1f} GB free; the merge copies {need / 1024**3:.1f} GB and must leave "
                         f"{min_free / 1024**3:.0f} GB")


def merge_shards(shards_dir, out, shards, plan, provenance, slots_of=p.shard_slots, min_free=contract.MIN_FREE_BYTES):
    """Check, aggregate, verify and write everything but the validation and the seal; returns (roots, journal, verify report)."""
    out = Path(out)
    if out.exists():
        raise SystemExit(f"No overwrite: {out}")
    roots, journal = check_shards(shards_dir, shards, plan, provenance, slots_of)
    check_disk(roots, out, min_free)
    out.mkdir(parents=True)
    dataset_roots = [r / "dataset" for r in roots]
    aggregate(dataset_roots, out / "dataset")
    report = verify(dataset_roots, out / "dataset")
    with (out / "journal.jsonl").open("w") as stream:
        for line in journal:
            stream.write(json.dumps(line, allow_nan=False) + "\n")
    link_recorded_files(roots, out)
    _write_json(out / "plan.json", plan)
    _write_json(out / "provenance.json", provenance)
    _write_json(out / "substitutions.json", substitutions_of(journal))
    _write_json(out / "merge.json", {**report, "shard_roots": [r.name for r in roots]})
    return roots, journal, report


def finish(out, plan, provenance, journal, validate=validate_dataset):
    """Validate the merged root against the plan and the journal, record the validation and the rejection report, then seal."""
    out = Path(out)
    if (out / "seal.json").exists():
        raise SystemExit(f"Already sealed: {out}")
    validation = validate(out, plan, journal)
    _write_json(out / "validation.json", validation)
    _write_json(out / "rejections.json", rejection_report(plan, journal))
    return seal(out, plan, provenance)


def merge_and_seal(shards_dir, run, shards=contract.SHARDS, seal_now=True, root=contract.ROOT):
    _require_pinned_runtime()
    plan = p.build()
    contract.check_plan(plan)
    provenance = contract.provenance()
    out = out_path(run, root)
    _, journal, report = merge_shards(shards_dir, out, shards, plan, provenance)
    print(f"G2 MERGE VERIFIED {report}", flush=True)
    if not seal_now:
        return report
    sealed = finish(out, plan, provenance, journal)
    print(f"G2 SEALED episodes={sealed['episodes']} fingerprint={sealed['fingerprint']}", flush=True)
    return report


def _existing_root(run, root=contract.ROOT):
    """An existing merged root with the plan of record and the current source it was merged under; returns (out, plan, provenance, journal)."""
    out = out_path(run, root)
    if not (out / "merge.json").exists():
        raise SystemExit(f"{out} is not a merged root (no merge.json)")
    plan = p.build()
    contract.check_plan(plan)
    provenance = contract.provenance()
    if _read_json(out / "plan.json") != json.loads(json.dumps(plan)) or _read_json(out / "provenance.json") != provenance:
        raise SystemExit(f"{out}: plan.json or provenance.json differs from the plan of record or the current source")
    return out, plan, provenance, read_journal(out / "journal.jsonl")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    modes = parser.add_subparsers(dest="mode", required=True)
    for name in ("merge", "verify", "validate", "seal"):
        mode = modes.add_parser(name)
        mode.add_argument("--run", required=True, help=f"run name: the merged root is {contract.OUTPUT}/<run>")
        if name in ("merge", "verify"):
            mode.add_argument("--shards-dir", required=True)
            mode.add_argument("--shards", type=int, default=contract.SHARDS)
    modes.choices["merge"].add_argument("--no-seal", action="store_true", help="stop after the verified merge")
    args = parser.parse_args(argv)
    if args.mode == "merge":
        merge_and_seal(args.shards_dir, args.run, args.shards, seal_now=not args.no_seal)
        return
    out, plan, provenance, journal = _existing_root(args.run)
    if args.mode == "verify":
        roots, _ = check_shards(args.shards_dir, args.shards, plan, provenance)
        print(f"G2 MERGE VERIFIED {verify([r / 'dataset' for r in roots], out / 'dataset')}", flush=True)
        return
    _require_pinned_runtime()
    if args.mode == "validate":
        print(json.dumps(validate_dataset(out, plan, journal), indent=2))
    else:
        sealed = finish(out, plan, provenance, journal)
        print(f"G2 SEALED episodes={sealed['episodes']} fingerprint={sealed['fingerprint']}", flush=True)


if __name__ == "__main__":
    main()
