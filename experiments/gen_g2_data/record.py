"""G2 collector: 16 parallel shards of contiguous plan slots, then a verified merge and the seal. A fork of G1's `record.py`.

Modes (one per container):
  --gate <dir> --shard k --shards n [--kind K]   the expert gate (C7): first attempts of the 240 gate attempts, unrendered, one row each
  --pilot <shards_dir> --shard k --slots ...     named slots into a scratch shard (a slot that exhausts its attempts is skipped)
  --collect <shards_dir> --shard k [--resume]
  --status <shards_dir>                          admissions and rejections per shard, by kind, object and reason
The bars over the gate rows (`gate.verdict`, Task 5) and the merge and seal (`merge.py`, Task 6) are separate modules.

Retries (G1's): attempt a of a slot uses scene r = a // 3 (r > 0 a substitute scene of the same slot, kind and stratum, with its own
recovery parameters) and expert draw k = a % 3 (seed and home jitter); the recovery parameters, the move-angle stream and the noise
stream belong to the scene and are the same for its three draws. Each shard: its own journal (one line per attempt, with kind, object,
reason and the episode's events), its own LeRobot dataset, finalized per episode without reconstructing the dataset object (FAILURES
#41), resumable alone. Per admitted episode: `episodes/episode_NNNN.npz` (the trace, the applied commands, the events and parameters,
the scene) and `signals/episode_NNNN.npz` (S0's arrays), both before the dataset episode. The scheduler imports no simulator.
"""
import argparse
import copy
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import contract
from experiments.gen_g2_data import plan as p

# Per shard (75 slots). Simulated rejections per shard on the real plan, before any episode was collected: at most 51 (shard 5), with
# `infeasible_pose` (a cereal drop that lies flat, a property of the scene) the largest share; 120 is about twice the worst shard.
# G1's 0.8 per slot (60 per shard) was too tight for this plan.
REJECTION_BUDGET = 120
# Scenes tried per slot (scene r = 0..11, three draws each): the plan's MAX_SUBSTITUTIONS (3) is not enough, since an infeasible scene
# is infeasible for every draw and the simulation found a slot (62, cereal drop) that needs r = 4. `plan.resample_start` accepts any r.
MAX_SCENES_PER_SLOT = 12
MAX_ATTEMPTS_PER_SLOT = p.ATTEMPTS_PER_LAYOUT * MAX_SCENES_PER_SLOT
CHECK_EVERY = 5
MUJOCO_VERSION = "3.4.0"
FLAG_FEATURES = {
    "forced_open": {"dtype": "bool", "shape": (1,), "names": None},
    "noise_burst": {"dtype": "bool", "shape": (1,), "names": None},
    "recovery_index": {"dtype": "int64", "shape": (1,), "names": None},
}


class SlotExhausted(RuntimeError):
    pass


class BudgetExhausted(RuntimeError):
    pass


def jsonable(value):
    """`value` with numpy arrays and scalars as plain lists and numbers (events, recovery logs, summaries)."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    return value


# --- journal -------------------------------------------------------------------------------------

def read_journal(path):
    """Journal lines; a truncated final line (killed mid-write) is dropped, any other bad line raises."""
    lines = Path(path).read_text().splitlines()
    records = []
    for n, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if n != len(lines) - 1:
                raise
    return records


def _append(path, record):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def substitutions_of(journal):
    return {str(j["slot"]): int(j["r"]) for j in journal if j.get("admitted") and int(j.get("r", 0)) > 0}


def outcome(result):
    """What a journal line or gate row records of an attempt besides its verdict (JSON-safe)."""
    if not result:
        return {}
    summary = result.get("disturbance") or {}
    return jsonable({
        "frames": int(result.get("frames", 0)), "recoveries": int(result.get("recoveries", 0)),
        "toppled": bool(result.get("toppled", False)), "infeasible": bool(result.get("infeasible", False)),
        "fire_tick": summary.get("disturbance_tick"), "angle_used": summary.get("angle_used"),
        "angle_redraws": summary.get("angle_redraws"), "to_xy": summary.get("to_xy"),
        "noise_bursts": summary.get("noise_bursts"),
        "recovery_log": [{k: e[k] for k in ("trigger", "tick", "replan_tick", "wait_ticks", "tilt_deg", "toppled", "in_bin", "infeasible")
                          if k in e} for e in result.get("recovery_log", [])],
    })


# --- scheduler -----------------------------------------------------------------------------------

def run_schedule(plan, execute, journal_path, commit, slots, resume=False, max_attempts=MAX_ATTEMPTS_PER_SLOT,
                 strict=True, budget=REJECTION_BUDGET, check=None, dataset_count=None, log=print, tag="G2"):
    """Admit every slot in `slots` once, in order.

    A rejected attempt retries the same slot: attempt a uses scene r = a // 3 and expert draw k = a % 3. `commit` runs before the
    journal line, so a journal line never claims an episode the dataset lacks. `budget` is per shard.
    """
    journal_path = Path(journal_path)
    existing = read_journal(journal_path) if journal_path.exists() else []
    if existing and not resume:
        raise FileExistsError(f"{journal_path} is not empty; use resume")
    if resume and not existing:
        raise ValueError("Nothing to resume")
    if any(j["slot"] not in slots for j in existing):
        raise ValueError("Journal holds slots outside this shard")
    admitted_slots = {j["slot"] for j in existing if j.get("admitted")}
    if resume and dataset_count is not None and dataset_count() != len(admitted_slots):
        raise ValueError(f"Dataset holds {dataset_count()} episodes but the journal admitted {len(admitted_slots)}")
    rejected = sum(1 for j in existing if not j.get("admitted"))
    if rejected > budget:
        raise BudgetExhausted(f"{rejected} rejected attempts already exceed the budget of {budget}")
    attempts_done = Counter(j["slot"] for j in existing)
    if check:
        check(len(admitted_slots))
    for slot in slots:
        if slot in admitted_slots:
            continue
        episode = plan["episodes"][slot]
        attempt = attempts_done[slot]
        while True:
            if attempt >= max_attempts:
                if strict:
                    raise SlotExhausted(f"Slot {slot} failed {attempt} attempts on {attempt // p.ATTEMPTS_PER_LAYOUT} scenes")
                break
            r, k = divmod(attempt, p.ATTEMPTS_PER_LAYOUT)
            layout = p.resample_start(episode, r)
            draw = p.attempt_draw(layout, k)
            started = time.monotonic()
            result = frames = verdict = None   # release the previous attempt's frames and trace before the next one runs
            result, frames, verdict = execute(layout, draw)
            wall = time.monotonic() - started
            details = verdict.get("details", {})
            record = {"slot": slot, "attempt": attempt, "r": r, "k": k, "layout_id": layout["layout_id"], "identity": layout["identity"],
                      "kind": layout["kind"], "object": layout["object"], "seed": draw["seed"], "admitted": bool(verdict["admitted"]),
                      "reason": verdict["reason"], "gates": verdict["gates"], "expert_reason": details.get("expert_reason"),
                      "distractor_motion": details.get("distractor_motion"), "distractor_touched": details.get("distractor_touched"),
                      **outcome(result), "wall_seconds": round(wall, 1)}
            if verdict["admitted"]:
                started = time.monotonic()
                commit(layout, draw, frames, result)
                record["commit_seconds"] = round(time.monotonic() - started, 1)
                _append(journal_path, record)
                admitted_slots.add(slot)
            else:
                _append(journal_path, record)
                rejected += 1
            log(f"{tag} slot={slot} kind={layout['kind']} attempt={attempt} r={r} k={k} admitted={record['admitted']} "
                f"reason={record['reason']} wall={wall:.1f}s admitted_total={len(admitted_slots)} rejected_total={rejected}")
            if verdict["admitted"]:
                if check and len(admitted_slots) % CHECK_EVERY == 0:
                    check(len(admitted_slots))
                break
            if rejected > budget:
                raise BudgetExhausted(f"{rejected} rejected attempts exceed the budget of {budget}")
            attempt += 1
    return {"admitted": len(admitted_slots), "rejected": rejected}


# --- real execution --------------------------------------------------------------------------------

def make_execute(render=True):
    from experiments.gen_g2_data.episode import run_attempt
    from experiments.gen_g2_data.validate import admit

    def execute(episode, draw):
        frames = []

        def sink(frame, trace):
            frames.append({key: np.copy(v) if isinstance(v, np.ndarray) else v for key, v in frame.items()})

        result = run_attempt(episode, draw, sink, render=render)
        return result, frames, admit(episode, result, frames, images=render)

    return execute


def features():
    from experiments.paired_demonstrations.media import FEATURES
    return {**copy.deepcopy(FEATURES), **copy.deepcopy(FLAG_FEATURES)}


def create_dataset(root, repo_id):
    from experiments.paired_demonstrations.media import ENCODING, PairedDataset
    dataset = PairedDataset.create(
        repo_id=repo_id, root=Path(root) / "dataset", fps=30, features=features(),
        vcodec=ENCODING["vcodec"], encoder_threads=ENCODING["encoder_threads"], metadata_buffer_size=1)
    # One file per episode, so a shard is readable after every finalize and the merge copies videos verbatim.
    dataset.meta.info["data_files_size_in_mb"] = 0
    dataset.meta.info["video_files_size_in_mb"] = 0
    return dataset


def open_dataset(root, repo_id):
    """Reopen a finalized shard for `--resume`; once per process, never per episode."""
    from experiments.paired_demonstrations.media import ENCODING, PairedDataset
    dataset = PairedDataset(repo_id=repo_id, root=Path(root) / "dataset", video_backend="pyav")
    dataset.vcodec = ENCODING["vcodec"]
    dataset._encoder_threads = ENCODING["encoder_threads"]
    dataset.batch_encoding_size = 1
    dataset._streaming_encoder = None
    dataset.meta.info["data_files_size_in_mb"] = 0
    dataset.meta.info["video_files_size_in_mb"] = 0
    return dataset


def episode_name(episode):
    return f"episode_{episode['episode_index']:04d}.npz"


def trace_arrays(episode, draw, result):
    """What `episodes/episode_NNNN.npz` holds: the recorded physics trace, the applied commands, the events and parameters, and the
    scene that produced it. `validate.check_recorded_files` reads the identity fields back; a replay needs `initial_state`,
    `applied_action`, the teleport in `events`, the condition and the draw."""
    trace = result["trace"]
    summary = result.get("disturbance") or {}
    return dict(
        qpos=np.stack([t["qpos"] for t in trace]), ctrl=np.stack([t["ctrl"] for t in trace]),
        props_pose=np.stack([t["props_pose"] for t in trace]), phase_index=np.array([int(t["phase_index"]) for t in trace]),
        substeps=np.array([int(t["substeps"]) for t in trace]), sim_time=np.array([float(t["sim_time"]) for t in trace]),
        success_tick=np.array([bool(t["success_tick"]) for t in trace]),
        recovery_wait=np.array([bool(t["recovery_wait"]) for t in trace]),
        applied_action=np.asarray(result["applied"], dtype=np.float32), label_action=np.asarray(result["labels"], dtype=np.float32),
        forced_open=np.asarray(result["forced_open"], dtype=bool), noise_burst=np.asarray(result["noise_burst"], dtype=bool),
        recovery_index=np.asarray(result["recovery_index"], dtype=np.int64),
        initial_state=result["initial_state"], final_qpos=result["final_qpos"], joint_bounds=np.asarray(result["bounds"]),
        kind=np.asarray(episode["kind"]), identity=np.asarray(episode["identity"]), params=np.asarray(json.dumps(episode["params"])),
        events=np.asarray(json.dumps(jsonable(result["events"]))), disturbance=np.asarray(json.dumps(jsonable(summary))),
        recovery_log=np.asarray(json.dumps(jsonable(result["recovery_log"]))),
        fire_tick=np.asarray(-1 if summary.get("disturbance_tick") is None else int(summary["disturbance_tick"])),
        teleport_tick=np.asarray(next((int(e["tick"]) for e in result["events"] if e["kind"] == "teleport"), -1)),
        teleport_xy=np.asarray(next((e["to_xy"] for e in result["events"] if e["kind"] == "teleport"), (np.nan, np.nan)), dtype=np.float64),
        move_angle_used=np.asarray(np.nan if summary.get("angle_used") is None else float(summary["angle_used"])),
        move_angle_redraws=np.asarray(-1 if summary.get("angle_redraws") is None else int(summary["angle_redraws"])),
        toppled=np.asarray(bool(result["toppled"])), recoveries=np.asarray(int(result["recoveries"])),
        object=np.asarray(episode["object"]), bin=np.asarray(episode["bin"]), blue_slot=np.asarray(episode["blue_slot"]),
        start=np.asarray(episode["start"]), distractors=np.asarray([d["object"] for d in episode["distractors"]]),
        distractor_poses=np.asarray([d["pose"] for d in episode["distractors"]], dtype=np.float64).reshape(-1, 3),
        primitives=np.asarray(result["primitives"]), layout_id=np.asarray(episode["layout_id"]),
        condition_sha256=np.asarray(episode["condition_sha256"]), condition=np.asarray(json.dumps(episode["condition"])),
        home_pose_jitter_deg=np.asarray(draw["home_pose_jitter_deg"], dtype=np.float64),
        draw=np.asarray(json.dumps({"seed": int(draw["seed"]), "home_pose_jitter_deg": list(draw["home_pose_jitter_deg"])})))


def write_npz(path, arrays):
    """Atomic; replaces a file a killed earlier run left behind (the journal, not the file, says an episode is admitted)."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **arrays)
    temporary.replace(path)


class Committer:
    """Writes an admitted episode and finalizes it immediately, without reconstructing the dataset object."""

    def __init__(self, root, dataset):
        self.root, self.dataset = Path(root), dataset
        (self.root / "episodes").mkdir(exist_ok=True)
        (self.root / "signals").mkdir(exist_ok=True)

    def count(self):
        return self.dataset.meta.total_episodes

    def __call__(self, episode, draw, frames, result):
        write_npz(self.root / "episodes" / episode_name(episode), trace_arrays(episode, draw, result))
        write_npz(self.root / "signals" / episode_name(episode), result["signals"])
        for frame in frames:
            self.dataset.add_frame(frame)
        self.dataset.save_episode()
        self.dataset.finalize()


def make_check(root, provenance):
    root = Path(root)

    def check(admitted):
        free = shutil.disk_usage(root).free
        if free < contract.MIN_FREE_BYTES:
            raise RuntimeError(f"Only {free / 1024**3:.1f} GB free; need {contract.MIN_FREE_BYTES / 1024**3:.0f}")
        if contract.provenance() != provenance:
            raise RuntimeError("provenance changed during collection; aborting before the seal")

    return check


def _require_pinned_runtime():
    import mujoco
    if mujoco.__version__ != MUJOCO_VERSION:
        raise SystemExit(f"MuJoCo {mujoco.__version__} is not the pinned {MUJOCO_VERSION}; run in the robosuite image")


def shard_root(shards_dir, k):
    return Path(shards_dir) / f"shard_{k:02d}"


# --- modes -----------------------------------------------------------------------------------------

def collect_shard(shards_dir, k, shards, resume=False, slots=None, pilot=False):
    _require_pinned_runtime()
    root = shard_root(shards_dir, k)
    plan = p.build()
    provenance = contract.provenance()
    slots = list(slots) if slots is not None else p.shard_slots(k, shards)
    repo_id = f"gen_g2_shard_{k:02d}"
    if resume:
        if json.loads((root / "plan.json").read_text()) != json.loads(json.dumps(plan)):
            raise SystemExit("plan.json differs from the plan of record; not resuming")
        if json.loads((root / "provenance.json").read_text()) != provenance:
            raise SystemExit("provenance.json differs from the current source; not resuming")
        if json.loads((root / "slots.json").read_text()) != slots:
            raise SystemExit("slots.json differs from this shard's slots; not resuming")
        dataset = open_dataset(root, repo_id)
    else:
        if root.exists():
            raise SystemExit(f"No overwrite: {root} exists")
        if shutil.disk_usage(Path(shards_dir)).free < contract.MIN_FREE_BYTES:
            raise SystemExit("Not enough free disk")
        root.mkdir(parents=True)
        _write_json(root / "plan.json", plan)
        _write_json(root / "provenance.json", provenance)
        _write_json(root / "slots.json", slots)
        dataset = create_dataset(root, repo_id)
    committer = Committer(root, dataset)
    try:
        summary = run_schedule(plan, make_execute(), root / "journal.jsonl", committer, slots, resume=resume,
                               strict=not pilot, check=make_check(root, provenance),
                               dataset_count=committer.count if resume else None, tag=f"G2 shard={k}")
    finally:
        committer.dataset.finalize()
    _write_json(root / "substitutions.json", substitutions_of(read_journal(root / "journal.jsonl")))
    _write_json(root / "done.json", {**summary, "slots": [slots[0], slots[-1]]})
    print(f"G2 SHARD {k} DONE {summary}", flush=True)


def status(shards_dir):
    total = rejected = 0
    by_kind, by_object, by_reason = Counter(), Counter(), Counter()
    for root in sorted(Path(shards_dir).glob("shard_*")):
        journal = read_journal(root / "journal.jsonl") if (root / "journal.jsonl").exists() else []
        admitted = sum(j["admitted"] for j in journal)
        bad = [j for j in journal if not j["admitted"]]
        total, rejected = total + admitted, rejected + len(bad)
        by_kind.update(j.get("kind") for j in bad)
        by_object.update(j.get("object") for j in bad)
        by_reason.update(j["reason"] for j in bad)
        print(f"{root.name}: admitted={admitted} rejected={len(bad)} done={(root / 'done.json').exists()} "
              f"{dict(Counter(j['reason'] for j in bad))}")
    print(f"TOTAL admitted={total}/{p.ADMIT_COUNT} rejected={rejected}")
    print(f"REJECTED by kind={dict(by_kind)} by object={dict(by_object)} by reason={dict(by_reason)}")


def gate_row(attempt, result, verdict, wall):
    """One gate attempt as Task 5's verdict reads it: the stratum, the verdict and the expert's outcome (JSON-safe)."""
    return {"index": attempt["episode_index"], "layout_id": attempt["layout_id"], "identity": attempt["identity"],
            "kind": attempt["kind"], "params": attempt["params"], "object": attempt["object"], "bin": attempt["bin"],
            "blue_slot": attempt["blue_slot"], "quintile": attempt["quintile"], "region": attempt["region"],
            "distractor_count": attempt["distractor_count"], "primitive_count": attempt["primitive_count"],
            "table_offset_m": attempt["condition"]["table_offset_m"], "admitted": bool(verdict["admitted"]),
            "reason": verdict["reason"], "expert_reason": result["reason"], "expert_success": bool(verdict["gates"]["expert_success"]),
            "feasible": bool(verdict["gates"]["feasible"]), "fired": bool(verdict["gates"]["fired"]),
            "gates": verdict["gates"], **outcome(result), "distractor_motion": jsonable(result["distractor_motion"]),
            "distractor_touched": jsonable(verdict["details"].get("distractor_touched")), "wall_seconds": round(wall, 1)}


def gate_shard(out, k, shards, kind=None, attempts=None, tag="gate"):
    """Unrendered first attempts of this worker's share of the gate attempts (rendering does not feed physics)."""
    _require_pinned_runtime()
    attempts = p.build()["gate_attempts"] if attempts is None else attempts
    attempts = [a for a in attempts if kind is None or a["kind"] == kind][k::shards]
    execute = make_execute(render=False)
    path = Path(out) / f"{tag}_{kind or 'all'}_{k:02d}.jsonl"
    if path.exists():
        raise SystemExit(f"No overwrite: {path}")
    for attempt in attempts:
        started = time.monotonic()
        result, _, verdict = execute(attempt, p.attempt_draw(attempt, 0))
        _append(path, gate_row(attempt, result, verdict, time.monotonic() - started))
    print(f"G2 GATE SHARD {k} DONE {len(attempts)}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("gate", "pilot", "collect", "status"):
        mode.add_argument(f"--{name}", dest=name, metavar="DIR")
    parser.add_argument("--shard", type=int)
    parser.add_argument("--shards", type=int, default=contract.SHARDS)
    parser.add_argument("--slots", type=int, nargs="+")
    parser.add_argument("--kind", choices=p.KINDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.gate:
        gate_shard(args.gate, args.shard, args.shards, kind=args.kind)
    elif args.pilot:
        collect_shard(args.pilot, args.shard, args.shards, slots=args.slots, pilot=True, resume=args.resume)
    elif args.collect:
        collect_shard(args.collect, args.shard, args.shards, resume=args.resume)
    elif args.status:
        status(args.status)


if __name__ == "__main__":
    main()
