"""G2 admission of one attempt, validation of the merged dataset, the rejection report, fingerprint and seal. A fork of G1's `validate.py`.

Imports no robosuite at module level; `admit` takes its replay and contact functions as parameters so it is testable without a simulator.
G1's gates are kept (`expert_success`, `distractors`, `frames`, `replay`, `labels`, `schema`, `signals`) and three are added (C3, C6):
`fired` (the `drop`/`move` disturbance fired and, for `move`, was placed; a `noise` episode ran at least one burst), `recovered` (a `drop`
lost the grasp after it fired, read from the expert's `recovery_log`; a `move` re-planned from the teleport) and `feasible` (no re-plan
stopped on `infeasible_pose`). The rejection reason is the first failing check in `REASON_ORDER`: `not_fired`, `infeasible_pose`,
`no_loss`, then `recoveries_exhausted` or `expert` for a failed expert, then G1's gate names. Episodes vary in length (at most
`plan.MAX_TICKS`); the journal records each admitted episode's frame count and the dataset must hold exactly that.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import contract
from experiments.gen_g2_data import plan as p

GATES = ("expert_success", "distractors", "frames", "replay", "labels", "schema", "signals", "fired", "recovered", "feasible")
REASON_ORDER = ("fired", "feasible", "recovered", "expert_success", "distractors", "frames", "replay", "labels", "schema", "signals")
GATE_REASONS = {"fired": "not_fired", "feasible": "infeasible_pose", "recovered": "no_loss"}
REASONS = ("not_fired", "infeasible_pose", "no_loss", "recoveries_exhausted", "expert", "distractors", "frames", "replay", "labels",
           "schema", "signals")
STABLE_TICKS = 30
CAMERA_KEYS = ("observation.images.image", "observation.images.image2")
FLAGS = {"forced_open": np.bool_, "noise_burst": np.bool_, "recovery_index": np.int64}


def _default_replay(episode, result, frames):
    from experiments.gen_g2_data.episode import replay_signals
    return {"ok": True, **replay_signals(result)}


def _default_contacts(result, frames):
    from experiments.gen_g2_data.episode import distractor_contacts
    return distractor_contacts(result)


def _schema_ok(frames, images):
    for frame in frames:
        state, action = np.asarray(frame["observation.state"]), np.asarray(frame["action"])
        if state.dtype != np.float32 or state.shape != (9,) or action.dtype != np.float32 or action.shape != (8,):
            return False
        for key, dtype in FLAGS.items():
            value = frame.get(key)
            if not isinstance(value, np.ndarray) or value.dtype != dtype or value.shape != (1,):
                return False
        for key in CAMERA_KEYS if images else ():
            image = frame.get(key)
            if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.shape != (512, 512, 3):
                return False
    return True


def _labels_ok(episode, result, frames):
    """The instruction, and every frame's label and flags are the expert's per-tick record."""
    if episode["instruction"] != p.instruction(episode["object"], episode["bin"]):
        return False
    if any(frame["task"] != episode["instruction"] for frame in frames):
        return False
    try:
        if not np.array_equal(np.stack([np.asarray(f["action"]) for f in frames]), np.asarray(result["labels"])):
            return False
        return all(np.array_equal(np.concatenate([np.asarray(f[key]) for f in frames]), np.asarray(result[key])) for key in FLAGS)
    except (KeyError, ValueError):
        return False


def distractors_ok(episode, result, report):
    """Every distractor present and touched by nothing but the table, at any physics substep."""
    expected = [d["object"] for d in episode["distractors"]] + [f"{s}_{c}" for s, c, *_ in p.condition_of(episode).primitives]
    if sorted(result["distractors"]) != sorted(expected):
        return False
    return not report["touched"]


def signals_ok(arrays, episode, frames):
    """The S0 sidecar checks (shapes, dtypes, finite, monotone segments) on this episode's arrays."""
    from experiments.vla_inputs_signals.sidecar import check_arrays
    try:
        check_arrays(arrays, int(episode["episode_index"]), frames)
    except ValueError:
        return False
    return True


def fired(episode, result):
    """`drop`/`move`: the disturbance fired (a move whose every angle was refused did not); `noise`: at least one burst ran."""
    summary = result.get("disturbance") or {}
    if episode["kind"] == "noise":
        return len(summary.get("noise_bursts", [])) > 0
    return bool(summary.get("disturbance_fired")) and summary.get("disturbance") == episode["kind"]


def recovered(episode, result):
    """`drop`: a lost grasp detected at or after the fire tick; `move`: the re-plan from the teleport; `noise`: nothing to recover."""
    log = result.get("recovery_log") or []
    if episode["kind"] == "drop":
        tick = (result.get("disturbance") or {}).get("disturbance_tick")
        return tick is not None and any(e["trigger"] == "lost_grasp" and e["tick"] >= tick for e in log)
    if episode["kind"] == "move":
        return any(e["trigger"] == "teleport" for e in log)
    return True


def admit(episode, result, frames, replay=_default_replay, contacts=_default_contacts, images=True):
    """Record every gate; `reason` is the first failing check in REASON_ORDER, or "admitted". `images=False` for unrendered gate runs.
    On success `result["signals"]` holds the sidecar arrays (the committer writes them)."""
    gates, details = {}, {"distractor_motion": result["distractor_motion"], "expert_reason": result["reason"]}
    gates["fired"] = fired(episode, result)
    gates["feasible"] = not result["infeasible"]
    gates["recovered"] = recovered(episode, result)
    gates["expert_success"] = bool(result["success"]) and int(result["stable_ticks"]) >= STABLE_TICKS
    try:
        report = contacts(result, frames)
        details["distractor_touched"] = report["touched"]
        gates["distractors"] = distractors_ok(episode, result, report)
    except ValueError as exc:
        details["distractor_error"] = str(exc)
        gates["distractors"] = False
    n = len(frames)
    gates["frames"] = 0 < n <= p.MAX_TICKS and n == int(result["frames"]) == len(result["trace"]) == len(result["labels"])
    arrays = None
    if gates["expert_success"] and gates["frames"]:
        try:
            check = replay(episode, result, frames)
            arrays = check.pop("arrays", None)
            details["replay"] = {k: v for k, v in check.items() if k != "ok"}
            gates["replay"] = bool(check["ok"])
        except ValueError as exc:
            details["replay_error"] = str(exc)
            gates["replay"] = False
    else:
        gates["replay"] = False
        details["replay_error"] = "skipped: expert or frame gate failed"
    gates["labels"] = _labels_ok(episode, result, frames)
    gates["schema"] = _schema_ok(frames, images)
    gates["signals"] = bool(gates["replay"] and arrays is not None and signals_ok(arrays, episode, n))
    if gates["signals"]:
        result["signals"] = arrays
    failing = next((name for name in REASON_ORDER if not gates[name]), None)
    if failing is None:
        reason = "admitted"
    elif failing == "expert_success":
        reason = "recoveries_exhausted" if result["reason"] == "recoveries_exhausted" else "expert"
    else:
        reason = GATE_REASONS.get(failing, failing)
    return {"admitted": reason == "admitted", "gates": gates, "reason": reason, "details": details}


# --- fingerprint and seal ------------------------------------------------------------------------

def _file_digest(path):
    if path.suffix == ".json":
        value = json.loads(path.read_text())
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def fingerprint(root):
    """sha256 over {relative path: digest} of every file but root/seal.json; JSON by canonical form."""
    root, files = Path(root), {}
    if root.is_symlink():
        raise ValueError("Symlink root")
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Symlink in sealed root: {path.relative_to(root)}")
        if path.is_file() and path != root / "seal.json":
            files[str(path.relative_to(root))] = _file_digest(path)
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


# --- dataset validation ---------------------------------------------------------------------------

def read_dataset_meta(root):
    """LeRobot v3 metadata: counts, fps, the task table, the feature dtypes, and each episode's instruction and length."""
    import pandas as pd
    import pyarrow.parquet as pq
    meta = Path(root) / "dataset/meta"
    info = json.loads((meta / "info.json").read_text())
    episodes = []
    for path in sorted((meta / "episodes").rglob("*.parquet")):
        episodes.extend(pq.read_table(path).to_pylist())
    episodes.sort(key=lambda e: e["episode_index"])
    return {"total_episodes": info["total_episodes"], "total_frames": info["total_frames"], "fps": info["fps"],
            "features": {k: {"dtype": f["dtype"], "shape": list(f["shape"])} for k, f in info["features"].items()},
            "task_table": sorted(pd.read_parquet(meta / "tasks.parquet").index),
            "tasks": [list(e["tasks"]) for e in episodes], "lengths": [e["length"] for e in episodes],
            "indices": [e["episode_index"] for e in episodes]}


def admitted_records(plan, journal):
    """The admitted journal line of every slot, in plan order; raises unless each slot is admitted exactly once."""
    admitted = [j for j in journal if j.get("admitted")]
    if [j["slot"] for j in admitted] != list(range(len(plan["episodes"]))):
        raise ValueError("Journal does not admit every slot exactly once, in plan order")
    return admitted


def admitted_episodes(plan, journal):
    """The admitted scene of every slot, in plan order."""
    return [p.resample_start(plan["episodes"][j["slot"]], int(j.get("r", 0))) for j in admitted_records(plan, journal)]


def _read_npz(path):
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in stored.files}


def check_recorded_files(root, episodes, lengths):
    """Every admitted slot has its trace and its signal arrays, of its own length, and both say what the plan says: the same scene,
    kind and parameters, the same signals."""
    root = Path(root)
    names = [f"episode_{e['episode_index']:04d}.npz" for e in episodes]
    for folder in ("episodes", "signals"):
        if sorted(q.name for q in (root / folder).iterdir()) != names:
            raise ValueError(f"{folder}/ does not hold exactly the admitted episodes")
    from experiments.vla_inputs_signals.sidecar import check_arrays
    for episode, name, frames in zip(episodes, names, lengths):
        trace = _read_npz(root / "episodes" / name)
        identity = (str(trace["object"]), str(trace["bin"]), str(trace["blue_slot"]), [str(d) for d in trace["distractors"]],
                    str(trace["kind"]), str(trace["identity"]))
        if (identity != (episode["object"], episode["bin"], episode["blue_slot"], [d["object"] for d in episode["distractors"]],
                         episode["kind"], episode["identity"])
                or json.loads(str(trace["params"])) != episode["params"]
                or not np.array_equal(trace["start"], np.asarray(episode["start"]))
                or str(trace["condition_sha256"]) != episode["condition_sha256"]
                or json.loads(str(trace["condition"])) != episode["condition"]
                or str(trace["layout_id"]) != episode["layout_id"]
                or not np.array_equal(trace["home_pose_jitter_deg"], np.asarray(json.loads(str(trace["draw"]))["home_pose_jitter_deg"]))):
            raise ValueError(f"{name}: the recorded trace is not the plan's scene")
        arrays = _read_npz(root / "signals" / name)
        check_arrays(arrays, int(episode["episode_index"]), frames)
        if str(arrays["object"]) != episode["object"] or str(arrays["split"]) != episode["split"]:
            raise ValueError(f"{name}: the signals are not this episode's")
        for key, shape in (("qpos", None), ("applied_action", (frames, 8)), ("forced_open", (frames,)), ("noise_burst", (frames,)),
                           ("recovery_index", (frames,))):
            if len(trace[key]) != frames or (shape and trace[key].shape != shape):
                raise ValueError(f"{name}: {key} is not {frames} ticks long")
        if len(arrays["wrist_wrench"]) != frames:
            raise ValueError(f"{name}: a signal array is not {frames} ticks long")


def _balance(episodes):
    """Per kind: the split sizes, and the cell, distractor-count, height-stratum and start-region decks (exact per kind)."""
    for kind in p.KINDS:
        rows = [e for e in episodes if e["kind"] == kind]
        total = p.PER_KIND[kind]
        if (len(rows) != total or sum(e["split"] == "train" for e in rows) != p.TRAIN_PER_KIND[kind]
                or Counter(tuple(e["cell"]) for e in rows) != {c: total // len(p.TRAINED_CELLS) for c in p.TRAINED_CELLS}
                or Counter(e["distractor_count"] for e in rows) != p.count_deck(total)
                or Counter(e["quintile"] for e in rows) != {q: total // p.QUINTILES for q in range(p.QUINTILES)}
                or Counter(e["region"] for e in rows) != {"outer": round(total * p.OUTER_SHARE), "p2": total - round(total * p.OUTER_SHARE)}):
            raise ValueError(f"{kind}: split, cell, distractor-count, height-stratum or region balance differs from the plan")


def validate_dataset(root, plan, journal, reader=read_dataset_meta, files=True):
    records = admitted_records(plan, journal)
    episodes = admitted_episodes(plan, journal)
    lengths = [int(j["frames"]) for j in records]
    meta = reader(root)
    n = len(episodes)
    if (meta["total_episodes"] != n or len(meta["tasks"]) != n or meta["indices"] != list(range(n))
            or meta["lengths"] != lengths or meta["total_frames"] != sum(lengths) or meta["fps"] != 30
            or any(not 0 < length <= p.MAX_TICKS for length in lengths)):
        raise ValueError("Dataset counts or episode lengths differ from the journal")
    for key, dtype in (("forced_open", "bool"), ("noise_burst", "bool"), ("recovery_index", "int64")):
        if meta.get("features", {}).get(key) != {"dtype": dtype, "shape": [1]}:
            raise ValueError(f"Dataset column {key} is missing or not {dtype}")
    if sorted(meta["task_table"]) != sorted({e["instruction"] for e in plan["episodes"]}):
        raise ValueError("Dataset task table differs from the trained instructions")
    for i, (episode, tasks) in enumerate(zip(episodes, meta["tasks"])):
        if tasks != [episode["instruction"]]:
            raise ValueError(f"Episode {i} instruction differs from its plan slot")
    _balance(episodes)
    if any((e["object"], e["bin"]) in {tuple(x) for x in p.HELD_OUT_PAIRS} for e in episodes):
        raise ValueError("A held-out pair was collected")
    for e in episodes:
        c = p.condition_of(e)
        c.check()
        if c.pool != "train":
            raise ValueError(f"{e['layout_id']}: a condition outside the train pool")
    if files:
        check_recorded_files(root, episodes, lengths)
    return {"episodes": n, "frames": sum(lengths), "train": sum(e["split"] == "train" for e in episodes),
            "validation": sum(e["split"] == "validation" for e in episodes),
            "kinds": dict(Counter(e["kind"] for e in episodes)),
            "distractor_counts": {str(k): v for k, v in sorted(Counter(e["distractor_count"] for e in episodes).items())},
            "height_strata": {str(k): v for k, v in sorted(Counter(e["quintile"] for e in episodes).items())},
            "start_regions": dict(Counter(e["region"] for e in episodes)),
            "substituted_slots": sum(int(j.get("r", 0)) > 0 for j in records),
            "held_out_pairs_collected": 0, "signals_checked": bool(files)}


def rejection_report(plan, journal):
    """The rejection budget as spent: attempts and rejections per kind, per object, per height stratum, distractor count and start
    region, each with its reasons, and overall by reason. Rates are rejected attempts over all attempts of that group."""
    slots = plan["episodes"]
    by = {"kind": lambda e: e["kind"], "object": lambda e: e["object"], "height_stratum": lambda e: str(e["quintile"]),
          "distractor_count": lambda e: str(e["distractor_count"]), "start_region": lambda e: e["region"]}
    report = {"attempts": len(journal), "rejected": sum(not j["admitted"] for j in journal),
              "reasons": dict(Counter(j["reason"] for j in journal if not j["admitted"]))}
    for name, key in by.items():
        attempts, rejected, reasons = Counter(), Counter(), {}
        for j in journal:
            k = key(slots[j["slot"]])
            attempts[k] += 1
            if not j["admitted"]:
                rejected[k] += 1
                reasons.setdefault(k, Counter())[j["reason"]] += 1
        report[name] = {k: {"attempts": attempts[k], "rejected": rejected[k], "rate": rejected[k] / attempts[k],
                            "reasons": dict(reasons.get(k, {}))} for k in sorted(attempts)}
    return report


def seal(root, plan, provenance):
    root = Path(root)
    substitutions = root / "substitutions.json"
    sealed = {"fingerprint": fingerprint(root), "provenance_sha256": p.digest(provenance), "plan_sha256": p.digest(plan),
              "substitutions_sha256": p.digest(json.loads(substitutions.read_text()) if substitutions.exists() else {}),
              "image": contract.IMAGE, "episodes": len(plan["episodes"])}
    (root / "seal.json").write_text(json.dumps(sealed, indent=2, allow_nan=False) + "\n")
    return sealed
