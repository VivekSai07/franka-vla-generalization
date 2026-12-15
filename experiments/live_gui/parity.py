"""GPU acceptance gate: the live GUI's loop with the real policy must reproduce G2's recorded benchmark episodes bit for bit.

For each G0 benchmark ordinal, the trial is run as the G0 worker ran it (`gen_eval.evaluate.worker` and `default_runner`): one adapter
loaded once (`LivePolicy(REGISTRY["g2_189290"])`), the scene from `gen_eval.scenes.restore`, a 512x512 `mujoco.Renderer`, and
`session.run_episode` with no hooks and the disturbance on. It is compared with arm A4's recording at step 189,290: `outcome`,
`task_success`, `ticks` and `cause` equal, and every `trace.npz` array byte-equal (same keys, dtypes, shapes and bytes); a mismatch
names the first differing key and tick. Writes `<out>/parity.json` and one episode folder per ordinal; exits 0 only if every
ordinal is equal. Robosuite image, GPU, launched by `scripts/live_gui.sh parity <ordinals>`.
"""
import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np

from experiments.live_gui import app, scenes

EPISODE_KEYS = ("outcome", "task_success", "ticks", "cause")
POLICY = "g2_189290"
# Fields that differ by construction: the wall clock, and what the live loop adds to the evaluator's record.
UNCOMPARED_FIELDS = ("wall_seconds", "parent", "instruction_mode", "judged_against")


def first_tick(recorded, replayed):
    """The first index along axis 0 where two arrays of equal dtype and row shape differ in bytes, or None if they are equal."""
    if recorded.ndim == 0 or replayed.ndim == 0:
        return None if recorded.tobytes() == replayed.tobytes() and recorded.shape == replayed.shape else 0
    for tick in range(min(len(recorded), len(replayed))):
        if recorded[tick].tobytes() != replayed[tick].tobytes():
            return tick
    return None if len(recorded) == len(replayed) else min(len(recorded), len(replayed))


def compare_traces(recorded, replayed):
    """Per-key differences between two traces (mappings of arrays), and the first one: the lowest tick, then the key order."""
    differences = []
    for key in sorted(set(recorded) | set(replayed)):
        if key not in recorded or key not in replayed:
            differences.append(dict(key=key, tick=None, reason="missing from " + ("recorded" if key not in recorded else "replayed")))
            continue
        a, b = np.asarray(recorded[key]), np.asarray(replayed[key])
        if a.dtype != b.dtype:
            differences.append(dict(key=key, tick=None, reason=f"dtype {a.dtype} != {b.dtype}"))
        elif a.shape[1:] != b.shape[1:]:
            differences.append(dict(key=key, tick=None, reason=f"shape {a.shape} != {b.shape}"))
        else:
            tick = first_tick(a, b)
            if tick is not None:
                reason = (f"length {len(a)} != {len(b)}" if tick == min(len(a), len(b)) and len(a) != len(b) else "bytes differ")
                differences.append(dict(key=key, tick=tick, reason=reason))
    ordered = sorted(differences, key=lambda d: (d["tick"] is not None, d["tick"] if d["tick"] is not None else 0, d["key"]))
    return dict(equal=not differences, first_difference=ordered[0] if ordered else None, differences=differences)


def compare_episodes(recorded, replayed):
    """The gate's episode fields, and (for information only) any other evaluator field that differs."""
    fields = {key: dict(recorded=recorded.get(key), replayed=replayed.get(key)) for key in EPISODE_KEYS
              if recorded.get(key) != replayed.get(key)}
    other = sorted(key for key in set(recorded) | set(replayed)
                   if key not in EPISODE_KEYS and key not in UNCOMPARED_FIELDS and recorded.get(key) != replayed.get(key))
    return dict(equal=not fields, differing=fields, other_fields_differing=other)


def process_setup():
    import torch
    return dict(env={key: os.environ.get(key) for key in (*app.THREAD_ENV, *app.DETERMINISM_ENV, "MUJOCO_GL")},
                cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(), torch=torch.__version__,
                cuda=torch.version.cuda, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Live GUI parity against G2's recorded G0 benchmark episodes (GPU)")
    parser.add_argument("--ordinals", required=True, help="comma-separated G0 benchmark ordinals")
    parser.add_argument("--out", default="/out/parity")
    parser.add_argument("--campaign", default=str(scenes.DEFAULT_CAMPAIGN))
    args = parser.parse_args(argv)
    ordinals = [int(part) for part in args.ordinals.split(",")]
    app.determinism()
    import mujoco
    from experiments.gen_eval import scenes as g0_scenes
    from experiments.gen_scene.conditions import Condition
    from experiments.live_gui.policies import REGISTRY, LivePolicy
    from experiments.live_gui.session import run_episode
    from experiments.vla_inputs_eval import adapters

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    policy = LivePolicy(REGISTRY[POLICY])
    adapters.check_adapter(policy.adapter)
    report = dict(date=datetime.date.today().isoformat(), policy=POLICY, checkpoint=REGISTRY[POLICY].checkpoint,
                  campaign=args.campaign, arm=scenes.DEFAULT_ARM, step=scenes.DEFAULT_CHECKPOINT, ordinals=ordinals,
                  process=process_setup(), trials=[])
    for ordinal in ordinals:
        scene = scenes.g0_scene(args.campaign, ordinal)
        recorded_folder = Path(scene["recorded"]["folder"])
        folder = out / recorded_folder.name
        folder.mkdir(exist_ok=True)
        condition = Condition.from_dict(scene["trial"]["condition"])
        model, data, resolved = g0_scenes.restore(scene["layout"], condition)
        with mujoco.Renderer(model, height=512, width=512) as renderer:
            result = run_episode(policy, policy.state_builder, model, data, resolved, renderer, scene["trial"], folder, condition)
        recorded = json.loads((recorded_folder / "episode.json").read_text())
        with np.load(recorded_folder / "trace.npz") as a, np.load(folder / "trace.npz") as b:
            trace = compare_traces(dict(a), dict(b))
        episode = compare_episodes(recorded, result)
        row = dict(ordinal=ordinal, recorded=str(recorded_folder), replayed=str(folder), axis=scene["trial"]["axis"],
                   level=scene["trial"]["level"], equal=trace["equal"] and episode["equal"],
                   recorded_result={k: recorded.get(k) for k in EPISODE_KEYS},
                   replayed_result={k: result.get(k) for k in EPISODE_KEYS}, episode=episode, trace=trace,
                   wall_seconds=result["wall_seconds"])
        report["trials"].append(row)
        print("PARITY", json.dumps({k: row[k] for k in ("ordinal", "axis", "level", "equal")}),
              json.dumps(trace["first_difference"]), f"{result['wall_seconds']:.0f}s", flush=True)
    report["all_equal"] = all(row["equal"] for row in report["trials"])
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print("PARITY_DONE", f"{sum(row['equal'] for row in report['trials'])}/{len(ordinals)} bit-equal", flush=True)
    return 0 if report["all_equal"] else 1


if __name__ == "__main__":
    sys.exit(main())
