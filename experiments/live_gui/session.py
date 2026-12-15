"""The live session loop: one episode of a policy in a restored G0 or random scene. Robosuite image (MuJoCo 3.4.0).

Forked from `experiments/gen_eval/rollout.py` (frozen, hash-bound by G0's core, imported read-only), whose `run` body is copied
here with its per-tick order unchanged. Differences, and only these:
- `on_frame(images, info)` is called after each render, with copies of the two camera images and the tick's read-outs;
- `poll()` is called at the top of each tick: `"stop"` ends the episode with `outcome="interrupted"`, saved like any other.
  Pausing blocks inside `poll`, so the loop never sees it;
- `disturb=False` turns the condition's disturbance off (and nothing else: scene and lighting are as composed);
- the episode record adds `parent`, `instruction_mode` and `judged_against`.
With no hooks and `disturb=True` an episode is `gen_eval.rollout.run`'s bit for bit (`tests/test_session.py`). A continuation is a
new episode from the current physical state with a new target (`continuation`); it never disturbs. Nothing here is an evaluation.
"""
import json
import time

import av
import numpy as np

from data_collection.benchmark import apply_action, step_control, synchronize_observation
from experiments.gen_eval.disturbance import FORCED_OPEN_COMMAND, Disturbance
from experiments.gen_eval.rollout import (CAMERA_NAMES, SIGNAL_KEYS, TRACE_KEYS, grasp_xy, lift_of, placed_bin_of, seed_trial,
                                          teleport)
from experiments.gen_scene import levels
from experiments.gen_scene.conditions import Condition
from experiments.props_p2_data.plan import HELD_OUT_PAIRS
from experiments.props_scene.metrics import in_bin, success_streak
from experiments.vla_inputs_eval import adapters
from experiments.vla_inputs_signals import signals
from experiments.xvla_props_p2_eval import analysis
from src.robots.franka_panda.config import ACTIVE_JOINTS, ARM_DOF
from validation.rollout_diagnostics import bound_action

INSTRUCTION_MODES = ("template", "raw")


def continuation(parent_trial, resolved, obj, bin_colour, instruction, mode, index):
    """(trial, resolved) of a continuation judged against `obj` in `bin_colour`, with `obj` first in `names`."""
    names = list(resolved["names"])
    if obj not in names:
        raise ValueError(f"{obj!r} is not in this scene ({names})")
    if mode not in INSTRUCTION_MODES:
        raise ValueError(f"mode must be one of {INSTRUCTION_MODES}")
    cell = list(parent_trial["cell"])
    cell[:2] = [obj, bin_colour]
    trial = dict(parent_trial, object=obj, bin=bin_colour, instruction=instruction, seed=parent_trial["seed"] + index, cell=cell,
                 kind="held_out" if (obj, bin_colour) in HELD_OUT_PAIRS else "trained", instruction_mode=mode,
                 judged_against=[obj, bin_colour])
    return trial, dict(resolved, names=[obj] + [n for n in names if n != obj])


def run_episode(adapter, state_builder, model, data, resolved, renderer, trial, folder, condition=None, *, on_frame=None,
                poll=None, disturb=True):
    """Run one episode from the current `data`; write cameras.mp4, trace.npz, episode.json in `folder`."""
    condition = condition if condition is not None else Condition.from_dict(trial["condition"])
    names = resolved["names"]
    obj, bin_colour = trial["object"], trial["bin"]
    if names[0] != obj:
        raise ValueError("names must list the target first")
    max_ticks = trial["max_ticks"]
    adapter.reset()
    seed_trial(trial["seed"])
    synchronize_observation(model, data)
    prop_ids = [model.body(f"prop_{name}").id for name in names]
    disturbance = Disturbance(condition if disturb else Condition.from_dict({**condition.to_dict(), "disturbance": "none"}))
    start_z = None
    trace = {key: [] for key in TRACE_KEYS + SIGNAL_KEYS}
    stable, success, outcome, started = 0, False, "timeout", time.monotonic()
    metrics = {}
    frame = dict(tick=0, tick_started=started, wall_seconds_per_tick=None)
    with av.open(str(folder / "cameras.mp4"), "w") as video:
        stream = video.add_stream("libx264", rate=30)
        stream.width, stream.height, stream.pix_fmt = 1024, 512, "yuv420p"
        stream.options = {"crf": "23", "preset": "fast"}

        def observe():
            images = []
            for camera in CAMERA_NAMES:
                renderer.update_scene(data, camera=camera)
                images.append(renderer.render().copy())
            for packet in stream.encode(av.VideoFrame.from_ndarray(np.concatenate(images, axis=1), format="rgb24")):
                video.mux(packet)
            if on_frame is not None:
                on_frame([image.copy() for image in images],
                         dict(tick=frame["tick"], sim_seconds=float(data.time), wall_seconds_per_tick=frame["wall_seconds_per_tick"],
                              instruction=trial["instruction"], gripper_open=metrics.get("gripper_open"), streak=stable))
            return images

        for tick in range(max_ticks):
            now = time.monotonic()
            if tick:
                frame["wall_seconds_per_tick"] = now - frame["tick_started"]
            frame["tick"], frame["tick_started"] = tick, now
            command = poll() if poll is not None else None
            if command == "stop":
                outcome = "interrupted"
                break
            if command is not None:
                raise ValueError(f"unknown session command {command!r}")
            synchronize_observation(model, data)
            if disturbance.kind != "none":
                target = data.xpos[prop_ids[0]]
                if start_z is None:
                    start_z = float(target[2])
                if disturbance.move_due(tick, grasp_xy(model, data), target[:2]):
                    teleport(model, data, obj, disturbance.move_to)
                    synchronize_observation(model, data)
                    disturbance.fire(tick)
                elif disturbance.drop_due(tick, float(target[2]), start_z):
                    disturbance.fire(tick)
            signal_rows = (signals.wrist_wrench(model, data), signals.finger_force(model, data),
                           signals.target_box(model, data, obj))
            state = state_builder(model, data, obj)
            action = adapter.act(dict(images=observe(), state=state, instruction=trial["instruction"]))
            adapters.check_action(action)
            trace["state"].append(state)
            trace["raw_action"].append(action.copy())
            trace["props_xyz"].append(np.stack([data.xpos[i] for i in prop_ids]))
            for key, row in zip(SIGNAL_KEYS, signal_rows):
                trace[key].append(row)
            if not adapters.is_finite_action(action):
                outcome = "nonfinite_action"
                break
            bounded, _ = bound_action(action, model.actuator_ctrlrange[list(ACTIVE_JOINTS)])
            if disturbance.forced_open(tick):
                bounded = np.array(bounded, copy=True)
                bounded[7] = FORCED_OPEN_COMMAND
            apply_action(model, data, bounded, ACTIVE_JOINTS)
            disturbance.note_applied_gripper(bounded[7])
            if step_control(model, data, 1 / 30, ARM_DOF) != 20:
                raise ValueError("Physics substep count changed")
            metrics = in_bin(model, data, obj, bin_colour)
            trace["applied_action"].append(bounded.copy())
            for key in ("xy_margin_m", "z_m", "lowest_z_m", "gripper_open", "finger_contact"):
                trace[key].append(metrics[key])
            stable, success = success_streak(stable, metrics)
            if success:
                outcome = "success"
                break
        frame["tick"] = len(trace["applied_action"])
        observe()
        for packet in stream.encode():
            video.mux(packet)
    arrays = {key: np.asarray(value) for key, value in trace.items()}
    arrays["applied_action"] = arrays["applied_action"].reshape(-1, 8)
    arrays["props_xyz"] = arrays["props_xyz"].reshape(-1, len(names), 3)
    arrays["wrist_wrench"] = arrays["wrist_wrench"].reshape(-1, 6)
    arrays["finger_force"] = arrays["finger_force"].reshape(-1, 2)
    arrays["target_box"] = arrays["target_box"].reshape(-1, 2, 5)
    np.savez_compressed(folder / "trace.npz", **arrays)
    placed_bin = placed_bin_of(model, data, obj)
    final_gripper_open = bool(metrics.get("gripper_open", True))
    props_z = arrays["props_xyz"][:, :, 2] if len(arrays["props_xyz"]) else np.zeros((1, len(names)))
    cause = analysis.classify(dict(props_z=props_z, names=names, placed_bin=placed_bin,
                                   final_gripper_open=final_gripper_open), obj, bin_colour, success)
    first = analysis.first_lifted(props_z, names)
    distractor_displacement = {n: float(np.linalg.norm(arrays["props_xyz"][-1, i, :2] - arrays["props_xyz"][0, i, :2]))
                               for i, n in enumerate(names) if i and len(arrays["props_xyz"])}
    lift = lift_of(props_z)
    result = dict(trial, outcome=outcome, task_success=bool(success), ticks=len(arrays["raw_action"]),
                  placed_bin=placed_bin, final_gripper_open=final_gripper_open, cause=cause,
                  first_lifted=first, wrong_object=cause == "wrong_object",
                  distractor_displacement_m=distractor_displacement, names=list(names),
                  wall_seconds=time.monotonic() - started, max_lift_m=lift, grasp_lift=bool(lift >= levels.LIFT_SUCCESS_M),
                  recovered=bool(success and disturbance.fired), **disturbance.summary(),
                  parent=trial.get("parent"), instruction_mode=trial.get("instruction_mode", "template"),
                  judged_against=[obj, bin_colour])
    (folder / "episode.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
