"""One G2 attempt: a randomized scene, its recovery driver, the recovering expert, how far each distractor moved, and the live signals.

Runs in the robosuite image. A fork of G1's `episode.py`: the scene is `gen_scene.compose.model_for(episode, condition)` (frozen, read-only)
and the expert is `expert.RecoveringExpert` with the slot's driver (`driver_of`): `disturb.Drop(params)`, `disturb.Move(params,
move_angle_stream(identity))` or `disturb.Noise(params, noise_stream(identity))`, where `identity` is the slot's (or its substitute's).

Every frame handed to the sink carries the dataset columns: the label `action` (the expert's command), `observation.state`, both images
when rendered, and `forced_open` (bool), `noise_burst` (bool) and `recovery_index` (int64), each of shape (1,). The physics trace of every
tick (with the `applied` command) is kept in `result["trace"]`.

Signals (C5): `replay_signals(result)` first checks that the applied commands are the labels changed only by the recorded events (the
forced-open window of a `drop` in the gripper, the recorded burst offsets of `noise` in the arm, clipped to the expert's bounds), then
re-applies the APPLIED commands from the recorded initial state and the teleport of a `move` at its recorded tick with the expert's own
`teleport` (after the tick's observation sync, as the expert does), and nothing else. At the observation instant of every tick it compares
`qpos` and every object's pose with the trace byte for byte and computes S0's `wrist_wrench`, `finger_force` and `props_box` (imported from
`vla_inputs_signals.signals`, read-only) exactly where G1 and S0 compute them; the state after the last tick must equal the recorded final
state. Any difference raises `ReplayMismatch` and the attempt is rejected (`replay`).
"""
import mujoco
import numpy as np

from data_collection.benchmark import apply_action, restore_state, step_control, synchronize_observation
from experiments.gen_g2_data import disturb
from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data.expert import RecoveringExpert, teleport
from experiments.gen_scene import compose
from experiments.props_scene import constants as c
from experiments.props_scene.metrics import in_bin, success_streak
from experiments.vla_inputs_signals import signals
from experiments.vla_inputs_signals.sidecar import segments_of
from src.robots.franka_panda.config import ACTIVE_JOINTS, ARM_DOF

GRIPPER_COLUMN = 7
TRACE_KEYS = ("qpos", "ctrl", "sim_time", "props_pose", "phase_index", "substeps", "success_tick", "applied", "forced_open",
              "noise_burst", "recovery_index", "recovery_wait")
PLANNED = "planned"


def scene_of(episode):
    """(model, resolved scene) of a plan slot or one of its substitutes."""
    return compose.model_for(episode, p.condition_of(episode))


def noise_stream(identity):
    """The slot's own stream of burst offsets."""
    return np.random.RandomState(p.seed(f"{identity}:noise"))


def driver_of(episode):
    """The slot's driver, built from its kind, params and identity (deterministic: the same for every attempt of a scene)."""
    kind, params, identity = episode["kind"], episode["params"], episode["identity"]
    if kind == "drop":
        return disturb.Drop(params)
    if kind == "move":
        return disturb.Move(params, angle_rng=disturb.move_angle_stream(identity))
    if kind == "noise":
        return disturb.Noise(params, noise_stream(identity))
    raise ValueError(f"kind must be one of {p.KINDS}, not {kind!r}")


def _tilt_deg(data, model, name):
    zz = data.xmat[model.body(f"prop_{name}").id].reshape(3, 3)[2, 2]
    return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))


def _poses(model, state, names):
    data = mujoco.MjData(model)
    restore_state(model, data, state)
    mujoco.mj_forward(model, data)
    return {n: (data.xpos[model.body(f"prop_{n}").id][:2].copy(), _tilt_deg(data, model, n)) for n in names}


def run_attempt(episode, draw, sink, render=True, driver=PLANNED):
    """One attempt with `draw`'s seed and home jitter and the slot's driver (`driver=None`: none); `sink(frame, trace)` per tick."""
    model, resolved = scene_of(episode)
    expert = RecoveringExpert(model, resolved["primitive_names"])
    scene = compose.reset(model, resolved["poses"], draw["home_pose_jitter_deg"])
    driver = driver_of(episode) if driver == PLANNED else driver
    run_episode = {"object": episode["object"], "bin": episode["bin"], "seed": draw["seed"],
                   "home_pose_jitter_deg": list(draw["home_pose_jitter_deg"])}
    trace = []

    def record(frame, tick):
        row = {key: np.copy(tick[key]) for key in TRACE_KEYS}
        trace.append(row)
        frame = {**frame, "forced_open": np.array([bool(tick["forced_open"])]), "noise_burst": np.array([bool(tick["noise_burst"])]),
                 "recovery_index": np.array([int(tick["recovery_index"])], dtype=np.int64)}
        sink(frame, row)

    result = expert.run(scene["initial_state"], run_episode, record, render=render, driver=driver)
    distractors = [n for n in resolved["names"] if n != episode["object"]]
    before, after = _poses(model, scene["initial_state"], distractors), _poses(model, result["final_state"], distractors)
    motion = [{"object": n, "displacement_m": float(np.linalg.norm(after[n][0] - before[n][0])), "tilt_deg": after[n][1]}
              for n in distractors]
    return {**result, "trace": trace, "slot": dict(episode), "reset": scene, "distractors": distractors, "props": list(expert.objects),
            "primitives": list(resolved["primitive_names"]), "distractor_motion": motion, "bounds": expert.bounds.copy()}


class ReplayMismatch(ValueError):
    pass


def teleports_of(result):
    """{tick: (x, y)} of the teleports that happened (a refused one stops the attempt and has no frame)."""
    out = {}
    for event in result["events"]:
        if event["kind"] == "teleport":
            if event.get("to_xy") is None:
                raise ReplayMismatch(f"teleport at tick {event['tick']} was refused")
            out[int(event["tick"])] = tuple(float(v) for v in event["to_xy"])
    return out


def check_applied(result):
    """Raises `ReplayMismatch` unless the applied commands are the labels changed only by the recorded events: the gripper set to
    `FORCED_OPEN_COMMAND` exactly on the window [fire, fire + d) of a `force_open`, and the arm offset by each recorded burst on exactly
    the ticks it ran (`disturbance["noise_bursts"]`), clipped to the expert's bounds."""
    labels, applied = np.asarray(result["labels"]), np.asarray(result["applied"])
    n = len(labels)
    if applied.shape != labels.shape or applied.dtype != np.float32 or labels.dtype != np.float32:
        raise ReplayMismatch("applied and labels differ in shape or dtype")
    forced, burst = np.zeros(n, bool), np.zeros(n, bool)
    expected = labels.copy()
    for event in result["events"]:
        if event["kind"] == "force_open":
            forced[int(event["tick"]):int(event["tick"]) + int(event["d"])] = True
    bursts = (result.get("disturbance") or {}).get("noise_bursts", [])
    starts = sorted(int(e["tick"]) for e in result["events"] if e["kind"] == "burst")
    if starts != sorted(int(start) for start, _ in bursts):
        raise ReplayMismatch("burst events differ from the bursts that ran")
    offsets = {int(e["tick"]): np.asarray(e["offset"], dtype=np.float64) for e in result["events"] if e["kind"] == "burst"}
    lower, upper = np.asarray(result["bounds"])[:, 0], np.asarray(result["bounds"])[:, 1]
    for start, length in bursts:
        ticks = slice(int(start), int(start) + int(length))
        burst[ticks] = True
        expected[ticks, :disturb.ARM_JOINTS] = np.clip(labels[ticks, :disturb.ARM_JOINTS].astype(np.float64) + offsets[int(start)],
                                                       lower, upper)
    expected[forced, GRIPPER_COLUMN] = disturb.FORCED_OPEN_COMMAND
    if not np.array_equal(forced, np.asarray(result["forced_open"])):
        raise ReplayMismatch(f"forced-open ticks differ from the recorded event at ticks {np.flatnonzero(forced != result['forced_open'])[:5].tolist()}")
    if not np.array_equal(burst, np.asarray(result["noise_burst"])):
        raise ReplayMismatch("noise-burst ticks differ from the recorded bursts")
    differs = np.flatnonzero((expected != applied).any(axis=1))
    if len(differs):
        raise ReplayMismatch(f"applied command differs from label + events at tick {int(differs[0])}")


def _bodies(model, result):
    return [model.body(f"prop_{n}").id for n in (*result["props"], *result["primitives"])]


def distractor_contacts(result):
    """Re-run the applied commands (and the teleport) substep by substep and list every distractor (prop or primitive) touched by
    anything but the table. `step_control` unrolled; every tick's state must equal the recorded trace exactly."""
    model, target, trace = result["model"], result["slot"]["object"], result["trace"]
    teleports = teleports_of(result)
    distractor_ids = {model.body(f"prop_{n}").id: n for n in result["distractors"]}
    allowed = {model.body("world").id, model.body("table").id}
    data = mujoco.MjData(model)
    restore_state(model, data, result["initial_state"])
    touched = {}
    for tick, row in enumerate(trace):
        synchronize_observation(model, data)
        if tick in teleports:
            teleport(model, data, target, teleports[tick])
            synchronize_observation(model, data)
        if not np.array_equal(data.qpos, row["qpos"]):
            raise ValueError(f"contact re-run diverged from the recorded trace at tick {tick}")
        apply_action(model, data, row["applied"], ACTIVE_JOINTS)
        if int(row["substeps"]) == 0:
            continue
        synchronize_observation(model, data)
        for _ in range(int(row["substeps"])):
            data.qfrc_applied[:ARM_DOF] = data.qfrc_bias[:ARM_DOF]
            mujoco.mj_step(model, data)
            for i in range(data.ncon):
                a = int(model.geom_bodyid[data.contact[i].geom1])
                b = int(model.geom_bodyid[data.contact[i].geom2])
                for mine, other in ((a, b), (b, a)):
                    if mine in distractor_ids and other not in allowed and distractor_ids[mine] not in touched:
                        touched[distractor_ids[mine]] = {"object": distractor_ids[mine], "partner": model.body(other).name,
                                                         "tick": tick}
        synchronize_observation(model, data)
    return {"touched": [touched[n] for n in result["distractors"] if n in touched]}


def replay_signals(result):
    """{"arrays", "ticks", "stable_ticks"}: the S0 sidecar arrays of this attempt by exact replay of the applied commands and the
    teleport. Raises `ReplayMismatch` on the first byte that differs. `arrays` has the keys and dtypes of
    `vla_inputs_signals.sidecar.build_episode`; `segment` is computed from the labels (the `action` column)."""
    check_applied(result)
    model, episode, trace = result["model"], result["slot"], result["trace"]
    target = episode["object"]
    teleports = teleports_of(result)
    if any(tick >= len(trace) for tick in teleports):
        raise ReplayMismatch("a teleport after the last recorded tick")
    props, bodies = result["props"], _bodies(model, result)
    column = props.index(target)
    applied = np.asarray(result["applied"])
    data = mujoco.MjData(model)
    restore_state(model, data, result["initial_state"])
    wrench, force, boxes, stable = [], [], [], 0
    for tick, row in enumerate(trace):
        synchronize_observation(model, data)
        if tick in teleports:
            teleport(model, data, target, teleports[tick])
            synchronize_observation(model, data)
        if not np.array_equal(data.qpos, row["qpos"]):
            raise ReplayMismatch(f"qpos differs at tick {tick}")
        if not np.array_equal(np.array([np.concatenate((data.xpos[b], data.xquat[b])) for b in bodies]), row["props_pose"]):
            raise ReplayMismatch(f"props_pose differs at tick {tick}")
        wrench.append(signals.wrist_wrench(model, data))
        force.append(signals.finger_force(model, data))
        boxes.append(signals.props_box(model, data, props))
        apply_action(model, data, applied[tick], ACTIVE_JOINTS)
        if not np.array_equal(data.ctrl, row["ctrl"]):
            raise ReplayMismatch(f"ctrl differs at tick {tick}")
        if int(row["substeps"]) == 0:
            raise ReplayMismatch(f"tick {tick} was recorded but never stepped")
        if step_control(model, data, 1 / c.FPS, ARM_DOF) != int(row["substeps"]):
            raise ReplayMismatch(f"substeps differ at tick {tick}")
        metrics = in_bin(model, data, target, episode["bin"])
        if metrics["success_tick"] != bool(row["success_tick"]):
            raise ReplayMismatch(f"success tick differs at tick {tick}")
        stable, _ = success_streak(stable, metrics)
    if not np.array_equal(data.qpos, result["final_qpos"]):
        raise ReplayMismatch("final qpos differs")
    if stable != result["stable_ticks"]:
        raise ReplayMismatch(f"stable ticks {stable} differ from the expert's {result['stable_ticks']}")
    props_box = np.stack(boxes)
    arrays = {
        "episode_index": np.array(episode["episode_index"]), "frame_index": np.arange(len(trace)),
        "wrist_wrench": np.stack(wrench), "finger_force": np.stack(force), "target_box": props_box[:, column].copy(),
        "props_box": props_box, "prop_names": np.array(props),
        "segment": segments_of(np.asarray(result["labels"]), np.stack([row["props_pose"] for row in trace])[:, column, 2]),
        "phase_index": np.array([int(row["phase_index"]) for row in trace], dtype=np.int64),
        "object": np.array(target), "split": np.array(episode["split"]),
    }
    return {"arrays": arrays, "ticks": len(trace), "stable_ticks": stable}
