"""G2's recovering expert (C2, C5, C6, U2, U9): `gen_scene.expert.GenExpert` with its `run` loop forked. Robosuite image.

`plan_grasp`, `_target`, `_measure` and `_lifted` are inherited unchanged (`gen_scene` is frozen with G0's core). The loop adds, and
only this:

- an optional per-episode `driver` (`disturb.Drop`, `Move` or `Noise`), stepped once per tick before the expert acts. A `teleport`
  puts the target where `Move.place` places it (G0's rules with the scene's own bin shift; the slot's angle, then up to 64 angles
  redrawn from the slot's stream, D kept); if every angle is refused the attempt stops with reason `not_fired`. A `force_open` sets the applied gripper command to `FORCED_OPEN_COMMAND` while `forced_open(tick)`. A noise
  burst adds its offset to the applied arm command (`Noise.apply`, clipped to the expert's joint bounds); at the first tick after a
  burst the integrated joint target is re-anchored to the measured joints (U9). The label is always the expert's own command.
- lost-grasp detection in `lift`, `move`, `lower` (C2a): not grasped for `LOST_TICKS` consecutive ticks outside a forced-open window,
  armed only after the target has been grasped in this cycle, and the target more than `SEPARATION_M` from where it sat relative to
  the finger midpoint at the start of `lift`. Then the expert waits in `approach` (arm held, gripper open) until the target's speed is
  under `REST_SPEED_M_S` or `REST_WAIT_TICKS` have passed, and re-plans: if the target's narrowest horizontal width exceeds
  `MAX_GRASP_WIDTH_M` the attempt stops (`infeasible_pose`, C6); if it rests in the commanded bin the expert goes to `retract`;
  otherwise it returns to `approach` with a fresh `plan_grasp`.
- a teleport re-plan: back to `approach` at the fire tick with `plan_grasp` of the teleported pose (armed only by the driver).
- at most `MAX_RECOVERIES` recoveries (teleport and lost grasp share the budget; one more loss stops with `recoveries_exhausted`) and
  `MAX_TICKS` ticks.
- if the lift check fails while the target is lost (forced open, or out of the hand and not grasped), the expert stays in `lift`
  holding its end pose until the detector fires; otherwise the frozen expert's `grasp` abort stands (a never-grasped target is not
  retried).

With `driver=None` and no lost grasp the arithmetic is the frozen expert's: on its successes in which the target never leaves the
hand, the actions, qpos and object poses equal `GenExpert.run` byte for byte (C2's equality gate).
"""
import functools
import math

import mujoco
import numpy as np

from experiments.gen_g2_data import disturb, plan as p
from experiments.gen_scene import levels
from experiments.gen_scene.expert import GenExpert, _rotation_z
from experiments.gen_scene.metrics import placement
from experiments.paired_demonstrations.expert_v1 import (
    ACTIVE_JOINTS, ARM_DOF, CAMERAS, GraspController, Q_HOME, bounded_joint_target, capture_state, pin, pixels_digest,
    restore_state, step_control, synchronize_observation, validate_expert_commands,
)
from experiments.pose_snapshot_v2.planner import SnapshotTaskSpaceTrajectory
from experiments.props_scene import constants as c
from experiments.props_scene import geometry as geo
from experiments.props_scene.expert import HOLDING, task_text
from experiments.props_scene.metrics import in_bin, success_streak

EXPERT_VERSION = "gen_g2_recovering_expert_v1"
# Pad-to-pad gap with both finger joints at their upper limit (`measure_max_grasp_width`; re-measured by a test).
MAX_GRASP_WIDTH_M = 0.079
# G1's 2,982 frozen successes: a held target moves at most 2.0 cm relative to the finger midpoint; a lemon that fell left by 9 cm or more.
SEPARATION_M = 0.03
LOST_TICKS = 5
LOST_PHASES = ("lift", "move", "lower")
REST_SPEED_M_S = 0.01
REST_WAIT_TICKS = 90           # spec C2, amended 2026-12-07 (was 30: rolling lemons were re-planned while still moving)
TOPPLED_DEG = 45.0
WIDTH_SWEEP = 360            # yaws over a half turn: 0.5 degree steps
FINGERS = ("left_finger", "right_finger")
STOPS = ("not_fired", "infeasible_pose", "recoveries_exhausted")
# The phase the driver is told while the expert waits for rest: not a noise phase, so no burst counts or starts (C4).
WAIT_PHASE = "wait"
# Round targets: a tilt is meaningless, so they never count as toppled (U1).
ROUND = ("lemon",)


def measure_max_grasp_width(model):
    """Smallest distance between a left and a right finger collision geom with the arm at Q_HOME and both fingers fully open."""
    data = mujoco.MjData(model)
    data.qpos[:len(Q_HOME)] = Q_HOME
    for name in ("gripper0_right_finger_joint1", "gripper0_right_finger_joint2"):
        joint = model.joint(name)
        data.qpos[joint.qposadr[0]] = model.jnt_range[joint.id][1]
    mujoco.mj_forward(model, data)
    sides = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == model.body(f).id
              and (model.geom_contype[g] or model.geom_conaffinity[g])] for f in FINGERS]
    fromto = np.zeros(6)
    return min(mujoco.mj_geomDistance(model, data, a, b, 1.0, fromto) for a in sides[0] for b in sides[1])


def narrowest_width(model, data, name):
    """Narrowest horizontal width of the target's collision hull over a 0.5 degree yaw sweep."""
    return min(geo.horizontal_width(model, data, name, k * math.pi / WIDTH_SWEEP) for k in range(WIDTH_SWEEP))


def infeasible_pose(model, data, name):
    """True if no top-down grasp fits: the narrowest horizontal width is wider than the open gripper (C6; cereal flat)."""
    return bool(narrowest_width(model, data, name) > MAX_GRASP_WIDTH_M)


def tilt_deg(model, data, name):
    zz = data.xmat[model.body(f"prop_{name}").id].reshape(3, 3)[2, 2]
    return float(np.degrees(np.arccos(np.clip(zz, -1.0, 1.0))))


def finger_midpoint(model, data):
    left, right = (data.xpos[model.body(f).id] for f in FINGERS)
    return (left + right) / 2


def offset_from_fingers(model, data, name):
    """The target's hull centre minus the finger midpoint, world frame."""
    return geo.centre_world(model, data, name) - finger_midpoint(model, data)


def teleport(model, data, name, xy):
    """G0's teleport (`gen_eval.rollout.teleport`): the prop at `xy`, its height and orientation kept, at rest."""
    body = model.body(f"prop_{name}")
    joint = model.joint(int(body.jntadr[0]))
    data.qpos[joint.qposadr[0]:joint.qposadr[0] + 2] = xy
    data.qvel[joint.dofadr[0]:joint.dofadr[0] + 6] = 0.0
    mujoco.mj_forward(model, data)


def speed(model, data, name):
    joint = model.joint(int(model.body(f"prop_{name}").jntadr[0]))
    return float(np.linalg.norm(data.qvel[joint.dofadr[0]:joint.dofadr[0] + 3]))


class RecoveringExpert(GenExpert):
    MAX_TICKS = p.MAX_TICKS
    MAX_RECOVERIES = p.MAX_RECOVERIES

    def __init__(self, model, primitives=()):
        super().__init__(model, primitives)
        self.config["expert_version"] = EXPERT_VERSION

    def bin_shift(self, data):
        """The scene's bin shift, from where the bins are (`compose` moves each bin outwards by it)."""
        return abs(float(data.xpos[self.model.body("bin_blue").id][1])) - abs(c.SLOT_XY["left"][1])

    def scene_xy(self, data, obj):
        """[(name, (x, y, yaw_deg))], the target first, then every other object, as `disturb.move_target` takes them."""
        out = []
        for name in (obj, *[n for n in (*self.objects, *self.primitives) if n != obj]):
            body = self.model.body(f"prop_{name}").id
            rotation = data.xmat[body].reshape(3, 3)
            out.append((name, (float(data.xpos[body][0]), float(data.xpos[body][1]),
                               math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])))))
        return out

    def move_rules(self, data):
        shift = self.bin_shift(data)
        return tuple(functools.partial(rule, bin_shift_m=shift) for rule in levels.MOVE_RULES)

    def run(self, initial_state, episode, sink, render=True, driver=None):
        """Restore once, execute once. Sink receives copied pre-step frame/trace after each tick's physics."""
        model, robot = self.model, self.robot
        obj, bin_colour = episode["object"], episode["bin"]
        if obj not in self.objects:
            raise ValueError(f"{obj} is not in this model ({self.objects})")
        if bin_colour not in c.BINS:
            raise ValueError(f"bin must be one of {c.BINS}")
        if len(episode["home_pose_jitter_deg"]) != 7:
            raise ValueError("home_pose_jitter_deg must have 7 values")
        data = mujoco.MjData(model)
        restore_state(model, data, initial_state)
        rng = np.random.RandomState(episode["seed"])
        q_target = np.zeros(model.nq)
        q_target[:7] = data.qpos[:7]
        q_home_pin = pin.neutral(robot.model)
        q_home_pin[:len(Q_HOME)] = Q_HOME
        home_pose = robot.forward_kinematics(q_home_pin)
        home_rotation, home_pos = home_pose.rotation.copy(), home_pose.translation.copy()
        grasp = GraspController(model, data, target=f"prop_{obj}")
        plan = self.plan_grasp(data, obj)
        grasp_rotation = _rotation_z(plan["hand_yaw"]) @ home_rotation
        bin_xy = data.xpos[model.body(f"bin_{bin_colour}").id][:2].copy()
        task = task_text(obj, bin_colour)
        prop_bodies = [model.body(f"prop_{name}").id for name in (*self.objects, *self.primitives)]
        target_body = model.body(f"prop_{obj}").id
        renderer = mujoco.Renderer(model, height=c.CAMERA_SIZE, width=c.CAMERA_SIZE) if render else None
        held = {}
        phase_index, start_time, trajectory = 0, data.time, None
        stable, frames, success, reached = 0, 0, False, False
        reason, metrics, grasp_lost = "not_in_bin", {}, None
        per_tick = {key: [] for key in ("labels", "applied", "forced_open", "noise_burst", "recovery_index")}
        events, recovery_log = [], []
        recoveries, armed, unheld, waiting, waited = 0, False, 0, False, 0
        lift_offset, start_z, closed_seen, burst_before = None, None, False, False
        toppled, infeasible, refused = False, False, False
        lower, upper = self.bounds[:, 0], self.bounds[:, 1]

        def replan(trigger, tick, extra=None):
            nonlocal plan, grasp_rotation, phase_index, start_time, trajectory, armed, unheld, lift_offset, grasp_lost
            plan = self.plan_grasp(data, obj)
            grasp_rotation = _rotation_z(plan["hand_yaw"]) @ home_rotation
            held.clear()
            phase_index, start_time, trajectory = 0, data.time, None
            armed, unheld, lift_offset, grasp_lost = False, 0, None, None
            entry = {"trigger": trigger, "replan_tick": tick, "target_xyz": data.xpos[target_body].copy(),
                     "tilt_deg": tilt_deg(model, data, obj), "hand_point": plan["hand_point"].copy(), "hand_yaw": plan["hand_yaw"]}
            entry.update(extra or {})
            return entry

        try:
            while phase_index < len(c.PHASE_NAMES):
                if frames >= self.MAX_TICKS:
                    reason = "timeout"
                    break
                tick = frames
                name = c.PHASE_NAMES[phase_index]
                synchronize_observation(model, data)
                forced = burst = False
                if driver is not None:
                    target_xyz = data.xpos[target_body].copy()
                    if start_z is None:
                        start_z = float(target_xyz[2])
                    event = driver.step(tick, WAIT_PHASE if waiting else name, finger_midpoint(model, data)[:2].copy(), target_xyz,
                                        start_z, closed_seen)
                    if event is not None:
                        record = {"kind": event.kind, "tick": event.tick, **event.data}
                        events.append(record)
                        if event.kind == "teleport":
                            to = driver.place(event.data["from_xy"], self.scene_xy(data, obj), rules=self.move_rules(data))
                            record.update(driver.placement)
                            if to is None:
                                refused, reason = True, "not_fired"
                                break
                            teleport(model, data, obj, to)
                            synchronize_observation(model, data)
                            if recoveries >= self.MAX_RECOVERIES:
                                reason = "recoveries_exhausted"
                                break
                            recoveries += 1
                            recovery_log.append(replan("teleport", tick, {"tick": tick}))
                            name = c.PHASE_NAMES[phase_index]
                    forced = bool(driver.forced_open(tick))
                    offset = driver.offset(tick) if hasattr(driver, "offset") else None
                    burst = offset is not None
                holding = grasp.is_grasped()
                if name == "lift" and trajectory is None and not waiting:
                    lift_offset = offset_from_fingers(model, data, obj)
                separation = (float(np.linalg.norm(offset_from_fingers(model, data, obj) - lift_offset))
                              if lift_offset is not None and name in LOST_PHASES else 0.0)
                if not waiting and name in LOST_PHASES:
                    if holding:
                        armed, unheld = True, 0
                    elif forced:
                        unheld = 0
                    elif armed:
                        unheld += 1
                    if unheld >= LOST_TICKS and separation > SEPARATION_M:
                        if recoveries >= self.MAX_RECOVERIES:
                            reason = "recoveries_exhausted"
                            break
                        recoveries += 1
                        recovery_log.append({"trigger": "lost_grasp", "tick": tick, "phase": name, "separation_m": separation})
                        waiting, waited = True, 0
                        phase_index, trajectory, name = 0, None, "approach"
                        armed, unheld = False, 0
                if waiting:
                    if speed(model, data, obj) < REST_SPEED_M_S or waited >= REST_WAIT_TICKS:
                        waiting = False
                        entry = recovery_log[-1]
                        entry["wait_ticks"] = waited
                        entry["speed_m_s"] = speed(model, data, obj)
                        if infeasible_pose(model, data, obj):
                            entry.update(replan_tick=tick, target_xyz=data.xpos[target_body].copy(),
                                         tilt_deg=tilt_deg(model, data, obj), infeasible=True)
                            toppled = toppled or (entry["tilt_deg"] > TOPPLED_DEG and obj not in ROUND)
                            infeasible, reason = True, "infeasible_pose"
                            break
                        if placement(model, data, obj, bin_colour)["resting_in_bin"]:
                            entry.update(replan_tick=tick, target_xyz=data.xpos[target_body].copy(),
                                         tilt_deg=tilt_deg(model, data, obj), in_bin=True)
                            phase_index, start_time, trajectory = c.PHASE_NAMES.index("retract"), data.time, None
                            grasp_lost = None
                        else:
                            entry.update(replan("lost_grasp", tick))
                        entry["toppled"] = entry["tilt_deg"] > TOPPLED_DEG and obj not in ROUND
                        toppled = toppled or entry["toppled"]
                        name = c.PHASE_NAMES[phase_index]
                    else:
                        waited += 1
                images, digests = {}, []
                if render:
                    for key, camera in CAMERAS.items():
                        renderer.update_scene(data, camera=camera)
                        images[key] = renderer.render().copy()
                        digests.append(pixels_digest(images[key]))
                q_current = data.qpos[:robot.model.nq].copy()
                hand = robot.forward_kinematics(q_current).translation
                trace = {"qpos": data.qpos.copy(), "sim_time": float(data.time), "phase_index": phase_index,
                         "props_pose": np.array([np.concatenate((data.xpos[b], data.xquat[b])) for b in prop_bodies])}
                if render:
                    trace["image_sha256"] = np.asarray(digests)
                if burst_before and not burst:   # U9: the first tick after a burst
                    q_target[:7] = np.clip(q_current[:7], lower, upper)
                q_base = q_target[:7].copy()
                if waiting:
                    gripper = 255
                    target_pos, t_state = hand.copy(), 0.0
                else:
                    if trajectory is None:
                        target_pos, rotation, jitter = self._target(
                            name, data, hand, obj, plan, grasp_rotation, home_pos, home_rotation, bin_xy, held)
                        if jitter:
                            target_pos = target_pos + rng.normal(0, c.TARGET_JITTER_M, 3)
                        trajectory = SnapshotTaskSpaceTrajectory(
                            start_pose=robot.forward_kinematics(q_current), end_pose=pin.SE3(rotation, target_pos),
                            duration=c.PHASE_DURATION_S[name], method="cubic")
                    t_state = data.time - start_time
                    dq, err, done = self.ik.compute_velocity(q_current, trajectory.get_pose(t_state), q_posture=q_home_pin)
                    target, applied_velocity, saturated = bounded_joint_target(
                        q_target[ACTIVE_JOINTS], dq[ACTIVE_JOINTS], 1 / c.FPS, self.bounds)
                    q_target[ACTIVE_JOINTS] = target
                    gripper = 0 if name in HOLDING else 255
                    target_pos = trajectory.end_pose.translation.copy()
                action = np.zeros(8, dtype=np.float32)
                action[:7], action[7] = q_target[:7], float(gripper)
                applied = action
                if burst or forced:
                    applied = action.copy()
                    if burst:
                        noisy = driver.apply(tick, action)
                        applied[:7] = np.clip(noisy[:7], lower, upper)
                    if forced:
                        applied[7] = disturb.FORCED_OPEN_COMMAND
                data.ctrl[ACTIVE_JOINTS] = applied[:7]  # the float32 value that is recorded, so a replay is exact
                grasp.command(gripper if applied is action else float(applied[7]))
                closed_seen = closed_seen or disturb.close_command(applied[7])
                burst_before = burst
                validate_expert_commands(action[None], self.bounds)
                frame = {**images, "observation.state": q_current[:9].astype(np.float32), "action": action, "task": task}
                trace.update(ctrl=data.ctrl.copy(), target_pos=target_pos, phase_time=t_state, applied=applied.copy(),
                             forced_open=forced, noise_burst=burst, recovery_index=recoveries, recovery_wait=waiting,
                             q_base=q_base, grasped=bool(holding), separation_m=separation)
                for key, value in (("labels", action.copy()), ("applied", applied.copy()), ("forced_open", forced),
                                   ("noise_burst", burst), ("recovery_index", recoveries)):
                    per_tick[key].append(value)
                if name in ("move", "lower") and not holding and grasp_lost is None and not waiting:
                    grasp_lost = phase_index
                if not waiting and t_state > c.PHASE_DURATION_S[name]:
                    if name == "lift" and not self._lifted(data, obj, holding, held):
                        if not (forced or (armed and not holding and separation > SEPARATION_M)):
                            reason = "grasp"
                            trace.update(substeps=0, success_tick=False)
                            sink(frame, trace)
                            frames += 1
                            break
                    else:
                        phase_index += 1
                        start_time, trajectory = data.time, None
                substeps = step_control(model, data, 1 / c.FPS, ARM_DOF)
                metrics = in_bin(model, data, obj, bin_colour)
                stable, reached = success_streak(stable, metrics)
                trace.update(substeps=substeps, success_tick=metrics["success_tick"])
                sink(frame, trace)
                frames += 1
                if phase_index >= len(c.PHASE_NAMES):
                    success = reached
            if not success and metrics and reason not in STOPS:   # the frozen expert's relabelling, its reasons only
                if grasp_lost is not None:
                    reason = "lost_in_carry"
                elif metrics["inside"]:
                    reason = "not_released"
            summary = driver.summary() if driver is not None else None
            if refused:
                summary.update(disturbance_fired=False, teleport_refused=True)
            n = len(per_tick["labels"])
            return {"success": bool(success), "reason": "success" if success else reason, "frames": frames,
                    "stable_ticks": stable, "final_metrics": metrics,
                    "final_placement": placement(model, data, obj, bin_colour), "final_qpos": data.qpos.copy(),
                    "final_state": capture_state(model, data), "phase_reached": min(phase_index, len(c.PHASE_NAMES) - 1),
                    "grasp_lost_phase": grasp_lost, "model": model, "initial_state": np.asarray(initial_state).copy(),
                    "episode": dict(episode),
                    "recoveries": recoveries, "recovery_log": recovery_log, "events": events, "disturbance": summary,
                    "toppled": bool(toppled), "infeasible": bool(infeasible),
                    "labels": np.asarray(per_tick["labels"], dtype=np.float32).reshape(n, 8),
                    "applied": np.asarray(per_tick["applied"], dtype=np.float32).reshape(n, 8),
                    "forced_open": np.asarray(per_tick["forced_open"], dtype=bool),
                    "noise_burst": np.asarray(per_tick["noise_burst"], dtype=bool),
                    "recovery_index": np.asarray(per_tick["recovery_index"], dtype=np.int64)}
        finally:
            if renderer is not None:
                renderer.close()
