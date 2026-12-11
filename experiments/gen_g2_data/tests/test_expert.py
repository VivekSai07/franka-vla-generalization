"""The recovering expert (C2, C5, C6, U2, U9); robosuite image. Needs G1's plan mounted read-only at `outputs/gen_g1_data` and the
texture folder at `.cache/gen_textures`; in the robosuite image it fails on a missing mount, in any other image the module skips."""
import json
import math
import unittest
from pathlib import Path

import mujoco
import numpy as np

from experiments.gen_g2_data.record import MUJOCO_VERSION

if mujoco.__version__ != MUJOCO_VERSION:
    raise unittest.SkipTest(f"runs only in the robosuite image (MuJoCo {MUJOCO_VERSION}); this is MuJoCo {mujoco.__version__}")

from data_collection.benchmark import capture_state, restore_state, synchronize_observation
from experiments.gen_g2_data import contract, disturb, expert as rx, plan as p
from experiments.gen_scene import compose
from experiments.gen_scene.expert import GenExpert
from experiments.props_scene import constants as c
from experiments.props_scene import geometry as geo
from experiments.props_scene.geometry import bbox
from src.controllers.grasp_controller import GraspController

G1_PLAN = Path(contract.ROOT) / "outputs/gen_g1_data/g1_20261110/plan.json"
EPISODES = json.loads(G1_PLAN.read_text())["episodes"]
# Frozen successes in which the target never leaves the hand; the lemons (2, 11, 35, 48, 84, 168) have 4-8 tick `is_grasped` dropouts at
# the start of `lift` while still held, the case that made C2 require separation as well.
EQUAL = (0, 1, 2, 3, 4, 5, 9, 11, 35, 48, 84, 168)
# Frozen "successes" whose lemon fell out of the hand mid-carry and still landed in the bin: (episode, tick the detector fires).
LEAVERS = ((59, 295), (439, 296), (457, 265))
MILK, CAN, BOTTLE, CEREAL = 5, 1, 9, 3


def lay(model, state, obj, axis):
    """`gen_g2_diagnosis/topple_probe.py`'s lying pose: rotated 90 degrees about the body's x or y axis, dropped 1 cm, settled 1 s."""
    data = mujoco.MjData(model)
    restore_state(model, data, state)
    body = model.body(f"prop_{obj}")
    adr = int(model.joint(int(body.jntadr[0])).qposadr[0])
    turn = np.concatenate([[math.cos(math.pi / 4)], math.sin(math.pi / 4) * np.array([1.0, 0, 0] if axis == "x" else [0, 1.0, 0])])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, data.qpos[adr + 3:adr + 7].copy(), turn)
    data.qpos[adr + 3:adr + 7] = quat
    data.qpos[adr + 2] = compose.table_top_z(model) + float(np.max(bbox(model, obj)[1])) + 0.01
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)
    for _ in range(round(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    synchronize_observation(model, data)
    return capture_state(model, data)


def scene(index, lying=None):
    episode = EPISODES[index]
    model, resolved = compose.model_for(episode, p.condition_of(episode))
    state = compose.reset(model, resolved["poses"], episode["home_pose_jitter_deg"])["initial_state"]
    if lying:
        state = lay(model, state, episode["object"], lying)
    return episode, model, resolved, state


def run(index, cls=rx.RecoveringExpert, lying=None, driver=None, built=None):
    episode, model, resolved, state = built or scene(index, lying)
    expert = cls(model, resolved["primitive_names"])
    frames, traces = [], []

    def sink(frame, trace):
        frames.append(frame)
        traces.append(trace)

    kwargs = {} if cls is GenExpert else {"driver": driver}
    run_episode = dict(object=episode["object"], bin=episode["bin"], seed=episode["seed"],
                       home_pose_jitter_deg=list(episode["home_pose_jitter_deg"]))
    result = expert.run(state, run_episode, sink, render=False, **kwargs)
    return result, frames, traces


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, mujoco.MjModel):
        return a is b
    return type(a) is type(b) and a == b


def frozen_separation(index):
    """(frozen result, largest distance in lift/move/lower of the target from where it sat relative to the finger midpoint at the
    first `lift` tick), measured independently of the recovering expert by observing the frozen expert's grasp checks."""
    episode, model, resolved, state = scene(index)
    obj, fingers = episode["object"], [model.body(f).id for f in ("left_finger", "right_finger")]
    offsets, original = [], GraspController.is_grasped

    def observed(self):
        offsets.append(geo.centre_world(model, self.d, obj) - (self.d.xpos[fingers[0]] + self.d.xpos[fingers[1]]) / 2)
        return original(self)

    GraspController.is_grasped = observed
    try:
        result, _, traces = run(index, GenExpert, built=(episode, model, resolved, state))
    finally:
        GraspController.is_grasped = original
    phases = [t["phase_index"] for t in traces]
    lift = phases.index(c.PHASE_NAMES.index("lift"))
    carry = {c.PHASE_NAMES.index(n) for n in rx.LOST_PHASES}
    return result, max(float(np.linalg.norm(o - offsets[lift])) for o, ph in zip(offsets, phases) if ph in carry)


class Equality(unittest.TestCase):
    def test_without_a_driver_it_is_the_frozen_expert_byte_for_byte(self):
        lemons = 0
        for index in EQUAL:
            frozen, f_frames, f_traces = run(index, GenExpert)
            self.assertTrue(frozen["success"], index)
            result, frames, traces = run(index)
            lemons += EPISODES[index]["object"] == "lemon"
            self.assertEqual(len(frames), len(f_frames), index)
            for tick, (a, b, ta, tb) in enumerate(zip(frames, f_frames, traces, f_traces)):
                for key in ("action", "observation.state"):
                    self.assertTrue(same(a[key], b[key]), (index, tick, key))
                for key in ("qpos", "props_pose", "ctrl", "sim_time", "phase_index", "target_pos", "substeps", "success_tick"):
                    self.assertTrue(same(ta[key], tb[key]), (index, tick, key))
            for key, value in frozen.items():
                self.assertTrue(same(result[key], value), (index, key))
            self.assertEqual((result["recoveries"], result["events"], result["recovery_log"]), (0, [], []), index)
            self.assertTrue(same(result["applied"], result["labels"]), index)
            self.assertFalse(result["forced_open"].any() or result["noise_burst"].any() or result["recovery_index"].any(), index)
        self.assertEqual(lemons, 6)

    def test_an_unfired_move_changes_nothing(self):
        move = disturb.Move({"t": 0.0, "D": 0.10, "angle": 1.0})
        result, frames, _ = run(MILK, driver=move)
        base, base_frames, _ = run(MILK)
        self.assertFalse(move.summary()["disturbance_fired"])
        self.assertTrue(all(same(a["action"], b["action"]) for a, b in zip(frames, base_frames)))
        self.assertEqual((len(frames), result["recoveries"]), (len(base_frames), 0))


class Separation(unittest.TestCase):
    def test_the_pinned_threshold_sits_in_the_gap_of_the_frozen_lemon_successes(self):
        lemons = [i for i, e in enumerate(EPISODES) if e["object"] == "lemon"][:32]
        held, left = [], []
        for index in sorted(set(lemons) | {i for i, _ in LEAVERS}):
            result, distance = frozen_separation(index)
            if result["success"]:
                (left if distance > rx.SEPARATION_M else held).append(distance)
        self.assertEqual(rx.SEPARATION_M, 0.03)
        self.assertGreaterEqual(len(held), 25)
        self.assertEqual(len(left), len(LEAVERS))
        self.assertLess(max(held), rx.SEPARATION_M * 2 / 3)
        self.assertGreater(min(left), rx.SEPARATION_M * 2)

    def test_a_lemon_that_leaves_the_hand_is_detected_where_the_frozen_expert_got_lucky(self):
        index, tick = LEAVERS[2]
        result, _, traces = run(index)
        self.assertEqual(result["recovery_log"][0]["trigger"], "lost_grasp")
        self.assertEqual(result["recovery_log"][0]["tick"], tick)
        self.assertFalse(traces[tick - 1]["grasped"])


class LostGrasp(unittest.TestCase):
    def check(self, index, h, d, lying=None):
        drop = disturb.Drop({"h": h, "d": d})
        result, frames, traces = run(index, lying=lying, driver=drop)
        fire = drop.summary()["disturbance_tick"]
        self.assertEqual([e["kind"] for e in result["events"]], ["force_open"])
        entry = result["recovery_log"][0]
        self.assertEqual(entry["trigger"], "lost_grasp")
        self.assertGreaterEqual(entry["tick"], fire + d + rx.LOST_TICKS - 1)   # 5 ticks counted from the end of the window
        self.assertLessEqual(entry["wait_ticks"], rx.REST_WAIT_TICKS)
        replan = entry["replan_tick"]
        self.assertEqual(replan - entry["tick"], entry["wait_ticks"])
        for t in range(entry["tick"], replan):
            self.assertEqual((traces[t]["phase_index"], float(frames[t]["action"][7]), traces[t]["recovery_wait"]), (0, 255.0, True))
            self.assertTrue(same(frames[t]["action"][:7], frames[entry["tick"]]["action"][:7]))   # the arm holds
        self.assertEqual(traces[replan]["phase_index"], 0)
        self.assertFalse(traces[replan]["recovery_wait"])
        # the fresh plan is made from the pose the target has now: the approach goes above it
        self.assertLess(np.linalg.norm(entry["hand_point"][:2] - entry["target_xyz"][:2]), 0.02)
        self.assertLess(np.linalg.norm(traces[replan]["target_pos"][:2] - entry["hand_point"][:2]), 4 * c.TARGET_JITTER_M + 1e-3)
        self.assertGreater(traces[replan]["target_pos"][2], entry["hand_point"][2] + c.APPROACH_HEIGHT_M - 4 * c.TARGET_JITTER_M)
        # labels are the expert's; applied differs only in the gripper of the forced-open ticks
        differs = (result["labels"] != result["applied"])
        self.assertFalse(differs[:, :7].any())
        self.assertTrue(np.array_equal(differs[:, 7], result["forced_open"] & (result["labels"][:, 7] != disturb.FORCED_OPEN_COMMAND)))
        self.assertEqual(np.flatnonzero(result["forced_open"]).tolist(), list(range(fire, fire + d)))
        self.assertEqual(result["recovery_index"][entry["tick"]], 1)
        self.assertEqual(result["recovery_index"][entry["tick"] - 1], 0)
        self.assertTrue(result["success"], result["reason"])
        return result

    def test_upright_milk(self):
        self.check(MILK, 0.07, 12)

    def test_a_drop_late_in_lift_stays_in_lift_until_detected(self):
        self.check(MILK, 0.11, 15)

    def test_lying_milk(self):
        self.check(MILK, 0.06, 8, lying="y")

    def test_a_target_still_moving_at_30_ticks_is_waited_for_until_at_rest(self):
        index, h, d = ROLLING_CASE
        self.assertEqual(EPISODES[index]["object"], "lemon")
        result, frames, traces = run(index, driver=disturb.Drop({"h": h, "d": d}))
        entry = result["recovery_log"][0]
        self.assertEqual(entry["trigger"], "lost_grasp")
        self.assertGreater(entry["wait_ticks"], 30)
        self.assertLess(entry["wait_ticks"], rx.REST_WAIT_TICKS)          # re-planned at rest, not at the cap
        self.assertLess(entry["speed_m_s"], rx.REST_SPEED_M_S)
        self.assertTrue(all(traces[t]["recovery_wait"] for t in range(entry["tick"], entry["replan_tick"])))
        self.assertFalse(traces[entry["replan_tick"]]["recovery_wait"])

    def test_at_most_two_recoveries(self):
        class EveryLift:
            """Forces the gripper open for 12 ticks every time the target is 5 cm up in `lift`."""
            def __init__(self):
                self.until, self.fires = -1, []

            def step(self, tick, phase, grasp_xy, target_xyz, start_z, closed_seen):
                if phase == "lift" and tick >= self.until and target_xyz[2] - start_z >= 0.05:
                    self.until = tick + 12
                    self.fires.append(tick)
                    return disturb.Event("force_open", tick, {})
                return None

            def forced_open(self, tick):
                return tick < self.until

            def summary(self):
                return {"fires": list(self.fires)}

        driver = EveryLift()
        result, _, _ = run(CAN, driver=driver)
        self.assertEqual(len(driver.fires), 3)
        self.assertEqual((result["recoveries"], result["reason"]), (2, "recoveries_exhausted"))
        self.assertEqual([e["trigger"] for e in result["recovery_log"]], ["lost_grasp", "lost_grasp"])


class WaitRulings(unittest.TestCase):
    """Task 3 review rulings: no noise while waiting for rest, a round target never topples, a loss resolved in the bin is not stale."""

    def test_noise_neither_counts_nor_starts_bursts_while_waiting_for_rest(self):
        class DropAndNoise:
            def __init__(self):
                self.drop = disturb.Drop({"h": 0.07, "d": 12})
                self.noise = disturb.Noise({"sigma": 0.02, "bursts": [[5, 5]] * 200}, np.random.RandomState(3))
                self.phases = {}

            def step(self, tick, phase, *args):
                self.phases[tick] = phase
                self.noise.step(tick, phase, *args)
                return self.drop.step(tick, phase, *args)

            def forced_open(self, tick):
                return self.drop.forced_open(tick)

            def offset(self, tick):
                return self.noise.offset(tick)

            def apply(self, tick, command):
                return self.noise.apply(tick, command)

            def summary(self):
                return self.drop.summary()

        driver = DropAndNoise()
        result, _, traces = run(MILK, driver=driver)
        waiting = [t for t in range(1, len(traces)) if traces[t - 1]["recovery_wait"]]
        self.assertGreater(len(waiting), 3)
        starts = {start for start, _ in driver.noise.summary()["noise_bursts"]}
        for t in waiting:
            self.assertNotIn(driver.phases[t], disturb.NOISE_PHASES, t)
            self.assertFalse(result["noise_burst"][t], t)
            self.assertNotIn(t, starts)

    def test_a_round_target_is_never_toppled(self):
        index, h, d = ROLLING_CASE
        result, _, _ = run(index, driver=disturb.Drop({"h": h, "d": d}))
        entry = result["recovery_log"][0]
        self.assertGreater(entry["tilt_deg"], rx.TOPPLED_DEG)   # a lemon's tilt is meaningless: it rolled
        self.assertEqual((entry["toppled"], result["toppled"]), (False, False))

    def test_a_loss_that_ends_resting_in_the_bin_leaves_no_stale_carry_loss(self):
        index, _ = LEAVERS[2]
        result, _, _ = run(index)
        self.assertTrue(result["recovery_log"][0]["in_bin"])
        self.assertTrue(result["success"])
        self.assertIsNone(result["grasp_lost_phase"])


class Lying(unittest.TestCase):
    def test_lying_regrasp(self):
        """The probe's lying poses (the first six G1 layouts of milk, can and bottle, on their side about x and y), no driver: the plan
        is made from the lying pose. One bottle fails its first lift check exactly as the frozen expert does (never grasped: not
        retried); the diagnosis's probe had bottle at 21/24 too."""
        failures = []
        for obj in ("milk", "can", "bottle"):
            for index in [i for i, e in enumerate(EPISODES) if e["object"] == obj][:6]:
                for axis in ("x", "y"):
                    result, _, _ = run(index, lying=axis)
                    if not result["success"]:
                        failures.append((obj, index, axis, result["reason"], result["recoveries"]))
        self.assertEqual(failures, [("bottle", 17, "x", "grasp", 0)])


class Infeasible(unittest.TestCase):
    def test_max_grasp_width_is_the_models(self):
        _, model, _, _ = scene(CEREAL)
        self.assertAlmostEqual(rx.measure_max_grasp_width(model), rx.MAX_GRASP_WIDTH_M, places=9)

    def test_only_cereal_lying_flat_is_infeasible(self):
        for index, axes in ((CEREAL, {None: False, "x": True, "y": False}), (MILK, {None: False, "x": False, "y": False}),
                            (CAN, {"x": False, "y": False}), (BOTTLE, {"x": False, "y": False})):
            for axis, expected in axes.items():
                episode, model, _, state = scene(index, axis)
                data = mujoco.MjData(model)
                restore_state(model, data, state)
                mujoco.mj_forward(model, data)
                self.assertEqual(rx.infeasible_pose(model, data, episode["object"]), expected, (episode["object"], axis))

    def test_cereal_that_falls_flat_stops_the_attempt_at_the_replan(self):
        index, h, d = INFEASIBLE_CASE
        self.assertEqual(EPISODES[index]["object"], "cereal")
        result, frames, traces = run(index, driver=disturb.Drop({"h": h, "d": d}))
        entry = result["recovery_log"][-1]
        self.assertEqual((result["reason"], result["infeasible"], result["toppled"], result["success"]),
                         ("infeasible_pose", True, True, False))
        self.assertTrue(entry["infeasible"])
        self.assertEqual(len(frames), entry["replan_tick"])   # nothing is executed after the re-plan


class Teleport(unittest.TestCase):
    def angles(self, index):
        """(an angle `move_target` accepts, one it refuses) at the target's start pose, D = 10 cm."""
        episode, model, resolved, state = scene(index)
        expert = rx.RecoveringExpert(model, resolved["primitive_names"])
        data = mujoco.MjData(model)
        restore_state(model, data, state)
        mujoco.mj_forward(model, data)
        xy = expert.scene_xy(data, episode["object"])
        found = {}
        for k in range(16):
            angle = k * math.pi / 8
            ok = disturb.move_target(xy[0][1][:2], 0.10, angle, xy, rules=expert.move_rules(data)) is not None
            found.setdefault(ok, angle)
        return found.get(True), found.get(False)

    def test_a_move_replans_from_the_new_pose(self):
        accept, _ = self.angles(MILK)
        move = disturb.Move({"t": 0.08, "D": 0.10, "angle": accept}, angle_rng=disturb.move_angle_stream("test:milk"))
        result, frames, traces = run(MILK, driver=move)
        (event,) = result["events"]
        entry = result["recovery_log"][0]
        self.assertEqual((event["kind"], entry["trigger"], entry["tick"], entry["replan_tick"]), ("teleport", "teleport", event["tick"], event["tick"]))
        self.assertEqual((event["angle_used"], event["angle_redraws"]), (accept, 0))
        to, start = np.array(event["to_xy"]), np.array(event["from_xy"])
        self.assertAlmostEqual(float(np.linalg.norm(to - start)), 0.10, places=9)
        column = list(rx.RecoveringExpert(result["model"]).objects).index("milk")
        self.assertTrue(np.allclose(traces[event["tick"]]["props_pose"][column][:2], to, atol=1e-6))
        self.assertLess(np.linalg.norm(entry["hand_point"][:2] - to), 0.015)
        self.assertEqual(traces[event["tick"]]["phase_index"], 0)
        self.assertLess(np.linalg.norm(traces[event["tick"]]["target_pos"][:2] - entry["hand_point"][:2]), 4 * c.TARGET_JITTER_M + 1e-3)
        self.assertEqual(result["recoveries"], 1)
        self.assertTrue(same(result["labels"], result["applied"]))
        self.assertTrue(result["success"], result["reason"])

    def test_an_outer_ring_start_refused_at_its_angle_is_placed_at_a_redrawn_one(self):
        index = next(i for i, e in enumerate(EPISODES) if e["region"] == "outer" and e["object"] == "milk")
        _, refuse = self.angles(index)
        move = disturb.Move({"t": 0.08, "D": 0.10, "angle": refuse}, angle_rng=disturb.move_angle_stream("test:outer"))
        result, _, traces = run(index, driver=move)
        (event,) = result["events"]
        self.assertNotEqual(result["reason"], "not_fired")
        self.assertTrue(result["disturbance"]["disturbance_fired"])
        self.assertGreaterEqual(event["angle_redraws"], 1)
        self.assertNotEqual(event["angle_used"], refuse)
        self.assertEqual((result["disturbance"]["angle_used"], result["disturbance"]["angle_redraws"]),
                         (event["angle_used"], event["angle_redraws"]))
        to, start = np.array(event["to_xy"]), np.array(event["from_xy"])
        self.assertAlmostEqual(float(np.linalg.norm(to - start)), 0.10, places=9)
        self.assertTrue(np.allclose(to - start, 0.10 * np.array([math.cos(event["angle_used"]), math.sin(event["angle_used"])]), atol=1e-12))
        self.assertEqual(result["recovery_log"][0]["trigger"], "teleport")

    def test_not_fired_only_when_every_redraw_fails(self):
        move = disturb.Move({"t": 0.08, "D": 0.50, "angle": 0.0}, angle_rng=disturb.move_angle_stream("test:far"))
        result, frames, _ = run(MILK, driver=move)
        self.assertEqual((result["reason"], result["disturbance"]["disturbance_fired"]), ("not_fired", False))
        self.assertEqual((result["events"][0]["to_xy"], result["events"][0]["angle_redraws"]), (None, disturb.MOVE_ANGLE_TRIES))
        self.assertEqual(len(frames), result["events"][0]["tick"])


class Bursts(unittest.TestCase):
    def test_labels_differ_from_applied_only_on_burst_frames_and_the_target_is_re_anchored_after(self):
        for index in (MILK, 0):
            noise = disturb.Noise({"sigma": 0.03, "bursts": [[30, 10]] * 40}, np.random.RandomState(7))
            result, frames, traces = run(index, driver=noise)
            burst = result["noise_burst"]
            self.assertGreaterEqual(len(noise.summary()["noise_bursts"]), 3)
            differs = result["labels"] != result["applied"]
            self.assertTrue(np.array_equal(differs.any(axis=1), burst))
            self.assertFalse(differs[:, 7].any())
            self.assertTrue(np.array_equal(result["labels"], np.stack([f["action"] for f in frames])))
            self.assertTrue(np.array_equal(result["applied"], np.stack([t["ctrl"][:8] for t in traces]).astype(np.float32)))
            after = [t for t in range(1, len(burst)) if burst[t - 1] and not burst[t]]
            self.assertTrue(after)
            for t in after:
                self.assertTrue(same(traces[t]["q_base"], traces[t]["qpos"][:7]), (index, t))
                self.assertFalse(same(traces[t - 1]["q_base"], traces[t - 1]["qpos"][:7]))
            self.assertTrue(result["success"], (index, result["reason"]))


class Limits(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((rx.RecoveringExpert.MAX_TICKS, p.MAX_TICKS), (1200, 1200))
        self.assertEqual((rx.RecoveringExpert.MAX_RECOVERIES, p.MAX_RECOVERIES), (2, 2))
        self.assertEqual((rx.LOST_TICKS, rx.REST_SPEED_M_S, rx.REST_WAIT_TICKS, rx.TOPPLED_DEG), (5, 0.01, 90, 45.0))

    def test_the_loop_stops_at_max_ticks(self):
        class Short(rx.RecoveringExpert):
            MAX_TICKS = 200

        result, frames, _ = run(MILK, Short)
        self.assertEqual((result["reason"], result["frames"], len(frames)), ("timeout", 200, 200))


ROLLING_CASE = (30, 0.06, 12)   # G1 layout 30, lemon: rolls for more than 30 ticks after the drop
INFEASIBLE_CASE = (6, 0.07, 12)   # G1 layout 6, cereal: falls flat on its broad face (tilt 90 degrees)

if __name__ == "__main__":
    unittest.main()
