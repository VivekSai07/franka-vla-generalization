import math
import unittest

import numpy as np

from experiments.gen_g2_data import disturb, plan as p
from experiments.gen_eval import disturbance as g0d
from experiments.gen_scene import levels
from experiments.gen_scene.tools import expert_probe

START_Z = 0.80


def run(driver, phases, z=None, dist=None, closed=None):
    """Step `driver` through `phases` (one per tick); returns the events in order."""
    events = []
    for tick, phase in enumerate(phases):
        target = (0.40, 0.0, START_Z + (z[tick] if z else 0.0))
        grasp = (0.40 + (dist[tick] if dist else 1.0), 0.0)
        event = driver.step(tick, phase, grasp, target, START_Z, bool(closed and closed[tick]))
        if event is not None:
            events.append(event)
    return events


class DropTests(unittest.TestCase):
    def test_fires_once_in_lift_at_the_first_tick_the_target_is_h_above_its_start(self):
        drop = disturb.Drop({"h": 0.07, "d": 7})
        phases = ["descend"] * 3 + ["lift"] * 10 + ["move"] * 5
        lift = [0.0, 0.02, 0.04, 0.06, 0.069, 0.0705, 0.08, 0.09, 0.10, 0.11]
        z = [0.09, 0.09, 0.09] + lift + [0.20] * 5   # 0.09 outside lift never fires
        events = run(drop, phases, z=z)
        self.assertEqual(len(events), 1)
        self.assertEqual((events[0].kind, events[0].tick), ("force_open", 3 + 5))
        self.assertEqual(drop.summary()["disturbance_tick"], 8)
        self.assertTrue(drop.summary()["disturbance_fired"])

    def test_not_in_other_phases(self):
        drop = disturb.Drop({"h": 0.05, "d": 5})
        self.assertEqual(run(drop, ["approach", "descend", "close", "move", "lower"] * 4, z=[0.5] * 20), [])
        self.assertFalse(drop.summary()["disturbance_fired"])

    def test_forces_open_exactly_d_ticks_from_the_firing_tick(self):
        for d in p.DROP_TICKS:
            drop = disturb.Drop({"h": 0.04, "d": d})
            run(drop, ["lift"] * 40, z=[0.0] * 6 + [0.045] * 34)
            self.assertEqual([t for t in range(60) if drop.forced_open(t)], list(range(6, 6 + d)), d)

    def test_never_forces_open_unfired(self):
        drop = disturb.Drop({"h": 0.12, "d": 15})
        run(drop, ["lift"] * 30, z=[0.10] * 30)
        self.assertFalse(any(drop.forced_open(t) for t in range(30)))

    def test_g0s_constants_are_the_evaluators(self):
        self.assertEqual(disturb.FORCED_OPEN_COMMAND, g0d.FORCED_OPEN_COMMAND)
        self.assertEqual(disturb.OPEN_THRESHOLD, g0d.OPEN_THRESHOLD)
        self.assertTrue(disturb.close_command(g0d.OPEN_THRESHOLD))
        self.assertFalse(disturb.close_command(g0d.OPEN_THRESHOLD + 1e-6))


class MoveTests(unittest.TestCase):
    def test_fires_once_at_the_first_tick_the_hand_is_within_t(self):
        move = disturb.Move({"t": 0.05, "D": 0.10, "angle": 1.0})
        dist = [0.20, 0.10, 0.0501, 0.049, 0.04, 0.0, 0.0]
        events = run(move, ["approach"] * 7, dist=dist)
        self.assertEqual(len(events), 1)
        e = events[0]
        self.assertEqual((e.kind, e.tick), ("teleport", 3))
        self.assertEqual((e.data["distance"], e.data["angle"]), (0.10, 1.0))
        self.assertEqual(tuple(e.data["from_xy"]), (0.40, 0.0))
        self.assertEqual(move.summary()["disturbance_tick"], 3)

    def test_never_after_a_close_command(self):
        move = disturb.Move({"t": 0.05, "D": 0.10, "angle": 1.0})
        events = run(move, ["approach", "descend", "close", "close"], dist=[0.2, 0.2, 0.0, 0.0], closed=[0, 0, 1, 1])
        self.assertEqual(events, [])
        self.assertFalse(move.summary()["disturbance_fired"])

    def test_horizontal_distance_only(self):
        move = disturb.Move({"t": 0.03, "D": 0.10, "angle": 0.0})
        event = move.step(0, "approach", (0.40 + 0.018, 0.023), (0.40, 0.0, 5.0), 0.8, False)   # 3 cm in xy, far in z
        self.assertIsNotNone(event)


class NoiseTests(unittest.TestCase):
    BURSTS = [[30, 5], [40, 15], [35, 9], [60, 12]]

    def noise(self, bursts=None, seed=3):
        return disturb.Noise({"sigma": 0.02, "bursts": bursts or self.BURSTS}, np.random.RandomState(seed))

    def test_bursts_follow_the_drawn_gaps_and_lengths_in_noise_phase_ticks(self):
        noise = self.noise()
        events = run(noise, ["approach"] * 300)
        starts = [30, 30 + 5 + 40, 30 + 5 + 40 + 15 + 35, 30 + 5 + 40 + 15 + 35 + 9 + 60]
        self.assertEqual([e.tick for e in events], starts)
        self.assertTrue(all(e.kind == "burst" for e in events))
        for (gap, length), start in zip(self.BURSTS, starts):
            on = [t for t in range(start - 2, start + length + 2) if noise.offset(t) is not None]
            self.assertEqual(on, list(range(start, start + length)))
        self.assertEqual(sum(noise.offset(t) is not None for t in range(300)), 5 + 15 + 9 + 12)

    def test_gaps_count_only_noise_phase_ticks(self):
        noise = self.noise([[30, 5], [40, 15]])
        phases = ["approach"] * 10 + ["close"] * 50 + ["descend"] * 20 + ["lower", "open", "retract", "home"] * 5 + ["move"] * 200
        events = run(noise, phases)
        # 30 noise-phase ticks: 10 approach + 20 descend, then 20 non-noise ticks, then the first burst at the start of `move`
        self.assertEqual(events[0].tick, 100)
        self.assertEqual(events[1].tick, 100 + 5 + 40)

    def test_never_outside_the_noise_phases(self):
        noise = self.noise([[0, 15]] * 10)
        phases = ["close", "lower", "open", "retract", "home"] * 40
        self.assertEqual(run(noise, phases), [])
        self.assertTrue(all(noise.offset(t) is None for t in range(len(phases))))
        self.assertEqual(disturb.NOISE_PHASES, ("approach", "descend", "lift", "move"))

    def test_a_burst_ends_where_the_noise_phases_end(self):
        noise = self.noise([[3, 10], [100, 5]])
        run(noise, ["lift"] * 6 + ["lower"] * 10)
        self.assertEqual([t for t in range(16) if noise.offset(t) is not None], [3, 4, 5])
        self.assertEqual(noise.summary()["noise_bursts"], [[3, 3]])

    def test_offsets_are_seven_joints_constant_within_a_burst_and_fresh_per_burst(self):
        noise = self.noise()
        run(noise, ["move"] * 300)
        first = [noise.offset(t) for t in range(30, 35)]
        second = noise.offset(75)
        for vector in first:
            self.assertEqual(vector.shape, (7,))
            np.testing.assert_array_equal(vector, first[0])
        self.assertFalse(np.array_equal(first[0], second))

    def test_offsets_are_drawn_from_the_given_stream_with_sigma(self):
        rng = np.random.RandomState(11)
        expected = [rng.normal(0.0, 0.02, 7) for _ in range(4)]
        noise = self.noise(seed=11)
        events = run(noise, ["approach"] * 300)
        self.assertEqual(len(events), 4)
        for event, vector in zip(events, expected):
            np.testing.assert_array_equal(noise.offset(event.tick), vector)
            np.testing.assert_array_equal(event.data["offset"], vector)

    def test_the_gripper_is_never_perturbed(self):
        noise = self.noise()
        run(noise, ["approach"] * 300)
        command = np.arange(8, dtype=float)
        for t in range(300):
            out = noise.apply(t, command)
            self.assertEqual(out[7], 7.0)
            offset = noise.offset(t)
            np.testing.assert_array_equal(out[:7], command[:7] + (0.0 if offset is None else offset))
        np.testing.assert_array_equal(command, np.arange(8, dtype=float))   # the caller's array is untouched

    def test_deterministic_per_stream(self):
        a, b = self.noise(seed=5), self.noise(seed=5)
        run(a, ["approach"] * 200), run(b, ["approach"] * 200)
        for t in range(200):
            x, y = a.offset(t), b.offset(t)
            self.assertTrue((x is None and y is None) or np.array_equal(x, y))


def _scene(layout):
    return [(layout["object"], tuple(layout["start"])), *((d["object"], tuple(d["pose"])) for d in layout["distractors"])]


class MoveTargetTests(unittest.TestCase):
    def test_reproduces_g0s_placement_at_eight_cm(self):
        """G0's frozen rule as oracle: replaying its stream with `move_target` as the acceptance test lands on G0's destination."""
        stages = []
        for layout in expert_probe.layouts():
            oracle = levels.disturbance("move", layout, layout["identity"]).move_to
            rng = levels.stream(f"{layout['identity']}:move")
            found = None
            for stage, rule in enumerate(levels.MOVE_RULES):
                for _ in range(levels.DRAW_LIMIT):
                    # private, but it is the draw G0's `levels.disturbance` makes: the oracle must replay that exact stream
                    angle = levels._uniform(rng, 0.0, 2 * math.pi)
                    found = disturb.move_target(layout["start"][:2], levels.MOVE_DISTANCE_M, angle, _scene(layout), rules=(rule,))
                    if found is not None:
                        break
                if found is not None:
                    break
            self.assertEqual(found, oracle, layout["identity"])
            self.assertEqual(disturb.move_target(layout["start"][:2], levels.MOVE_DISTANCE_M, angle, _scene(layout)), oracle)
            stages.append(stage)
        self.assertIn(0, stages)
        self.assertIn(2, stages)   # the probe layout with no spaced or free spot exercises the last rule

    def test_respects_g0s_move_region_and_the_distance(self):
        layout = expert_probe.layouts()[0]
        rng = np.random.RandomState(0)
        placed = 0
        for _ in range(2000):
            distance, angle = rng.uniform(0.04, 0.12), rng.uniform(0, 2 * math.pi)
            start = layout["start"][:2]
            got = disturb.move_target(start, distance, angle, _scene(layout))
            x, y = start[0] + distance * math.cos(angle), start[1] + distance * math.sin(angle)
            inside = (levels.MOVE_REGION_X_M[0] <= x <= levels.MOVE_REGION_X_M[1]
                      and levels.MOVE_REGION_Y_M[0] <= y <= levels.MOVE_REGION_Y_M[1] and math.hypot(x, y) >= levels.REGION_RADIUS_MIN_M)
            if not inside:
                self.assertIsNone(got)
            if got is not None:
                placed += 1
                self.assertEqual(got, (x, y))
                self.assertAlmostEqual(math.hypot(got[0] - start[0], got[1] - start[1]), distance, places=12)
        self.assertGreater(placed, 0)

    def test_none_when_every_rule_refuses(self):
        start = (0.40, 0.0, 0.0)
        self.assertEqual(disturb.move_target(start[:2], 0.08, math.pi, [("can", start)]), (0.40 - 0.08, 0.08 * math.sin(math.pi)))
        blocker = ("bread", (0.32, 0.0, 0.0))   # sits on the destination
        self.assertIsNone(disturb.move_target(start[:2], 0.08, math.pi, [("can", start), blocker]))


class MovePlacementTests(unittest.TestCase):
    """A refused slot angle is redrawn from the slot's own stream, up to MOVE_ANGLE_TRIES times, keeping D (ruling 2026-12-07)."""

    def fired(self, start, distance, angle, identity="gen:g2:train:move:0"):
        move = disturb.Move({"t": 0.05, "D": distance, "angle": angle}, angle_rng=disturb.move_angle_stream(identity))
        (event,) = run(move, ["approach"], dist=[0.0])
        return move, event

    def test_the_stream_is_the_slots(self):
        self.assertEqual(disturb.move_angle_stream("gen:g2:train:move:7").randint(2**31),
                         np.random.RandomState(p.seed("gen:g2:train:move:7:move_angle")).randint(2**31))

    def test_an_accepted_slot_angle_is_kept(self):
        start = (0.40, 0.0)
        move, event = self.fired(start, 0.08, math.pi)
        got = move.place(event.data["from_xy"], [("can", (*start, 0.0))])
        self.assertEqual(got, (0.40 - 0.08, 0.08 * math.sin(math.pi)))
        s = move.summary()
        self.assertEqual((s["angle_used"], s["angle_redraws"], s["to_xy"]), (math.pi, 0, got))

    def test_a_refused_slot_angle_is_redrawn_from_the_stream_keeping_d(self):
        start = (0.40, 0.0)
        scene = [("can", (*start, 0.0))]
        move, event = self.fired(start, 0.10, 0.0)   # 0.50 m is past the region's 0.46 m
        self.assertIsNone(disturb.move_target(start, 0.10, 0.0, scene))
        got = move.place(event.data["from_xy"], scene)
        oracle, rng = None, disturb.move_angle_stream("gen:g2:train:move:0")
        for redraws in range(1, disturb.MOVE_ANGLE_TRIES + 1):
            angle = float(rng.uniform(0.0, 2 * math.pi))
            oracle = disturb.move_target(start, 0.10, angle, scene)
            if oracle is not None:
                break
        s = move.summary()
        self.assertEqual(got, oracle)
        self.assertEqual((s["angle_used"], s["angle_redraws"], s["to_xy"]), (angle, redraws, got))
        self.assertGreaterEqual(redraws, 1)
        self.assertAlmostEqual(math.hypot(got[0] - start[0], got[1] - start[1]), 0.10, places=12)
        self.assertTrue(s["disturbance_fired"])

    def test_none_only_after_every_redraw_fails(self):
        start = (0.40, 0.0)
        move, event = self.fired(start, 0.50, 0.0)   # 50 cm from anywhere in the region leaves it
        self.assertIsNone(move.place(event.data["from_xy"], [("can", (*start, 0.0))]))
        s = move.summary()
        self.assertEqual((s["angle_used"], s["angle_redraws"], s["to_xy"]), (None, disturb.MOVE_ANGLE_TRIES, None))
        self.assertEqual(disturb.MOVE_ANGLE_TRIES, 64)

    def test_placing_needs_the_stream_and_a_fired_move(self):
        move = disturb.Move({"t": 0.05, "D": 0.08, "angle": 0.0})
        run(move, ["approach"], dist=[0.0])
        with self.assertRaises(ValueError):
            move.place((0.40, 0.0), [("can", (0.40, 0.0, 0.0))])
        unfired = disturb.Move({"t": 0.05, "D": 0.08, "angle": 0.0}, angle_rng=np.random.RandomState(0))
        with self.assertRaises(RuntimeError):
            unfired.place((0.40, 0.0), [("can", (0.40, 0.0, 0.0))])


if __name__ == "__main__":
    unittest.main()
