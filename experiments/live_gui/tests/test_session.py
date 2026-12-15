"""The live session loop, a fork of `gen_eval.rollout.run`; robosuite image, CPU. Scripted adapters, no policy.

With no interaction it must be the G0 evaluator bit for bit; the hooks (frames, stop, continuations) must change nothing else.
"""
import ast
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mujoco
import numpy as np

from experiments.gen_eval import rollout
from experiments.gen_eval import scenes as g0_scenes
from experiments.gen_scene.conditions import Condition
from experiments.live_gui import session
from experiments.vla_inputs_eval import adapters

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gen_eval" / "tests"))
from test_rollout import Constant, ReplayAdapter, expert_actions, hold, planned, trace_of, trial_for  # noqa: E402
from helpers import make_layout  # noqa: E402

TRACE_KEYS = rollout.TRACE_KEYS + rollout.SIGNAL_KEYS
SESSION_SOURCE = (Path(__file__).resolve().parents[1] / "session.py").read_text()


def drop_layout():
    return next(l for l in planned(8) if l["axes"]["disturbance"]["level"] == "drop")


def restored(layout, trial):
    condition = Condition.from_dict(trial["condition"])
    return (*g0_scenes.restore(layout, condition), condition)


def folder_in(tmp, name):
    folder = Path(tmp) / name
    folder.mkdir()
    return folder


def props_now(model, data, names):
    return np.stack([data.xpos[model.body(f"prop_{n}").id] for n in names])


class Parity(unittest.TestCase):
    """Without interaction, `run_episode` is `gen_eval.rollout.run`: every trace array and every episode field."""

    def assert_same_as_the_evaluator(self, layout, trial, actions):
        with tempfile.TemporaryDirectory() as tmp:
            mine, theirs = folder_in(tmp, "mine"), folder_in(tmp, "g0")
            model, data, resolved, condition = restored(layout, trial)
            with mujoco.Renderer(model, height=512, width=512) as renderer:
                row = session.run_episode(ReplayAdapter(actions), adapters.state_p2, model, data, resolved, renderer, trial, mine,
                                          condition)
            model, data, resolved, condition = restored(layout, trial)
            with mujoco.Renderer(model, height=512, width=512) as renderer:
                g0_row = rollout.run(ReplayAdapter(actions), adapters.state_p2, model, data, resolved, renderer, trial, theirs,
                                     condition)
            a, b = trace_of(mine), trace_of(theirs)
        self.assertEqual(sorted(a), sorted(TRACE_KEYS))
        self.assertEqual(sorted(a), sorted(b))
        for key in TRACE_KEYS:
            self.assertEqual((a[key].dtype, a[key].shape), (b[key].dtype, b[key].shape), key)
            self.assertEqual(a[key].tobytes(), b[key].tobytes(), key)
        for key, value in g0_row.items():
            if key != "wall_seconds":
                self.assertEqual(row[key], value, key)
        self.assertEqual((row["parent"], row["instruction_mode"], row["judged_against"]),
                         (None, "template", [trial["object"], trial["bin"]]))
        return row

    def test_without_interaction_the_fork_is_the_evaluator_bit_for_bit(self):
        layout = make_layout(1, "milk", ("can",))
        row = self.assert_same_as_the_evaluator(layout, trial_for(layout), expert_actions(layout))
        self.assertTrue(row["task_success"])
        layout = drop_layout()
        row = self.assert_same_as_the_evaluator(layout, trial_for(layout, "disturbance"), expert_actions(layout))
        self.assertTrue(row["disturbance_fired"])          # the disturbance path ran, and ran identically


class Hooks(unittest.TestCase):
    def setUp(self):
        self.layout = make_layout(1, "milk", ("can",))
        self.trial = trial_for(self.layout)
        self.model, self.data, self.resolved, self.condition = restored(self.layout, self.trial)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def run_with(self, trial, **hooks):
        with mujoco.Renderer(self.model, height=512, width=512) as renderer:
            return session.run_episode(Constant(hold(self.model, self.data)), adapters.state_p2, self.model, self.data,
                                       self.resolved, renderer, trial, Path(self.tmp.name), self.condition, **hooks)

    def test_stop_saves_an_interrupted_episode(self):
        ticks = iter(range(10_000))
        row = self.run_with(self.trial, poll=lambda: "stop" if next(ticks) == 50 else None)
        self.assertEqual((row["outcome"], row["ticks"], row["task_success"]), ("interrupted", 50, False))
        for name in ("cameras.mp4", "trace.npz", "episode.json"):
            self.assertTrue((Path(self.tmp.name) / name).is_file(), name)
        self.assertEqual(len(trace_of(self.tmp.name)["applied_action"]), 50)

    def test_on_frame_gets_both_cameras_each_tick(self):
        calls = []
        row = self.run_with(dict(self.trial, max_ticks=5), on_frame=lambda images, info: calls.append((images, info)))
        self.assertEqual((row["ticks"], len(calls)), (5, 6))
        for images, info in calls:
            self.assertEqual(len(images), 2)
            for image in images:
                self.assertEqual((image.shape, image.dtype), ((512, 512, 3), np.uint8))
            self.assertEqual(set(info), {"tick", "sim_seconds", "wall_seconds_per_tick", "instruction", "gripper_open", "streak"})
        self.assertEqual([info["tick"] for _, info in calls], [0, 1, 2, 3, 4, 5])
        self.assertEqual(calls[0][1]["instruction"], self.trial["instruction"])

    def test_an_unknown_poll_command_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_with(dict(self.trial, max_ticks=5), poll=lambda: "pause")


class Continuations(unittest.TestCase):
    def test_continuation_puts_the_new_target_first_and_refuses_an_absent_object(self):
        layout = make_layout(1, "milk", ("can",))
        trial = trial_for(layout)
        _, _, resolved, _ = restored(layout, trial)
        self.assertEqual(resolved["names"][0], "milk")
        child, child_resolved = session.continuation(trial, resolved, "can", "orange", "put the can in the orange bin", "raw", 3)
        self.assertEqual(child_resolved["names"], ["can"] + [n for n in resolved["names"] if n != "can"])
        self.assertEqual(resolved["names"][0], "milk")            # the parent's `resolved` is not mutated
        self.assertEqual((child["object"], child["bin"], child["instruction"], child["instruction_mode"]),
                         ("can", "orange", "put the can in the orange bin", "raw"))
        self.assertEqual((child["seed"], child["judged_against"]), (trial["seed"] + 3, ["can", "orange"]))
        self.assertEqual((child["condition"], child["max_ticks"]), (trial["condition"], trial["max_ticks"]))
        with self.assertRaises(ValueError):
            session.continuation(trial, resolved, "lemon", "orange", "put the lemon in the orange bin", "template", 1)

    def test_a_continuation_runs_from_the_current_state_and_never_disturbs(self):
        """Review Focus 1: the new target may be anywhere, even off the table or in a bin; the continuation still runs."""
        layout = drop_layout()
        trial = trial_for(layout, "disturbance")
        model, data, resolved, condition = restored(layout, trial)
        distractor = resolved["names"][1]
        with tempfile.TemporaryDirectory() as tmp, mujoco.Renderer(model, height=512, width=512) as renderer:
            parent = session.run_episode(Constant(hold(model, data)), adapters.state_p2, model, data, resolved, renderer,
                                         dict(trial, max_ticks=40), folder_in(tmp, "000"), condition, disturb=True)
            self.assertEqual((parent["outcome"], parent["ticks"]), ("timeout", 40))
            child, child_resolved = session.continuation(trial, resolved, distractor, "blue", "x", "template", 1)
            before = props_now(model, data, child_resolved["names"])
            with mock.patch.object(session, "Disturbance", wraps=session.Disturbance) as built:
                row = session.run_episode(Constant(hold(model, data)), adapters.state_p2, model, data, child_resolved, renderer,
                                          dict(child, max_ticks=10), folder_in(tmp, "001"), condition, disturb=False)
            (used,), _ = built.call_args
            self.assertEqual(condition.disturbance, "drop")
            self.assertEqual(used, Condition.from_dict({**condition.to_dict(), "disturbance": "none"}))
            self.assertFalse(row["disturbance_fired"])
            self.assertEqual((row["names"][0], row["judged_against"]), (distractor, [distractor, "blue"]))
            np.testing.assert_array_equal(trace_of(Path(tmp) / "001")["props_xyz"][0], before)

            body = model.body(f"prop_{distractor}")
            z_adr = model.joint(int(body.jntadr[0])).qposadr[0] + 2
            for name, xy, dz in (("off_table", (0.4, 1.1), -0.05), ("in_bin", (0.32, 0.33), 0.015)):
                z = float(data.qpos[z_adr])
                rollout.teleport(model, data, distractor, xy)
                data.qpos[z_adr] = z + dz
                mujoco.mj_forward(model, data)
                row = session.run_episode(Constant(hold(model, data)), adapters.state_p2, model, data, child_resolved, renderer,
                                          dict(child, max_ticks=30), folder_in(tmp, name), condition, disturb=False)
                self.assertIn(row["outcome"], ("timeout", "success"), name)
                self.assertEqual(row["judged_against"], [distractor, "blue"], name)
                if name == "off_table":
                    self.assertEqual((row["outcome"], row["ticks"]), ("timeout", 30))
                    self.assertLess(float(trace_of(Path(tmp) / name)["props_xyz"][-1, 0, 2]), 0.0)
                else:
                    self.assertEqual(row["placed_bin"], "blue")


class ForkHygiene(unittest.TestCase):
    SHARED = ("seed_trial", "placed_bin_of", "grasp_xy", "teleport", "lift_of", "TRACE_KEYS", "SIGNAL_KEYS", "CAMERA_NAMES")

    def test_the_fork_imports_the_evaluators_helpers_and_redefines_none(self):
        tree = ast.parse(SESSION_SOURCE)
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "experiments.gen_eval.rollout"
                    for a in n.names}
        defined = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        assigned = {t.id for n in ast.walk(tree) if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        self.assertEqual(set(self.SHARED) - imported, set())
        self.assertEqual(set(self.SHARED) & (defined | assigned), set())
        self.assertNotIn("getpid", SESSION_SOURCE)


if __name__ == "__main__":
    unittest.main()
