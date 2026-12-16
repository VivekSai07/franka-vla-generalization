"""The live GUI controller: one worker thread, commands that return at once, episodes saved per session. Robosuite image, CPU.

A fake policy factory holds the arm still (no GPU, no model); the scene is a small P2-style layout wrapped as a `Scene`.
"""
import dataclasses
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments.gen_eval import rollout
from experiments.gen_eval import scenes as g0_scenes
from experiments.gen_scene.conditions import Condition
from experiments.live_gui import controller as controller_module
from experiments.live_gui.controller import Controller
from experiments.vla_inputs_eval import adapters

sys.path.append(str(Path(__file__).resolve().parents[2] / "gen_eval" / "tests"))
from test_rollout import hold, trace_of, trial_for  # noqa: E402
from helpers import make_layout  # noqa: E402

TIMEOUT = 120


def worker_threads():
    return [t for t in threading.enumerate() if t.name == controller_module.WORKER_NAME and t.is_alive()]


class FakePolicy:
    """Holds the arm where the scene starts, gripper open, through both the template and the raw path."""

    def __init__(self, action):
        self.action, self.closed, self.raw_texts = action, False, []

    state_builder = staticmethod(adapters.state_p2)

    def reset(self):
        pass

    def act(self, obs):
        return self.action.copy()

    def act_raw(self, obs):
        self.raw_texts.append(obs["instruction"])
        return self.action.copy()

    def close(self):
        self.closed = True


class ControllerCase(unittest.TestCase):
    def setUp(self):
        layout = make_layout(1, "milk", ("can",))
        trial = dict(trial_for(layout), max_ticks=60)
        model, data, _ = g0_scenes.restore(layout, Condition.from_dict(trial["condition"]))
        self.action = hold(model, data)
        self.scene = dict(source="test", layout=layout, trial=trial, label="test scene", recorded=None, seed_used=None)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.policies = []
        self.controller = Controller(Path(self.tmp.name), policy_factory=self.factory)
        self.addCleanup(self.shutdown)
        self.seen = []

    def factory(self, spec):
        self.policies.append(FakePolicy(self.action))
        return self.policies[-1]

    def shutdown(self):
        self.controller.stop()
        self.controller.join(TIMEOUT)

    def next_event(self, kind, timeout=TIMEOUT):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                event = self.controller.events.get(timeout=0.1)
            except queue.Empty:
                continue
            self.seen.append(event)
            if event["type"] == kind:
                return event
        self.fail(f"no {kind!r} event within {timeout} s; saw {[e['type'] for e in self.seen]}")

    def tick(self, episode=None):
        frame = self.controller.latest_frame
        if frame is None or (episode is not None and frame["info"]["episode"] != episode):
            return None
        return frame["info"]["tick"]

    def wait_for_tick(self, at_least, timeout=TIMEOUT, episode=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if (self.tick(episode) or 0) >= at_least:
                return self.tick(episode)
            time.sleep(0.02)
        self.fail(f"tick never reached {at_least}")

    def folders(self):
        return sorted(p for p in Path(self.tmp.name).glob("*/[0-9][0-9][0-9]") if p.is_dir())

    def episode(self, folder):
        return json.loads((folder / "episode.json").read_text())

    def load(self):
        self.controller.load_scene(self.scene)
        self.next_event("scene")

    def start_trial(self):
        trial = self.scene["trial"]
        self.controller.start("template", trial["object"], trial["bin"])


class Commands(ControllerCase):
    def test_start_twice_runs_one_episode(self):
        """Review Focus 2: a double Start gives one episode and one thread, never two threads stepping the same MjData."""
        self.load()
        self.start_trial()
        self.start_trial()
        self.assertEqual(len(worker_threads()), 1)
        error = self.next_event("error")
        self.assertIn("running", error["message"])
        self.wait_for_tick(2)
        self.assertEqual(len(worker_threads()), 1)
        self.controller.stop()
        end = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertEqual(end["outcome"], "interrupted")
        self.assertEqual(len(self.folders()), 1)
        self.assertEqual(len(self.policies), 1)

    def test_commands_without_a_scene_are_errors(self):
        self.start_trial()
        self.next_event("error")
        self.controller.instruct("template", "milk", "blue")
        self.next_event("error")
        self.assertEqual(worker_threads(), [])
        self.assertEqual(self.folders(), [])

    def test_instruct_mid_episode_makes_an_interrupted_parent_and_a_continuation(self):
        self.load()
        self.start_trial()
        self.wait_for_tick(3)
        self.controller.instruct("raw", "can", "orange", "  move the can please  ")
        first = self.next_event("episode_end")
        second = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        parent, child = self.folders()
        self.assertEqual((first["folder"], second["folder"]), (parent.name, child.name))
        a, b = self.episode(parent), self.episode(child)
        self.assertEqual((a["outcome"], a["parent"], a["disturb"]), ("interrupted", None, True))
        self.assertEqual((b["parent"], b["judged_against"], b["disturb"]), (parent.name, ["can", "orange"], False))
        self.assertEqual((b["instruction"], b["instruction_mode"]), ("move the can please", "raw"))
        self.assertEqual(self.policies[0].raw_texts[0], "move the can please")
        lines = [json.loads(l) for l in (parent.parent / "instructions.jsonl").read_text().splitlines()]
        self.assertEqual(len(lines), 2)
        self.assertEqual([(l["episode"], l["mode"], l["object"], l["bin"]) for l in lines],
                         [(parent.name, "template", "milk", "blue"), (child.name, "raw", "can", "orange")])
        self.assertEqual(lines[1]["text"], "move the can please")

    def test_pause_holds_the_tick(self):
        self.load()
        self.start_trial()
        self.wait_for_tick(2)
        self.controller.pause()
        time.sleep(0.3)
        held = self.tick()
        time.sleep(0.5)
        self.assertEqual(self.tick(), held)
        self.controller.resume()
        infos, deadline = {}, time.monotonic() + 30
        while held + 2 not in infos and time.monotonic() < deadline:
            info = self.controller.latest_frame["info"]
            infos[info["tick"]] = info
            time.sleep(0.002)
        self.assertIn(held + 1, infos)
        self.assertLess(infos[held + 1]["wall_seconds_per_tick"], 0.5)   # the tick that waited out the pause excludes it

    def test_a_failing_frame_callback_does_not_end_the_episode(self):
        self.load()
        with mock.patch.object(controller_module, "jpeg_of", side_effect=OSError("encoder broke")):
            self.start_trial()
            end = self.next_event("episode_end")
        self.assertEqual((end["outcome"], end["ticks"]), ("timeout", self.scene["trial"]["max_ticks"]))
        self.assertIsNone(self.controller.latest_frame)

    def test_load_policy_is_refused_mid_episode_and_closes_the_previous_policy(self):
        self.load()
        self.start_trial()
        self.wait_for_tick(2)
        self.controller.load_policy(controller_module.DEFAULT_POLICY)
        self.assertIn("episode is running", self.next_event("error")["message"])
        self.controller.stop()
        self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertEqual((len(self.policies), self.policies[0].closed), (1, False))
        spec = controller_module.REGISTRY[controller_module.DEFAULT_POLICY]
        with mock.patch.dict(controller_module.REGISTRY, second=dataclasses.replace(spec, key="second", label="second")):
            self.controller.load_policy("second")
            while self.next_event("policy")["state"] != "loaded":
                pass
            self.controller.join(TIMEOUT)
        self.assertEqual(len(self.policies), 2)
        self.assertTrue(self.policies[0].closed)
        self.assertFalse(self.policies[1].closed)
        self.assertEqual(self.controller.policy_key, "second")

    def test_restart_restores_the_initial_state(self):
        self.load()
        self.start_trial()
        self.wait_for_tick(20)
        self.controller.stop()
        self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        moved = self.controller.data.xpos[self.controller.model.body("prop_milk").id].copy()
        rollout.teleport(self.controller.model, self.controller.data, "milk", (moved[0] + 0.1, moved[1]))
        self.controller.restart()
        self.wait_for_tick(1, episode="001")
        self.controller.stop()
        self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        first, second = self.folders()
        a, b = trace_of(first)["props_xyz"], trace_of(second)["props_xyz"]
        np.testing.assert_array_equal(b[0], a[0])
        self.assertEqual(self.episode(second)["parent"], None)
        self.assertEqual(self.episode(second)["disturb"], True)


class Readouts(ControllerCase):
    def test_frames_carry_the_target_lift_and_the_exact_trial_is_compared_with_its_recording(self):
        recorded = dict(outcome="timeout", task_success=False, ticks=59, cause="never_lifted")
        self.scene = dict(self.scene, recorded=dict(recorded, video="unused.mp4"))
        self.load()
        self.start_trial()
        end = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertLess(abs(self.controller.latest_frame["info"]["lift_m"]), 0.01)
        self.assertLess(abs(self.controller.latest_frame["info"]["other_lift_m"]), 0.01)
        self.assertEqual(end["recorded_match"]["recorded"], recorded)
        self.assertFalse(end["recorded_match"]["equal"])
        self.assertEqual((end["ticks"], end["max_ticks"], end["disturbance_fired"], end["first_lifted"]), (60, 60, False, None))
        self.controller.instruct("template", "can", "orange")
        child = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertIsNone(child["recorded_match"])

    def test_an_exact_trial_that_reproduces_the_recording_is_equal(self):
        self.load()
        self.start_trial()
        first = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertIsNone(first["recorded_match"])
        recorded = {k: first[k] for k in ("outcome", "task_success", "ticks", "cause")}
        self.scene = dict(self.scene, recorded=recorded)
        self.load()
        self.start_trial()
        second = self.next_event("episode_end")
        self.controller.join(TIMEOUT)
        self.assertEqual(second["recorded_match"], dict(recorded=recorded, equal=True))


if __name__ == "__main__":
    unittest.main()
