"""Scene sources: a recorded G0 benchmark trial, rebuilt from the plan, and a seeded training-distribution scene."""
import json
import unittest
from unittest import mock

from experiments.gen_eval import protocol
from experiments.gen_eval import scenes as g0_scenes
from experiments.gen_scene import levels
from experiments.gen_scene.conditions import Condition
from experiments.live_gui import scenes

CAMPAIGN = scenes.DEFAULT_CAMPAIGN


class G0Scenes(unittest.TestCase):
    def test_g0_scene_rebuilds_the_recorded_trial(self):
        scene = scenes.g0_scene(CAMPAIGN, 1)
        plan = json.loads((CAMPAIGN / "plan/plan.json").read_text())
        trial = scene["trial"]
        self.assertEqual(scene["source"], "g0")
        self.assertEqual(trial, protocol.trial_of(plan["layouts"][trial["layout_id"]], trial["axis"], 1))
        folder = next((CAMPAIGN / "arms/A4/benchmark/step_189290").glob("trial_0001_*"))
        episode = json.loads((folder / "episode.json").read_text())
        self.assertEqual(trial, {k: v for k, v in episode.items() if k not in scenes.RESULT_KEYS})
        self.assertIsInstance(scene["recorded"]["task_success"], bool)
        self.assertTrue(scene["recorded"]["video"].endswith("cameras.mp4"))
        self.assertEqual(scene["layout"], plan["layouts"][trial["layout_id"]])

    def test_g0_index_lists_every_recorded_trial(self):
        rows = scenes.g0_index(CAMPAIGN)
        self.assertEqual(len(rows), 849)
        self.assertEqual(len({r["ordinal"] for r in rows}), 849)
        self.assertEqual(set(rows[0]), {"ordinal", "layout_id", "axis", "level", "object", "bin", "instruction", "task_success",
                                        "ticks", "cause", "folder"})

    def test_a_recorded_trial_that_differs_from_the_plan_is_refused(self):
        real = protocol.trial_of
        with mock.patch.object(protocol, "trial_of", lambda *a: {**real(*a), "seed": 1}):
            with self.assertRaises(ValueError):
                scenes.g0_scene(CAMPAIGN, 1)


class RandomScenes(unittest.TestCase):
    def test_random_scene_is_reproducible(self):
        a, b = scenes.random_scene(7), scenes.random_scene(7)
        self.assertEqual(a["layout"], b["layout"])
        self.assertEqual(a["trial"], b["trial"])
        self.assertEqual(a["source"], "random")
        self.assertEqual(a["seed_used"], 7)
        self.assertEqual(a["trial"]["condition"]["axis"], "randomized")
        self.assertEqual(a["trial"]["condition"]["pool"], "train")
        self.assertEqual(a["trial"]["max_ticks"], levels.NOMINAL_TICKS)
        self.assertNotEqual(scenes.random_scene(8)["layout"], a["layout"])

    def test_random_scene_restores(self):
        for seed in range(5):
            s = scenes.random_scene(seed)
            g0_scenes.restore(s["layout"], Condition.from_dict(s["trial"]["condition"]))

    def test_a_failing_seed_moves_to_the_next(self):
        real = g0_scenes.restore

        def fails_for_seed_3(layout, condition):
            if layout["layout_id"] == "live_random_3":
                raise ValueError("drifted")
            return real(layout, condition)

        with mock.patch.object(g0_scenes, "restore", fails_for_seed_3):
            self.assertEqual(scenes.random_scene(3)["seed_used"], 4)

        def always_fails(layout, condition):
            raise ValueError("drifted")

        with mock.patch.object(g0_scenes, "restore", always_fails):
            with self.assertRaises(RuntimeError):
                scenes.random_scene(3, max_tries=2)


if __name__ == "__main__":
    unittest.main()
