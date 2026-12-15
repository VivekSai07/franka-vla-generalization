"""parity.py's comparison: byte equality per trace key, and the first differing key and tick."""
import unittest

import numpy as np

from experiments.live_gui.parity import compare_episodes, compare_traces


def trace(n=5):
    return dict(state=np.arange(n * 3, dtype=np.float32).reshape(n, 3), raw_action=np.ones((n, 8), dtype=np.float32))


class CompareTracesTest(unittest.TestCase):
    def test_equal_traces(self):
        self.assertEqual(compare_traces(trace(), trace()), dict(equal=True, first_difference=None, differences=[]))

    def test_first_difference_is_the_lowest_tick_across_keys(self):
        replayed = trace()
        replayed["state"][3, 0] += 1e-6
        replayed["raw_action"][1, 7] = np.nextafter(np.float32(1), np.float32(2))
        result = compare_traces(trace(), replayed)
        self.assertFalse(result["equal"])
        self.assertEqual(result["first_difference"], dict(key="raw_action", tick=1, reason="bytes differ"))
        self.assertEqual({(d["key"], d["tick"]) for d in result["differences"]}, {("raw_action", 1), ("state", 3)})

    def test_negative_zero_and_nan_payloads_are_differences(self):
        recorded, replayed = trace(), trace()
        replayed["state"][0, 0] = -0.0
        self.assertEqual(compare_traces(recorded, replayed)["first_difference"]["tick"], 0)

    def test_length_dtype_and_missing_keys(self):
        short = trace(4)
        self.assertEqual(compare_traces(trace(), short)["first_difference"]["tick"], 4)
        self.assertIn("length", compare_traces(trace(), short)["first_difference"]["reason"])
        wide = dict(trace(), state=trace()["state"].astype(np.float64))
        self.assertIn("dtype", compare_traces(trace(), wide)["first_difference"]["reason"])
        extra = dict(trace(), props_xyz=np.zeros((5, 2, 3)))
        self.assertEqual(compare_traces(trace(), extra)["first_difference"]["key"], "props_xyz")


class CompareEpisodesTest(unittest.TestCase):
    def test_gate_fields_and_ignored_fields(self):
        recorded = dict(outcome="success", task_success=True, ticks=344, cause="success", wall_seconds=60.0, placed_bin="blue")
        same = dict(recorded, wall_seconds=12.0, parent=None, instruction_mode="template", judged_against=["can", "blue"])
        self.assertEqual(compare_episodes(recorded, same), dict(equal=True, differing={}, other_fields_differing=[]))
        other = dict(same, ticks=345, placed_bin="red")
        result = compare_episodes(recorded, other)
        self.assertFalse(result["equal"])
        self.assertEqual(result["differing"], {"ticks": dict(recorded=344, replayed=345)})
        self.assertEqual(result["other_fields_differing"], ["placed_bin"])


if __name__ == "__main__":
    unittest.main()
