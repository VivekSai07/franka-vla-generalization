"""The policy registry and the raw-instruction path; robosuite image, CPU. No checkpoint and no GPU: the adapter's model is stubbed."""
import re
import unittest
from pathlib import Path

import numpy as np
import torch

from experiments.live_gui import policies
from experiments.vla_inputs_arm_xvla_g2.adapter import XVLAG2Adapter, state_g2
from experiments.xvla_single_task import contract as single_task

REPO = Path(__file__).resolve().parents[3]
APPROVED = single_task.TASK  # read at import, before any test can leak a raw text into it


class StubModel:
    def __init__(self):
        self.resets = 0

    def select_action(self, processed):
        return torch.zeros((1, 8))

    def reset(self):
        self.resets += 1


def stub_policy(pre_raises=False):
    seen = []

    def pre(frame):
        seen.append(frame)
        if pre_raises:
            raise RuntimeError("pre failed")
        return frame

    adapter = object.__new__(XVLAG2Adapter)
    adapter.pre, adapter.post, adapter.policy, adapter.state_builder = pre, (lambda x: x), StubModel(), state_g2
    live = object.__new__(policies.LivePolicy)
    live.spec, live.adapter = policies.REGISTRY["g2_189290"], adapter
    return live, seen


def obs(instruction):
    return {"images": [np.zeros((512, 512, 3), np.uint8)] * 2, "state": np.zeros(17), "instruction": instruction}


class Paths(unittest.TestCase):
    def setUp(self):
        single_task.TASK = APPROVED  # each test starts from the approved text, whatever an earlier one leaked

    def test_template_path_still_refuses_unapproved_text(self):
        live, _ = stub_policy()
        with self.assertRaisesRegex(ValueError, "^Unapproved instruction"):
            live.act(obs("pick up the lemon"))

    def test_raw_path_passes_the_text_and_restores_TASK(self):
        live, seen = stub_policy()
        action = live.act_raw(obs("grab the lemon please"))
        self.assertEqual((action.shape, action.dtype), ((8,), np.float32))
        self.assertEqual(seen[0]["task"], "grab the lemon please")
        self.assertEqual(single_task.TASK, APPROVED)
        live, seen = stub_policy(pre_raises=True)
        with self.assertRaisesRegex(RuntimeError, "pre failed"):
            live.act_raw(obs("grab the lemon please"))
        self.assertEqual(seen[0]["task"], "grab the lemon please")
        self.assertEqual(single_task.TASK, APPROVED)

    def test_raw_adapter_is_taken_like_any_adapter(self):
        live, seen = stub_policy()
        raw = policies.RawInstructionAdapter(live)
        raw.reset()
        self.assertEqual(live.adapter.policy.resets, 1)
        self.assertIs(raw.state_builder, state_g2)
        self.assertEqual(raw.act(obs("grab the lemon please")).shape, (8,))
        self.assertEqual(seen[0]["task"], "grab the lemon please")

    def test_raw_path_keeps_the_physical_checks(self):
        live, _ = stub_policy()
        bad = obs("grab the lemon please")
        bad["images"] = [np.full((512, 512, 3), 300, dtype=np.int64), bad["images"][1]]
        with self.assertRaises(ValueError):
            live.act_raw(bad)
        frame = {"observation.state": torch.zeros(17), "task": "grab the lemon please",
                 **{k: torch.zeros(3, 512, 512) for k in policies.IMAGE_KEYS}}
        frame[policies.IMAGE_KEYS[0]][0, 0, 0] = 300 / 255
        with self.assertRaisesRegex(ValueError, "RGB must be float32"):
            with policies.raw_instruction("grab the lemon please"):
                policies.contract.observation(frame)
        bad_state = obs("grab the lemon please")
        bad_state["state"] = np.zeros(9)
        with self.assertRaises(ValueError):
            live.act_raw(bad_state)

    def test_validate_raw(self):
        for empty in ("", "   ", "\n\t "):
            with self.assertRaises(ValueError):
                policies.validate_raw(empty)
        long = ("put the lemon in the bin " * 25)[:599] + "."
        self.assertEqual(len(long), 600)
        self.assertEqual(policies.validate_raw(long), long)
        self.assertEqual(policies.validate_raw("  grab it  "), "grab it")
        live, _ = stub_policy()
        with self.assertRaises(ValueError):
            live.act_raw(obs("   "))


class Registry(unittest.TestCase):
    def test_registry_entry_points_at_the_evaluated_checkpoint(self):
        script = (REPO / "scripts/gen_g2_eval.sh").read_text()
        adapter = re.search(r"^ADAPTER=(\S+)$", script, re.M).group(1)
        spec = policies.REGISTRY["g2_189290"]
        self.assertEqual(spec.adapter, adapter)
        self.assertTrue(spec.checkpoint.endswith("step_189290"))
        self.assertEqual(spec.label, "G2 (A4) · 189,290")


if __name__ == "__main__":
    unittest.main()
