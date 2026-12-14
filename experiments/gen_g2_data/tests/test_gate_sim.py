"""The gate's simulator-dependent modes on one real noise attempt: the sigma = 0 run of the same draw, the hand from recorded qpos, the digest
and the rendered strip; robosuite image. Needs `outputs/gen_g1_data`, `outputs/props_p2_data`, `outputs/vla_inputs_signals` and
`.cache/gen_textures` mounted read-only; in the robosuite image a missing mount fails, in any other image the module skips."""
import unittest

import mujoco
import numpy as np

from experiments.gen_g2_data.record import MUJOCO_VERSION

if mujoco.__version__ != MUJOCO_VERSION:
    raise unittest.SkipTest(f"runs only in the robosuite image (MuJoCo {MUJOCO_VERSION}); this is MuJoCo {mujoco.__version__}")

from data_collection.benchmark import synchronize_observation
from experiments.gen_g2_data import gate as g
from experiments.gen_g2_data import sheet as s
from experiments.gen_g2_data.expert import finger_midpoint
from test_gate import ATTEMPTS, row

NOISE = next(a for a in ATTEMPTS if a["kind"] == "noise")
CACHE = {}


def pair():
    if not CACHE:
        CACHE["pair"] = g.noise_pair(NOISE)
    return CACHE["pair"]


class SigmaZeroRun(unittest.TestCase):
    def test_the_clean_run_applies_its_labels_and_the_noisy_run_differs_from_them_only_on_burst_ticks(self):
        noisy, clean = pair()
        self.assertTrue(np.array_equal(clean["applied"], clean["labels"]))
        differs = np.flatnonzero((noisy["applied"] != noisy["labels"]).any(axis=1))
        self.assertGreater(len(differs), 0)
        self.assertTrue(noisy["noise_burst"][differs].all())

    def test_histories_agree_until_the_first_burst_and_burst_timing_is_the_same(self):
        noisy, clean = pair()
        first = noisy["disturbance"]["noise_bursts"][0][0]
        self.assertEqual(noisy["disturbance"]["noise_bursts"], clean["disturbance"]["noise_bursts"])
        self.assertTrue(np.array_equal(np.stack([t["qpos"] for t in noisy["trace"][:first + 1]]),
                                       np.stack([t["qpos"] for t in clean["trace"][:first + 1]])))
        self.assertTrue(np.array_equal(noisy["noise_burst"][:first + 1], clean["noise_burst"][:first + 1]))

    def test_every_burst_moves_the_hand_and_the_entry_reports_timing_and_lengths(self):
        noisy, clean = pair()
        entry = g.entry_of_pair(NOISE, noisy, clean)
        self.assertEqual(len(entry["dev"]), len(noisy["disturbance"]["noise_bursts"]))
        self.assertTrue(all(d > 0.0 for d in entry["dev"]), entry["dev"])
        self.assertTrue(entry["timing_equal"])
        self.assertEqual(entry["unmeasured"], 0)
        self.assertEqual((entry["frames_noisy"], entry["frames_clean"]), (len(noisy["trace"]), len(clean["trace"])))

    def test_forward_kinematics_from_qpos_is_the_experts_finger_midpoint(self):
        noisy, _ = pair()
        model, trace = noisy["model"], noisy["trace"]
        ticks = [0, len(trace) // 3, len(trace) - 1]
        path = g.hand_path(model, [trace[t]["qpos"] for t in ticks])
        data = mujoco.MjData(model)
        for k, t in enumerate(ticks):
            data.qpos[:] = trace[t]["qpos"]
            synchronize_observation(model, data)
            self.assertTrue(np.array_equal(path[k], finger_midpoint(model, data)), (t, path[k], finger_midpoint(model, data)))


class DigestAndStrip(unittest.TestCase):
    def test_a_rerun_in_the_same_process_has_the_same_digest_and_the_clean_run_another(self):
        noisy, clean = pair()
        self.assertEqual(g.attempt_digest(g._run(NOISE)), g.attempt_digest(noisy))
        self.assertNotEqual(g.attempt_digest(noisy), g.attempt_digest(clean))

    def test_a_rendered_strip_reproduces_the_gate_row_and_keys_the_first_burst(self):
        noisy, _ = pair()
        gate_row = {**row(NOISE), "frames": len(noisy["trace"]), "expert_reason": noisy["reason"], "toppled": bool(noisy["toppled"])}
        strip, record = s.render_episode(NOISE, gate_row)
        self.assertEqual(strip.size, (6 * s.TILE, s.TILE + s.BAND + s.LABEL_BAND))
        self.assertTrue(record["reproduces_gate_row"])
        keys = {k["label"]: k["tick"] for k in record["key_ticks"]}
        self.assertEqual(keys["fire"], noisy["disturbance"]["noise_bursts"][0][0])
        self.assertEqual(keys["final"], len(noisy["trace"]) - 1)
        tile = np.asarray(strip)[s.BAND + s.LABEL_BAND:, :s.TILE]
        self.assertGreater(float(tile.std()), 5.0)     # a real camera image, not a blank tile


if __name__ == "__main__":
    unittest.main()
