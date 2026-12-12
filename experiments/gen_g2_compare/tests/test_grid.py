"""The driver's checkpoint grid, the chain's final checkpoint and the control agree with the training contract and the campaign. Admission image or
robosuite image, CPU: it imports the training contract (no data needed) and runs the driver against a `result.json` built from the contract."""
import json
import re
import unittest
from pathlib import Path

import test_chain
import test_driver
from experiments.gen_eval import evaluate as g0
from experiments.gen_g2_compare import compare
from experiments.xvla_g2_recovery import contract

SCRIPT = test_driver.SCRIPT
G0_ROOT = Path(test_driver.os.environ.get("G0_ROOT", g0.ROOT / "outputs/gen_g0/g0_20261109"))


def contract_record():
    """What the trainer's `result.json` records after a complete run: one marker per `checkpoint_updates(False)` entry."""
    return dict(status="complete", checkpoints=[dict(status="complete", update=u) for u in contract.checkpoint_updates(False)])


class GridMatchesTheContract(test_driver.Driver):
    def test_the_typed_grid_of_the_driver_and_chain_tests_is_the_contracts(self):
        self.assertEqual(list(test_driver.GRID), contract.checkpoint_updates(False)[1:])
        self.assertEqual(list(test_chain.GRID), contract.checkpoint_updates(False)[1:])
        self.assertEqual(len(test_driver.GRID), len(contract.FRACTIONS))
        self.assertEqual(test_driver.GRID[-1], contract.TOTAL_UPDATES)

    def test_the_driver_derives_the_grid_and_the_final_checkpoint_from_a_record_the_contract_describes(self):
        self.record(contract_record())
        self.assertEqual(self.run_step("grid").stdout.split(), [str(u) for u in contract.checkpoint_updates(False)[1:]])
        self.assertEqual(self.run_step("final").stdout.strip(), str(contract.TOTAL_UPDATES))

    def test_prepare_names_the_directories_the_trainer_writes(self):
        self.record(contract_record())
        out = self.run_step("prepare").stdout
        for update in contract.checkpoint_updates(False)[1:]:
            self.assertIn(f"{update}=/ckpt/{contract.checkpoint_directory(update)}", out)
        self.assertNotIn(contract.checkpoint_directory(1), out)

    def test_the_snippet_the_driver_runs_in_the_container_prints_the_contracts_grid(self):
        """The `python -c` the driver's `contract_grid` runs, executed here: it must print exactly the grid the typed copies and the record carry."""
        import contextlib
        import io
        match = re.search(r'-c "(from experiments\.xvla_g2_recovery import contract as c; [^"]+)"', SCRIPT.read_text())
        self.assertIsNotNone(match)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(match.group(1), {})
        self.assertEqual(out.getvalue().split(), [str(u) for u in contract.checkpoint_updates(False)[1:]])
        self.assertEqual(out.getvalue().split(), [str(u) for u in test_driver.GRID])

    def test_the_driver_reads_the_run_the_contract_writes_to(self):
        self.assertEqual(contract.OUTPUT.relative_to(contract.ROOT).as_posix(), "outputs/train/xvla_g2_recovery_v1")
        self.assertIn('RUN="${RUN:-$MAIN/outputs/train/xvla_g2_recovery_v1}"', SCRIPT.read_text())
        self.assertIn('CK="${CK:-$RUN/checkpoints}"', SCRIPT.read_text())
        self.assertEqual(contract.OUTPUT.name, "xvla_g2_recovery_v1")


class ControlMatchesTheCampaign(unittest.TestCase):
    def test_the_control_checkpoint_is_the_same_in_the_script_the_chain_and_the_compare_module(self):
        for path in (SCRIPT, test_chain.CHAIN):
            self.assertRegex(path.read_text(), rf"(?m)^CONTROL_CHECKPOINT={compare.CONTROL_CHECKPOINT}\b")
        self.assertEqual((compare.NEW_ARM, compare.CONTROL), ("A4", "A1"))
        self.assertRegex(SCRIPT.read_text(), r"(?m)^ARM=A4$")
        self.assertRegex(SCRIPT.read_text(), r"(?m)^CONTROL=A1$")

    def test_it_is_a1s_final_checkpoint_in_g0s_campaign(self):
        prepared = G0_ROOT / "arms/A1/prepared.json"
        if not prepared.is_file():
            self.skipTest("G0's campaign is not mounted")
        record = json.loads(prepared.read_text())
        self.assertEqual(max(int(k) for k in record["checkpoints"]), compare.CONTROL_CHECKPOINT)
        self.assertEqual(json.loads((G0_ROOT / "arms/A1/selection.json").read_text())["winner"], compare.CONTROL_CHECKPOINT)
        self.assertTrue((G0_ROOT / f"arms/A1/benchmark/step_{compare.CONTROL_CHECKPOINT:06d}/result.json").is_file())

    def test_the_compare_pin_equals_g0s_core(self):
        recorded = G0_ROOT / "arms/A1/prepared.json"
        if not recorded.is_file():
            self.skipTest("G0's campaign is not mounted")
        self.assertEqual(json.loads(recorded.read_text())["core"]["sha256"], compare.G0_CORE_SHA256)
        self.assertTrue(re.fullmatch(r"512806282b1f[0-9a-f]{52}", compare.G0_CORE_SHA256))


if __name__ == "__main__":
    unittest.main()
