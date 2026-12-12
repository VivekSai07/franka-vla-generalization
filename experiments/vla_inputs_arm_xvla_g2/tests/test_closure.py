"""The G2 arm closure the G0 evaluator and M0 record is complete, and this arm leaves both shared cores untouched. Robosuite image, CPU.

Needs `outputs/gen_g1_data` and `outputs/gen_g2_data` (the sealed seals, journal and signals the arm declares as inputs) mounted read-only; G0's
campaign (`outputs/gen_g0`) and M0's (`outputs/vla_inputs_eval`) for the core-hash tests, which skip when they are not mounted.
"""
import ast
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

from experiments.gen_eval import contract as gen_contract
from experiments.gen_eval import evaluate as gen_evaluate
from experiments.vla_inputs_eval import adapters, contract as m0_contract, evaluate as m0_evaluate

IDENTIFIER = "experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter"
ROOT = gen_contract.ROOT
G0_ROOT = Path(os.environ.get("G0_ROOT", ROOT / "outputs/gen_g0/g0_20261109"))
M0_ROOT = ROOT / "outputs/vla_inputs_eval/m0_20261030"
G0_CORE_PREFIX, M0_CORE_PREFIX = "512806282b1f", "c4f6c303f2ae"
UNION_CONSTANTS_SHA256 = "84e83b1140c808cdc2d4483d03269c0000046a52f163a73850d0810ac713fa96"
G1_SIGNALS = "outputs/gen_g1_data/g1_20261110/signals"
G2_SIGNALS = "outputs/gen_g2_data/g2_20261211/signals"
G1_PACKAGE, A2_PACKAGE = "experiments.xvla_g1_" + "rand", "experiments.xvla_p2_" + "force"


def run_python(code):
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    assert out.returncode == 0, out.stderr[-800:]
    return out.stdout.strip().splitlines()[-1]


def closure(evaluator="gen_eval"):
    """The arm's source closure as `prepare` computes it: in a fresh process, so no other test's imports leak into it."""
    return json.loads(run_python(f"import json; from experiments.{evaluator} import evaluate; "
                                 f"print(json.dumps(sorted(evaluate.arm_files({IDENTIFIER!r}))))"))


class ArmClosureTests(unittest.TestCase):
    def test_both_evaluators_accept_the_identifier_and_the_module_exposes_the_adapter_and_its_inputs(self):
        self.assertTrue(adapters._IDENTIFIER.match(IDENTIFIER))
        for evaluate in (gen_evaluate, m0_evaluate):
            module = evaluate._arm_module(IDENTIFIER)
            self.assertTrue(callable(module.XVLAG2Adapter))
            self.assertTrue(callable(module.state_g2))
        self.assertEqual(module.INPUT_DIRS, (".cache/xvla_trial/bundle", G1_SIGNALS, G2_SIGNALS))
        self.assertEqual(module.EXTRA_SOURCE, ("outputs/gen_g1_data/g1_20261110/seal.json", "outputs/gen_g2_data/g2_20261211/seal.json",
                                               "outputs/gen_g2_data/g2_20261211/journal.jsonl"))

    def test_the_closure_names_the_adapter_the_g2_forces_and_the_seals_and_nothing_from_the_tests_or_the_training_loop(self):
        files = closure()
        for rel in ("experiments/vla_inputs_arm_xvla_g2/adapter.py", "experiments/vla_inputs_arm_xvla_g2/README.md",
                    "experiments/xvla_g2_recovery/contract.py", "experiments/xvla_g2_recovery/forces.py",
                    "experiments/vla_inputs_arm_xvla/adapter.py", "experiments/xvla_props_p2_eval/protocol.py",
                    "experiments/xvla_props_p2_eval/evaluate.py", "experiments/xvla_single_task/contract.py",
                    "outputs/gen_g1_data/g1_20261110/seal.json", "outputs/gen_g2_data/g2_20261211/seal.json",
                    "outputs/gen_g2_data/g2_20261211/journal.jsonl"):
            self.assertIn(rel, files)
        for rel in files:
            self.assertNotIn("/tests/", rel)
        for rel in ("experiments/xvla_g2_recovery/runner.py", "experiments/xvla_g2_recovery/masking.py"):
            self.assertNotIn(rel, files)

    def test_neither_g1s_training_package_nor_a2s_forces_are_in_the_closure(self):
        for evaluator in ("gen_eval", "vla_inputs_eval"):
            for rel in closure(evaluator):
                self.assertNotIn("xvla_g1_" + "rand", rel)
                self.assertNotIn("xvla_p2_" + "force", rel)

    def test_importing_the_arm_and_building_a_state_never_loads_g1s_or_a2s_force_module(self):
        out = run_python("import sys; import experiments.vla_inputs_arm_xvla_g2.adapter as a; a.forces.constants(); "
                         f"print([m for m in sys.modules if m.startswith({G1_PACKAGE!r}) or m.startswith({A2_PACKAGE!r})])")
        self.assertEqual(out, "[]")

    def test_the_closure_does_not_repeat_what_either_core_binds(self):
        self.assertEqual(sorted(set(closure("gen_eval")) & set(gen_contract.core_provenance())), [])
        self.assertEqual(sorted(set(closure("vla_inputs_eval")) & set(m0_contract.core_provenance())), [])

    def test_the_arms_input_directories_exist_and_are_not_empty(self):
        for rel in gen_evaluate._arm_module(IDENTIFIER).INPUT_DIRS:
            directory = ROOT / rel
            if not directory.is_dir():
                self.skipTest(f"{rel} is not mounted")
            self.assertTrue(any(p.is_file() for p in directory.rglob("*")), rel)

    def test_neither_package_of_this_arm_is_in_a_shared_core(self):
        for core in (gen_contract.core_provenance(), m0_contract.core_provenance()):
            for rel in core:
                self.assertNotIn("xvla_g2_recovery", rel)
                self.assertNotIn("vla_inputs_arm_xvla_g2", rel)
                self.assertNotIn("gen_g2_data", rel)

    def test_every_file_the_constants_read_is_declared_as_an_input_of_the_arm(self):
        """The arm manifest binds INPUT_DIRS and EXTRA_SOURCE: a file the constants derivation opens that neither names would be unbound."""
        for rel in gen_evaluate._arm_module(IDENTIFIER).INPUT_DIRS[1:]:
            if not (ROOT / rel).is_dir():
                self.skipTest(f"{rel} is not mounted")
        out = run_python(
            "import sys, json\nopened = set()\n"
            "def hook(event, args):\n"
            "    if event == 'open' and isinstance(args[0], (str, bytes)):\n"
            "        opened.add(os.fsdecode(args[0]))\n"
            "import os\nsys.addaudithook(hook)\n"
            "from experiments.vla_inputs_arm_xvla_g2 import adapter\n"
            "opened.clear()\nadapter.forces.constants()\n"
            f"print(json.dumps(sorted(p for p in opened if p.startswith({str(ROOT / 'outputs')!r}))))")
        opened = [Path(p).relative_to(ROOT).as_posix() for p in json.loads(out)]
        module = gen_evaluate._arm_module(IDENTIFIER)
        self.assertGreater(len(opened), 4000)
        for rel in opened:
            self.assertTrue(rel in module.EXTRA_SOURCE or any(rel.startswith(d + "/") for d in module.INPUT_DIRS), f"{rel} is read but not bound")
        for rel in module.EXTRA_SOURCE:
            self.assertIn(rel, opened)
        for directory in module.INPUT_DIRS[1:]:
            self.assertTrue(any(p.startswith(directory + "/") for p in opened), directory)

    def test_the_arms_state_builder_uses_the_unions_constants_read_from_the_training_package(self):
        from experiments.vla_inputs_arm_xvla_g2 import adapter
        from experiments.xvla_g2_recovery import forces
        self.assertIs(adapter.forces, forces)
        self.assertEqual(forces.CONSTANTS_SHA256, UNION_CONSTANTS_SHA256)
        if not (forces.ROOTS["g1"] / "seal.json").is_file() or not (forces.ROOTS["g2"] / "seal.json").is_file():
            self.skipTest("the sealed signals are not mounted")
        self.assertEqual(forces.constants_digest(forces.constants()), UNION_CONSTANTS_SHA256)
        # the adapter retypes no constant: no 64-hex digest and no float literal in its source
        tree = ast.parse(Path(adapter.__file__).read_text())
        constants = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        for value in constants:
            if isinstance(value, str):
                self.assertIsNone(re.fullmatch(r"[0-9a-f]{64}", value), value)
            self.assertNotIsInstance(value, float)

    def test_the_g0_core_hash_equals_the_one_a1_was_measured_with(self):
        prepared = G0_ROOT / "arms/A1/prepared.json"
        if not prepared.is_file():
            self.skipTest("G0's campaign is not mounted")
        recorded = json.loads(prepared.read_text())
        self.assertTrue(recorded["core"]["sha256"].startswith(G0_CORE_PREFIX))
        self.assertEqual(gen_contract.core_sha256(), recorded["core"]["sha256"])
        self.assertEqual(gen_contract.core_provenance(), recorded["core"]["provenance"])

    def test_the_m0_core_hash_equals_the_one_a0_was_prepared_with(self):
        prepared = M0_ROOT / "arms/A0/prepared.json"
        if not prepared.is_file():
            self.skipTest("M0's campaign is not mounted")
        recorded = json.loads(prepared.read_text())
        self.assertTrue(recorded["core"]["sha256"].startswith(M0_CORE_PREFIX))
        self.assertEqual(m0_contract.core_sha256(), recorded["core"]["sha256"])


if __name__ == "__main__":
    unittest.main()
