import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from experiments.gen_g2_data import contract, plan as p

P2_PROVENANCE = Path(contract.ROOT) / "outputs/props_p2_data/props_p2_20261013/provenance.json"
G1_PROVENANCE = Path(contract.ROOT) / "outputs/gen_g1_data/g1_20261110/provenance.json"


class ContractTests(unittest.TestCase):
    def test_provenance_binds_the_package_g1s_sampler_the_scene_the_engine_g0s_evaluator_and_the_signals(self):
        prov = contract.provenance()
        for required in ("experiments/gen_g2_data/plan.py", "experiments/gen_g2_data/README.md", "experiments/gen_g2_data/disturb.py",
                         "experiments/gen_eval/disturbance.py", "experiments/gen_eval/plan.py",
                         "experiments/gen_g2_data/tests/test_plan.py", "experiments/gen_g2_data/contract.py",
                         "experiments/gen_g1_data/plan.py", "experiments/gen_g1_data/README.md",
                         "experiments/props_scene/expert.py", "experiments/robosuite_scene/xml_contract.py",
                         "experiments/gen_scene/compose.py", "experiments/gen_scene/expert.py", "experiments/gen_scene/levels.py",
                         "experiments/gen_scene/pools.py", "experiments/gen_scene/conditions.py",
                         "experiments/gen_scene/assets_manifest.json", "experiments/vla_inputs_signals/signals.py",
                         "experiments/props_p2_data/plan.py", "experiments/props_p2_data/README.md",
                         "data_collection/collect_libero_dataset.py", "src/robots/franka_panda/config.py"):
            self.assertIn(required, prov)
        self.assertEqual(prov, contract.provenance())

    def test_provenance_does_not_bind_the_live_design_documents(self):
        for doc in (p.SPEC, p.PLAN_DOC):
            self.assertNotIn(doc, contract.provenance())
        self.assertFalse(any(path.startswith("docs/") for path in contract.provenance()))

    def test_provenance_covers_everything_g1s_and_p2s_seals_covered_but_their_docs(self):
        # needs the sealed P2 and G1 data mounted; fails, never skips, without
        for sealed_file in (P2_PROVENANCE, G1_PROVENANCE):
            sealed = set(json.loads(sealed_file.read_text()))
            missing = sealed - set(contract.provenance()) - {path for path in sealed if path.startswith("docs/")}
            self.assertEqual(missing, set(), sealed_file)

    def test_a_changed_byte_changes_the_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rel in contract.provenance():
                target = Path(tmp) / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(contract.ROOT / rel, target)
            before = contract.provenance(tmp)
            self.assertEqual(before, contract.provenance())
            for rel in ("experiments/gen_g2_data/README.md", "experiments/gen_g1_data/plan.py", "experiments/gen_scene/levels.py",
                        "experiments/vla_inputs_signals/signals.py", "experiments/gen_eval/disturbance.py"):
                path = Path(tmp) / rel
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                self.assertNotEqual(contract.provenance(tmp)[rel], before[rel], rel)
                path.write_bytes(original)
            self.assertEqual(contract.provenance(tmp), before)

    def test_a_symlinked_source_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "x.py"
            target.write_text("x = 1\n")
            link = Path(tmp) / "link.py"
            link.symlink_to(target)
            with self.assertRaises(ValueError):
                contract._file_hash(link)

    def test_output_and_disk_floor_are_g2s(self):
        self.assertEqual(contract.OUTPUT, "outputs/gen_g2_data")
        self.assertEqual(contract.MIN_FREE_BYTES, 60 * 1024**3)
        self.assertTrue(contract.IMAGE.startswith("sha256:54d861aa"))
        self.assertTrue(contract.ADMISSION_IMAGE.startswith("sha256:08de1e09"))

    def test_check_plan_accepts_the_plan_of_record_only(self):
        contract.check_plan(p.build())
        changed = p.build()
        changed["episodes"][0]["seed"] += 1
        with self.assertRaises(ValueError):
            contract.check_plan(changed)

    def test_plan_and_contract_import_no_simulator(self):
        # a fresh interpreter: sys.modules here is polluted by whichever other tests ran first
        code = ("import sys; from experiments.gen_g2_data import contract, plan; "
                "print(sorted(n for n in ('mujoco', 'robosuite', 'torch', 'lerobot') if n in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], cwd=contract.ROOT, capture_output=True, text=True, check=True,
                             env={**os.environ, "PYTHONPATH": str(contract.ROOT)})
        self.assertEqual(out.stdout.strip().splitlines()[-1], "[]")


if __name__ == "__main__":
    unittest.main()
