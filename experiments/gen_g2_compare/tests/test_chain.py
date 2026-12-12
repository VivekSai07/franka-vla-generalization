"""The G2 chain `scripts/gen_g2_chain.sh` against a fake driver, `docker` and `nvidia-smi`: order, skipping, resuming, stopping, the GPU and disk
guards, and the winner deciding the second benchmark. Only bash runs; a container's `/tmp` is noexec, so these skip there and run on the host."""
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CHAIN = ROOT / "scripts/gen_g2_chain.sh"
GRID = (75716, 113574, 132503, 151432, 170361, 189290)   # `test_grid.py` proves it equals the training contract's

FAKE_DRIVER = r"""#!/usr/bin/env bash
echo "$*" >> "$LOGF"
[ "${FAIL_AT:-}" = "$1" ] && exit 5
ck() { printf '%06d' "$1"; }
done_stage() { mkdir -p "$1"; printf '{\n  "status": "complete"\n}\n' > "$1/result.json"; }
GRID="${GRID:-75716 113574 132503 151432 170361 189290}"
case "$1" in
  grid) [ -n "${NO_GRID:-}" ] && exit 1; echo "$GRID" ;;
  final) echo "${GRID##* }" ;;
  prepare) mkdir -p "$OUT/arms/A4"; echo '{}' > "$OUT/arms/A4/prepared.json" ;;
  stage) done_stage "$OUT/arms/A4/$2/step_$(ck "$3")" ;;
  selection) for c in $GRID; do done_stage "$OUT/arms/A4/selection/step_$(ck $c)"; done ;;
  select) echo "{\"winner\": ${WINNER:-151432}}" > "$OUT/arms/A4/selection.json" ;;
  winner) python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['winner'])" "$OUT/arms/A4/selection.json" ;;
  compare) echo '{}' > "$OUT/arms/A4/compare_A1_step_$(ck "$2").json" ;;
esac
exit 0
"""


class Chain(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        probe = base / "probe"
        probe.write_text("#!/usr/bin/env bash\n")
        probe.chmod(0o755)
        if not os.access(probe, os.X_OK) or subprocess.run([str(probe)], capture_output=True).returncode != 0:
            self.skipTest("this temporary directory is mounted noexec (a container /tmp): run these on the host")
        self.out, self.wt, self.bin = base / "out", base / "wt", base / "bin"
        (self.out / "arms/A1/benchmark/step_126900").mkdir(parents=True)
        self.control = self.out / "arms/A1/benchmark/step_126900/result.json"
        self.control.write_text('{\n  "status": "complete"\n}\n')
        (self.wt / "scripts").mkdir(parents=True)
        self.bin.mkdir()
        self.log = base / "driver.log"
        driver = self.wt / "scripts/gen_g2_eval.sh"
        driver.write_text(FAKE_DRIVER)
        driver.chmod(driver.stat().st_mode | stat.S_IEXEC)
        for name, body in (("docker", "#!/usr/bin/env bash\nexit 0\n"),
                           ("nvidia-smi", '#!/usr/bin/env bash\n[ -n "${FAKE_GPU_BUSY:-}" ] && echo 4242\nexit 0\n')):
            (self.bin / name).write_text(body)
            (self.bin / name).chmod(0o755)

    def run_chain(self, **env):
        e = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}", "WT": str(self.wt), "OUT": str(self.out), "MAIN": str(self.out),
             "LOGF": str(self.log), "CHAIN_POLL_SECONDS": "0", **env}
        return subprocess.run(["bash", str(CHAIN)], env=e, capture_output=True, text=True, timeout=120)

    def calls(self):
        return [c for c in self.log.read_text().splitlines() if c not in ("grid", "final", "winner")] if self.log.exists() else []

    def test_the_whole_sequence_in_order_with_the_winner_deciding_the_second_benchmark(self):
        r = self.run_chain()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), ["prepare", "stage smoke 189290 6 7", "selection", "select", "stage benchmark 151432 6 7", "compare 151432",
                                        "stage benchmark 189290 6 7", "compare 189290"])
        self.assertTrue((self.out / "chain_g2.done").is_file())
        self.assertFalse(any(c.startswith("m0") for c in self.calls()))

    def test_a_winner_that_is_the_final_checkpoint_runs_one_benchmark(self):
        r = self.run_chain(WINNER="189290")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(sum(1 for c in self.calls() if c.startswith("stage benchmark")), 1)
        self.assertEqual(sum(1 for c in self.calls() if c.startswith("compare")), 1)

    def test_the_grid_and_the_final_checkpoint_come_from_the_driver(self):
        r = self.run_chain(GRID="10 20 30 40 50 60", WINNER="30")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls(), ["prepare", "stage smoke 60 6 7", "selection", "select", "stage benchmark 30 6 7", "compare 30",
                                        "stage benchmark 60 6 7", "compare 60"])

    def test_rerunning_a_finished_chain_does_nothing(self):
        self.run_chain()
        before = len(self.calls())
        r = self.run_chain()
        self.assertEqual(r.returncode, 0)
        self.assertEqual(self.calls()[before:], [])

    def test_it_stops_at_the_first_failing_step_and_resumes_from_there(self):
        r = self.run_chain(FAIL_AT="selection")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.calls(), ["prepare", "stage smoke 189290 6 7", "selection"])
        self.assertIn("selection tier, six candidates failed", (self.out / "chain_g2.log").read_text())
        self.assertFalse((self.out / "chain_g2.done").exists())
        self.log.unlink()
        r = self.run_chain()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertEqual(self.calls()[0], "selection")                      # prepare and smoke were not repeated

    def test_an_incomplete_stage_result_is_not_skipped(self):
        self.run_chain()
        (self.out / "arms/A4/benchmark/step_151432/result.json").write_text('{\n  "status": "incomplete"\n}\n')
        self.log.unlink()
        self.run_chain()
        self.assertIn("stage benchmark 151432 6 7", self.calls())

    def test_a_missing_selection_stage_stops_before_select(self):
        driver = self.wt / "scripts/gen_g2_eval.sh"
        driver.write_text(FAKE_DRIVER.replace('selection) for c in $GRID; do', 'selection) for c in 75716 113574 132503 151432 170361; do'))
        r = self.run_chain()
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("select", self.calls())
        self.assertIn("selection stage 189290 is not complete", (self.out / "chain_g2.log").read_text())

    def test_it_waits_for_a_busy_gpu_then_stops_resumably(self):
        r = self.run_chain(FAKE_GPU_BUSY="1", MAX_GPU_WAIT="0")
        self.assertEqual(r.returncode, 3)
        self.assertEqual(self.calls(), [])
        self.assertIn("GPU held by another job", (self.out / "chain_g2.log").read_text())

    def test_it_stops_when_the_disk_is_nearly_full(self):
        r = self.run_chain(MIN_FREE_GB="100000000")
        self.assertEqual(r.returncode, 4)
        self.assertEqual(self.calls(), [])
        self.assertIn("ask the user", (self.out / "chain_g2.log").read_text())

    def test_a_cancel_file_stops_before_the_next_step(self):
        (self.out / "chain_g2.cancel").write_text("")
        r = self.run_chain()
        self.assertEqual(r.returncode, 0)
        self.assertEqual(self.calls(), [])

    def test_it_refuses_without_a1s_benchmark_stage(self):
        self.control.write_text('{\n  "status": "incomplete"\n}\n')
        r = self.run_chain()
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual(self.calls(), [])
        self.assertIn("nothing to compare with", (self.out / "chain_g2.log").read_text())

    def test_it_refuses_while_the_training_run_is_not_complete(self):
        r = self.run_chain(NO_GRID="1")
        self.assertNotEqual(r.returncode, 0)
        self.assertEqual([c for c in self.calls() if c != "grid"], [])
        self.assertIn("no checkpoint grid", (self.out / "chain_g2.log").read_text())


if __name__ == "__main__":
    unittest.main()
