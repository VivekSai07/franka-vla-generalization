"""scripts/live_gui.sh, run on the host with bash and a fake `nvidia-smi` (no Docker, no GPU)."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts" / "live_gui.sh"


class LauncherTest(unittest.TestCase):
    def run_script(self, gpu_apps, *args, **env):
        here = Path(__file__).parent  # writable on the host; inside the image the worktree is read-only and /tmp is a tmpfs
        with tempfile.TemporaryDirectory(dir=here if os.access(here, os.W_OK) else None) as fake:
            smi = Path(fake) / "nvidia-smi"
            smi.write_text("#!/bin/sh\nprintf '%s' \"$FAKE_GPU_APPS\"\n")
            smi.chmod(0o755)
            if not os.access(smi, os.X_OK):  # the image's /tmp is noexec and its /vla read-only: these tests run on the host
                self.skipTest("cannot execute a fake nvidia-smi here; run with host python3")
            full = {k: v for k, v in os.environ.items() if k not in ("LIVE_GUI_FORCE", "LIVE_GUI_NO_RUN", "PORT", "CPUSET")}
            full.update(PATH=f"{fake}:{os.environ['PATH']}", FAKE_GPU_APPS=gpu_apps, WT=str(ROOT), DOCKER="false", **env)
            return subprocess.run(["bash", str(SCRIPT), *args], env=full, capture_output=True, text=True, timeout=60)

    def test_refuses_when_a_gpu_process_runs(self):
        result = self.run_script("12345, python\n", "start", LIVE_GUI_NO_RUN="1")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("12345, python", result.stderr)
        self.assertNotIn("docker run", result.stdout)

    def test_dry_run_has_the_flags(self):
        result = self.run_script("", "start", LIVE_GUI_NO_RUN="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        command = result.stdout
        for flag in ("-p 127.0.0.1:8765:8765", "--read-only", ":/ckpt:ro", "outputs/live_gui:/out:rw",
                     "outputs/gen_g0:/vla/outputs/gen_g0:ro", "CUBLAS_WORKSPACE_CONFIG=:4096:8", "HF_HUB_OFFLINE=1",
                     "TRANSFORMERS_OFFLINE=1", "OMP_NUM_THREADS=7", "MKL_NUM_THREADS=7", "LP_NUM_THREADS=7",
                     "MUJOCO_GL=osmesa", "PYTHONPATH=/vla", "BUNDLE=/bundle", "--runtime nvidia", "--gpus all",
                     "--cpuset-cpus 0-6", "--name live-gui", "experiments.live_gui.app", "--out /out"):
            self.assertIn(flag, command)
        self.assertNotIn("--network none", command)

    def test_parity_dry_run_runs_in_the_foreground_without_a_port(self):
        result = self.run_script("", "parity", "1,20,6", "--extra", "x", LIVE_GUI_NO_RUN="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        command = result.stdout
        for flag in ("run --rm", "--read-only", ":/ckpt:ro", "outputs/live_gui:/out:rw", "outputs/gen_g0:/vla/outputs/gen_g0:ro",
                     "CUBLAS_WORKSPACE_CONFIG=:4096:8", "OMP_NUM_THREADS=7", "MKL_NUM_THREADS=7", "LP_NUM_THREADS=7",
                     "--runtime nvidia", "--gpus all", "--cpuset-cpus 0-6",
                     "-m experiments.live_gui.parity --ordinals 1,20,6 --out /out/parity --extra x"):
            self.assertIn(flag, command)
        for absent in ("-p ", " -d ", "--name"):
            self.assertNotIn(absent, command)

    def test_parity_refuses_when_a_gpu_process_runs(self):
        result = self.run_script("12345, python\n", "parity", "1,20,6", LIVE_GUI_NO_RUN="1")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertNotIn("docker run", result.stdout)

    def test_force_overrides_the_gpu_refusal(self):
        result = self.run_script("12345, python\n", "start", LIVE_GUI_NO_RUN="1", LIVE_GUI_FORCE="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("experiments.live_gui.app", result.stdout)


if __name__ == "__main__":
    unittest.main()
