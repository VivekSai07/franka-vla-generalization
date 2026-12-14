"""The G2 driver `scripts/gen_g2_eval.sh`: its docker commands in dry-run mode and its polling, collecting, skipping and resuming against a fake
`docker`. Only bash and a stdlib `python3` run (the driver reads the training run's `result.json` with it), so these run on the host and in either
image. The agreement of the grid with the training contract is `test_grid.py`'s (admission image)."""
import json
import os
import shlex
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/gen_g2_eval.sh"
ROB = "sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e"
GRID = (75716, 113574, 132503, 151432, 170361, 189290)   # the training contract's checkpoint_updates(False)[1:]: `test_grid.py` proves it

FAKE_DOCKER = r"""#!/usr/bin/env bash
state="$FAKE_STATE"; mkdir -p "$state/running"
echo "$*" >> "$state/calls.log"
case "$1" in
  run)
    case " $* " in
      *checkpoint_updates*)
        [ -n "${FAKE_CONTRACT_FAILS:-}" ] && exit 3
        echo "${FAKE_CONTRACT_GRID:-75716 113574 132503 151432 170361 189290}"; exit 0 ;;
    esac
    name=""; detach=0; prev=""
    for a in "$@"; do [ "$prev" = "--name" ] && name="$a"; [ "$a" = "-d" ] && detach=1; prev="$a"; done
    if [ "$detach" = 1 ]; then : > "$state/running/$name"; echo "fakeid-$name"; exit 0; fi
    case " $* " in
      *" collect "*)
        n=$(cat "$state/collects" 2>/dev/null || echo 0); echo $((n + 1)) > "$state/collects"
        [ "$n" -lt "${FAKE_COLLECT_FAILS:-0}" ] && exit 3
        exit 0 ;;
    esac
    exit 0 ;;
  ps)
    prefix=""; for a in "$@"; do case "$a" in name=*) prefix="${a#name=}" ;; esac; done
    shown=0
    for f in "$state/running/$prefix"*; do [ -e "$f" ] || continue; basename "$f"; shown=1; done
    if [ -e "$state/seen_$prefix" ]; then rm -f "$state/running/$prefix"*; fi
    [ "$shown" = 1 ] && : > "$state/seen_$prefix"
    exit 0 ;;
  inspect) echo 0; exit 0 ;;
  rm) rm -f "$state/running/${@: -1}"; echo "${@: -1}"; exit 0 ;;
  wait) echo "docker wait must never be used" >&2; exit 99 ;;
esac
exit 0
"""


def commands(text):
    return [line for line in text.splitlines() if line.startswith("docker ")]


def mounts(command):
    """The `-v` specs of one printed docker command."""
    tokens = shlex.split(command)
    return [tokens[i + 1] for i, token in enumerate(tokens) if token == "-v"]


def training_record(updates=(1, *GRID), status="complete"):
    return dict(status=status, checkpoints=[dict(status="complete", update=u) for u in updates])


class Driver(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        base = Path(self.tmp.name)
        self.out, self.main, self.wt = base / "campaign", base / "main", base / "wt"
        self.wt.mkdir()
        self.run_dir = self.main / "outputs/train/xvla_g2_recovery_v1"
        self.ck = self.run_dir / "checkpoints"
        self.record(training_record())
        (self.out / "arms/A4").mkdir(parents=True)
        self.bin = base / "bin"
        self.bin.mkdir()
        (self.bin / "docker").write_text(FAKE_DOCKER)
        (self.bin / "docker").chmod((self.bin / "docker").stat().st_mode | stat.S_IEXEC)
        self.state = base / "state"

    def record(self, report, with_checkpoints=True):
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "result.json").write_text(json.dumps(report))
        if with_checkpoints:
            for marker in report["checkpoints"]:
                directory = self.ck / f"step_{marker['update']:06d}"
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "checkpoint_result.json").write_text("{}")

    def run_step(self, *args, check=True, dry=True, fake=False, wt=None, **env):
        e = {**os.environ, "WT": str(wt or self.wt), "OUT": str(self.out), "MAIN": str(self.main),
             "BUNDLE": str(self.main / "bundle"), "TEXTURES": str(self.main / ".cache/gen_textures"), "POLL_SECONDS": "0",
             "DOCKER": f"bash {self.bin / 'docker'}", "FAKE_STATE": str(self.state), **env}
        if dry:
            e["GEN_NO_RUN"] = "1"
        if fake:
            e["GEN_NO_RUN"] = "0"
        result = subprocess.run(["bash", str(SCRIPT), *args], env=e, capture_output=True, text=True, timeout=120)
        if check:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def prepared(self):
        (self.out / "arms/A4/prepared.json").write_text("{}")

    def control(self, present=True):
        folder = self.out / "arms/A1/benchmark/step_126900"
        folder.mkdir(parents=True, exist_ok=True)
        if present:
            (folder / "result.json").write_text('{\n  "status": "complete"\n}\n')

    def decided(self, winner=151432):
        (self.out / "arms/A4/selection.json").write_text(json.dumps(dict(winner=winner)))

    def calls(self):
        return (self.state / "calls.log").read_text().splitlines() if (self.state / "calls.log").exists() else []


class Grid(Driver):
    def test_the_grid_is_checked_against_the_training_contract_in_an_admission_container(self):
        self.run_step("grid")
        (call,) = [c for c in self.calls() if "checkpoint_updates" in c]
        self.assertIn("run --rm --runtime runc --network none --read-only", call)
        self.assertIn(f"-v {self.wt}:/vla:ro", call)
        self.assertIn("sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc", call)
        self.assertIn("experiments.xvla_g2_recovery import contract", call)
        self.assertNotIn("nvidia", call)
        self.assertNotIn("/out", call)

    def test_a_record_that_differs_from_the_contract_is_refused_by_grid_and_prepare(self):
        for env in (dict(FAKE_CONTRACT_GRID="75716 113574 132503 151432 170361 189300"), dict(FAKE_CONTRACT_GRID="75716 113574 132503 151432 170361"),
                    dict(FAKE_CONTRACT_GRID="113574 75716 132503 151432 170361 189290")):
            for step in ("grid", "prepare"):
                with self.subTest(step=step, contract=env["FAKE_CONTRACT_GRID"]):
                    result = self.run_step(step, check=False, **env)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("differs from the training contract's", result.stderr)
                    self.assertEqual(result.stdout.strip(), "")

    def test_a_contract_that_cannot_be_read_refuses(self):
        result = self.run_step("prepare", check=False, FAKE_CONTRACT_FAILS="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot derive the checkpoint grid from the training contract", result.stderr)
        self.assertEqual(commands(result.stdout), [])

    def test_the_grid_is_the_checkpoints_the_trainer_recorded_after_update_one(self):
        self.assertEqual(self.run_step("grid").stdout.split(), [str(c) for c in GRID])
        self.assertEqual(self.run_step("final").stdout.strip(), str(GRID[-1]))

    def test_it_follows_the_record_and_never_a_number_typed_in_the_script(self):
        self.record(training_record(updates=(1, 10, 20, 30, 40, 50, 60)))
        env = dict(FAKE_CONTRACT_GRID="10 20 30 40 50 60")
        self.assertEqual(self.run_step("grid", **env).stdout.split(), ["10", "20", "30", "40", "50", "60"])
        out = self.run_step("prepare", **env).stdout
        for c in (10, 60):
            self.assertIn(f"{c}=/ckpt/step_{c:06d}", out)
        self.assertNotIn(str(GRID[-1]), out)
        text = SCRIPT.read_text()
        for c in GRID:
            self.assertNotIn(str(c), text)

    def test_a_run_that_is_not_complete_or_has_an_unexpected_list_is_refused(self):
        for report in (training_record(status="paused"), training_record(status="training"), training_record(updates=(1, *GRID[:-1])),
                       training_record(updates=GRID), training_record(updates=(1, 5, 3, 7, 9, 11, 13))):
            with self.subTest(status=report["status"], updates=[m["update"] for m in report["checkpoints"]]):
                self.record(report, with_checkpoints=False)
                result = self.run_step("grid", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, "")
        (self.run_dir / "result.json").unlink()
        result = self.run_step("prepare", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no training record", result.stderr)
        self.assertEqual(commands(result.stdout), [])


class Dry(Driver):
    def test_prepare_binds_the_six_candidates_the_adapter_and_both_datasets(self):
        out = self.run_step("prepare").stdout
        self.assertEqual(len(commands(out)), 1)
        self.assertIn("--arm A4 ", out)
        self.assertIn("--adapter experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter ", out)
        for c in GRID:
            self.assertIn(f"{c}=/ckpt/step_{c:06d}", out)
        self.assertNotIn("step_000001", out)
        self.assertIn("--runtime nvidia", out)
        self.assertIn(ROB, out)
        specs = mounts(commands(out)[0])
        for spec in (f"{self.wt}:/vla:ro", f"{self.main}/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro",
                     f"{self.main}/outputs/gen_g2_data:/vla/outputs/gen_g2_data:ro", f"{self.ck}:/ckpt:ro", f"{self.out}:/out:rw"):
            self.assertIn(spec, specs)
        self.assertNotIn("phase", out)

    def test_prepare_refuses_without_a_candidate(self):
        (self.ck / f"step_{GRID[1]:06d}/checkpoint_result.json").unlink()
        result = self.run_step("prepare", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing checkpoint", result.stderr)
        self.assertEqual(commands(result.stdout), [])

    def other_arms(self, *names):
        for name in names:
            (self.out / "arms" / name).mkdir(parents=True, exist_ok=True)

    def nested(self, *names):
        return [f"{self.out}/arms/{n}:/out/arms/{n}:ro" for n in names]

    def test_the_campaign_is_mounted_once_at_out_and_no_command_names_m0_or_g0(self):
        """FAILURES #74: a wrapper once mounted G0's campaign as M0's. Every command of every step mounts OUT at /out:rw, with the other arms'
        directories read-only on top of it, and nothing else of it."""
        self.prepared()
        self.decided()
        self.control()
        self.other_arms("A0", "A2")
        outputs = [self.run_step("prepare").stdout, self.run_step("stage", "benchmark", str(GRID[4]), "6", "7").stdout,
                   self.run_step("selection").stdout, self.run_step("compare", str(GRID[4])).stdout]
        seen = 0
        for out in outputs:
            for command in commands(out):
                seen += 1
                specs = mounts(command)
                expected = [f"{self.out}:/out:rw", *self.nested("A0", "A1", "A2")]
                self.assertEqual([s for s in specs if str(self.out) in s], expected, command)
                self.assertEqual([s for s in specs if s.split(":")[1].startswith("/out")], expected)
                self.assertEqual([s for s in specs if s.split(":")[1] == "/out"], [f"{self.out}:/out:rw"])
                for spec in specs:
                    self.assertNotIn("m0_", spec)
                    self.assertNotIn(":/g0", spec)
                    if spec.split(":")[1].startswith("/out/arms/"):
                        self.assertTrue(spec.endswith(":ro"), spec)
                self.assertNotIn("/out/arms/A4", command)
                self.assertNotIn("M0C", command)
        self.assertEqual(seen, 1 + 6 + 6 + 2)
        for forbidden in ("M0C", "m0_20261030", "m0prepare", "m0compare", "m0comparison", ":/g0"):
            self.assertNotIn(forbidden, SCRIPT.read_text())

    def test_only_the_arm_directories_that_exist_are_nested_and_a4s_is_never_read_only(self):
        self.prepared()
        self.other_arms("A1")
        (spec,) = [mounts(c) for c in commands(self.run_step("prepare").stdout)]
        self.assertEqual([s for s in spec if s.split(":")[1].startswith("/out")], [f"{self.out}:/out:rw", *self.nested("A1")])
        (self.out / "arms/A1").rmdir()
        (spec,) = [mounts(c) for c in commands(self.run_step("prepare").stdout)]
        self.assertEqual([s for s in spec if s.split(":")[1].startswith("/out")], [f"{self.out}:/out:rw"])

    def test_a_stage_is_one_pool_of_six_workers_on_seven_cores_each(self):
        self.prepared()
        cmds = commands(self.run_step("stage", "benchmark", "151432", "6", "7").stdout)
        self.assertEqual(len(cmds), 6)
        for k, cmd in enumerate(cmds):
            lo = k * 7
            self.assertIn(f"--name g2-A4-benchmark-151432-{k} ", cmd)
            self.assertIn(f"--cpuset-cpus {lo}-{lo + 6} ", cmd)
            self.assertIn("-e OMP_NUM_THREADS=7 ", cmd)
            self.assertIn(f"--checkpoint 151432 --shard {k} --shards 6", cmd)
            self.assertIn("--arm A4 --tier benchmark", cmd)
            self.assertIn(" -d ", cmd)

    def test_selection_runs_each_candidate_alone_on_eight_cores_all_at_once(self):
        self.prepared()
        cmds = commands(self.run_step("selection").stdout)
        self.assertEqual(len(cmds), 6)
        seen = {}
        for cmd in cmds:
            checkpoint = int(cmd.split("--checkpoint ")[1].split()[0])
            seen[checkpoint] = cmd.split("--cpuset-cpus ")[1].split()[0]
            self.assertIn("--tier selection", cmd)
            self.assertIn("--arm A4", cmd)
            self.assertIn("--shard 0 --shards 1", cmd)
            self.assertIn("-e OMP_NUM_THREADS=8 ", cmd)
        self.assertEqual(seen, {c: f"{8 * i}-{8 * i + 7}" for i, c in enumerate(GRID)})

    def test_steps_refuse_without_prepare(self):
        self.control()
        for step in (("stage", "smoke", "189290", "6", "7"), ("selection",), ("select",), ("compare", "151432")):
            result = self.run_step(*step, check=False)
            self.assertNotEqual(result.returncode, 0, step)
            self.assertIn("run prepare first", result.stderr)

    def test_winner_and_compare_read_a4_against_a1_and_need_a1s_benchmark_stage(self):
        self.prepared()
        self.decided(151432)
        self.assertEqual(self.run_step("winner").stdout.strip(), "151432")
        refused = self.run_step("compare", "151432", check=False)
        self.assertNotEqual(refused.returncode, 0)
        self.assertIn("the control's benchmark stage is missing", refused.stderr)
        self.control()
        cmds = commands(self.run_step("compare", "151432").stdout)
        self.assertEqual(len(cmds), 2)
        self.assertIn("experiments.gen_eval.evaluate --root /out compare --arm A4 --checkpoint 151432", cmds[0])
        self.assertIn("experiments.gen_g2_compare.compare g0 --root /out --checkpoint 151432", cmds[1])
        self.assertNotIn("nvidia", cmds[0] + cmds[1])

    def test_compare_skips_what_exists(self):
        self.prepared()
        self.control()
        (self.out / "arms/A4/compare_step_151432.json").write_text("{}")
        self.assertEqual(len(commands(self.run_step("compare", "151432").stdout)), 1)
        (self.out / "arms/A4/compare_A1_step_151432.json").write_text("{}")
        self.assertEqual(commands(self.run_step("compare", "151432").stdout), [])

    def test_there_is_no_m0_step(self):
        self.prepared()
        for step in ("m0prepare", "m0comparison", "m0compare"):
            result = self.run_step(step, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("unknown command", result.stderr)

    def test_the_control_is_a1_at_its_final_checkpoint(self):
        text = SCRIPT.read_text()
        self.assertIn("ARM=A4\n", text)
        self.assertIn("CONTROL=A1\n", text)
        self.assertIn("CONTROL_CHECKPOINT=126900 ", text)


class Fake(Driver):
    def test_a_stage_polls_with_ps_collects_and_never_waits(self):
        self.prepared()
        r = self.run_step("stage", "benchmark", "151432", "6", "7", dry=False, fake=True)
        self.assertIn("STAGE COMPLETE A4 benchmark 151432", r.stdout)
        calls = self.calls()
        self.assertEqual(sum(1 for c in calls if c.startswith("run ") and " -d " in c), 6)
        self.assertTrue(any(c.startswith("ps ") for c in calls))
        self.assertEqual(sum(1 for c in calls if " collect " in c), 1)
        self.assertFalse(any(c.startswith("wait") for c in calls))

    def test_an_incomplete_stage_is_resumed_once_then_loud(self):
        self.prepared()
        r = self.run_step("stage", "benchmark", "151432", "6", "7", dry=False, fake=True, FAKE_COLLECT_FAILS="1")
        self.assertIn("resuming the missing trials once", r.stdout)
        self.assertIn("STAGE COMPLETE", r.stdout)
        self.assertEqual(sum(1 for c in self.calls() if c.startswith("run ") and " -d " in c), 12)
        self.state = self.state.parent / "state2"
        r = self.run_step("stage", "benchmark", "151432", "6", "7", dry=False, fake=True, FAKE_COLLECT_FAILS="2", check=False)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("STAGE STILL INCOMPLETE", r.stderr)
        self.assertEqual(sum(1 for c in self.calls() if c.startswith("run ") and " -d " in c), 12)

    def test_a_complete_stage_is_skipped(self):
        self.prepared()
        folder = self.out / "arms/A4/benchmark/step_151432"
        folder.mkdir(parents=True)
        (folder / "result.json").write_text('{\n  "status": "complete"\n}\n')
        r = self.run_step("stage", "benchmark", "151432", "6", "7", dry=False, fake=True)
        self.assertIn("STAGE ALREADY COMPLETE", r.stdout)
        self.assertEqual(self.calls(), [])
        (folder / "result.json").write_text('{\n  "status": "incomplete"\n}\n')
        self.run_step("stage", "benchmark", "151432", "6", "7", dry=False, fake=True)
        self.assertNotEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
