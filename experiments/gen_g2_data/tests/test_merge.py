"""The G2 merge on real LeRobot shards of different episode lengths, written through the real `Committer`: aggregate, verify (every data
column including the three per-frame flags, indices, video bytes), the hard links, the refusals before anything is written, and the
seal step. Runs in either image (LeRobot and pyarrow are in both). The full 1,200-slot validation needs the real plan and is not run
here; `finish` takes the validator as a parameter and is tested with a stand-in."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from experiments.gen_g2_data import merge as m
from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data import record as r
from experiments.gen_g2_data import validate as v

import test_record as tr

FULL = p.build()
PLAN = {"episodes": FULL["episodes"][:7]}
SHARDS = 3
LENGTHS = [4, 8, 12, 4, 16, 8, 20]   # frames per slot; a multiple of 4 because the test signals are in four segments
PROVENANCE = {"experiments/gen_g2_data/merge.py": "0" * 64}
SUBSTITUTED = {4: 1}                  # slot 4 was admitted on its first substitute scene
REJECTED = {1: ("no_loss", 0)}        # slot 1: one rejected attempt (attempt 0) before the admitted one
FRAME_COUNT = sum(LENGTHS)


def slots_of(k, shards, total=None):
    return p.shard_slots(k, shards, total=len(PLAN["episodes"]))


def _frames(episode, n, rng):
    return [{"observation.state": rng.rand(9).astype(np.float32), "action": rng.rand(8).astype(np.float32),
             "task": episode["instruction"],
             **{key: rng.randint(0, 255, (512, 512, 3), dtype=np.uint8) for key in v.CAMERA_KEYS},
             "forced_open": np.array([3 <= t < 5]), "noise_burst": np.array([t % 4 == 3]), "recovery_index": np.array([t // 3], np.int64)}
            for t in range(n)]


def build_shard(base, k, rng, slots=None):
    """One finished shard as `record.collect_shard` leaves it, for `slots` (default the shard's block); slot s holds LENGTHS[s] frames."""
    root = Path(base) / f"shard_{k:02d}"
    root.mkdir(parents=True)
    slots = slots_of(k, SHARDS) if slots is None else slots
    dataset = r.create_dataset(root, f"gen_g2_shard_{k:02d}")
    committer = r.Committer(root, dataset)
    journal = []
    for slot in slots:
        base_episode = PLAN["episodes"][slot]
        episode = p.resample_start(base_episode, SUBSTITUTED.get(slot, 0))
        n = LENGTHS[slot]
        if slot in REJECTED:
            reason, attempt = REJECTED[slot]
            journal.append({"slot": slot, "attempt": attempt, "r": 0, "k": 0, "kind": episode["kind"], "object": episode["object"],
                            "admitted": False, "reason": reason, "frames": 0})
        result = tr._result(episode, n)
        committer(episode, p.attempt_draw(episode, 0), _frames(episode, n, rng), result)
        journal.append({"slot": slot, "attempt": len(journal), "r": SUBSTITUTED.get(slot, 0), "k": 0, "kind": episode["kind"],
                        "object": episode["object"], "admitted": True, "reason": "admitted", "frames": n})
    committer.dataset.finalize()
    with (root / "journal.jsonl").open("w") as stream:
        for line in journal:
            stream.write(json.dumps(line) + "\n")
    r._write_json(root / "plan.json", PLAN)
    r._write_json(root / "provenance.json", PROVENANCE)
    r._write_json(root / "slots.json", slots)
    r._write_json(root / "substitutions.json", r.substitutions_of(journal))
    r._write_json(root / "done.json", {"admitted": len(slots), "rejected": sum(not j["admitted"] for j in journal),
                                      "slots": [slots[0], slots[-1]]})
    return root


def read_json(path):
    return json.loads(Path(path).read_text())


def edit_parquet(path, change):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    frame = table.to_pandas()
    change(frame)
    pq.write_table(pa.Table.from_pandas(frame, schema=table.schema, preserve_index=False), path)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.tmp.name)
        rng = np.random.RandomState(0)
        cls.shards_dir = cls.base / "shards"
        for k in range(SHARDS):
            build_shard(cls.shards_dir, k, rng)
        cls.out = cls.base / "merged"
        cls.roots, cls.journal, cls.report = m.merge_shards(cls.shards_dir, cls.out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of,
                                                           min_free=0)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def copy_of(self, name):
        """A private copy of (shards, merged) to damage."""
        base = Path(tempfile.mkdtemp(prefix=f"{name}_", dir=self.base))
        shutil.copytree(self.shards_dir, base / "shards")
        shutil.copytree(self.out, base / "merged", symlinks=True)
        return base / "shards", base / "merged"

    def roots_of(self, shards_dir):
        return [shards_dir / f"shard_{k:02d}" / "dataset" for k in range(SHARDS)]


class MergeTests(Fixture):
    def test_the_merge_equals_the_shards_and_keeps_variable_lengths(self):
        self.assertEqual(self.report["episodes"], 7)
        self.assertEqual((self.report["frames"], self.report["videos_verified"]), (FRAME_COUNT, 14))
        self.assertEqual([e["length"] for e in m._episodes(self.out / "dataset")], LENGTHS)
        m.verify(self.roots_of(self.shards_dir), self.out / "dataset")

    def test_every_per_frame_column_is_in_the_merge_with_its_dtype(self):
        info = read_json(self.out / "dataset/meta/info.json")
        for key, dtype in (("forced_open", "bool"), ("noise_burst", "bool"), ("recovery_index", "int64")):
            self.assertEqual(info["features"][key]["dtype"], dtype)
        frame = m._data(self.out / "dataset", m._episodes(self.out / "dataset")[2])
        self.assertEqual(frame["forced_open"].tolist(), [3 <= t < 5 for t in range(12)])
        self.assertEqual(frame["recovery_index"].tolist(), [t // 3 for t in range(12)])

    def test_the_recorded_files_are_hard_linked_under_their_plan_slot_names(self):
        names = [f"episode_{slot:04d}.npz" for slot in range(7)]
        for folder in ("episodes", "signals"):
            self.assertEqual(sorted(q.name for q in (self.out / folder).iterdir()), names)
            for k, root in enumerate(self.roots):
                for slot in slots_of(k, SHARDS):
                    self.assertTrue((self.out / folder / names[slot]).samefile(root / folder / names[slot]))

    def test_the_journal_is_every_shards_lines_in_slot_order_and_the_records_are_written(self):
        lines = r.read_journal(self.out / "journal.jsonl")
        self.assertEqual([j["slot"] for j in lines if j["admitted"]], list(range(7)))
        self.assertEqual(lines, self.journal)
        self.assertEqual(sum(not j["admitted"] for j in lines), 1)
        self.assertEqual(read_json(self.out / "substitutions.json"), {"4": 1})
        self.assertEqual(read_json(self.out / "plan.json"), PLAN)
        self.assertEqual(read_json(self.out / "provenance.json"), PROVENANCE)
        merge = read_json(self.out / "merge.json")
        self.assertEqual((merge["episodes"], merge["shard_roots"]), (7, ["shard_00", "shard_01", "shard_02"]))

    def test_a_merged_root_is_never_overwritten(self):
        before = sorted(str(q) for q in self.out.rglob("*"))
        with self.assertRaises(SystemExit):
            m.merge_shards(self.shards_dir, self.out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of, min_free=0)
        self.assertEqual(sorted(str(q) for q in self.out.rglob("*")), before)


class VerifyRefusesTests(Fixture):
    def test_the_wrong_shard_order_or_a_missing_shard_is_refused(self):
        roots = self.roots_of(self.shards_dir)
        for wrong in (list(reversed(roots)), roots[:2]):
            with self.assertRaises(ValueError):
                m.verify(wrong, self.out / "dataset")

    def test_one_flipped_byte_in_a_shard_video_or_a_merged_video_is_refused(self):
        for side in ("shard", "merged"):
            shards, merged = self.copy_of(f"video_{side}")
            top = shards / "shard_01/dataset" if side == "shard" else merged / "dataset"
            video = sorted((top / "videos/observation.images.image2").rglob("*.mp4"))[0]
            data = video.read_bytes()
            video.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaises(ValueError, msg=side):
                m.verify(self.roots_of(shards), merged / "dataset")

    def test_a_changed_flag_value_in_one_shard_parquet_is_refused(self):
        for column in ("forced_open", "noise_burst", "recovery_index"):
            shards, merged = self.copy_of(f"flag_{column}")
            path = sorted((shards / "shard_02/dataset/data").rglob("*.parquet"))[0]

            def change(frame, column=column):
                cell = frame[column][0]
                frame.at[0, column] = (not cell) if isinstance(cell, (bool, np.bool_)) else cell + 1

            edit_parquet(path, change)
            with self.assertRaises(ValueError, msg=column):
                m.verify(self.roots_of(shards), merged / "dataset")

    def test_a_changed_label_state_timestamp_or_frame_index_in_the_merge_is_refused(self):
        for column in ("action", "observation.state", "timestamp", "frame_index"):
            shards, merged = self.copy_of(f"col_{column}")

            def change(frame, column=column):
                cell = frame[column][3]
                frame.at[3, column] = cell + 1 if np.isscalar(cell) else cell + np.float32(1)

            for path in sorted((merged / "dataset/data").rglob("*.parquet")):
                edit_parquet(path, change)
            with self.assertRaises(ValueError, msg=column):
                m.verify(self.roots_of(shards), merged / "dataset")

    def test_a_flag_column_with_another_dtype_is_refused(self):
        import pyarrow.parquet as pq
        shards, merged = self.copy_of("dtype")
        for path in sorted((merged / "dataset/data").rglob("*.parquet")):
            table = pq.read_table(path)
            at = table.schema.get_field_index("recovery_index")
            pq.write_table(table.set_column(at, "recovery_index", table["recovery_index"].cast("int32")), path)
        with self.assertRaises(ValueError):
            m.verify(self.roots_of(shards), merged / "dataset")
        shards, merged = self.copy_of("features")
        info = read_json(merged / "dataset/meta/info.json")
        info["features"]["noise_burst"]["dtype"] = "int64"
        (merged / "dataset/meta/info.json").write_text(json.dumps(info))
        with self.assertRaises(ValueError):
            m.verify(self.roots_of(shards), merged / "dataset")

    def test_shifted_indices_a_wrong_task_or_a_changed_length_are_refused(self):
        def index(frame):
            frame["index"] = frame["index"] + 1

        def task(frame):
            frame["task_index"] = frame["task_index"].map(lambda t: t + 1)

        for name, change, folder in (("index", index, "data"), ("task", task, "data")):
            shards, merged = self.copy_of(name)
            for path in sorted((merged / "dataset" / folder).rglob("*.parquet")):
                edit_parquet(path, change)
            with self.assertRaises(ValueError, msg=name):
                m.verify(self.roots_of(shards), merged / "dataset")
        for column in ("length", "dataset_to_index"):
            shards, merged = self.copy_of(f"meta_{column}")
            for path in sorted((merged / "dataset/meta/episodes").rglob("*.parquet")):
                edit_parquet(path, lambda frame, column=column: frame.__setitem__(column, frame[column] + 1))
            with self.assertRaises(ValueError, msg=column):
                m.verify(self.roots_of(shards), merged / "dataset")


class RefusalsTests(Fixture):
    """Every refusal comes before anything is written to the output."""

    def refused(self, name, damage, message):
        shards, _ = self.copy_of(name)
        damage(shards)
        out = self.base / f"out_{name}"
        with self.assertRaises(SystemExit) as raised:
            m.merge_shards(shards, out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of, min_free=0)
        self.assertIn(message, str(raised.exception))
        self.assertFalse(out.exists(), name)

    def test_a_shard_without_done_json_is_refused(self):
        self.refused("nodone", lambda s: (s / "shard_01/done.json").unlink(), "done.json")

    def test_a_shard_whose_provenance_differs_from_the_current_source_is_refused(self):
        self.refused("prov", lambda s: r._write_json(s / "shard_00/provenance.json", {**PROVENANCE, "x.py": "1"}), "provenance")

    def test_a_plan_that_is_not_the_plan_of_record_is_refused(self):
        def damage(s):
            plan = read_json(s / "shard_02/plan.json")
            plan["episodes"][0]["layout_id"] = "other"
            r._write_json(s / "shard_02/plan.json", plan)
        self.refused("plan", damage, "plan")

    def test_a_shard_that_is_not_its_slot_block_is_refused(self):
        self.refused("slots", lambda s: r._write_json(s / "shard_01/slots.json", [2, 3, 4]), "slots")

    def test_admitted_slots_that_do_not_partition_the_plan_are_refused(self):
        def drop_last_admitted(s):
            path = s / "shard_02/journal.jsonl"
            path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
        self.refused("lost", drop_last_admitted, "admitted")

        def admit_twice(s):
            path = s / "shard_00/journal.jsonl"
            lines = path.read_text().splitlines(keepends=True)
            path.write_text("".join(lines + lines[-1:]))
        self.refused("twice", admit_twice, "admitted")

        def foreign_line(s):
            path = s / "shard_00/journal.jsonl"
            path.write_text(path.read_text() + json.dumps({"slot": 6, "admitted": False, "reason": "no_loss", "frames": 0}) + "\n")
        self.refused("foreign", foreign_line, "slot")

    def test_a_rejection_record_that_disagrees_with_the_journal_is_refused(self):
        def count(s):
            done = read_json(s / "shard_01/done.json")
            r._write_json(s / "shard_01/done.json", {**done, "rejected": done["rejected"] + 1})
        self.refused("rejected", count, "rejected")

        def subs(s):
            r._write_json(s / "shard_01/substitutions.json", {})
        self.refused("subs", subs, "substitutions")

    def rejections(self, shards, total):
        """Shard 0's journal and `done.json` agreeing on `total` rejected attempts (its fixture journal holds one)."""
        path = shards / "shard_00/journal.jsonl"
        extra = json.dumps({"slot": 0, "admitted": False, "reason": "no_loss", "frames": 0}) + "\n"
        path.write_text(extra * (total - 1) + path.read_text())
        done = read_json(shards / "shard_00/done.json")
        r._write_json(shards / "shard_00/done.json", {**done, "rejected": total})

    def test_more_rejections_than_the_budget_is_refused_and_exactly_the_budget_is_not(self):
        self.refused("budget", lambda s: self.rejections(s, r.REJECTION_BUDGET + 1), "budget")
        shards, _ = self.copy_of("at_budget")
        self.rejections(shards, r.REJECTION_BUDGET)
        roots, journal = m.check_shards(shards, SHARDS, PLAN, PROVENANCE, slots_of)
        self.assertEqual(sum(not j["admitted"] for j in journal), r.REJECTION_BUDGET)

    def test_a_dataset_that_does_not_hold_the_journals_lengths_is_refused(self):
        def damage(s):
            path = s / "shard_01/journal.jsonl"
            lines = [json.loads(line) for line in path.read_text().splitlines()]
            lines[0]["frames"] += 4
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
        self.refused("lengths", damage, "lengths")

    def test_shards_that_overlap_do_not_partition_the_plan_and_are_refused(self):
        blocks = [[0, 1, 2], [2, 3]]
        with tempfile.TemporaryDirectory() as tmp:
            rng = np.random.RandomState(1)
            for k, block in enumerate(blocks):
                build_shard(Path(tmp) / "shards", k, rng, slots=block)
            with self.assertRaises(SystemExit) as raised:
                m.merge_shards(Path(tmp) / "shards", Path(tmp) / "out", 2, PLAN, PROVENANCE, slots_of=lambda k, s, t: blocks[k], min_free=0)
        self.assertIn("partition", str(raised.exception))

    def test_too_little_disk_for_the_copy_is_refused_before_it_starts(self):
        out = self.base / "out_disk"
        with self.assertRaises(SystemExit) as raised:
            m.merge_shards(self.shards_dir, out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of, min_free=1 << 60)
        self.assertIn("free", str(raised.exception))
        self.assertFalse(out.exists())


class FinishTests(Fixture):
    def finished(self, validate):
        shards, merged = self.copy_of("finish")
        calls = []

        def stand_in(root, plan, journal):
            calls.append((root, [j["slot"] for j in journal if j["admitted"]]))
            return validate(root)

        sealed = m.finish(merged, PLAN, PROVENANCE, self.journal, validate=stand_in)
        return merged, sealed, calls

    def test_validation_report_and_seal_are_written_in_that_order_and_the_seal_binds_every_file(self):
        merged, sealed, calls = self.finished(lambda root: {"episodes": 7})
        self.assertEqual(calls, [(merged, list(range(7)))])
        self.assertEqual(read_json(merged / "validation.json"), {"episodes": 7})
        report = read_json(merged / "rejections.json")
        self.assertEqual((report["attempts"], report["rejected"], report["reasons"]), (8, 1, {"no_loss": 1}))
        self.assertEqual(set(report), {"attempts", "rejected", "reasons", "kind", "object", "height_stratum", "distractor_count",
                                       "start_region"})
        self.assertEqual(sealed, read_json(merged / "seal.json"))
        self.assertEqual(sealed["fingerprint"], v.fingerprint(merged))
        self.assertEqual(sealed["substitutions_sha256"], p.digest({"4": 1}))
        (merged / "journal.jsonl").write_text((merged / "journal.jsonl").read_text() + "\n")
        self.assertNotEqual(v.fingerprint(merged), sealed["fingerprint"])

    def test_a_failed_validation_seals_nothing(self):
        def fail(root, plan, journal):
            raise ValueError("balance")

        shards, merged = self.copy_of("finish_fail")
        with self.assertRaises(ValueError):
            m.finish(merged, PLAN, PROVENANCE, self.journal, validate=fail)
        self.assertFalse((merged / "seal.json").exists())
        self.assertFalse((merged / "rejections.json").exists())

    def test_a_sealed_root_is_never_sealed_again(self):
        merged, _, _ = self.finished(lambda root: {"episodes": 7})
        with self.assertRaises(SystemExit):
            m.finish(merged, PLAN, PROVENANCE, self.journal, validate=lambda *a: {})


class FailedMergeTests(Fixture):
    def test_a_merge_that_fails_after_creating_the_root_leaves_a_root_no_mode_accepts(self):
        out = self.base / "failed_out"
        with mock.patch.object(m, "verify", side_effect=ValueError("column differs")):
            with self.assertRaises(ValueError):
                m.merge_shards(self.shards_dir, out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of, min_free=0)
        self.assertTrue(out.exists() and not (out / "merge.json").exists())
        with self.assertRaises(SystemExit):
            m.merge_shards(self.shards_dir, out, SHARDS, PLAN, PROVENANCE, slots_of=slots_of, min_free=0)
        root = self.base / "outputs"
        shutil.copytree(out, root / "gen_g2_data/failed_run")
        with self.assertRaises(SystemExit) as raised:
            m._existing_root("failed_run", root=self.base)
        self.assertIn("not a merged root", str(raised.exception))


class RunPathTests(unittest.TestCase):
    def test_the_output_is_the_contract_output_joined_with_a_plain_run_name(self):
        root = Path("/somewhere")
        self.assertEqual(m.out_path("g2_20261215", root), root / "outputs/gen_g2_data/g2_20261215")
        for bad in ("", ".", "..", "../x", "a/b", "/abs", "shard_00", "gate_x"):
            with self.assertRaises(SystemExit, msg=bad):
                m.out_path(bad, root)


if __name__ == "__main__":
    unittest.main()
