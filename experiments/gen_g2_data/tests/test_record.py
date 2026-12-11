"""The G2 collector without a simulator: scheduler, journal, trace files, committer, the dataset schema with the new columns, status
and gate rows; admission image (LeRobot is used for the schema test)."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data import record as r
from experiments.gen_g2_data import validate as v
from experiments.vla_inputs_signals.sidecar import KEYS

PLAN = p.build()
N = 640


class Interrupted(Exception):
    pass


class Fake:
    """execute/commit stand-ins; `reject` is a set of (slot, attempt) that fail, `stop_at` raises."""

    def __init__(self, reject=(), stop_at=None, reason="no_loss"):
        self.reject, self.stop_at, self.reason = set(reject), stop_at, reason
        self.executed, self.committed = [], []

    def attempt_of(self, episode, draw):
        resample = int(episode["layout_id"].rsplit("_r", 1)[1]) if "_r" in episode["layout_id"] else 0
        k = [p.attempt_draw(episode, i)["seed"] for i in range(3)].index(draw["seed"])
        return resample * 3 + k

    def execute(self, episode, draw):
        slot, attempt = episode["episode_index"], self.attempt_of(episode, draw)
        if self.stop_at == (slot, attempt):
            raise Interrupted()
        self.executed.append((slot, attempt, episode["layout_id"], draw["seed"], tuple(episode["start"]), json.dumps(episode["params"])))
        ok = (slot, attempt) not in self.reject
        verdict = {"admitted": ok, "reason": "admitted" if ok else self.reason, "gates": {"recovered": ok},
                   "details": {"distractor_motion": [], "expert_reason": "success"}}
        result = {"frames": N, "recoveries": 1, "toppled": False, "infeasible": False, "recovery_log": [],
                  "disturbance": {"disturbance": episode["kind"], "disturbance_tick": np.int64(150)}}
        return result, ["frame"], verdict

    def commit(self, episode, draw, frames, result):
        self.committed.append((episode["episode_index"], episode["layout_id"], draw["seed"]))


class ShardSchedulerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.journal = Path(self.tmp.name) / "journal.jsonl"
        self.log = []

    def tearDown(self):
        self.tmp.cleanup()

    def run_(self, fake, slots, **kwargs):
        return r.run_schedule(PLAN, fake.execute, self.journal, fake.commit, slots, log=self.log.append, **kwargs)

    def test_sixteen_shards_together_admit_every_slot_once(self):
        admitted = []
        for k in range(16):
            journal = Path(self.tmp.name) / f"j{k}.jsonl"
            fake = Fake()
            r.run_schedule(PLAN, fake.execute, journal, fake.commit, p.shard_slots(k, 16), log=self.log.append)
            admitted += [j["slot"] for j in r.read_journal(journal) if j["admitted"]]
        self.assertEqual(admitted, list(range(1200)))

    def test_a_rejected_attempt_retries_the_same_scene_and_params_with_the_next_draw(self):
        fake = Fake(reject={(5, 0), (5, 1)})
        self.assertEqual(self.run_(fake, [5, 6]), {"admitted": 2, "rejected": 2})
        tries = [c for c in fake.executed if c[0] == 5]
        self.assertEqual([c[1] for c in tries], [0, 1, 2])
        self.assertEqual(len({c[3] for c in tries}), 3)
        self.assertEqual(len({(c[4], c[5]) for c in tries}), 1)   # same scene, same params
        self.assertEqual(r.read_journal(self.journal)[0]["reason"], "no_loss")

    def test_three_rejections_substitute_the_scene_and_redraw_its_params(self):
        fake = Fake(reject={(40, 0), (40, 1), (40, 2)})
        self.run_(fake, [40])
        line = r.read_journal(self.journal)[-1]
        self.assertTrue(line["admitted"] and line["r"] == 1 and line["k"] == 0)
        self.assertEqual(line["identity"], f"{PLAN['episodes'][40]['identity']}:r1")
        self.assertEqual(len({c[4] for c in fake.executed}), 2)
        self.assertEqual(len({c[5] for c in fake.executed}), 2)
        self.assertEqual(r.substitutions_of(r.read_journal(self.journal)), {"40": 1})

    def test_the_journal_records_kind_object_frames_and_the_events_json_safe(self):
        self.run_(Fake(reject={(450, 0)}, reason="not_fired"), [450], tag="G2 shard=6")
        first, last = r.read_journal(self.journal)
        self.assertEqual((first["kind"], first["object"], first["reason"]), ("move", PLAN["episodes"][450]["object"], "not_fired"))
        self.assertEqual((last["frames"], last["fire_tick"], last["recoveries"]), (N, 150, 1))
        self.assertTrue(self.log[0].startswith("G2 shard=6 slot=450 kind=move "))

    def test_a_slot_failing_every_scene_stops_the_shard_and_is_skipped_only_in_a_pilot(self):
        cap = r.MAX_ATTEMPTS_PER_SLOT
        self.assertEqual((r.MAX_SCENES_PER_SLOT, cap), (12, 36))
        with self.assertRaises(r.SlotExhausted) as raised:
            self.run_(Fake(reject={(20, a) for a in range(cap)}), [20, 21])
        self.assertIn("36 attempts on 12 scenes", str(raised.exception))
        self.journal.unlink()
        fake = Fake(reject={(20, a) for a in range(cap)})
        self.assertEqual(self.run_(fake, [20, 21], strict=False), {"admitted": 1, "rejected": 36})

    def test_a_slot_that_fails_35_attempts_is_admitted_on_the_36th_on_its_twelfth_scene(self):
        fake = Fake(reject={(62, a) for a in range(35)})
        self.assertEqual(self.run_(fake, [62]), {"admitted": 1, "rejected": 35})
        line = r.read_journal(self.journal)[-1]
        self.assertTrue(line["admitted"])
        self.assertEqual((line["attempt"], line["r"], line["k"]), (35, 11, 2))
        self.assertEqual(line["identity"], f"{PLAN['episodes'][62]['identity']}:r11")
        self.assertEqual(r.substitutions_of(r.read_journal(self.journal)), {"62": 11})
        self.assertEqual(len({c[2] for c in fake.executed}), 12)   # twelve different scenes

    def test_the_budget_is_per_shard(self):
        self.assertEqual(r.REJECTION_BUDGET, 120)
        slots = p.shard_slots(0, 16)[:40]
        reject = {(s, a) for s in slots for a in range(3)}
        self.assertEqual(self.run_(Fake(reject=reject), slots)["rejected"], 120)
        self.journal.unlink()
        with self.assertRaises(r.BudgetExhausted):
            self.run_(Fake(reject=reject), slots, budget=119)

    def test_resume_continues_and_refuses_mismatches(self):
        slots = p.shard_slots(1, 16)
        first = Fake(reject={(slots[2], 0)}, stop_at=(slots[2], 1))
        with self.assertRaises(Interrupted):
            self.run_(first, slots)
        with self.assertRaises(ValueError):
            self.run_(Fake(), slots, resume=True, dataset_count=lambda: 1)
        second = Fake(reject={(slots[2], 0)})
        self.run_(second, slots, resume=True, dataset_count=lambda: 2)
        self.assertEqual(second.executed[0][:2], (slots[2], 1))
        self.assertEqual([c[0] for c in first.committed + second.committed], slots)

    def test_a_journal_line_never_claims_an_episode_the_dataset_lacks(self):
        fake = Fake()

        def failing_commit(episode, draw, frames, result):
            raise Interrupted()

        with self.assertRaises(Interrupted):
            r.run_schedule(PLAN, fake.execute, self.journal, failing_commit, [5], log=self.log.append)
        self.assertFalse(self.journal.exists() and r.read_journal(self.journal))


def _result(episode, n=N):
    """A recorded attempt as `run_attempt` returns it, with a drop's event at tick 150 and a burst offset as an array."""
    trace = [{"qpos": np.full(18, t, np.float64), "ctrl": np.zeros(8), "sim_time": 0.03 * t, "props_pose": np.zeros((3, 7)),
              "phase_index": t // 80, "substeps": 5, "success_tick": t > n - 30, "recovery_wait": 170 <= t < 180} for t in range(n)]
    forced = np.zeros(n, bool)
    forced[150:157] = True
    return {"trace": trace, "initial_state": np.arange(5.0), "final_qpos": np.zeros(18), "primitives": ["cube_red"],
            "bounds": np.ones((7, 2)), "labels": np.zeros((n, 8), np.float32), "applied": np.zeros((n, 8), np.float32),
            "forced_open": forced, "noise_burst": np.zeros(n, bool), "recovery_index": (np.arange(n) >= 170).astype(np.int64),
            "events": [{"kind": "force_open", "tick": 150, "h": 0.07, "d": 7, "offset": np.zeros(7)}],
            "disturbance": {"disturbance": "drop", "disturbance_fired": True, "disturbance_tick": 150, "params": episode["params"]},
            "recovery_log": [{"trigger": "lost_grasp", "tick": 170, "target_xyz": np.zeros(3), "toppled": True}],
            "toppled": True, "recoveries": 1, "signals": _signals(episode, n)}


def _signals(episode, n=N):
    arrays = {"episode_index": np.array(episode["episode_index"]), "frame_index": np.arange(n),
              "wrist_wrench": np.zeros((n, 6)), "finger_force": np.zeros((n, 2)), "target_box": np.zeros((n, 2, 5)),
              "props_box": np.zeros((n, 3, 2, 5)), "prop_names": np.array([episode["object"], "x", "y"]),
              "segment": np.repeat(np.arange(4), n // 4).astype(np.int8), "phase_index": np.zeros(n, np.int64),
              "object": np.array(episode["object"]), "split": np.array(episode["split"])}
    assert set(arrays) == set(KEYS)
    return arrays


class TraceFilesTests(unittest.TestCase):
    def test_the_sidecar_holds_the_applied_commands_events_and_parameters(self):
        episode = PLAN["episodes"][7]
        draw = p.attempt_draw(episode, 1)
        arrays = r.trace_arrays(episode, draw, _result(episode))
        self.assertEqual((arrays["applied_action"].shape, arrays["applied_action"].dtype), ((N, 8), np.float32))
        self.assertEqual(arrays["forced_open"].sum(), 7)
        self.assertEqual(arrays["recovery_index"].dtype, np.int64)
        self.assertEqual((int(arrays["fire_tick"]), int(arrays["teleport_tick"]), bool(arrays["toppled"]), int(arrays["recoveries"])),
                         (150, -1, True, 1))
        self.assertEqual(json.loads(str(arrays["params"])), episode["params"])
        self.assertEqual(json.loads(str(arrays["events"]))[0]["tick"], 150)
        self.assertEqual(json.loads(str(arrays["recovery_log"]))[0]["trigger"], "lost_grasp")
        self.assertEqual((str(arrays["kind"]), str(arrays["identity"])), ("drop", episode["identity"]))
        self.assertEqual(json.loads(str(arrays["draw"]))["seed"], draw["seed"])

    def test_a_move_records_its_teleport_and_the_angle_it_used(self):
        episode = PLAN["episodes"][440]
        result = _result(episode)
        result["events"] = [{"kind": "teleport", "tick": 22, "from_xy": (0.3, 0.0), "to_xy": (0.35, 0.02), "angle_used": 0.4,
                             "angle_redraws": 2}]
        result["disturbance"] = {"disturbance": "move", "disturbance_fired": True, "disturbance_tick": 22, "to_xy": (0.35, 0.02),
                                 "angle_used": 0.4, "angle_redraws": 2}
        arrays = r.trace_arrays(episode, p.attempt_draw(episode, 0), result)
        self.assertEqual((int(arrays["teleport_tick"]), list(arrays["teleport_xy"])), (22, [0.35, 0.02]))
        self.assertEqual((float(arrays["move_angle_used"]), int(arrays["move_angle_redraws"])), (0.4, 2))

    def test_what_the_recorder_writes_is_what_the_validator_reads(self):
        episodes = [PLAN["episodes"][7], p.resample_start(PLAN["episodes"][900], 1)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            committer = r.Committer(root, CommitterTests.Dataset(root, []))
            for e in episodes:
                committer(e, p.attempt_draw(e, 2), [{}], _result(e))
            v.check_recorded_files(root, episodes, [N, N])
            with self.assertRaises(ValueError):
                v.check_recorded_files(root, [PLAN["episodes"][7], PLAN["episodes"][900]], [N, N])


class CommitterTests(unittest.TestCase):
    class Dataset:
        def __init__(self, root, order):
            self.root, self.order = Path(root), order
            self.meta = type("Meta", (), {"total_episodes": 0})()

        def add_frame(self, frame):
            self.order.append(("add_frame", sorted(q.name for q in (self.root / "episodes").iterdir()),
                               sorted(q.name for q in (self.root / "signals").iterdir())))

        def save_episode(self):
            self.order.append("save_episode")

        def finalize(self):
            self.order.append("finalize")

    def test_both_files_exist_before_the_dataset_episode_and_the_episode_is_finalized_at_once(self):
        episode = PLAN["episodes"][3]
        with tempfile.TemporaryDirectory() as tmp:
            order = []
            r.Committer(Path(tmp), self.Dataset(tmp, order))(episode, p.attempt_draw(episode, 0), [{}] * 3, _result(episode))
        self.assertEqual(order[0], ("add_frame", ["episode_0003.npz"], ["episode_0003.npz"]))
        self.assertEqual(order[-2:], ["save_episode", "finalize"])


class DatasetSchemaTests(unittest.TestCase):
    def test_the_dataset_has_the_new_columns_with_their_dtypes(self):
        import pyarrow.parquet as pq
        episode = PLAN["episodes"][0]
        rng = np.random.RandomState(0)
        with tempfile.TemporaryDirectory() as tmp:
            dataset = r.create_dataset(tmp, "gen_g2_schema_test")
            for t in range(6):
                dataset.add_frame({"observation.state": np.zeros(9, np.float32), "action": np.full(8, t, np.float32),
                                   "task": episode["instruction"],
                                   **{k: rng.randint(0, 255, (512, 512, 3)).astype(np.uint8) for k in v.CAMERA_KEYS},
                                   "forced_open": np.array([2 <= t < 4]), "noise_burst": np.array([t == 5]),
                                   "recovery_index": np.array([t // 3], np.int64)})
            dataset.save_episode()
            dataset.finalize()
            meta = v.read_dataset_meta(tmp)
            table = pq.read_table(next((Path(tmp) / "dataset/data").rglob("*.parquet"))).to_pydict()
        for key, dtype in (("forced_open", "bool"), ("noise_burst", "bool"), ("recovery_index", "int64")):
            self.assertEqual(meta["features"][key], {"dtype": dtype, "shape": [1]}, key)
        self.assertEqual(table["forced_open"], [False, False, True, True, False, False])
        self.assertEqual(table["noise_burst"], [False] * 5 + [True])
        self.assertEqual(table["recovery_index"], [0, 0, 0, 1, 1, 1])
        self.assertEqual(meta["lengths"], [6])


class StatusAndGateRowTests(unittest.TestCase):
    def test_status_totals_rejections_per_shard_kind_object_and_reason(self):
        with tempfile.TemporaryDirectory() as tmp:
            for k, lines in ((0, [{"admitted": True, "reason": "admitted", "kind": "drop", "object": "can"},
                                  {"admitted": False, "reason": "no_loss", "kind": "drop", "object": "can"}]),
                             (1, [{"admitted": False, "reason": "not_fired", "kind": "move", "object": "lemon"},
                                  {"admitted": True, "reason": "admitted", "kind": "move", "object": "lemon"}])):
                root = r.shard_root(tmp, k)
                root.mkdir()
                (root / "journal.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                r.status(tmp)
            text = out.getvalue()
        self.assertIn("shard_00: admitted=1 rejected=1 done=False {'no_loss': 1}", text)
        self.assertIn("TOTAL admitted=2/1200 rejected=2", text)
        self.assertIn("by kind={'drop': 1, 'move': 1} by object={'can': 1, 'lemon': 1} by reason={'no_loss': 1, 'not_fired': 1}", text)

    def test_gate_rows_name_what_the_gate_needs_and_are_json_safe(self):
        attempt = PLAN["gate_attempts"][4]
        result = {**_result(attempt), "reason": "success", "distractor_motion": [{"object": "x", "displacement_m": np.float64(0.0)}],
                  "frames": N, "infeasible": False}
        verdict = {"admitted": True, "reason": "admitted", "gates": {"expert_success": True, "feasible": True, "fired": True},
                   "details": {}}
        row = r.gate_row(attempt, result, verdict, 3.14159)
        self.assertEqual((row["kind"], row["object"], row["quintile"], row["fired"], row["feasible"], row["toppled"], row["fire_tick"]),
                         (attempt["kind"], attempt["object"], attempt["quintile"], True, True, True, 150))
        self.assertEqual(row["recovery_log"], [{"trigger": "lost_grasp", "tick": 170, "toppled": True}])
        json.dumps(row, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
