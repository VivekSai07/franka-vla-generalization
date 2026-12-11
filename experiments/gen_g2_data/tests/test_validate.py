"""G2 admission (pure, synthetic results), dataset validation, the rejection report and the fingerprint; admission image."""
import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data import validate as v
from experiments.vla_inputs_signals.sidecar import KEYS

PLAN = p.build()
EPISODES = PLAN["episodes"]
N = 700


def _first(kind, **match):
    return next(e for e in EPISODES if e["kind"] == kind and e["prop_distractors"] >= 1 and e["primitive_count"] >= 1
                and all(e[k] == val for k, val in match.items()))


DROP, MOVE, NOISE = _first("drop"), _first("move"), _first("noise")


def _frames(episode, n=N, images=True):
    frame = {"observation.state": np.zeros(9, np.float32), "action": np.zeros(8, np.float32), "task": episode["instruction"],
             "forced_open": np.zeros(1, bool), "noise_burst": np.zeros(1, bool), "recovery_index": np.zeros(1, np.int64)}
    if images:
        frame.update({k: np.zeros((512, 512, 3), np.uint8) for k in v.CAMERA_KEYS})
    return [frame] * n


def _names(episode):
    return [d["object"] for d in episode["distractors"]] + [f"{s}_{c}" for s, c, *_ in p.condition_of(episode).primitives]


def _result(episode, success=True, n=N, **change):
    names = _names(episode)
    kind = episode["kind"]
    disturbance = {"drop": {"disturbance": "drop", "disturbance_fired": True, "disturbance_tick": 150},
                   "move": {"disturbance": "move", "disturbance_fired": True, "disturbance_tick": 20, "to_xy": (0.3, 0.0),
                            "angle_used": 1.0, "angle_redraws": 0},
                   "noise": {"disturbance": "noise", "noise_bursts": [[40, 8]]}}[kind]
    log = {"drop": [{"trigger": "lost_grasp", "tick": 170}], "move": [{"trigger": "teleport", "tick": 20}], "noise": []}[kind]
    result = {"success": success, "stable_ticks": 30 if success else 0, "frames": n, "reason": "success" if success else "grasp",
              "distractors": names, "distractor_motion": [{"object": x, "displacement_m": 0.0, "tilt_deg": 0.0} for x in names],
              "infeasible": False, "disturbance": disturbance, "recovery_log": log, "trace": [{}] * n,
              "labels": np.zeros((n, 8), np.float32), "forced_open": np.zeros(n, bool), "noise_burst": np.zeros(n, bool),
              "recovery_index": np.zeros(n, np.int64)}
    result.update(change)
    return result


def _arrays(episode, frames=N, props=3):
    """Arrays that pass S0's `check_arrays`: the right keys, shapes, dtypes and a monotone segment."""
    arrays = {"episode_index": np.array(episode["episode_index"]), "frame_index": np.arange(frames),
              "wrist_wrench": np.zeros((frames, 6)), "finger_force": np.zeros((frames, 2)), "target_box": np.zeros((frames, 2, 5)),
              "props_box": np.zeros((frames, props, 2, 5)), "prop_names": np.array([episode["object"], "x", "y"][:props]),
              "segment": np.repeat(np.arange(4), frames // 4).astype(np.int8), "phase_index": np.zeros(frames, np.int64),
              "object": np.array(episode["object"]), "split": np.array(episode["split"])}
    assert set(arrays) == set(KEYS)
    return arrays


def replay_ok(episode, n=N):
    return lambda ep, result, frames: {"ok": True, "arrays": _arrays(episode, n), "ticks": n}


UNTOUCHED = lambda result, frames: {"touched": []}


def _mismatch(ep, result, frames):
    raise ValueError("qpos differs at tick 3")


class AdmitTests(unittest.TestCase):
    def admit(self, episode=DROP, images=True, contacts=UNTOUCHED, replay=None, frames=None, result=None, **kwargs):
        result = result or _result(episode, **kwargs)
        frames = frames if frames is not None else _frames(episode, n=result["frames"], images=images)
        return v.admit(episode, result, frames, replay=replay or replay_ok(episode, len(frames)), contacts=contacts, images=images), result

    def test_a_clean_episode_of_each_kind_is_admitted_and_carries_its_signals(self):
        for episode in (DROP, MOVE, NOISE):
            verdict, result = self.admit(episode)
            self.assertTrue(verdict["admitted"], (episode["kind"], verdict))
            self.assertEqual(set(result["signals"]), set(KEYS))

    def test_the_gates_are_g1s_plus_fired_recovered_and_feasible(self):
        self.assertEqual(v.GATES, ("expert_success", "distractors", "frames", "replay", "labels", "schema", "signals",
                                   "fired", "recovered", "feasible"))
        self.assertEqual(set(v.REASON_ORDER), set(v.GATES))

    def test_not_fired_rejected(self):
        for episode, disturbance in ((DROP, {"disturbance": "drop", "disturbance_fired": False, "disturbance_tick": None}),
                                     (MOVE, {"disturbance": "move", "disturbance_fired": False, "teleport_refused": True}),
                                     (NOISE, {"disturbance": "noise", "noise_bursts": []})):
            verdict, _ = self.admit(episode, disturbance=disturbance, recovery_log=[])
            self.assertEqual((verdict["admitted"], verdict["reason"]), (False, "not_fired"), episode["kind"])
            self.assertTrue(verdict["gates"]["expert_success"])
        verdict, _ = self.admit(MOVE, success=False, disturbance={"disturbance": "move", "disturbance_fired": False}, recovery_log=[])
        self.assertEqual(verdict["reason"], "not_fired")

    def test_a_drop_that_kept_its_grasp_is_no_loss(self):
        for log in ([], [{"trigger": "lost_grasp", "tick": 100}], [{"trigger": "teleport", "tick": 160}]):
            verdict, _ = self.admit(DROP, recovery_log=log)
            self.assertEqual(verdict["reason"], "no_loss", log)
        verdict, _ = self.admit(DROP, recovery_log=[{"trigger": "lost_grasp", "tick": 150}])
        self.assertTrue(verdict["admitted"])

    def test_infeasible_recoveries_exhausted_and_expert_failures_have_their_own_reasons(self):
        self.assertEqual(self.admit(DROP, success=False, infeasible=True)[0]["reason"], "infeasible_pose")
        self.assertEqual(self.admit(DROP, success=False, reason="recoveries_exhausted")[0]["reason"], "recoveries_exhausted")
        for reason in ("grasp", "timeout", "lost_in_carry", "not_in_bin"):
            self.assertEqual(self.admit(DROP, success=False, reason=reason)[0]["reason"], "expert", reason)
        result = _result(DROP)
        result["stable_ticks"] = v.STABLE_TICKS - 1
        self.assertEqual(self.admit(result=result)[0]["reason"], "expert")

    def test_the_reason_is_the_first_failing_check_in_order(self):
        verdict, _ = self.admit(MOVE, success=False, infeasible=True, disturbance={"disturbance": "move", "disturbance_fired": False},
                                recovery_log=[])
        self.assertEqual(verdict["reason"], "not_fired")
        verdict, _ = self.admit(DROP, success=False, infeasible=True, recovery_log=[])
        self.assertEqual(verdict["reason"], "infeasible_pose")
        verdict, _ = self.admit(DROP, success=False, recovery_log=[])
        self.assertEqual(verdict["reason"], "no_loss")
        verdict, _ = self.admit(DROP, success=False, contacts=lambda r, f: {"touched": [{"object": r["distractors"][0]}]})
        self.assertEqual(verdict["reason"], "expert")
        self.assertTrue(set(v.REASONS) >= {"not_fired", "no_loss", "infeasible_pose", "recoveries_exhausted", "expert",
                                           "distractors", "frames", "replay", "labels", "schema", "signals"})

    def test_g1s_gates_keep_their_reasons(self):
        self.assertEqual(self.admit(contacts=lambda r, f: {"touched": [{"object": r["distractors"][0], "partner": "x"}]})[0]["reason"],
                         "distractors")
        self.assertEqual(self.admit(replay=_mismatch)[0]["reason"], "replay")
        wrong = [{**f, "task": "put the can in the blue bin"} for f in _frames(DROP)]
        self.assertNotEqual(DROP["instruction"], "put the can in the blue bin")
        self.assertEqual(self.admit(frames=wrong)[0]["reason"], "labels")
        bad = [{**f, "observation.state": np.zeros(9, np.float64)} for f in _frames(DROP)]
        self.assertEqual(self.admit(frames=bad)[0]["reason"], "schema")

    def test_episode_length_varies_up_to_max_ticks_and_must_agree_everywhere(self):
        for n in (452, 1200):
            self.assertTrue(self.admit(result=_result(DROP, n=n))[0]["admitted"], n)
        self.assertEqual(self.admit(result=_result(DROP, n=1201))[0]["reason"], "frames")
        self.assertEqual(self.admit(result={**_result(DROP), "frames": N - 1})[0]["reason"], "frames")
        self.assertEqual(self.admit(result={**_result(DROP), "trace": [{}] * (N - 1)})[0]["reason"], "frames")

    def test_the_label_column_and_flags_are_the_experts_record(self):
        result = _result(DROP)
        result["labels"][5, 7] = 255.0
        self.assertEqual(self.admit(result=result)[0]["reason"], "labels")
        for key in ("forced_open", "noise_burst", "recovery_index"):
            result = _result(DROP)
            result[key][9] = 1
            self.assertEqual(self.admit(result=result)[0]["reason"], "labels", key)

    def test_the_new_columns_must_have_their_dtypes(self):
        for key, value in (("forced_open", np.zeros(1, np.int64)), ("noise_burst", np.zeros(1, np.uint8)),
                           ("recovery_index", np.zeros(1, np.int32))):
            frames = [{**f, key: value} for f in _frames(DROP)]
            self.assertEqual(self.admit(frames=frames)[0]["reason"], "schema", key)
        frames = [{k: x for k, x in f.items() if k != "noise_burst"} for f in _frames(DROP)]
        self.assertIn(self.admit(frames=frames)[0]["reason"], ("labels", "schema"))

    def test_a_replay_that_is_skipped_does_not_run(self):
        calls = []
        verdict, _ = self.admit(success=False, replay=lambda *a: calls.append(a) or {"ok": True, "arrays": _arrays(DROP)})
        self.assertEqual(calls, [])
        self.assertFalse(verdict["gates"]["replay"])


def _journal(r_for=None, frames=N):
    r_for = r_for or {}
    return [{"slot": s, "admitted": True, "r": r_for.get(s, 0), "frames": frames} for s in range(p.ADMIT_COUNT)]


def _meta(episodes, frames=N):
    return {"total_episodes": len(episodes), "total_frames": frames * len(episodes), "fps": 30,
            "features": {"forced_open": {"dtype": "bool", "shape": [1]}, "noise_burst": {"dtype": "bool", "shape": [1]},
                         "recovery_index": {"dtype": "int64", "shape": [1]}},
            "task_table": sorted({e["instruction"] for e in PLAN["episodes"]}),
            "tasks": [[e["instruction"]] for e in episodes], "lengths": [frames] * len(episodes),
            "indices": list(range(len(episodes)))}


def _validate(journal=None, meta=None, plan=PLAN):
    return v.validate_dataset("x", plan, journal or _journal(), reader=lambda root: meta or _meta(plan["episodes"]), files=False)


class DatasetTests(unittest.TestCase):
    def test_a_complete_dataset_validates(self):
        summary = _validate()
        self.assertEqual((summary["episodes"], summary["train"], summary["validation"], summary["frames"]), (1200, 1080, 120, 1200 * N))
        self.assertEqual(summary["kinds"], {"drop": 480, "move": 480, "noise": 240})
        self.assertEqual(summary["start_regions"], {"outer": 360, "p2": 840})

    def test_lengths_come_from_the_journal_and_must_match_the_dataset(self):
        journal = _journal()
        journal[7]["frames"] = 901
        meta = _meta(PLAN["episodes"])
        with self.assertRaises(ValueError):
            _validate(journal, meta)
        meta["lengths"][7], meta["total_frames"] = 901, meta["total_frames"] + 901 - N
        self.assertEqual(_validate(journal, meta)["frames"], 1199 * N + 901)
        journal[8]["frames"] = meta["lengths"][8] = 1201
        meta["total_frames"] += 1201 - N
        with self.assertRaises(ValueError):
            _validate(journal, meta)

    def test_the_new_columns_must_be_in_the_dataset(self):
        meta = _meta(PLAN["episodes"])
        for key in ("forced_open", "recovery_index"):
            broken = json.loads(json.dumps(meta))
            del broken["features"][key]
            with self.assertRaises(ValueError, msg=key):
                _validate(meta=broken)
        meta["features"]["noise_burst"]["dtype"] = "int64"
        with self.assertRaises(ValueError):
            _validate(meta=meta)

    def test_out_of_order_or_missing_slots_are_refused(self):
        journal = _journal()
        journal[3], journal[4] = journal[4], journal[3]
        with self.assertRaises(ValueError):
            _validate(journal)
        with self.assertRaises(ValueError):
            v.validate_dataset("x", PLAN, _journal()[:-1], reader=lambda root: _meta(PLAN["episodes"][:-1]), files=False)

    def test_a_substitute_scene_is_what_gets_validated_and_counted(self):
        summary = _validate(_journal({5: 1, 600: 2}))
        self.assertEqual(summary["substituted_slots"], 2)
        self.assertEqual(v.admitted_episodes(PLAN, _journal({5: 1}))[5], p.resample_start(PLAN["episodes"][5], 1))

    def test_a_kind_or_stratum_balance_that_differs_from_the_plan_is_refused(self):
        for key, change in (("kind", lambda e: "noise" if e["kind"] == "drop" else "drop"),
                            ("distractor_count", lambda e: (e["distractor_count"] + 1) % 6),
                            ("quintile", lambda e: (e["quintile"] + 1) % 5),
                            ("region", lambda e: "p2" if e["region"] == "outer" else "outer"),
                            ("split", lambda e: "validation" if e["split"] == "train" else "train")):
            plan = json.loads(json.dumps(PLAN))
            plan["episodes"][0][key] = change(plan["episodes"][0])
            with self.assertRaises(ValueError, msg=key):
                _validate(plan=plan)

    def test_a_held_out_pair_or_a_test_pool_condition_is_refused(self):
        plan = json.loads(json.dumps(PLAN))
        plan["episodes"][0].update(object="milk", bin="blue")
        with self.assertRaises(ValueError):
            _validate(plan=plan)
        plan = json.loads(json.dumps(PLAN))
        plan["episodes"][1]["condition"]["pool"] = "none"
        with self.assertRaises(ValueError):
            _validate(plan=plan)


def _trace(episode, frames=N, **change):
    draw = {"seed": episode["seed"], "home_pose_jitter_deg": list(episode["home_pose_jitter_deg"])}
    fields = dict(qpos=np.zeros((frames, 18)), applied_action=np.zeros((frames, 8), np.float32), forced_open=np.zeros(frames, bool),
                  noise_burst=np.zeros(frames, bool), recovery_index=np.zeros(frames, np.int64),
                  object=np.asarray(episode["object"]), bin=np.asarray(episode["bin"]), blue_slot=np.asarray(episode["blue_slot"]),
                  kind=np.asarray(episode["kind"]), identity=np.asarray(episode["identity"]), params=np.asarray(json.dumps(episode["params"])),
                  start=np.asarray(episode["start"]), distractors=np.asarray([d["object"] for d in episode["distractors"]]),
                  condition_sha256=np.asarray(episode["condition_sha256"]), condition=np.asarray(json.dumps(episode["condition"])),
                  layout_id=np.asarray(episode["layout_id"]), home_pose_jitter_deg=np.asarray(episode["home_pose_jitter_deg"]),
                  draw=np.asarray(json.dumps(draw)))
    fields.update(change)
    return fields


class RecordedFilesTests(unittest.TestCase):
    EPISODES = [EPISODES[0], EPISODES[500]]
    LENGTHS = [640, 472]

    def build(self, root, trace_change=None, arrays_change=None):
        (root / "episodes").mkdir()
        (root / "signals").mkdir()
        for e, n in zip(self.EPISODES, self.LENGTHS):
            name = f"episode_{e['episode_index']:04d}.npz"
            np.savez(root / "episodes" / name, **_trace(e, n, **(trace_change or {}).get(e["episode_index"], {})))
            np.savez(root / "signals" / name, **{**_arrays(e, n), **(arrays_change or {}).get(e["episode_index"], {})})

    def check(self, lengths=None, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, **kwargs)
            v.check_recorded_files(root, self.EPISODES, lengths or self.LENGTHS)

    def test_files_that_say_what_the_plan_says_pass(self):
        self.check()

    def test_a_trace_of_another_scene_kind_or_params_is_refused(self):
        other = EPISODES[2]
        for key in ("condition_sha256", "layout_id", "start", "object", "distractors", "kind", "identity", "params"):
            changed = _trace(other) if key != "kind" else {"kind": np.asarray("noise")}
            with self.assertRaises(ValueError, msg=key):
                self.check(trace_change={0: {key: changed[key]}})

    def test_lengths_must_be_each_episodes_own(self):
        with self.assertRaises(ValueError):
            self.check(lengths=[640, 470])
        with self.assertRaises(ValueError):
            self.check(trace_change={0: {"applied_action": np.zeros((639, 8), np.float32)}})


class RejectionReportTests(unittest.TestCase):
    def test_the_budget_is_counted_per_kind_per_object_and_per_reason(self):
        drop = next(e for e in EPISODES if e["kind"] == "drop" and e["object"] == "cereal")
        move = next(e for e in EPISODES if e["kind"] == "move" and e["object"] == "lemon")
        noise = next(e for e in EPISODES if e["kind"] == "noise")
        journal = [{"slot": drop["episode_index"], "admitted": False, "reason": "infeasible_pose"},
                   {"slot": drop["episode_index"], "admitted": False, "reason": "no_loss"},
                   {"slot": drop["episode_index"], "admitted": True, "reason": "admitted"},
                   {"slot": move["episode_index"], "admitted": False, "reason": "not_fired"},
                   {"slot": move["episode_index"], "admitted": True, "reason": "admitted"},
                   {"slot": noise["episode_index"], "admitted": True, "reason": "admitted"}]
        report = v.rejection_report(PLAN, journal)
        self.assertEqual((report["attempts"], report["rejected"]), (6, 3))
        self.assertEqual(report["reasons"], {"infeasible_pose": 1, "no_loss": 1, "not_fired": 1})
        self.assertEqual(report["kind"]["drop"], {"attempts": 3, "rejected": 2, "rate": 2 / 3,
                                                  "reasons": {"infeasible_pose": 1, "no_loss": 1}})
        self.assertEqual(report["kind"]["move"]["reasons"], {"not_fired": 1})
        self.assertEqual(report["kind"]["noise"], {"attempts": 1, "rejected": 0, "rate": 0.0, "reasons": {}})
        self.assertEqual(report["object"]["cereal"]["reasons"], {"infeasible_pose": 1, "no_loss": 1})
        self.assertEqual(report["object"]["lemon"]["rejected"], 1)
        self.assertEqual(sum(s["rejected"] for s in report["height_stratum"].values()), 3)


class FingerprintTests(unittest.TestCase):
    def test_fingerprint_ignores_seal_and_json_key_order_and_refuses_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.json").write_text(json.dumps({"x": 1, "y": 2}))
            (root / "b.bin").write_bytes(b"abc")
            first = v.fingerprint(root)
            (root / "seal.json").write_text("{}")
            (root / "a.json").write_text(json.dumps({"y": 2, "x": 1}))
            self.assertEqual(v.fingerprint(root), first)
            (root / "b.bin").write_bytes(b"abd")
            self.assertNotEqual(v.fingerprint(root), first)
            os.symlink(root / "b.bin", root / "c.bin")
            with self.assertRaises(ValueError):
                v.fingerprint(root)


if __name__ == "__main__":
    unittest.main()
