"""The G2 attempt, its exact replay with events, admission on the real path, and S0's signals; robosuite image. Needs G1's plan and
the sealed P2 data and S0 sidecar mounted read-only (`outputs/gen_g1_data`, `outputs/props_p2_data`, `outputs/vla_inputs_signals`) and the
texture folder at `.cache/gen_textures`; in the robosuite image it fails on a missing mount, in any other image the module skips.

The slots used were measured on the real path (first attempt, unrendered): drop slot 2 (can, admitted, 720 ticks), move slot 432 (can,
teleport at tick 15, admitted), noise slot 864 (bread, 3 bursts, admitted), move slot 435 (cereal, every angle refused: not fired) and
drop slot 1 (cereal falls flat: infeasible)."""
import copy
import gc
import unittest
from pathlib import Path

import mujoco
import numpy as np

from experiments.gen_g2_data.record import MUJOCO_VERSION

if mujoco.__version__ != MUJOCO_VERSION:
    raise unittest.SkipTest(f"runs only in the robosuite image (MuJoCo {MUJOCO_VERSION}); this is MuJoCo {mujoco.__version__}")

from experiments.gen_g2_data import disturb
from experiments.gen_g2_data import episode as ep
from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data.validate import CAMERA_KEYS, FLAGS, admit
from experiments.gen_scene import compose, gates
from experiments.gen_scene.conditions import NOMINAL
from experiments.vla_inputs_signals import sidecar, signals
from src.controllers.grasp_controller import GraspController

PLAN = p.build()
DROP, MOVE, NOISE, NOT_FIRED, INFEASIBLE = 2, 432, 864, 435, 1
S0_ROOT = Path(gates.ROOT) / "outputs/vla_inputs_signals/p2_signals_20261030/episodes"


def _run(episode, draw=None, render=False, **kwargs):
    frames = []

    def sink(frame, trace):
        frames.append({k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in frame.items()})

    result = ep.run_attempt(episode, draw or p.attempt_draw(episode, 0), sink, render=render, **kwargs)
    return result, frames


def _slot(index, **params):
    episode = PLAN["episodes"][index]
    return {**episode, "params": {**episode["params"], **params}} if params else episode


def _shifted(result, kind, by):
    events = copy.deepcopy(result["events"])
    for event in events:
        if event["kind"] == kind:
            event["tick"] += by
    return {**result, "events": events}


class ReplayWithEventsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = {name: _run(_slot(index)) for name, index in (("drop", DROP), ("move", MOVE), ("noise", NOISE))}

    def test_replay_with_events(self):
        for name, kind in (("drop", "force_open"), ("move", "teleport")):
            result, frames = self.runs[name]
            self.assertTrue(result["success"], (name, result["reason"]))
            self.assertEqual([e["kind"] for e in result["events"]], [kind], name)
            replayed = ep.replay_signals(result)
            self.assertEqual(replayed["ticks"], len(frames))
            for by in (-1, 1):
                with self.assertRaises(ep.ReplayMismatch, msg=(name, by)):
                    ep.replay_signals(_shifted(result, kind, by))

    def test_the_drop_differs_from_its_labels_only_in_the_forced_window(self):
        result, _ = self.runs["drop"]
        fire, d = result["events"][0]["tick"], result["events"][0]["d"]
        self.assertEqual(np.flatnonzero(result["forced_open"]).tolist(), list(range(fire, fire + d)))
        with self.assertRaises(ep.ReplayMismatch):   # the labels are not what the physics got
            ep.replay_signals({**result, "applied": result["labels"].copy()})
        shifted = np.roll(result["forced_open"], 1)   # the recorded column must be the event's window, not only the applied commands
        with self.assertRaises(ep.ReplayMismatch):
            ep.replay_signals({**result, "forced_open": shifted})

    def test_a_move_replayed_without_its_teleport_diverges(self):
        result, _ = self.runs["move"]
        with self.assertRaises(ep.ReplayMismatch) as caught:
            ep.replay_signals({**result, "events": []})
        self.assertIn(f"tick {result['events'][0]['tick']}", str(caught.exception))
        with self.assertRaises(ValueError):
            ep.distractor_contacts({**result, "events": []})
        ep.distractor_contacts(result)

    def test_noise_replays_with_its_recorded_offsets_and_not_with_others(self):
        result, _ = self.runs["noise"]
        self.assertTrue(result["noise_burst"].any())
        ep.replay_signals(result)
        events = copy.deepcopy(result["events"])
        events[0]["offset"] = events[0]["offset"] + 1e-6
        with self.assertRaises(ep.ReplayMismatch):
            ep.replay_signals({**result, "events": events})

    def test_a_recorded_trace_that_differs_is_a_mismatch(self):
        result, _ = self.runs["move"]
        tick = result["events"][0]["tick"] + 3
        trace = [dict(t) for t in result["trace"]]
        trace[tick]["qpos"] = trace[tick]["qpos"] + 1e-9
        with self.assertRaises(ep.ReplayMismatch):
            ep.replay_signals({**result, "trace": trace})
        with self.assertRaises(ep.ReplayMismatch):
            ep.replay_signals({**result, "final_qpos": result["final_qpos"] + 1e-9})

    def test_the_real_path_admits_each_kind(self):
        for name in ("drop", "move", "noise"):
            result, frames = self.runs[name]
            episode = PLAN["episodes"][{"drop": DROP, "move": MOVE, "noise": NOISE}[name]]
            verdict = admit(episode, result, frames, images=False)
            self.assertTrue(verdict["admitted"], (name, verdict["reason"], verdict["details"].get("replay_error")))
            self.assertEqual(set(result["signals"]), set(sidecar.KEYS))


class NotFiredTests(unittest.TestCase):
    def test_not_fired_rejected(self):
        # a move whose every angle is refused stops at the fire tick
        result, frames = _run(_slot(NOT_FIRED))
        verdict = admit(PLAN["episodes"][NOT_FIRED], result, frames, images=False)
        self.assertEqual((result["reason"], verdict["reason"], verdict["gates"]["fired"]), ("not_fired", "not_fired", False))
        # a drop that never fires is a clean pick-and-place the expert completes: it must still be rejected
        episode = _slot(DROP, h=0.5)
        result, frames = _run(episode)
        verdict = admit(episode, result, frames, images=False)
        self.assertTrue(result["success"])
        self.assertTrue(verdict["gates"]["expert_success"])
        self.assertEqual((verdict["admitted"], verdict["reason"]), (False, "not_fired"))

    def test_a_drop_that_never_loses_the_grasp_is_rejected_no_loss(self):
        episode = _slot(DROP, d=1)
        result, frames = _run(episode)
        verdict = admit(episode, result, frames, images=False)
        self.assertTrue(result["disturbance"]["disturbance_fired"])
        self.assertEqual(result["recovery_log"], [])
        self.assertEqual((verdict["admitted"], verdict["reason"]), (False, "no_loss"))

    def test_an_infeasible_pose_is_rejected_by_its_own_reason(self):
        result, frames = _run(_slot(INFEASIBLE))
        verdict = admit(PLAN["episodes"][INFEASIBLE], result, frames, images=False)
        self.assertEqual((result["reason"], verdict["reason"]), ("infeasible_pose", "infeasible_pose"))


class SignalsMatchS0Tests(unittest.TestCase):
    def test_signals_match_s0(self):
        """S0's functions evaluated on the live expert's own data at its observation instant (the one `is_grasped` call per tick, after
        the teleport) equal the replay's arrays byte for byte; the observing run is itself the same physics as an unobserved one."""
        for index in (DROP, MOVE):
            episode = _slot(index)
            model, resolved = ep.scene_of(episode)
            names = list(ep.RecoveringExpert(model, resolved["primitive_names"]).objects)
            live, original = {"wrench": [], "force": [], "box": []}, GraspController.is_grasped

            def observed(self):
                live["wrench"].append(signals.wrist_wrench(self.m, self.d))
                live["force"].append(signals.finger_force(self.m, self.d))
                live["box"].append(signals.props_box(self.m, self.d, names))
                return original(self)

            GraspController.is_grasped = observed
            try:
                result, frames = _run(episode)
            finally:
                GraspController.is_grasped = original
            plain, _ = _run(episode)
            self.assertTrue(np.array_equal(np.stack([t["qpos"] for t in result["trace"]]), np.stack([t["qpos"] for t in plain["trace"]])))
            arrays = ep.replay_signals(result)["arrays"]
            self.assertEqual(len(live["wrench"]), len(frames))
            column = names.index(episode["object"])
            for key, values in (("wrist_wrench", live["wrench"]), ("finger_force", live["force"]), ("props_box", live["box"])):
                self.assertEqual(arrays[key].tobytes(), np.stack(values).tobytes(), (index, key))
            self.assertEqual(arrays["target_box"].tobytes(), np.stack(live["box"])[:, column].tobytes())
            sidecar.check_arrays(arrays, episode["episode_index"], len(frames))
            compose.clear_cache()
            gc.collect()

    def test_undisturbed_signals_equal_the_sealed_s0_sidecar(self):
        """With no driver, the recovering expert's replay of the sealed P2 episodes under the nominal condition is S0's sidecar."""
        for index in gates.GATE_EPISODES:
            row, _ = gates.sealed_episode(index)
            episode = {**row, "condition": NOMINAL.to_dict(), "condition_sha256": NOMINAL.digest()}
            draw = {"seed": row["seed"], "home_pose_jitter_deg": list(row["home_pose_jitter_deg"])}
            result, _ = _run(episode, draw, driver=None)
            self.assertTrue(result["success"], (index, result["reason"]))
            arrays = ep.replay_signals(result)["arrays"]
            with np.load(S0_ROOT / f"episode_{index:03d}.npz", allow_pickle=False) as stored:
                sealed = {key: stored[key] for key in stored.files}
            self.assertEqual(set(arrays), set(sealed))
            for key in sealed:
                self.assertEqual(arrays[key].dtype, sealed[key].dtype, (index, key))
                self.assertTrue(np.array_equal(arrays[key], sealed[key]), (index, key))
            compose.clear_cache()
            gc.collect()


class DriverTests(unittest.TestCase):
    def test_each_kind_gets_its_driver_and_its_own_streams(self):
        drop, move, noise = (ep.driver_of(PLAN["episodes"][i]) for i in (DROP, MOVE, NOISE))
        self.assertIsInstance(drop, disturb.Drop)
        self.assertIsInstance(move, disturb.Move)
        self.assertIsInstance(noise, disturb.Noise)
        identity = PLAN["episodes"][MOVE]["identity"]
        self.assertEqual(move.angle_rng.uniform(), disturb.move_angle_stream(identity).uniform())
        self.assertEqual(noise._rng.normal(), np.random.RandomState(p.seed(f"{PLAN['episodes'][NOISE]['identity']}:noise")).normal())
        substitute = p.resample_start(PLAN["episodes"][NOISE], 1)
        self.assertNotEqual(ep.driver_of(substitute)._rng.normal(), ep.noise_stream(PLAN["episodes"][NOISE]["identity"]).normal())


class RenderedFramesTests(unittest.TestCase):
    def test_rendered_frames_carry_the_dataset_columns_and_admit(self):
        episode = PLAN["episodes"][DROP]
        result, frames = _run(episode, render=True)
        for frame in (frames[0], frames[-1]):
            for key in CAMERA_KEYS:
                self.assertEqual((frame[key].shape, frame[key].dtype), ((512, 512, 3), np.uint8))
            for key, dtype in FLAGS.items():
                self.assertEqual((frame[key].shape, frame[key].dtype), ((1,), np.dtype(dtype)), key)
        self.assertEqual(sum(bool(f["forced_open"][0]) for f in frames), episode["params"]["d"])
        self.assertEqual(int(frames[-1]["recovery_index"][0]), result["recoveries"])
        verdict = admit(episode, result, frames)
        self.assertTrue(verdict["admitted"], verdict["reason"])


if __name__ == "__main__":
    unittest.main()
