"""Train/rollout parity of A4's 17-value state on sealed G2 and G1 episodes. Robosuite image, CPU (OSMesa renders every tick); no policy.

G0's own rollout loop (`gen_eval.rollout.run`, the loop every trial runs) is driven by the recorded APPLIED actions of sealed episodes, in the
scene rebuilt from the plan with `gen_scene.compose`. The state it hands the policy at every tick must equal, byte for byte, the row the
training loader builds for that frame (`contract.joined_state`: the sealed dataset's nine joint values and the union's standardised extras,
global episode id and frame), and the normalised, padded proprio tensor must equal the one the training processors build.

The bin the rollout is told to fill is the wrong one, so the episode never ends early and every recorded tick runs. A G2 episode carries events the
loop does not know: the applied actions already hold a `drop`'s forced-open window and a noise burst's offsets (the physics receives them as
recorded), and a `move`'s teleport is replayed by a stand-in for G0's `Disturbance` that fires once at the recorded tick with the recorded
target (`gen_g2_data.expert.teleport` is G0's teleport). Each test proves the rollout reproduces the sealed trajectory before it compares states.

Episodes (slots chosen from the sealed journal, first attempt, no substitution): a `drop` (the target is dropped from the hand: forced-open window),
a `move` (teleport after tick 0), a noise episode (bursts), and one of G1's (2155, dark, three distractors).

Runs only in the robosuite image (MuJoCo 3.4.0, the one the episodes were collected in): in another image the module skips; in the robosuite image
it fails on a missing mount (`outputs/gen_g1_data`, `outputs/gen_g2_data`, `outputs/props_p2_data`, `outputs/vla_inputs_signals`,
`outputs/vla_inputs_eval`, `.cache/gen_textures`, `.cache/xvla_trial/bundle`).
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import mujoco
import numpy as np
import torch

from experiments.gen_g2_data.record import MUJOCO_VERSION

if mujoco.__version__ != MUJOCO_VERSION:
    raise unittest.SkipTest(f"runs only in the robosuite image (MuJoCo {MUJOCO_VERSION}); this is MuJoCo {mujoco.__version__}")

G2_EPISODES = {"drop": 2, "move": 432, "noise": 864}
G1_EPISODE = 2155
TICKS = (0, 120, 260, 400)


def modules():
    from experiments.gen_g1_data import plan as g1_plan
    from experiments.gen_g2_data import plan as g2_plan
    from experiments.vla_inputs_arm_xvla_g2 import adapter
    from experiments.xvla_g2_recovery import contract, forces
    return g1_plan, g2_plan, adapter, contract, forces


def mounted():
    forces = modules()[4]
    return all((forces.ROOTS[s] / name).exists() for s in forces.SOURCE_NAMES for name in ("seal.json", "episodes", "dataset"))


def sealed_rows(source, index):
    """The sealed dataset's (action, state) rows of one episode, float32 (the files the trainer reads)."""
    import pyarrow.parquet as pq
    forces = modules()[4]
    root = forces.ROOTS[source] / "dataset"
    rows = [r for path in sorted((root / "meta/episodes").rglob("*.parquet")) for r in pq.read_table(path).to_pylist()
            if r["episode_index"] == index]
    if len(rows) != 1:
        raise ValueError(f"{source} episode {index} is not in the sealed dataset exactly once")
    path = root / f"data/chunk-{rows[0]['data/chunk_index']:03d}/file-{rows[0]['data/file_index']:03d}.parquet"
    table = pq.read_table(path, columns=["episode_index", "frame_index", "action", "observation.state"]).to_pandas()
    table = table[table["episode_index"] == index].sort_values("frame_index")
    if table["frame_index"].tolist() != list(range(rows[0]["length"])):
        raise ValueError(f"{source} episode {index}: frame_index is not 0..length-1")
    return np.stack(table["action"].to_numpy()).astype(np.float32), np.stack(table["observation.state"].to_numpy()).astype(np.float32)


class ReplayPolicy:
    """Plays the recorded actions and keeps the observations it was given, exactly as the rollout built them."""
    name = "replay"

    def __init__(self, actions):
        self.actions, self.observations, self.calls = actions, [], 0

    def reset(self):
        self.calls = 0

    def act(self, obs):
        self.observations.append({"state": obs["state"].copy(), "instruction": obs["instruction"]})
        action = self.actions[self.calls]
        self.calls += 1
        return action.copy()


def replay_events(teleports):
    """A stand-in for `gen_eval.disturbance.Disturbance` that replays recorded teleports ({tick: xy}) and forces nothing:
    forced-open windows are already in the applied actions it is fed."""
    from experiments.gen_eval.disturbance import Disturbance

    class Replay(Disturbance):
        def __init__(self, condition):
            super().__init__(condition)
            self.kind = "replay"

        def move_due(self, tick, grasp_xy, target_xy):
            if tick in teleports and not self.fired:
                self.move_to = teleports[tick]
                return True
            return False

        def drop_due(self, tick, target_z, start_z):
            return False

        def forced_open(self, tick):
            return False

    return Replay


def load_g2(slot):
    """(plan slot with the draw it was collected with, sealed trace arrays, (label, state) dataset rows)."""
    g1_plan, g2_plan, adapter, contract, forces = modules()
    plan = json.loads((forces.ROOTS["g2"] / "plan.json").read_text())["episodes"][slot]
    with np.load(forces.ROOTS["g2"] / "episodes" / f"episode_{slot:04d}.npz", allow_pickle=False) as npz:
        sealed = {key: npz[key] for key in npz.files}
    plan = dict(plan, home_pose_jitter_deg=[float(x) for x in sealed["home_pose_jitter_deg"]])
    label, state = sealed_rows("g2", slot)
    np.testing.assert_array_equal(label, sealed["label_action"])
    return plan, sealed, label, state


def load_g1(index):
    g1_plan, g2_plan, adapter, contract, forces = modules()
    plan = json.loads((forces.ROOTS["g1"] / "plan.json").read_text())["episodes"][index]
    with np.load(forces.ROOTS["g1"] / "episodes" / f"episode_{index:04d}.npz", allow_pickle=False) as npz:
        sealed = {key: npz[key] for key in ("qpos", "initial_state", "ctrl")}
        # a retried attempt drew its own home pose; the sealed episode records the one it was collected with
        plan = dict(plan, home_pose_jitter_deg=[float(x) for x in npz["home_pose_jitter_deg"]])
    action, state = sealed_rows("g1", index)
    sealed["applied_action"] = action
    return plan, sealed, action, state


def rollout_states(source, index):
    """Run one sealed episode through G0's rollout loop with the recorded applied actions and teleport."""
    import mujoco
    from data_collection.benchmark import capture_state
    from experiments.gen_eval import rollout, scenes
    g1_plan, g2_plan, adapter, contract, forces = modules()
    if source == "g1":
        plan, sealed, label, state = load_g1(index)
        condition, teleports, global_id, prop_names = g1_plan.condition_of(plan), {}, index, []
    else:
        plan, sealed, label, state = load_g2(index)
        condition, global_id = g2_plan.condition_of(plan), 3000 + index
        teleports = {int(sealed["teleport_tick"]): tuple(float(v) for v in sealed["teleport_xy"])} if int(sealed["teleport_tick"]) >= 0 else {}
        with np.load(forces.ROOTS["g2"] / "signals" / f"episode_{index:04d}.npz", allow_pickle=False) as stored:
            prop_names = stored["prop_names"].tolist()
    model, data, resolved = scenes.restore(plan, condition)
    if not np.array_equal(capture_state(model, data), sealed["initial_state"]):
        raise ValueError(f"{source} episode {index}: the rebuilt scene is not the sealed initial state")
    frames = len(label)
    wrong_bin = "orange" if plan["bin"] == "blue" else "blue"
    trial = dict(ordinal=1, layout_id=plan["layout_id"], tier="parity", seed=plan["seed"], seed_index=0, object=plan["object"],
                 bin=wrong_bin, instruction=plan["instruction"], max_ticks=frames, condition=condition.to_dict(), axis="nominal",
                 level="nominal", kind="trained")
    policy = ReplayPolicy(sealed["applied_action"])
    with tempfile.TemporaryDirectory() as folder, mujoco.Renderer(model, height=512, width=512) as renderer, \
            mock.patch.object(rollout, "Disturbance", replay_events(teleports)):
        result = rollout.run(policy, adapter.state_g2, model, data, resolved, renderer, trial, Path(folder), condition)
        with np.load(Path(folder) / "trace.npz") as trace:
            arrays = {key: trace[key] for key in trace.files}
    return dict(result=result, trace=arrays, observations=policy.observations, sealed=sealed, label=label, state=state, plan=plan,
                global_id=global_id, frames=frames, teleports=teleports, source=source, index=index, prop_names=prop_names)


def training_row(run, tick):
    return modules()[3].joined_state(torch.from_numpy(run["state"][tick]), run["global_id"], tick).numpy()


class ParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert mounted(), "the sealed G1 and G2 datasets are not mounted (outputs/gen_g1_data, outputs/gen_g2_data)"
        cls.g1_plan, cls.g2_plan, cls.adapter, cls.c, cls.f = modules()
        cls.runs = {name: rollout_states("g2", slot) for name, slot in G2_EPISODES.items()}
        cls.runs["g1"] = rollout_states("g1", G1_EPISODE)
        cls.raw = cls.f.load_raw(verify=False)

    def raw_rows(self, run):
        lay = self.raw["layout"]
        start = int(lay.offsets[run["global_id"]])
        return self.raw["values"][start:start + run["frames"]]

    def test_every_tick_runs_and_the_rollout_reproduces_the_sealed_trajectory(self):
        for name, run in self.runs.items():
            self.assertEqual(run["result"]["ticks"], run["frames"], name)
            self.assertEqual(run["result"]["outcome"], "timeout", name)
            np.testing.assert_array_equal(run["trace"]["state"][:, :9], run["sealed"]["qpos"][:, :9], err_msg=name)
            np.testing.assert_array_equal(run["trace"]["applied_action"], run["sealed"]["applied_action"], err_msg=name)
            if name != "g1":
                # every prop is where the recording has it at every tick: a teleport or a drop that went wrong shows here
                order = [*run["prop_names"], *run["sealed"]["primitives"].tolist()]
                for column, prop in enumerate(run["result"]["names"]):
                    np.testing.assert_array_equal(run["trace"]["props_xyz"][:, column], run["sealed"]["props_pose"][:, order.index(prop), :3],
                                                  err_msg=f"{name} {prop}")

    def test_the_episodes_contain_what_they_are_chosen_for(self):
        drop, move, noise = (self.runs[k] for k in ("drop", "move", "noise"))
        forced = drop["sealed"]["forced_open"]
        self.assertGreaterEqual(int(forced.sum()), 5)
        self.assertTrue((drop["sealed"]["applied_action"][forced, 7] != drop["label"][forced, 7]).all())
        self.assertEqual(len(move["teleports"]), 1)
        self.assertGreater(next(iter(move["teleports"])), 0)
        self.assertGreater(int(noise["sealed"]["noise_burst"].sum()), 0)
        burst = noise["sealed"]["noise_burst"]
        self.assertTrue((noise["sealed"]["applied_action"][burst, :7] != noise["label"][burst, :7]).any())
        self.assertEqual(self.runs["g1"]["frames"], 452)
        for name in ("drop", "move", "noise"):
            self.assertEqual(self.runs[name]["sealed"]["kind"].item(), name)

    def test_the_state_the_policy_is_given_equals_the_training_row_byte_for_byte_at_every_frame(self):
        for name, run in self.runs.items():
            given = np.stack([o["state"] for o in run["observations"]])
            self.assertEqual(given.shape, (run["frames"], 17), name)
            for tick in range(run["frames"]):
                live = np.asarray(given[tick], dtype=np.float32)
                self.assertEqual(live.tobytes(), training_row(run, tick).tobytes(), (name, tick))

    def test_the_trace_records_what_the_policy_was_given(self):
        for name, run in self.runs.items():
            np.testing.assert_array_equal(run["trace"]["state"], np.stack([o["state"] for o in run["observations"]]), err_msg=name)

    def test_the_nine_joint_values_are_the_sealed_state_and_the_rest_are_the_unions_standardised_signals(self):
        k = self.f.constants()
        for name, run in self.runs.items():
            live = run["trace"]["state"]
            np.testing.assert_array_equal(live[:, :9].astype(np.float32), run["state"], err_msg=name)
            expected = ((np.clip(self.raw_rows(run), k["low"], k["high"]) - k["mean"]) / k["std"]).astype(np.float32)
            self.assertEqual(live[:, 9:].astype(np.float32).tobytes(), expected.tobytes(), name)

    def test_the_rollouts_signals_are_the_sealed_ones_before_the_clip(self):
        for name, run in self.runs.items():
            np.testing.assert_array_equal(np.concatenate([run["trace"]["wrist_wrench"], run["trace"]["finger_force"]], axis=1),
                                          self.raw_rows(run), err_msg=name)

    def test_some_frames_are_clipped_so_the_clip_is_part_of_what_is_proven(self):
        k = self.f.constants()
        clipped = {name: int(((self.raw_rows(run) < k["low"]) | (self.raw_rows(run) > k["high"])).any(axis=1).sum())
                   for name, run in self.runs.items()}
        self.assertGreater(sum(clipped.values()), 0, clipped)

    def test_g1s_constants_would_not_have_matched_a_g2_episode(self):
        """The union's constants are not G1's (spec U5): the same raw rows standardised with G1's differ, and the arm used the union's."""
        with self.f.profile(["g1"]):
            g1 = self.f.constants()
        union = self.f.constants()
        self.assertEqual(self.f.constants_digest(union), self.f.CONSTANTS_SHA256)
        self.assertEqual(self.f.constants_digest(g1), self.f.G1_CONSTANTS_SHA256)
        run = self.runs["drop"]
        mine = run["trace"]["state"][:, 9:].astype(np.float32)
        theirs = self.f.standardise(self.raw_rows(run), g1)
        self.assertNotEqual(mine.tobytes(), theirs.tobytes())


class PolicyInputParityTests(unittest.TestCase):
    """The normalised, padded tensor the policy receives, not only the raw concatenation."""

    @classmethod
    def setUpClass(cls):
        assert mounted(), "the sealed G1 and G2 datasets are not mounted (outputs/gen_g1_data, outputs/gen_g2_data)"
        cls.g1_plan, cls.g2_plan, cls.adapter, cls.c, cls.f = modules()
        assert (cls.c.CACHE / "tokenizer").exists(), "the base bundle is not mounted at .cache/xvla_trial/bundle"
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
        from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
        config = cls.c.make_config("cpu")
        cls.policy = XVLAPolicy.__new__(XVLAPolicy)
        torch.nn.Module.__init__(cls.policy)
        cls.policy.config, cls.policy.model = config, SimpleNamespace(dim_proprio=20, dim_action=20)
        cls.pre, _ = make_xvla_pre_post_processors(config, {"action": {"mean": torch.zeros(8), "std": torch.ones(8)}})
        cls.rolled = rollout_states("g2", G2_EPISODES["drop"])

    def rollout_proprio(self, tick):
        """What `XVLAG2Adapter.act` hands the processors for the state the rollout built, then what the policy builds from it."""
        from experiments.xvla_props_p2_eval import protocol
        c = self.c
        instruction = c.planned_instructions()[self.rolled["global_id"]]
        frame = {"observation.state": torch.tensor(self.rolled["observations"][tick]["state"], dtype=torch.float32), "task": instruction,
                 **{key: torch.zeros(3, 512, 512) for key in c.CAMERAS}}
        with protocol.eval_instruction(instruction):
            batch = self.pre(c.observation(frame))
        return self.policy._build_model_inputs(batch)["proprio"]

    def test_the_normalised_and_padded_proprio_is_identical_in_training_and_rollout(self):
        c, gid = self.c, self.rolled["global_id"]
        rows = [{"episode_index": torch.tensor(gid), "task": c.planned_instructions()[gid],
                 "observation.state": c.joined_state(torch.from_numpy(self.rolled["state"][tick]), gid, tick),
                 **{key: torch.zeros(3, 512, 512) for key in c.CAMERAS},
                 "action": torch.zeros(30, 8), "action_is_pad": torch.zeros(30, dtype=torch.bool),
                 **{key: torch.zeros(30, dtype=torch.bool) for key in c.MASK_KEYS}} for tick in TICKS]
        batch, _, _ = c.split_masks(c.collate_rows(rows))
        trained = self.policy._build_model_inputs(self.pre(batch))["proprio"]
        self.assertEqual(tuple(trained.shape), (4, 20))
        for k, tick in enumerate(TICKS):
            live = self.rollout_proprio(tick)
            self.assertEqual(live.numpy().tobytes(), trained[k:k + 1].numpy().tobytes(), tick)
            self.assertEqual(torch.count_nonzero(live[:, 17:]).item(), 0)
            self.assertGreater(torch.count_nonzero(live[:, 9:17]).item(), 0)

    def test_a_nine_value_state_is_not_accepted_by_the_rollout_check(self):
        c = self.c
        frame = {"observation.state": torch.zeros(9), "task": c.planned_instructions()[self.rolled["global_id"]],
                 **{key: torch.zeros(3, 512, 512) for key in c.CAMERAS}}
        from experiments.xvla_props_p2_eval import protocol
        with protocol.eval_instruction(frame["task"]), self.assertRaises(ValueError):
            c.observation(frame)


if __name__ == "__main__":
    unittest.main()
