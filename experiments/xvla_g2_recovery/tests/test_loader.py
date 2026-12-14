"""The loader: each chunk step's flag reaches the batch aligned with its action label, across variable-length episodes. Admission image.

Synthetic worlds test the logic (two sources, episodes of several lengths, the layout and the extras table replaced); the real sealed
G2 episodes test the alignment against the *recorded traces*, which are independent of the parquet columns the loader reads.
"""
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

_REAL = {}


def c():
    return importlib.import_module('experiments.xvla_g2_recovery.contract')


def forces():
    return importlib.import_module('experiments.xvla_g2_recovery.forces')


def mounted():
    return all((forces().ROOTS[s]/'dataset/meta/info.json').is_file() for s in ('g1', 'g2'))


LENGTHS = {'g1': (40, 35), 'g2': (45, 60, 38)}


class FakeDataset:
    """What LeRobot returns for a row: its own episode and frame, a 9-value state, a (30, 8) chunk and the row's own flags."""

    def __init__(self, lengths, flags, source):
        self.episode = np.repeat(np.arange(len(lengths)), lengths)
        self.frame = np.concatenate([np.arange(n) for n in lengths])
        self.flags, self.source, self.shift = flags, source, 0

    def __len__(self):
        return len(self.episode)

    def __getitem__(self, i):
        row = {'episode_index': torch.tensor(int(self.episode[i])+self.shift), 'frame_index': torch.tensor(int(self.frame[i])),
               'observation.state': torch.full((9,), float(i)), 'action': torch.arange(30*8, dtype=torch.float32).reshape(30, 8)+i}
        if self.source == 1:
            row['forced_open'], row['noise_burst'] = torch.tensor([bool(self.flags[0][i])]), torch.tensor([bool(self.flags[1][i])])
        return row


class FakeWorld(unittest.TestCase):
    def setUp(self):
        f = forces()
        stack = patch.multiple(f, EPISODES={'g1': 2, 'g2': 3}, TRAIN_EPISODES={'g1': 2, 'g2': 2}, layout=lambda sources=None: self.lay,
                               table=lambda: self.table)
        stack.start()
        self.addCleanup(stack.stop)
        self.lay = f.Layout(('g1', 'g2'), LENGTHS)
        rng = np.random.default_rng(0)
        self.table = rng.normal(size=(self.lay.rows, 8)).astype(np.float32)
        n = {'g1': sum(LENGTHS['g1']), 'g2': sum(LENGTHS['g2'])}
        self.flags = {0: (np.zeros(n['g1'], bool), np.zeros(n['g1'], bool)), 1: (rng.random(n['g2']) < .1, rng.random(n['g2']) < .1)}
        # a forced_open window at frames 10-15 of the first G2 episode and a noise burst at the first five frames of its second
        self.flags[1][0][:] = False
        self.flags[1][0][10:16] = True
        self.flags[1][1][:] = False
        self.flags[1][1][45:50] = True
        self.sets = {0: FakeDataset(LENGTHS['g1'], self.flags[0], 0), 1: FakeDataset(LENGTHS['g2'], self.flags[1], 1)}
        self.ds = c().JoinedDataset(self.sets, self.flags)


class AlignmentTests(FakeWorld):
    def test_every_chunk_steps_flag_is_the_datasets_flag_at_that_frame_for_every_complete_start(self):
        for source, lengths in ((0, LENGTHS['g1']), (1, LENGTHS['g2'])):
            for (_, row) in c().starts_from_lengths(lengths, source):
                item = self.ds[(source, row)]
                forced, noise = self.flags[source]
                for j in range(30):
                    self.assertEqual(bool(item['gripper_mask'][j]), bool(forced[row+j]), (source, row, j))
                    self.assertEqual(bool(item['joint_mask'][j]), bool(noise[row+j]), (source, row, j))

    def test_the_flags_of_the_window_appear_at_the_chunk_steps_that_cover_it(self):
        """Window at frames 10-15 of G2's first episode (45 frames, starts 0-15): a start at t sees it at steps 10-t..15-t, those in 0..29."""
        got = {t: np.flatnonzero(self.ds[(1, t)]['gripper_mask'].numpy()).tolist() for t in (0, 5, 10, 12, 15)}
        self.assertEqual(got, {0: [10, 11, 12, 13, 14, 15], 5: [5, 6, 7, 8, 9, 10], 10: [0, 1, 2, 3, 4, 5], 12: [0, 1, 2, 3], 15: [0]})

    def test_a_chunk_never_reads_the_next_episodes_flags(self):
        """G2's second episode has a burst at its frames 45-49 (global rows 90-94 of the source): the last start of the first
        episode (t = 15, frames 15..44) must not see it, though its flags sit right after in the table."""
        last = 45-30
        self.assertFalse(self.ds[(1, last)]['joint_mask'].any())
        self.assertTrue(self.flags[1][1][45:50].all())
        with self.assertRaisesRegex(ValueError, 'inside its episode'):
            self.ds[(1, last+1)]

    def test_the_flag_of_the_observation_frame_is_not_the_masks_first_step_by_accident(self):
        """The row's own `forced_open` is the observation frame's; `gripper_mask[0]` equals it only because step 0 is that frame."""
        item = self.ds[(1, 12)]
        self.assertTrue(bool(item['forced_open'][0]) and bool(item['gripper_mask'][0]))
        self.assertEqual(item['gripper_mask'].dtype, torch.bool)
        self.assertEqual(tuple(item['gripper_mask'].shape), (30,))

    def test_g1_rows_carry_all_false_masks_and_g2_rows_global_ids(self):
        item = self.ds[(0, 3)]
        self.assertFalse(item['gripper_mask'].any() or item['joint_mask'].any())
        self.assertEqual(int(item['episode_index']), 0)
        self.assertEqual(int(self.ds[(1, 0)]['episode_index']), 2)  # G2's first episode follows G1's two
        self.assertEqual(int(self.ds[(1, 45)]['episode_index']), 3)

    def test_the_state_is_the_nine_values_then_the_extras_of_the_global_row(self):
        item = self.ds[(1, 47)]  # G2 episode 1 frame 2: global row 75+47-... = source base + 47
        row = self.lay.global_row('g2', 47)
        self.assertEqual(item['observation.state'].shape, (17,))
        self.assertTrue(torch.equal(item['observation.state'][:9], torch.full((9,), 47.)))
        self.assertTrue(np.array_equal(item['observation.state'][9:].numpy(), self.table[row]))

    def test_a_row_that_is_not_at_its_sealed_position_is_refused(self):
        self.sets[1].shift = 1  # the dataset says episode 1 where the layout says 0
        with self.assertRaisesRegex(ValueError, 'sealed position'):
            self.ds[(1, 0)]
        self.sets[1].shift = 0
        original = self.sets[1].frame.copy()
        self.sets[1].frame[3] = 4
        with self.assertRaisesRegex(ValueError, 'sealed position'):
            self.ds[(1, 3)]
        self.sets[1].frame[:] = original

    def test_a_row_whose_own_flag_differs_from_the_flag_table_is_refused(self):
        wrong = self.flags[1][0].copy()
        wrong[12] = not wrong[12]
        self.ds.flags[1] = (wrong, self.flags[1][1])
        with self.assertRaisesRegex(ValueError, 'forced_open differs'):
            self.ds[(1, 12)]

    def test_a_dataset_and_its_flags_are_needed_for_every_active_source(self):
        with self.assertRaises(ValueError):
            c().JoinedDataset({0: self.sets[0]}, {0: self.flags[0]})
        with self.assertRaises(ValueError):
            c().JoinedDataset(self.sets, {0: self.flags[0]})
        self.assertEqual(len(self.ds), sum(map(sum, LENGTHS.values())))

    def test_collation_keeps_the_masks_per_row_and_the_policy_row_refuses_a_malformed_one(self):
        c_ = c()
        rows = [self.ds[(1, t)] for t in (0, 5, 10, 15)]
        for row in rows:  # the identity and instruction checks read the plan; the world here has none
            row['task'] = c_.INSTRUCTIONS[0]
            row['observation.images.image'] = row['observation.images.image2'] = torch.zeros(3, 512, 512)
            row['action_is_pad'] = torch.zeros(30, dtype=torch.bool)
        planned = tuple([c_.INSTRUCTIONS[0]]*5)
        with patch.object(c_, 'planned_instructions', return_value=planned), patch.object(c_, 'TRAIN', (0, 1, 2, 3, 4)):
            batch = c_.collate_rows(rows)
            self.assertEqual(tuple(batch['gripper_mask'].shape), (4, 30))
            self.assertEqual(batch['gripper_mask'][2].nonzero().flatten().tolist(), [0, 1, 2, 3, 4, 5])
            raw, joint, gripper = c_.split_masks(batch)
            self.assertNotIn('gripper_mask', raw)
            self.assertIs(gripper, batch['gripper_mask'])
            for key, bad in (('gripper_mask', torch.zeros(30)), ('joint_mask', torch.zeros(29, dtype=torch.bool)), ('joint_mask', None)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    c_.policy_row({**rows[0], key: bad}, True)
            missing = dict(rows[0])
            del missing['gripper_mask']
            with self.assertRaises(ValueError):
                c_.policy_row(missing, True)

    def test_check_masks_compares_the_batch_with_the_flag_tables(self):
        c_ = c()
        starts = [(1, 0), (1, 15), (0, 5), (1, 48)]
        batch = {'gripper_mask': torch.stack([self.ds[s]['gripper_mask'] for s in starts]),
                 'joint_mask': torch.stack([self.ds[s]['joint_mask'] for s in starts])}
        self.assertEqual(c_.check_masks(self.ds, starts, batch)['gripper_steps_masked'], 6+1)
        self.assertEqual(c_.check_masks(self.ds, starts, batch)['joint_steps_masked'], 2)  # frames 3-4 of the burst, steps 0-1
        batch['gripper_mask'][0, 0] = not batch['gripper_mask'][0, 0]
        with self.assertRaisesRegex(ValueError, 'not the flags'):
            c_.check_masks(self.ds, starts, batch)


class CensusTests(FakeWorld):
    def test_the_census_counts_flagged_frames_the_chunk_steps_they_fill_and_the_starts_that_contain_one(self):
        census = c().masking_census(self.flags)
        # G2's training episodes are the first two (45 and 60 frames), 16 + 31 complete starts; recomputed here by brute force
        starts = [row for _, row in c().starts_from_lengths(LENGTHS['g2'][:2], 1)]
        forced = self.flags[1][0]
        steps = sum(int(forced[t:t+30].sum()) for t in starts)
        touched = sum(bool(forced[t:t+30].any()) for t in starts)
        self.assertEqual(census['g2']['forced_open'], dict(frames=int(forced[:105].sum()), chunk_steps=steps, starts_touched=touched))
        self.assertEqual(census['g2']['complete_starts'], 16+31)
        self.assertEqual(census['g1']['forced_open'], dict(frames=0, chunk_steps=0, starts_touched=0))

    def test_flagged_rows_are_the_first_and_last_start_with_a_masked_step(self):
        picks = c().flagged_rows(self.ds, c().starts_from_lengths(LENGTHS['g1'], 0)+c().starts_from_lengths(LENGTHS['g2'][:2], 1))
        starts = [s for s in c().starts_from_lengths(LENGTHS['g2'][:2], 1)]
        covering = lambda flags: [s for s in starts if flags[s[1]:s[1]+30].any()]
        self.assertEqual([picks[0], picks[1]], [covering(self.flags[1][0])[0], covering(self.flags[1][0])[-1]])
        self.assertEqual([picks[2], picks[3]], [covering(self.flags[1][1])[0], covering(self.flags[1][1])[-1]])
        with self.assertRaisesRegex(ValueError, 'No complete start'):
            self.ds.flags[1] = (np.zeros_like(self.flags[1][0]), self.flags[1][1])
            c().flagged_rows(self.ds, c().starts_from_lengths(LENGTHS['g2'][:2], 1))


class ColumnTests(unittest.TestCase):
    def test_read_columns_gives_list_columns_as_rows_by_width_and_scalars_as_vectors(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            for k in (0, 1):  # two files, read in sorted order
                folder = Path(tmp)/'data'/'chunk-000'
                folder.mkdir(parents=True, exist_ok=True)
                pq.write_table(pa.table({'index': pa.array([3*k, 3*k+1, 3*k+2]), 'forced_open': pa.array([False, k == 1, True]),
                                         'action': pa.array([[1.*i, 2.*i] for i in range(3)], pa.list_(pa.float32()))}),
                               folder/f'file-{k:03d}.parquet')
            cols = c().read_columns(tmp, ['index', 'forced_open', 'action'])
        self.assertEqual(cols['index'].tolist(), list(range(6)))
        self.assertEqual(cols['forced_open'].tolist(), [False, False, True, False, True, True])
        self.assertEqual((cols['action'].shape, cols['action'].dtype), ((6, 2), np.float32))

    def test_verify_columns_refuses_every_misplaced_row(self):
        c_, f = c(), forces()
        with patch.object(f, 'TRAIN_EPISODES', {'g1': 2, 'g2': 2}), patch.object(f, 'EPISODES', {'g1': 2, 'g2': 3}):
            lay = f.Layout(('g1', 'g2'), LENGTHS)
            with patch.object(f, 'layout', return_value=lay):
                lengths = np.array(LENGTHS['g2'])
                episode = np.repeat(np.arange(3), lengths)
                good = dict(index=np.arange(143), episode_index=episode, frame_index=np.concatenate([np.arange(n) for n in lengths]),
                            task_index=np.array([4, 5, 6])[episode])
                c_.verify_columns('g2', good, [4, 5, 6])
                for key in good:
                    bad = {k: v.copy() for k, v in good.items()}
                    bad[key][50] += 1
                    with self.subTest(column=key), self.assertRaisesRegex(ValueError, 'membership'):
                        c_.verify_columns('g2', bad, [4, 5, 6])
                with self.assertRaises(ValueError):
                    c_.verify_columns('g2', {k: v[:-1] for k, v in good.items()}, [4, 5, 6])
                with self.assertRaises(ValueError):
                    c_.verify_columns('g2', good, [4, 5, 7])

    def test_the_dataset_flags_must_equal_the_sealed_traces(self):
        c_ = c()
        lengths = (4, 3)
        flags = (np.array([0, 1, 1, 0, 0, 0, 1], bool), np.array([0, 0, 0, 0, 1, 1, 0], bool))
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp)/'episodes').mkdir()
            for i, (a, b) in enumerate(((slice(0, 4), slice(0, 4)), (slice(4, 7), slice(4, 7)))):
                np.savez(Path(tmp)/'episodes'/f'episode_{i:04d}.npz', forced_open=flags[0][a], noise_burst=flags[1][b])
            c_.check_flags_against_traces(tmp, lengths, flags)
            wrong = (flags[0].copy(), flags[1].copy())
            wrong[1][5] = False
            with self.assertRaisesRegex(ValueError, 'differ from the sealed trace'):
                c_.check_flags_against_traces(tmp, lengths, wrong)


def real_world():
    """The joined dataset on the real sealed data, once per process."""
    if 'world' not in _REAL:
        _REAL['world'] = c().load_data()
    return _REAL['world']


def trace(source_root, episode):
    with np.load(Path(source_root)/'episodes'/f'episode_{episode:04d}.npz', allow_pickle=False) as stored:
        return {k: stored[k] for k in ('forced_open', 'noise_burst', 'applied_action')}


class RealG2AlignmentTests(unittest.TestCase):
    """Real sealed G2 episodes: a `drop` episode with a forced_open window and a `noise` episode with bursts, read through LeRobot's
    video decoder and compared with the sealed traces."""

    def setUp(self):
        if not mounted():
            self.skipTest('sealed datasets not mounted')
        self.f, self.c = forces(), c()
        self.ds, self.starts, _ = real_world()
        self.root = self.f.ROOTS['g2']
        plan = json.loads((self.root/'plan.json').read_text())
        self.kinds = [e['kind'] for e in plan['episodes']]

    def episode_with(self, kind, key):
        for episode in range(1080):
            if self.kinds[episode] == kind and trace(self.root, episode)[key].any():
                return episode
        self.fail(f'no {kind} training episode with {key}')

    def check_episode(self, episode, key, mask_key, other_mask_key):
        lengths = self.f.episode_lengths('g2')
        base = sum(lengths[:episode])
        length = lengths[episode]
        flags = trace(self.root, episode)[key]
        positions = np.flatnonzero(flags)
        first, last = int(positions[0]), int(positions[-1])
        # starts whose chunk ends just before the window, overlaps its first step, sits inside it, and starts after its last step
        candidates = {max(0, first-30), max(0, first-29), max(0, first-3), first, (first+last)//2, last, min(last+1, length-30)}
        checked = 0
        for t in sorted(t for t in candidates if t <= length-30):
            item = self.ds[(1, base+t)]
            expected = flags[t:t+30]
            self.assertEqual(item[mask_key].tolist(), expected.tolist(), (episode, t))
            self.assertFalse(item[other_mask_key].any(), 'the other flag must stay clear in this episode')
            self.assertEqual(bool(item[key]), bool(flags[t]))  # the observation frame's own flag
            self.assertEqual(int(item['episode_index']), 3000+episode)
            checked += int(expected.any())
        self.assertGreaterEqual(checked, 2, 'the sampled starts must include chunks that contain masked steps')

    def test_a_forced_open_window_reaches_gripper_mask_at_the_steps_it_covers(self):
        episode = self.episode_with('drop', 'forced_open')
        self.check_episode(episode, 'forced_open', 'gripper_mask', 'joint_mask')

    def test_noise_bursts_reach_joint_mask_at_the_steps_they_cover(self):
        episode = self.episode_with('noise', 'noise_burst')
        self.check_episode(episode, 'noise_burst', 'joint_mask', 'gripper_mask')

    def test_the_chunk_step_j_flag_belongs_to_the_label_action_j_of_the_same_frame(self):
        """Step j's flag and step j's action are the same dataset row t+j: the dataset action column at t+j equals the chunk's step j."""
        episode = self.episode_with('drop', 'forced_open')
        lengths = self.f.episode_lengths('g2')
        base = sum(lengths[:episode])
        flags = trace(self.root, episode)['forced_open']
        t = max(0, int(np.flatnonzero(flags)[0])-4)
        item = self.ds[(1, base+t)]
        actions = self.c.read_columns(self.root/'dataset', ['action'])['action']
        np.testing.assert_array_equal(item['action'].numpy(), actions[base+t:base+t+30])
        self.assertEqual(item['gripper_mask'].tolist(), flags[t:t+30].tolist())

    def test_every_g1_row_has_clear_masks_and_the_union_loader_serves_both_sources(self):
        g1 = self.ds[(0, 1220370)]
        self.assertFalse(g1['gripper_mask'].any() or g1['joint_mask'].any())
        self.assertEqual(int(g1['episode_index']), 2699)

    def test_the_census_agrees_with_the_traces(self):
        census = self.c.masking_census(self.ds.flags)['g2']
        lengths = self.f.episode_lengths('g2')
        frames = sum(int(trace(self.root, e)['forced_open'].sum()) for e in range(1080))
        noise = sum(int(trace(self.root, e)['noise_burst'].sum()) for e in range(1080))
        self.assertEqual((census['forced_open']['frames'], census['noise_burst']['frames']), (frames, noise))
        self.assertEqual(census['training_frames'], sum(lengths[:1080]))
        self.assertGreater(frames, 0)
        self.assertGreater(noise, 0)


if __name__ == '__main__':
    unittest.main()
