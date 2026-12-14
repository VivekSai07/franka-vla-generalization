"""The 8 extra state values of G2: both sealed signals sets, the clip and the standardisation. Pure numpy; admission image.

Structure, split, seals and constants are tested on a small fake pair of sealed trees (G1's episodes of one length, G2's of several)
built in a temp directory with the module's size constants, roots, records and pins patched, so those tests never need the real
data. The real signals are tested separately and skipped when the sealed datasets are not mounted.
"""
import functools
import hashlib
import importlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

G1_FRAMES_SMALL = 20
G2_LENGTHS_SMALL = (40, 33, 50)
TRAIN_SMALL = {'g1': 2, 'g2': 2}
EPISODES_SMALL = {'g1': 3, 'g2': 3}
_REAL = {}


def forces():
    return importlib.import_module('experiments.xvla_g2_recovery.forces')


def mounted():
    f = forces()
    return all((f.ROOTS[s]/'seal.json').is_file() and (f.ROOTS[s]/'signals').is_dir() for s in f.SOURCE_NAMES)


def real_derived(sources=('g1', 'g2')):
    """(raw, constants) derived once per process from the real sealed signals, seals verified."""
    if sources not in _REAL:
        _REAL[sources] = forces().derived(sources)
    return _REAL[sources]


def fake_arrays(index, split, frames, big=None):
    rng = np.random.default_rng(1000+index+frames)
    big = split == 'validation' if big is None else big  # extremes that must never reach the constants
    return {'episode_index': np.array(index), 'frame_index': np.arange(frames),
            'wrist_wrench': np.full((frames, 6), 1e6) if big else rng.normal(index, 5., (frames, 6)),
            'finger_force': np.full((frames, 2), 1e6) if big else rng.normal(-index, 3., (frames, 2)),
            'target_box': np.zeros((frames, 2, 5)), 'props_box': np.zeros((frames, 1, 2, 5)),
            'prop_names': np.array(['lemon']), 'segment': np.zeros(frames, dtype=np.int8),
            'phase_index': np.zeros(frames, dtype=np.int64), 'object': np.array('lemon'), 'split': np.array(split)}


def build_fake(root, source):
    lengths = (G1_FRAMES_SMALL,)*EPISODES_SMALL['g1'] if source == 'g1' else G2_LENGTHS_SMALL
    (root/'signals').mkdir(parents=True)
    for index, frames in enumerate(lengths):
        np.savez(root/'signals'/f'episode_{index:04d}.npz',
                 **fake_arrays(index, 'train' if index < TRAIN_SMALL[source] else 'validation', frames))
    if source == 'g2':
        lines = [{'slot': i, 'attempt': 0, 'admitted': False, 'frames': 1} for i in range(2)]  # rejected attempts are ignored
        for i, frames in enumerate(lengths):
            lines.append({'slot': i, 'attempt': 1, 'admitted': True, 'frames': frames})
        (root/'journal.jsonl').write_text(''.join(json.dumps(line)+'\n' for line in lines))
    seal = {'fingerprint': source[-1]*64, 'plan_sha256': 'a'*64, 'episodes': EPISODES_SMALL[source]}
    (root/'seal.json').write_text(json.dumps(seal))
    return seal


def rewrite_episode(root, index, **changes):
    path = root/'signals'/f'episode_{index:04d}.npz'
    with np.load(path, allow_pickle=False) as stored:
        arrays = {key: stored[key] for key in stored.files}
    arrays.update(changes)
    path.unlink()
    np.savez(path, **arrays)


class FakeSealedCase(unittest.TestCase):
    """`forces` pointed at a small fake pair of sealed signals trees for the duration of one test."""

    def setUp(self):
        self.f = f = forces()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.roots = {s: Path(tmp.name)/s for s in f.SOURCE_NAMES}
        self.seals = {s: build_fake(self.roots[s], s) for s in f.SOURCE_NAMES}
        for name in ('_layout', '_loaded'):  # private caches: neither read nor wipe the ones holding the real data
            patcher = patch.object(f, name, functools.lru_cache(maxsize=4)(getattr(f, name).__wrapped__))
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch.multiple(f, EPISODES=EPISODES_SMALL, TRAIN_EPISODES=TRAIN_SMALL, G1_FRAMES=G1_FRAMES_SMALL,
                                 ROOTS=self.roots, SEAL_RECORDS=self.seals, G2_FRAMES=sum(G2_LENGTHS_SMALL),
                                 G2_LENGTHS_SHA256=f.lengths_digest(G2_LENGTHS_SMALL))
        patcher.start()
        self.addCleanup(patcher.stop)

    def pin(self):
        """Pin the constants derived from the fake trees, as `CONSTANTS_SHA256` pins the real ones."""
        pins = {('g1', 'g2'): self.f.constants_digest(self.f.derived(('g1', 'g2'))[1]),
                ('g1',): self.f.constants_digest(self.f.derived(('g1',))[1])}
        patcher = patch.object(self.f, 'pinned_constants', return_value=pins)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.f._loaded.cache_clear()
        return pins

    def train_rows(self):
        out = []
        for source, lengths in (('g1', (G1_FRAMES_SMALL,)*3), ('g2', G2_LENGTHS_SMALL)):
            for i in range(TRAIN_SMALL[source]):
                a = fake_arrays(i, 'train', lengths[i])
                out.append(np.concatenate([a['wrist_wrench'], a['finger_force']], axis=1))
        return np.concatenate(out)


class LayoutTests(FakeSealedCase):
    def test_the_layout_is_g1_then_g2_with_each_episodes_own_length(self):
        lay = self.f.layout()
        self.assertEqual(list(lay.lengths), [20, 20, 20, 40, 33, 50])
        self.assertEqual(lay.rows, 60+123)
        self.assertEqual((lay.episode_base, lay.source_base), ({'g1': 0, 'g2': 3}, {'g1': 0, 'g2': 60}))
        self.assertEqual(list(lay.train_episode), [True, True, False, True, True, False])
        self.assertEqual(int(lay.train_rows.sum()), 40+73)

    def test_locate_maps_every_row_to_its_episode_and_frame_across_variable_lengths(self):
        lay = self.f.layout()
        seen = [lay.locate(row) for row in range(lay.rows)]
        expected = [(e, f) for e, length in enumerate(lay.lengths) for f in range(length)]
        self.assertEqual(seen, expected)
        with self.assertRaises(ValueError):
            lay.locate(lay.rows)
        self.assertEqual(lay.global_row('g2', 5), 65)
        with self.assertRaises(ValueError):
            lay.global_row('g2', sum(G2_LENGTHS_SMALL))

    def test_the_lengths_come_from_the_admitted_journal_lines_and_are_pinned(self):
        self.assertEqual(self.f.episode_lengths('g2'), G2_LENGTHS_SMALL)
        with patch.object(self.f, 'G2_LENGTHS_SHA256', '0'*64), self.assertRaisesRegex(ValueError, 'pinned'):
            self.f.episode_lengths('g2')
        journal = self.roots['g2']/'journal.jsonl'
        lines = journal.read_text().splitlines()
        for bad in (lines[:-1], lines+[lines[-1]], lines[:2]+lines[3:]):  # a missing, a duplicated, an unadmitted slot
            journal.write_text(''.join(line+'\n' for line in bad))
            with self.subTest(lines=len(bad)), self.assertRaisesRegex(ValueError, 'every slot exactly once'):
                self.f.episode_lengths('g2')

    def test_profile_narrows_and_restores_even_when_the_body_raises(self):
        self.assertEqual(self.f.ACTIVE, ['g1', 'g2'])
        with self.f.profile(['g1']):
            self.assertEqual(self.f.layout().rows, 60)
        self.assertEqual(self.f.ACTIVE, ['g1', 'g2'])
        with self.assertRaises(RuntimeError), self.f.profile(['g1']):
            raise RuntimeError
        self.assertEqual(self.f.ACTIVE, ['g1', 'g2'])
        for bad in ([], ['g2', 'g1'], ['g3'], ['g1', 'g1']):
            with self.subTest(bad=bad), self.assertRaises(ValueError), self.f.profile(bad):
                pass


class LoadTests(FakeSealedCase):
    def test_every_episode_and_frame_is_present_once_in_union_order(self):
        raw = self.f.load_raw()
        self.assertEqual(raw['values'].shape, (183, 8))
        first = fake_arrays(0, 'train', 20)
        self.assertTrue(np.array_equal(raw['values'][:20, :6], first['wrist_wrench']))
        g2_second = fake_arrays(1, 'train', 33)
        self.assertTrue(np.array_equal(raw['values'][60+40:60+73, 6:], g2_second['finger_force']))
        self.assertTrue(np.array_equal(raw['train'], self.f.layout().train_rows))

    def test_every_structural_defect_is_refused_in_each_source(self):
        for source in ('g1', 'g2'):
            n = G1_FRAMES_SMALL if source == 'g1' else G2_LENGTHS_SMALL[1]  # episode 1's length
            cases = {
                'missing': lambda root: (root/'signals'/'episode_0001.npz').unlink(),
                'unexpected': lambda root: (root/'signals'/'episode_0009.npz').write_bytes(b'x'),
                'short': lambda root: rewrite_episode(root, 1, **fake_arrays(1, 'train', n-1)),
                'long': lambda root: rewrite_episode(root, 1, **fake_arrays(1, 'train', n+1)),
                'shifted': lambda root: rewrite_episode(root, 1, frame_index=np.arange(1, n+1)),
                'nonfinite': lambda root: rewrite_episode(root, 1, wrist_wrench=np.full((n, 6), np.nan)),
                'wrong split': lambda root: rewrite_episode(root, 1, split=np.array('validation')),
                'wrong identity': lambda root: rewrite_episode(root, 1, episode_index=np.array(2)),
            }
            tree = self.roots[source]
            backup = {p.name: p.read_bytes() for p in (tree/'signals').iterdir()}
            for name, damage in cases.items():
                with self.subTest(defect=name, source=source):
                    self.f.load_raw()  # intact
                    try:
                        damage(tree)
                        with self.assertRaises((ValueError, OSError)):
                            self.f.load_raw()
                    finally:
                        for p in (tree/'signals').iterdir():
                            p.unlink()
                        for file, data in backup.items():
                            (tree/'signals'/file).write_bytes(data)

    def test_a_seal_that_is_not_the_pinned_record_is_refused_for_each_source_and_field(self):
        for source in ('g1', 'g2'):
            for key in self.seals[source]:
                with self.subTest(source=source, field=key):
                    (self.roots[source]/'seal.json').write_text(json.dumps({**self.seals[source], key: 'changed'}))
                    with self.assertRaisesRegex(ValueError, 'pinned sealed one'):
                        self.f.load_raw()
                    (self.roots[source]/'seal.json').write_text(json.dumps(self.seals[source]))

    def test_the_seals_are_checked_before_a_single_signal_file_is_read(self):
        (self.roots['g2']/'seal.json').write_text(json.dumps({**self.seals['g2'], 'fingerprint': 'x'}))
        with patch.object(np, 'load', side_effect=AssertionError('a signals file was read')):
            with self.assertRaisesRegex(ValueError, 'G2 dataset is not the pinned'):
                self.f.load_raw(('g2',))


class ConstantsTests(FakeSealedCase):
    def test_clip_bounds_mean_and_std_are_of_the_unions_clipped_training_rows_only(self):
        raw, k = self.f.derived()
        rows = self.train_rows()
        low, high = np.percentile(rows, 0.1, axis=0), np.percentile(rows, 99.9, axis=0)
        clipped = np.clip(rows, low, high)
        np.testing.assert_array_equal(k['low'], low)
        np.testing.assert_array_equal(k['high'], high)
        np.testing.assert_allclose(k['mean'], clipped.mean(0), rtol=1e-12)
        np.testing.assert_allclose(k['std'], clipped.std(0), rtol=1e-12)
        self.assertLess(abs(k['mean']).max(), 100)  # the 1e6 validation rows never reached them

    def test_both_sources_move_the_constants_and_the_g1_profile_uses_g1_alone(self):
        union = self.f.derived(('g1', 'g2'))[1]
        alone = self.f.derived(('g1',))[1]
        self.assertNotEqual(self.f.constants_digest(union), self.f.constants_digest(alone))
        rows = np.concatenate([np.concatenate([fake_arrays(i, 'train', 20)[k] for k in ('wrist_wrench', 'finger_force')], axis=1)
                               for i in range(2)])
        np.testing.assert_array_equal(alone['low'], np.percentile(rows, 0.1, axis=0))

    def test_the_constants_do_not_depend_on_the_order_of_the_rows(self):
        raw, k = self.f.derived()
        order = np.random.default_rng(5).permutation(len(raw['values']))
        again = self.f.derive_constants(raw['values'][order], raw['train'][order], *self.f.clip_bounds(raw['values'][order], raw['train'][order]))
        self.assertEqual(self.f.constants_digest(k), self.f.constants_digest(again))

    def test_a_digest_mismatch_is_refused_and_the_right_pin_passes(self):
        with self.assertRaisesRegex(ValueError, 'differ from the pinned'):
            self.f.constants()
        self.pin()
        self.assertEqual(set(self.f.constants()), {'low', 'high', 'mean', 'std'})
        with self.f.profile(['g1']):
            self.assertEqual(self.f.table().shape, (60, 8))
        self.assertEqual(self.f.table().shape, (183, 8))

    def test_extra_state_and_expected_extras_are_by_global_episode_and_row(self):
        self.pin()
        table = self.f.table()
        np.testing.assert_array_equal(self.f.extra_state(4, 7), table[60+40+7])  # G2's second episode, frame 7
        np.testing.assert_array_equal(self.f.expected_extras([0, 60, 182]), table[[0, 60, 182]])
        for episode, frame in ((6, 0), (3, 40), (4, 33), (-1, 0), (True, 0), (0, 20), (1.5, 0)):
            with self.subTest(episode=episode, frame=frame), self.assertRaises(ValueError):
                self.f.extra_state(episode, frame)
        with self.assertRaises(ValueError):
            self.f.expected_extras([183])

    def test_binding_records_both_seals_their_digests_the_lengths_and_the_constants(self):
        pins = self.pin()
        b = self.f.binding()
        self.assertEqual(b['seals'], self.seals)
        self.assertEqual(b['seal_sha256'], {s: hashlib.sha256((self.roots[s]/'seal.json').read_bytes()).hexdigest() for s in self.roots})
        self.assertEqual(b['constants_sha256'], pins[('g1', 'g2')])
        self.assertEqual(b['lengths_sha256']['g2'], self.f.lengths_digest(G2_LENGTHS_SMALL))
        self.assertEqual(b['sources'], ['g1', 'g2'])
        json.dumps(b)  # JSON types only: it is compared with a stored copy

    def test_clipping_rates_are_reported_per_split(self):
        self.pin()
        rates = self.f.clipping_rates()
        self.assertEqual((rates['train']['rows'], rates['validation']['rows']), (113, 70))
        self.assertGreater(max(rates['validation']['fraction_clipped']), 0.99)  # the huge validation rows are all clipped


class PureConstantsTests(unittest.TestCase):
    def test_derive_constants_refuses_bad_shapes_masks_and_bounds(self):
        f = forces()
        raw, train = np.random.default_rng(0).normal(size=(50, 8)), np.arange(50) < 40
        low, high = f.clip_bounds(raw, train)
        f.derive_constants(raw, train, low, high)
        for args in ((raw[:, :7], train, low, high), (raw, train[:10], low, high), (raw, np.zeros(50, bool), low, high),
                     (raw, train, high, low), (raw, train, low[:7], high), (raw, train, low*np.nan, high)):
            with self.subTest(), self.assertRaises(ValueError):
                f.derive_constants(*args)
        with self.assertRaises(ValueError):
            f.derive_constants(np.ones((50, 8)), train, np.zeros(8), np.ones(8)*2)  # no spread

    def test_standardise_clips_first_then_standardises_and_returns_float32(self):
        f = forces()
        k = dict(low=np.zeros(8), high=np.ones(8)*2, mean=np.ones(8), std=np.ones(8)*2)
        out = f.standardise(np.array([[-5., 0.5, 1, 2, 9, 1, 1, 1]]), k)
        self.assertEqual(out.dtype, np.float32)
        np.testing.assert_allclose(out[0], [-.5, -.25, 0, .5, .5, 0, 0, 0])
        for bad in (np.ones((2, 7)), np.full((1, 8), np.nan)):
            with self.assertRaises(ValueError):
                f.standardise(bad, k)


class RealSignalsTests(unittest.TestCase):
    def setUp(self):
        if not mounted():
            self.skipTest('sealed datasets not mounted')
        self.f = forces()

    def test_the_pinned_records_are_the_sealed_ones_and_the_lengths_the_pinned_ones(self):
        for source in self.f.SOURCE_NAMES:
            self.assertEqual(self.f.verify_seal(source), self.f.SEAL_RECORDS[source])
        lengths = self.f.episode_lengths('g2')
        self.assertEqual((len(lengths), sum(lengths), min(lengths), max(lengths)), (1200, 658764, 368, 964))

    def test_the_derived_union_constants_equal_the_pin_and_g1_alone_equals_g1s_own_pin(self):
        self.assertEqual(self.f.constants_digest(real_derived()[1]), self.f.CONSTANTS_SHA256)
        self.assertEqual(self.f.constants_digest(real_derived(('g1',))[1]), self.f.G1_CONSTANTS_SHA256)
        self.assertNotEqual(self.f.CONSTANTS_SHA256, self.f.G1_CONSTANTS_SHA256)  # "the data differs"

    def test_the_constants_come_from_g1s_2700_and_g2s_1080_training_episodes(self):
        raw = real_derived()[0]
        lay = raw['layout']
        self.assertEqual((int(lay.train_episode.sum()), int(raw['train'].sum())), (2700+1080, 1220400+592796))
        self.assertEqual(list(np.flatnonzero(~lay.train_episode)[[0, 299, 300, 419]]), [2700, 2999, 3000+1080, 3000+1199])

    def test_extra_state_is_the_clipped_standardised_signal_row_of_a_g2_frame(self):
        raw, k = real_derived()
        f = self.f
        with patch.object(f, '_loaded', return_value=(k, f.standardise(raw['values'], k))):
            lay = f.layout()
            episode, frame = 3000+500, 321  # a G2 training episode
            row = int(lay.offsets[episode])+frame
            np.testing.assert_array_equal(f.extra_state(episode, frame), f.standardise(raw['values'][row], k))
            self.assertEqual(lay.locate(row), (episode, frame))

    def test_the_g2_constants_are_not_g1s_the_union_moves_the_mean_and_std(self):
        k, k1 = real_derived()[1], real_derived(('g1',))[1]
        self.assertFalse(np.array_equal(k['std'], k1['std']))
        self.assertFalse(np.array_equal(k['mean'], k1['mean']))


if __name__ == '__main__':
    unittest.main()
