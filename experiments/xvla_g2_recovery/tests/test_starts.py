"""Complete chunk starts of variable-length episodes, and the budget derived from them (spec T1, T2). Admission image, CPU."""
import importlib
import json
import math
import re
import unittest
from pathlib import Path

import numpy as np

PACKAGE = Path(__file__).resolve().parents[1]


def c():
    return importlib.import_module('experiments.xvla_g2_recovery.contract')


def forces():
    return importlib.import_module('experiments.xvla_g2_recovery.forces')


def mounted():
    return all((forces().ROOTS[s]/'dataset/meta/info.json').is_file() for s in ('g1', 'g2'))


class StartsTests(unittest.TestCase):
    def test_starts_variable_length(self):
        """An episode of L frames gives L - 29 starts, in order, and none crosses into the next episode."""
        lengths = [30, 31, 452, 368, 964, 100]
        starts = c().starts_from_lengths(lengths, source=1, base=1000)
        self.assertEqual([len(range(l-29)) for l in lengths], [1, 2, 423, 339, 935, 71])
        self.assertEqual(len(starts), sum(l-29 for l in lengths))
        boundaries = np.concatenate([[0], np.cumsum(lengths)])+1000
        previous = None
        for source, row in starts:
            self.assertEqual(source, 1)
            episode = int(np.searchsorted(boundaries, row, side='right'))-1
            self.assertLessEqual(row+29, boundaries[episode+1]-1, 'a chunk crosses into the next episode')
            self.assertTrue(previous is None or row > previous)
            previous = row
        self.assertEqual(starts[0], (1, 1000))
        self.assertEqual(starts[1], (1, 1030))  # the second episode starts where the 30-frame first one ends
        for short in ([29], [452, 10]):
            with self.assertRaises(ValueError):
                c().starts_from_lengths(short)

    def test_g1_alone_gives_2700_times_423_starts(self):
        c_, f = c(), forces()
        with f.profile(['g1']):
            starts = c_.complete_starts()
        self.assertEqual(len(starts), 2700*423)
        self.assertEqual(len(starts), 1_142_100)
        self.assertEqual(starts[0], (0, 0))
        self.assertEqual(starts[422], (0, 422))
        self.assertEqual(starts[423], (0, 452))
        self.assertEqual(starts[-1], (0, 2699*452+422))

    def test_the_union_is_g1s_training_episodes_then_g2s(self):
        if not mounted():
            self.skipTest('sealed G2 journal not mounted')
        c_, f = c(), forces()
        starts = c_.complete_starts()
        self.assertEqual(len(starts), c_.COMPLETE_STARTS)
        self.assertEqual(c_.COMPLETE_STARTS, c_.STARTS_OF['g1']+c_.STARTS_OF['g2'])
        first_g2 = c_.STARTS_OF['g1']
        self.assertTrue(all(s == 0 for s, _ in starts[:first_g2]) and all(s == 1 for s, _ in starts[first_g2:]))
        lengths = f.episode_lengths('g2')
        self.assertEqual(starts[first_g2], (1, 0))
        self.assertEqual(starts[first_g2+lengths[0]-29], (1, lengths[0]))  # the second G2 episode begins at its own first row
        self.assertEqual(starts[-1], (1, sum(lengths[:1080])-30))  # the last training episode's last start; episodes 1080.. are validation

    def test_the_pinned_totals_are_recomputed_from_the_sealed_dataset_itself(self):
        """From the parquet `episode_index` column of each dataset, not from the journal or the pins."""
        if not mounted():
            self.skipTest('sealed datasets not mounted')
        c_, f = c(), forces()
        totals = {}
        for source in ('g1', 'g2'):
            episode = c_.read_columns(f.ROOTS[source]/'dataset', ['episode_index'])['episode_index']
            lengths = np.bincount(episode)
            self.assertEqual(len(lengths), f.EPISODES[source])
            train = lengths[:f.TRAIN_EPISODES[source]]
            totals[source] = (int(train.sum()), int((train-29).sum()), int(lengths.sum()))
        self.assertEqual({s: totals[s][0] for s in totals}, c_.TRAINING_ROWS_OF)
        self.assertEqual({s: totals[s][1] for s in totals}, c_.STARTS_OF)
        self.assertEqual({s: totals[s][2] for s in totals}, c_.FRAMES)
        self.assertEqual(totals['g1'][1], 1_142_100)
        self.assertEqual(totals['g2'][1], 561_476)
        self.assertEqual(totals['g2'][2], 658_764)
        self.assertEqual(c_.COMPLETE_STARTS, 1_703_576)

    def test_a_start_list_that_is_not_the_complete_ordered_one_is_refused_by_the_sampler(self):
        c_ = c()
        starts = c_.complete_starts()
        for bad in (starts[:-1], starts[::-1], starts[1:]+starts[:1], starts+[(1, 0)]):
            with self.assertRaises(ValueError):
                next(c_.sample_batches(bad))
        batches = c_.sample_batches(starts)
        first = [next(batches) for _ in range(3)]
        again = c_.sample_batches(c_.complete_starts())
        self.assertEqual(first, [next(again) for _ in range(3)])
        self.assertTrue(all(len(b) == 4 and all(s in (0, 1) for s, _ in b) for b in first))


class BudgetTests(unittest.TestCase):
    """N, the grid and the warm-up all derive from the starts; nothing is typed twice."""

    def test_n_is_the_starts_over_nine_rounded_up_to_a_multiple_of_ten(self):
        c_ = c()
        for starts in (1, 9, 90, 91, 100, 1_142_100, 1_142_101, 1_703_576, 1_703_580, 1_703_581):
            n = c_.total_updates_for(starts)
            self.assertEqual(n % 10, 0, starts)
            self.assertGreaterEqual(n, starts/9)
            self.assertLess(n-10, starts/9)
        self.assertEqual(c_.total_updates_for(1_142_100), 126_900)  # A1: exactly 8/9 of an epoch
        self.assertEqual(c_.TOTAL_UPDATES, c_.total_updates_for(c_.COMPLETE_STARTS))
        self.assertEqual(c_.TOTAL_UPDATES, 189_290)
        self.assertAlmostEqual(c_.TOTAL_UPDATES*8/c_.COMPLETE_STARTS, 8/9, places=4)
        self.assertLess(c_.TOTAL_UPDATES*8, c_.COMPLETE_STARTS)

    def test_the_grid_and_the_final_update_derive_from_n_and_agree_with_the_recipe(self):
        c_ = c()
        n = c_.recipe(False)['max_optimizer_updates']
        self.assertEqual(c_.checkpoint_updates(False)[-1], n)
        self.assertEqual(c_.recipe(False)['schedule']['total'], n)
        self.assertEqual(c_.TOTAL_UPDATES, n)
        self.assertEqual(c_.checkpoint_updates(False), [1]+[round(f*n) for f in (.4, .6, .7, .8, .9, 1.)])
        self.assertEqual(c_.checkpoint_updates(False), [1, 75716, 113574, 132503, 151432, 170361, 189290])
        self.assertEqual(c_.checkpoint_updates(True), [1, 2])
        self.assertEqual(c_.recipe(True)['max_optimizer_updates'], 2)
        self.assertEqual(c_.snapshot_updates(False)[:2]+c_.snapshot_updates(False)[-1:], [2600, 5200, 187_200])
        self.assertTrue(all(u < n for u in c_.snapshot_updates(False)))
        self.assertEqual(c_.KEEP_SNAPSHOTS, 2)

    def test_the_grid_at_a1s_n_is_a1s_grid_and_the_warmup_is_500(self):
        c_ = c()
        self.assertEqual(c_.checkpoint_grid(126_900), (1, 50760, 76140, 88830, 101520, 114210, 126900))
        self.assertEqual(c_.warmup_updates(126_900), 500)
        self.assertEqual(c_.warmup_updates(), round(500*c_.TOTAL_UPDATES/126_900))
        self.assertEqual(c_.warmup_updates(), 746)
        self.assertEqual(c_.recipe(False)['schedule']['warmup'], c_.warmup_updates())

    def test_the_learning_rate_warms_up_for_the_derived_warmup_then_decays_to_the_floor_at_n(self):
        c_ = c()
        w, n = c_.warmup_updates(), c_.TOTAL_UPDATES
        self.assertAlmostEqual(c_.learning_rate(1), 1e-4/w)
        self.assertAlmostEqual(c_.learning_rate(w), 1e-4)
        self.assertLess(c_.learning_rate(w+1), 1e-4)
        self.assertAlmostEqual(c_.learning_rate(n), 1e-5, places=9)
        self.assertAlmostEqual(c_.learning_rate((w+n)//2), 5.5e-5, delta=1e-7)
        rates = [c_.learning_rate(u) for u in range(w, n+1, 1000)]
        self.assertEqual(rates, sorted(rates, reverse=True))
        for bad in (0, n+1, 1.0, True):
            with self.assertRaises(ValueError):
                c_.learning_rate(bad)

    def test_the_make_config_decay_horizon_is_n(self):
        from unittest.mock import patch
        c_ = c()

        class Config:
            normalization_mapping = {'STATE': type('v', (), {'value': 'IDENTITY'})()}
            max_state_dim = 20
            input_features = {}

            def validate_features(self):
                pass

        with patch.object(c_, '_make_config', return_value=Config()):
            self.assertEqual(c_.make_config('cpu').scheduler_decay_steps, c_.TOTAL_UPDATES)

    def test_no_n_is_hardcoded_anywhere_in_the_modules(self):
        """The horizon lives in `contract.TOTAL_UPDATES`; A1's 126,900 appears once, as the named reference `A1_UPDATES`."""
        for name in ('contract.py', 'runner.py', 'forces.py', 'masking.py'):
            source = (PACKAGE/name).read_text()
            code = re.sub(r'"""[\s\S]*?"""', '', source)
            code = '\n'.join(line.split('#')[0] for line in code.splitlines())
            with self.subTest(file=name):
                for literal in ('189290', '189_290', '1703576', '1_703_576', '75716', '170361', '746'):
                    self.assertNotIn(literal, code)
                hits = re.findall(r'126_?900', code)
                self.assertEqual(len(hits), 1 if name == 'contract.py' else 0)
        self.assertRegex((PACKAGE/'contract.py').read_text(), r'A1_UPDATES, A1_WARMUP = 126900, 500')
        runner = (PACKAGE/'runner.py').read_text()
        self.assertIn("c.recipe(False)['max_optimizer_updates']", runner)
        self.assertNotRegex(runner, r'else \d{4,}')

    def test_the_g1_profile_reproduces_a1s_horizon_grid_and_schedule(self):
        """Under `g1_alone` the same derivations give G1's own numbers (the equality gate's premise)."""
        c_ = c()
        g1 = importlib.import_module(importlib.import_module('experiments.xvla_g2_recovery.runner').REFERENCE_RUNNER).c
        with c_.g1_alone(g1):
            self.assertEqual(c_.total_updates_for(c_.COMPLETE_STARTS), g1.TOTAL_UPDATES)
            self.assertEqual(c_.TOTAL_UPDATES, 126_900)
            self.assertEqual(c_.checkpoint_updates(False), g1.checkpoint_updates(False))
            self.assertEqual(c_.warmup_updates(), 500)
            for update in (1, 2, 30, 250, 500, 501, 1000, 50760, 126_900):
                self.assertEqual(c_.learning_rate(update), g1.learning_rate(update), update)
            self.assertEqual(c_.recipe(False)['schedule'], g1.recipe(False)['schedule'])
        self.assertEqual(c_.TOTAL_UPDATES, 189_290)
        self.assertEqual(forces().ACTIVE, ['g1', 'g2'])


if __name__ == '__main__':
    unittest.main()
