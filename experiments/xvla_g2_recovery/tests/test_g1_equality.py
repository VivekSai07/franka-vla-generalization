"""The G1-equality gate: the proof's validator, the G1-alone profile, the CLI and the gate's flow. Admission image, CPU.

The GPU part, 30 updates of G1's own loop against 30 of this loop pointed at G1's data alone, runs as `runner --g1-equality`; here its
flow is run with the two loops replaced by recorders, so what is tested is what the gate hands each loop, in what order, under which
profile, and what it records and refuses. The update function itself is compared in `test_masking.py` (a tiny model, G1's `one_update`
against this one, bit for bit, on G1's budget).
"""
import importlib
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch


def runner():
    return importlib.import_module('experiments.xvla_g2_recovery.runner')


def contract():
    return importlib.import_module('experiments.xvla_g2_recovery.contract')


def forces():
    return importlib.import_module('experiments.xvla_g2_recovery.forces')


def g1():
    return importlib.import_module(runner().REFERENCE_RUNNER)


class ValidatorTests(unittest.TestCase):
    def setUp(self):
        self.c, self.r = contract(), runner()
        self.good = dict(status='complete', binding={'b': 1}, updates=30, statistics_equal=True, starts_equal=True, metrics_equal=True,
                         model_state_equal=True, optimizer_state_equal=True, reference=self.r.REFERENCE_RUNNER)

    def test_an_exact_proof_passes(self):
        self.c.validate_g1_equality(self.good, {'b': 1})

    def test_each_inexact_or_stale_proof_is_refused(self):
        for change in ({'metrics_equal': False}, {'model_state_equal': False}, {'optimizer_state_equal': False},
                       {'statistics_equal': False}, {'starts_equal': False},
                       {'updates': 29}, {'updates': 31}, {'updates': 30.0}, {'metrics_equal': 1}, {'binding': {'b': 2}},
                       {'binding': {}}, {'status': 'failed'}, {'status': 'preparing'}, {'reference': ''},
                       {'reference': 'experiments.xvla_g2_recovery.runner'}):  # this loop compared with itself proves nothing
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.c.validate_g1_equality({**self.good, **change}, {'b': 1})
        for missing in self.good:
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                self.c.validate_g1_equality({k: v for k, v in self.good.items() if k != missing}, {'b': 1})

    def test_a_proof_for_another_binding_is_refused_in_both_directions(self):
        with self.assertRaises(ValueError):
            self.c.validate_g1_equality(self.good, {'b': 2})
        with self.assertRaises(ValueError):
            self.c.validate_g1_equality({**self.good, 'binding': {'b': 1, 'sources': {'x': 'y'}}}, {'b': 1})

    def test_train_requires_the_proof_and_the_runner_reads_it_from_its_own_directory(self):
        source = (Path(__file__).parents[1]/'runner.py').read_text()
        self.assertIn("c.validate_g1_equality(json.loads((c.G1_EQUALITY/'result.json').read_text()), binding)", source)
        self.assertEqual(self.c.G1_EQUALITY.name, 'xvla_g2_recovery_v1_g1equality')

    def test_the_cli_has_the_g1_equality_gate_and_no_m2_gate(self):
        r = self.r
        self.assertTrue(r.parse_args(['--g1-equality']).g1_equality)
        for argv in (['--m2-equivalence'], ['--g1-equality', '--train'], ['--g1-equality', '--resume'], ['--g1-equality', '--stop-at', '1'],
                     ['--g1-eq']):
            with self.subTest(argv=argv), self.assertRaises(SystemExit):
                r.parse_args(argv)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.c, self.f = contract(), forces()
        self.ref = g1().c

    def test_g1_alone_rebinds_exactly_the_data_and_the_budget_and_restores_them(self):
        c, f = self.c, self.f
        before = {n: getattr(c, n) for n in ('TRAIN', 'VAL', 'TOTAL_UPDATES', 'COMPLETE_STARTS', 'TRAINING_ROWS', 'EPISODES', 'TOTAL_FRAMES')}
        with c.g1_alone(self.ref):
            self.assertEqual(f.ACTIVE, ['g1'])
            self.assertEqual((c.TRAIN, c.VAL), (self.ref.TRAIN, self.ref.VAL))
            self.assertEqual((c.TOTAL_UPDATES, c.COMPLETE_STARTS, c.TRAINING_ROWS), (126900, 1142100, 1220400))
            self.assertEqual(c.checkpoint_updates(False), [1, 50760, 76140, 88830, 101520, 114210, 126900])
            self.assertEqual(len(c.planned_instructions()), 3000)
            self.assertEqual(len(c.complete_starts()), 1142100)
            self.assertEqual(c.recipe(False)['train_episodes'], list(self.ref.TRAIN))
        self.assertEqual({n: getattr(c, n) for n in before}, before)
        self.assertEqual(f.ACTIVE, ['g1', 'g2'])
        with self.assertRaises(RuntimeError), c.g1_alone(self.ref):
            raise RuntimeError
        self.assertEqual({n: getattr(c, n) for n in before}, before)
        self.assertEqual(f.ACTIVE, ['g1', 'g2'])

    def test_it_refuses_a_reference_that_differs_in_more_than_the_data_and_the_budget(self):
        c = self.c
        for field, value in (('INSTRUCTIONS', ('x',)), ('CHUNK_SIZE', 32), ('SEED', 1), ('COMPLETE_STARTS', 1), ('TRAINING_ROWS', 1),
                             ('TOTAL_FRAMES', 1), ('TRAIN_EPISODES', 2000)):
            fake = SimpleNamespace(**{k: getattr(self.ref, k) for k in ('INSTRUCTIONS', 'CHUNK_SIZE', 'SEED', 'COMPLETE_STARTS',
                                                                         'TRAINING_ROWS', 'TOTAL_FRAMES', 'TRAIN_EPISODES')})
            setattr(fake, field, value)
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'more than the data'), c.g1_alone(fake):
                pass
            self.assertEqual(self.f.ACTIVE, ['g1', 'g2'])

    def test_the_g1_profile_derives_g1s_constants_digest_not_the_unions(self):
        """With only G1 active the pinned digest that applies is G1's own, so the loader the gate runs uses G1's constants."""
        f = self.f
        self.assertEqual(f.pinned_constants()[('g1',)], f.G1_CONSTANTS_SHA256)
        self.assertEqual(f.pinned_constants()[('g1', 'g2')], f.CONSTANTS_SHA256)
        self.assertEqual(f.G1_CONSTANTS_SHA256, importlib.import_module(self.ref.forces.__name__).CONSTANTS_SHA256)


class GateFlowTests(unittest.TestCase):
    """`runner.g1_equality()` with both loops replaced by recorders and the data by synthetic stand-ins."""

    def run_gate(self, mutate=None, ours_fail=False):
        r, c, f = runner(), contract(), forces()
        reference = g1()
        calls, self.tmp = [], tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        out = Path(self.tmp.name)/'g1equality'
        stats = {'action': {'mean': torch.arange(8.)}}
        g1_starts = [(0, i) for i in range(100)]
        rows = lambda starts: [dict(update=u, loss=1.+u, grad_norm=2., dataset_rows=[starts[:4], starts[4:8]],
                                    learning_rates={'other': 1e-4}) for u in range(1, 31)]

        def recorder(mod, ds, starts, stats_, wrap):
            first = mod is reference
            calls.append(dict(mod=mod, ds=ds, starts=starts, stats=stats_, active=list(f.ACTIVE), total=c.TOTAL_UPDATES, train=c.TRAIN))
            plain = [index for index in (starts if first else [i for _, i in starts])]
            result = dict(rows=rows(plain) if first else rows([(0, i) for i in plain]), model='m', optimizer='o', seconds_per_update=1.)
            if mutate and not first:
                mutate(result)
            return result

        binding = {'bound': 'data'}
        with ExitStack() as stack:
            stack.enter_context(patch.object(c, 'G1_EQUALITY', out))
            stack.enter_context(patch.object(c, 'claim_output'))
            stack.enter_context(patch.object(c, 'current_binding', return_value=binding))
            stack.enter_context(patch.object(c, 'load_data', return_value=(
                'own-ds', list(g1_starts), dict(stats) if not ours_fail else {'action': {'mean': torch.arange(8.)+1}})))
            stack.enter_context(patch.object(reference.c, 'load_data', return_value=('g1-ds', [i for _, i in g1_starts], stats)))
            stack.enter_context(patch.object(r, 'thirty_updates', side_effect=recorder))
            stack.enter_context(patch.object(r, 'require_resources'))
            stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=True))
            stack.enter_context(patch.object(torch.cuda, 'is_bf16_supported', return_value=True))
            stack.enter_context(patch.object(torch, 'use_deterministic_algorithms'))
            out.mkdir()
            try:
                r.g1_equality()
                error = None
            except (ValueError, OSError) as exc:
                error = exc
        report = json.loads((out/'result.json').read_text()) if (out/'result.json').exists() else None
        return calls, report, error, out, binding

    def test_each_loop_gets_its_own_loader_output_in_order_and_ours_runs_under_the_g1_profile(self):
        calls, report, error, out, binding = self.run_gate()
        self.assertIsNone(error)
        self.assertEqual(len(calls), 2)
        first, second = calls
        self.assertIs(first['mod'], g1())
        self.assertEqual((first['ds'], first['active'], first['total']), ('g1-ds', ['g1', 'g2'], 189290))
        self.assertIs(second['mod'], runner())
        self.assertEqual((second['ds'], second['active'], second['total']), ('own-ds', ['g1'], 126900))  # G1 alone, N = 126,900
        self.assertEqual(second['train'], g1().c.TRAIN)
        self.assertEqual((forces().ACTIVE, contract().TOTAL_UPDATES), (['g1', 'g2'], 189290))  # restored
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(report['reference'], runner().REFERENCE_RUNNER)
        for key in ('starts_equal', 'statistics_equal', 'metrics_equal', 'model_state_equal', 'optimizer_state_equal'):
            self.assertIs(report[key], True, key)
        self.assertEqual(report['binding'], binding)
        contract().validate_g1_equality(report, binding)

    def test_every_difference_is_recorded_and_refused(self):
        for name, mutate in (('model', lambda result: result.update(model='other')), ('optimizer', lambda result: result.update(optimizer='other')),
                             ('metrics', lambda result: result['rows'][7].update(loss=99.))):
            with self.subTest(difference=name):
                calls, report, error, out, _ = self.run_gate(mutate)
                self.assertIsInstance(error, ValueError)
                self.assertEqual(json.loads((out/'result.json').read_text())['status'], 'failed')
                self.assertTrue((out/'failure.json').is_file())

    def test_different_statistics_are_refused_before_any_credit_is_given(self):
        calls, report, error, out, _ = self.run_gate(ours_fail=True)
        self.assertIsInstance(error, ValueError)
        self.assertEqual(json.loads((out/'failure.json').read_text())['status'], 'failed')

    def test_plain_rows_reduces_starts_to_g1s_bare_indices_and_refuses_g2_rows(self):
        r = runner()
        row = dict(update=1, loss=1., dataset_rows=[[(0, 5), (0, 7)], [(0, 9), (0, 11)]])
        self.assertEqual(r.plain_rows([row]), [dict(update=1, loss=1., dataset_rows=[[5, 7], [9, 11]])])
        with self.assertRaisesRegex(ValueError, 'must all come from G1'):
            r.plain_rows([{**row, 'dataset_rows': [[(1, 5)]]}])

    def test_the_gate_imports_g1s_runner_only_by_the_one_bound_name(self):
        source = (Path(__file__).parents[1]/'runner.py').read_text()
        self.assertEqual(source.count('importlib.import_module('), 1)
        self.assertIn('importlib.import_module(REFERENCE_RUNNER)', source)
        self.assertEqual(runner().REFERENCE_RUNNER, 'experiments.xvla_g1_' + 'rand.runner')
        self.assertEqual(sorted(contract().REFERENCE_FILES), sorted(f'experiments/xvla_g1_rand/{n}.py' for n in ('__init__', 'contract', 'forces', 'runner')))


if __name__ == '__main__':
    unittest.main()
