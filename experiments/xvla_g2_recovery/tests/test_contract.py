"""CPU contract of the G2 training package: both seals' binding and every tamper, the proof validators, the claims, the instruction
whitelist, the statistics over the union, the model-input check and the real admission path on real rows. Admission image.

Tests that need the sealed datasets or the base bundle skip when they are not mounted.
"""
import importlib
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

_REAL = {}


def c():
    return importlib.import_module('experiments.xvla_g2_recovery.contract')


def f():
    return importlib.import_module('experiments.xvla_g2_recovery.forces')


def runner():
    return importlib.import_module('experiments.xvla_g2_recovery.runner')


def mounted():
    return all((f().ROOTS[s]/'seal.json').is_file() for s in ('g1', 'g2'))


def bundle():
    return (c().CACHE/'model/model.safetensors').is_file() and (c().CACHE/'tokenizer').exists()


def real_world():
    if 'world' not in _REAL:
        _REAL['world'] = c().load_data()
    return _REAL['world']


SMALL = ('seal.json', 'plan.json', 'substitutions.json', 'provenance.json', 'validation.json', 'journal.jsonl')


class BindingTests(unittest.TestCase):
    def setUp(self):
        if not mounted():
            self.skipTest('sealed datasets not mounted')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.copies = {}
        for source in ('g1', 'g2'):
            root = Path(self.tmp.name)/source
            root.mkdir()
            for name in SMALL:
                if (f().ROOTS[source]/name).is_file():
                    shutil.copy2(f().ROOTS[source]/name, root/name)
            self.copies[source] = root

    def binding(self):
        with patch.dict(f().ROOTS, self.copies), patch.object(c(), 'require_assets', return_value={}), \
                patch.object(f(), 'binding', return_value={'signals': 'x'}):
            return c().current_binding()

    def edit(self, source, name, change):
        path = self.copies[source]/name
        value = json.loads(path.read_text())
        change(value)
        path.write_text(json.dumps(value))

    def test_a_copy_of_both_parents_small_files_binds_and_each_tamper_is_rejected(self):
        b = self.binding()
        self.assertEqual(set(b['datasets']), {'g1', 'g2'})
        for source in ('g1', 'g2'):
            self.assertEqual(b['datasets'][source]['dataset_fingerprint'], c().SEAL[source])
            self.assertEqual(b['datasets'][source]['provenance_sha256'], f().SEAL_RECORDS[source]['provenance_sha256'])
        tampers = {
            'seal': ('seal.json', lambda v: v.update(fingerprint='0'*64), 'seal record changed'),
            'plan': ('plan.json', lambda v: v['episodes'][3].update(object='cube'), ''),
            'plan digest': ('plan.json', lambda v: v.update(master_seed=1), ''),
            'substitutions': ('substitutions.json', lambda v: (v.append(1) if isinstance(v, list) else v.update(extra=1)), 'substitutions'),
            'provenance (changed hash)': ('provenance.json', lambda v: v.update({next(iter(v)): '0'*64}), 'drifted'),
            'provenance (missing file)': ('provenance.json', lambda v: v.pop(next(iter(v))), 'drifted'),
            'validation (value)': ('validation.json', lambda v: v.update(episodes=v['episodes']-1), 'validation proof changed'),
            'validation (extra field)': ('validation.json', lambda v: v.update(extra=1), 'other fields'),
        }
        for source in ('g1', 'g2'):
            for name, (file, change, message) in tampers.items():
                with self.subTest(source=source, tamper=name):
                    original = (self.copies[source]/file).read_text()
                    self.edit(source, file, change)
                    with self.assertRaisesRegex(ValueError, message):
                        self.binding()
                    (self.copies[source]/file).write_text(original)
        self.assertEqual(self.binding(), b)

    def test_each_parent_is_checked_against_its_own_collection_package(self):
        """G2's provenance.json equals a fresh `gen_g2_data.contract.provenance()`, G1's `gen_g1_data`'s; swapping them is refused."""
        shutil.copy2(f().ROOTS['g1']/'provenance.json', self.copies['g2']/'provenance.json')
        with self.assertRaisesRegex(ValueError, 'G2 source provenance drifted'):
            self.binding()
        shutil.copy2(f().ROOTS['g2']/'provenance.json', self.copies['g2']/'provenance.json')
        shutil.copy2(f().ROOTS['g2']/'provenance.json', self.copies['g1']/'provenance.json')
        with self.assertRaisesRegex(ValueError, 'G1 source provenance drifted'):
            self.binding()

    def test_the_real_parents_bind_and_the_binding_is_json(self):
        if not bundle():
            self.skipTest('base bundle not mounted')
        b = c().current_binding()
        json.dumps(b)
        self.assertEqual(b['signals']['constants_sha256'], f().CONSTANTS_SHA256)
        self.assertEqual(b['signals']['sources'], ['g1', 'g2'])
        self.assertEqual(set(b['sources']), set(c().SOURCE_FILES))
        self.assertEqual(b['required_image'], c().IMAGE)
        self.assertEqual(b['datasets']['g2']['provenance'], json.loads((f().ROOTS['g2']/'provenance.json').read_text()))
        self.assertEqual(c().admission.__name__, 'admission')

    def test_the_two_seals_are_pinned_g1s_and_g2s_in_that_order(self):
        self.assertEqual(c().SEALS, (f().SEAL_RECORDS['g1'], f().SEAL_RECORDS['g2']))
        self.assertEqual(c().SEALS[0]['fingerprint'], '845ac94063fd367cc315b8d287fc141df76ea171f9227f5794eef0bd8e4e161e')
        self.assertEqual(c().SEALS[1]['fingerprint'], 'eec00305fe8d501b819a65d6ad1d4b9f5389a991d61d7362dd716b1909b14645')
        for source in ('g1', 'g2'):
            self.assertEqual(json.loads((f().ROOTS[source]/'seal.json').read_text()), f().SEAL_RECORDS[source])

    def test_the_parent_fingerprints_are_the_collections_own_recomputation_for_each_parent(self):
        from experiments.gen_g1_data import validate as v1
        from experiments.gen_g2_data import validate as v2
        with patch.object(c().g1_validate, 'fingerprint', return_value='a') as a, patch.object(c().g2_validate, 'fingerprint', return_value='b') as b:
            self.assertEqual(c().parent_fingerprints(), {'g1': 'a', 'g2': 'b'})
        a.assert_called_once_with(f().ROOTS['g1'])
        b.assert_called_once_with(f().ROOTS['g2'])
        self.assertIs(c().g1_validate, v1)
        self.assertIs(c().g2_validate, v2)


class ProofTests(unittest.TestCase):
    def setUp(self):
        self.c = c()
        stack = ExitStack()
        self.addCleanup(stack.close)
        constants = {k: np.arange(8.)+i for i, k in enumerate(('low', 'high', 'mean', 'std'))}
        stack.enter_context(patch.object(f(), 'constants', return_value=constants))
        stack.enter_context(patch.object(f(), 'clipping_rates', return_value={'train': {}, 'validation': {}}))
        self.validation = {s: {'episodes': 1, 's': s} for s in ('g1', 'g2')}
        self.binding = {'datasets': {s: {'validation_sha256': self.c.digest_json(self.validation[s])} for s in ('g1', 'g2')}, 'x': 1}
        self.stats, self.processor = {'action': {'mean': [0.]*8}}, [{'check': 1}]
        self.good = self.c.cpu_proof(self.binding, self.validation, self.stats, self.processor, dict(self.c.SEAL), {'g2': {}})

    def test_a_proof_built_from_matching_parts_validates_and_is_json(self):
        self.c.validate_cpu(json.loads(json.dumps(self.good)), self.binding)
        self.assertEqual(self.good['parent_fingerprints_recomputed'], {'g1': True, 'g2': True})
        self.assertEqual((self.good['training_rows'], self.good['complete_training_chunks']), (1220400+592796, 1703576))

    def test_a_fingerprint_that_is_not_the_seal_is_recorded_false_and_refused_for_either_parent(self):
        for source in ('g1', 'g2'):
            report = json.loads(json.dumps(self.c.cpu_proof(self.binding, self.validation, self.stats, self.processor,
                                                             {**self.c.SEAL, source: 'x'*64}, {})))
            self.assertFalse(report['parent_fingerprints_recomputed'][source])
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, 'full CPU admission'):
                self.c.validate_cpu(report, self.binding)

    def test_every_stale_or_tampered_proof_is_refused(self):
        report = json.loads(json.dumps(self.good))
        changes = {'status': 'failed', 'gpu_executed': True, 'optimizer_updates': 1, 'training_rows': 1, 'complete_training_chunks': 1,
                   'binding': {'x': 2}, 'train_episodes': [0], 'validation_episodes': [0], 'extra_constants': {}}
        for key, value in changes.items():
            with self.subTest(change=key), self.assertRaises(ValueError):
                self.c.validate_cpu({**report, key: value}, self.binding)
        for key, value in (('semantic_gate', {**report['semantic_gate'], 'g2': {'episodes': 2}}), ('semantic_gate', {'g1': report['semantic_gate']['g1']}),
                           ('training_stats_digest', 'x'), ('training_stats', {'action': {'mean': [1.]*8}}), ('processor_digest', 'x'),
                           ('processor_check', [{'check': 2}]), ('training_stats', None), ('processor_check', None)):
            with self.subTest(change=key), self.assertRaises(ValueError):
                self.c.validate_cpu({**report, key: value}, self.binding)

    def test_the_admission_rehashes_without_the_full_fingerprint_and_binds_the_proof_to_the_current_binding(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'result.json'
            path.write_text(json.dumps(self.good))
            with patch.object(self.c, 'CPU_ADMISSION', path), patch.object(self.c, 'current_binding', return_value=self.binding):
                self.assertEqual(self.c.admission(), self.binding)
            with patch.object(self.c, 'CPU_ADMISSION', path), patch.object(self.c, 'current_binding', return_value={**self.binding, 'x': 9}):
                with self.assertRaises(ValueError):
                    self.c.admission()


class ClaimTests(unittest.TestCase):
    def test_output_claims_are_exclusive_resumable_only_from_the_original_mount_and_name_this_package(self):
        c_ = c()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/'run'
            c_.claim_output(out)
            claim = json.loads((out/'run_claim.json').read_text())
            self.assertEqual(claim['purpose'], 'xvla_g2_recovery')
            with self.assertRaises(FileExistsError):
                c_.claim_output(out)
            with patch.object(c_, 'is_mountpoint', return_value=True):
                self.assertEqual(c_.claim_resume(out), 1)
                self.assertEqual(c_.claim_resume(out), 2)
                (out/'run_claim.json').write_text(json.dumps({**claim, 'purpose': 'xvla_g1_' + 'rand'}))
                with self.assertRaises(ValueError):
                    c_.claim_resume(out)
            with self.assertRaises(FileExistsError):  # not a mount point
                c_.claim_resume(out)


class InstructionTests(unittest.TestCase):
    def setUp(self):
        if not mounted():
            self.skipTest('sealed datasets not mounted')
        self.c = c()

    def test_the_planned_instructions_are_both_real_plans_in_order_and_cover_both_splits(self):
        planned = self.c.planned_instructions()
        self.assertEqual(len(planned), 4200)
        for source, base in (('g1', 0), ('g2', 3000)):
            plan = json.loads((f().ROOTS[source]/'plan.json').read_text())
            self.assertEqual(list(planned[base:base+len(plan['episodes'])]), [e['instruction'] for e in plan['episodes']])
        self.assertEqual(len(self.c.INSTRUCTIONS), 10)
        self.assertEqual(set(planned), set(self.c.INSTRUCTIONS))
        for ids in (self.c.TRAIN, self.c.VAL):
            self.assertEqual({planned[i] for i in ids}, set(self.c.INSTRUCTIONS))
        for held_out in ('put the milk in the blue bin', 'put the bread in the orange bin'):
            self.assertNotIn(held_out, planned)

    def test_the_split_is_the_plans_in_global_ids(self):
        self.assertEqual((len(self.c.TRAIN), len(self.c.VAL)), (2700+1080, 300+120))
        self.assertEqual(self.c.TRAIN[:2], (0, 1))
        self.assertEqual(self.c.TRAIN[2699:2701], (2699, 3000))
        self.assertEqual(self.c.TRAIN[-1], 3000+1079)
        self.assertEqual(self.c.VAL[:2], (2700, 2701))
        self.assertEqual(self.c.VAL[299:301], (2999, 3000+1080))
        self.assertEqual(set(self.c.TRAIN) & set(self.c.VAL), set())
        plan = json.loads((f().ROOTS['g2']/'plan.json').read_text())
        self.assertEqual([3000+i for i in plan['train_ids']], list(self.c.TRAIN[2700:]))
        self.assertEqual([3000+i for i in plan['validation_ids']], list(self.c.VAL[300:]))

    def test_policy_row_admits_training_episodes_of_both_sources_and_refuses_validation_ones_and_other_instructions(self):
        c_ = self.c
        planned = c_.planned_instructions()

        def row(episode, task=None):
            return {'episode_index': torch.tensor(episode), 'task': task or planned[episode],
                    'observation.state': torch.zeros(17), 'observation.images.image': torch.zeros(3, 512, 512),
                    'observation.images.image2': torch.zeros(3, 512, 512), 'action': torch.zeros(30, 8),
                    'action_is_pad': torch.zeros(30, dtype=torch.bool), 'joint_mask': torch.zeros(30, dtype=torch.bool),
                    'gripper_mask': torch.zeros(30, dtype=torch.bool)}
        for episode in (0, 2699, 3000, 4079):
            self.assertEqual(c_.policy_row(row(episode), True)['task'], planned[episode])
        for episode in (2700, 2999, 4080, 4199):
            with self.subTest(episode=episode):
                with self.assertRaises(ValueError):
                    c_.policy_row(row(episode), True)
                c_.policy_row(row(episode), False)  # evaluation-side rows may be validation
        with self.assertRaises(ValueError):
            c_.policy_row(row(3000, task='put the milk in the blue bin'), True)
        with self.assertRaises(ValueError):
            c_.policy_row(row(3000, task=planned[0] if planned[0] != planned[3000] else planned[1]), True)

    def test_the_approved_instruction_swap_restores_the_shared_task(self):
        from experiments.xvla_single_task import contract as shared
        before = shared.TASK
        with self.c.approved_instruction(self.c.INSTRUCTIONS[3]):
            self.assertEqual(shared.TASK, self.c.INSTRUCTIONS[3])
        self.assertEqual(shared.TASK, before)
        with self.assertRaises(ValueError), self.c.approved_instruction('put the milk in the blue bin'):
            pass
        with self.assertRaises(RuntimeError), self.c.approved_instruction(self.c.INSTRUCTIONS[0]):
            raise RuntimeError
        self.assertEqual(shared.TASK, before)


class StatisticsTests(unittest.TestCase):
    """`selected_stats` on a small synthetic union: only training rows, in union order, G1's rows first."""

    def setUp(self):
        self.lengths = {'g1': (40, 35, 30), 'g2': (45, 60, 38)}
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.multiple(f(), EPISODES={'g1': 3, 'g2': 3}, TRAIN_EPISODES={'g1': 2, 'g2': 2}))
        self.lay = f().Layout(('g1', 'g2'), self.lengths)
        rng = np.random.default_rng(2)
        self.table = rng.normal(size=(self.lay.rows, 8)).astype(np.float32)
        self.table[105:][np.arange(143) >= 105] *= 1e3  # G2's validation rows are huge, so a leak shows
        stack.enter_context(patch.object(f(), 'layout', return_value=self.lay))
        stack.enter_context(patch.object(f(), 'table', return_value=self.table))
        stack.enter_context(patch.object(c(), 'TRAINING_ROWS_OF', {'g1': 75, 'g2': 105}))
        stack.enter_context(patch.object(c(), 'TRAINING_ROWS', 180))
        self.columns = {0: dict(state=rng.normal(size=(105, 9)).astype(np.float32), action=rng.normal(size=(105, 8)).astype(np.float32)),
                        1: dict(state=rng.normal(size=(143, 9)).astype(np.float32), action=rng.normal(size=(143, 8)).astype(np.float32))}
        self.columns[1]['state'][105:] = 1e6

    def test_the_statistics_are_of_the_training_rows_of_both_sources_in_union_order(self):
        stats = c().selected_stats(self.columns)
        states = np.concatenate([self.columns[0]['state'][:75], self.columns[1]['state'][:105]])
        actions = np.concatenate([self.columns[0]['action'][:75], self.columns[1]['action'][:105]])
        extras = np.concatenate([self.table[:75], self.table[105:105+105]])
        torch.testing.assert_close(stats['observation.state']['mean'][:9], torch.from_numpy(states).mean(0), rtol=0, atol=0)
        torch.testing.assert_close(stats['observation.state']['std'][9:], torch.from_numpy(extras).std(0, unbiased=False), rtol=0, atol=0)
        torch.testing.assert_close(stats['action']['max'], torch.from_numpy(actions).amax(0), rtol=0, atol=0)
        self.assertEqual(tuple(stats['observation.state']['mean'].shape), (17,))
        self.assertEqual(tuple(stats['action']['mean'].shape), (8,))
        self.assertLess(float(stats['observation.state']['max'].max()), 100)  # nothing of the validation rows

    def test_a_wrong_row_count_or_a_nonfinite_value_is_refused(self):
        bad = {k: {n: v.copy() for n, v in col.items()} for k, col in self.columns.items()}
        bad[0]['action'][3, 2] = np.nan
        with self.assertRaises(ValueError):
            c().selected_stats(bad)
        with patch.object(c(), 'TRAINING_ROWS_OF', {'g1': 74, 'g2': 105}), self.assertRaises(ValueError):
            c().selected_stats(self.columns)


class ModelInputTests(unittest.TestCase):
    """The 17-value input check and the real admission path (processor + masks) on real rows."""

    def setUp(self):
        if not (mounted() and bundle()):
            self.skipTest('sealed datasets or base bundle not mounted')
        from types import SimpleNamespace
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
        from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
        self.c = c()
        self.ds, self.starts, self.stats = real_world()
        self.config = self.c.make_config('cpu')
        self.policy = XVLAPolicy.__new__(XVLAPolicy)
        torch.nn.Module.__init__(self.policy)
        self.policy.config, self.policy.model = self.config, SimpleNamespace(dim_proprio=20, dim_action=20)
        self.pre, _ = make_xvla_pre_post_processors(self.config, self.stats)
        self.group = self.c.checked_rows(self.starts)[1]  # G2's edges: first, last of episode 0, first of episode 1, last
        collated = self.c.collate_rows([self.ds[i] for i in self.group])
        self.raw, _, _ = self.c.split_masks(collated)
        self.batch = self.pre(self.raw)

    def test_state_normalisation_stays_identity_and_the_state_feature_has_17_values(self):
        mapping = self.config.normalization_mapping
        self.assertEqual((mapping['STATE'].value, mapping['ACTION'].value), ('IDENTITY', 'MEAN_STD'))
        self.assertEqual(self.config.input_features['observation.state'].shape, (17,))
        self.assertEqual(self.config.max_state_dim, 20)
        self.assertEqual(self.config.scheduler_decay_steps, self.c.TOTAL_UPDATES)

    def test_the_check_passes_on_real_g2_rows_and_reports_17_real_values(self):
        evidence = self.c.check_model_inputs(self.policy, self.batch, self.raw['observation.state'], self.group)
        self.assertEqual(evidence['proprio_shape'], [4, 20])
        self.assertEqual((evidence['real_state_dim'], evidence['extra_state_dim'], evidence['real_action_dim']), (17, 8, 8))
        proprio = self.policy._build_model_inputs(self.batch)['proprio']
        self.assertEqual(torch.count_nonzero(proprio[:, 17:]).item(), 0)
        self.assertTrue(torch.equal(proprio[:, :17], self.raw['observation.state']))

    def test_the_check_fails_on_truncated_raw_shifted_or_wrong_extras_and_nonzero_padding(self):
        state = self.raw['observation.state']
        trunc = dict(self.batch)
        trunc['observation.state'] = self.batch['observation.state'][:, :9]
        wide = dict(self.batch)
        wide['observation.state'] = torch.cat([self.batch['observation.state'], torch.ones(4, 1)], dim=1)
        nan = dict(self.batch)
        nan['observation.state'] = self.batch['observation.state'].clone()
        nan['observation.state'][1, 12] = float('nan')
        other_state = state.clone()
        other_state[2, 11] += 1e-3
        for name, args in {'truncated batch': (trunc, state, self.group), 'truncated raw': (trunc, state[:, :9], self.group),
                           'extras of other rows': (self.batch, state, [(s, r+1) for s, r in self.group]),
                           'too few rows': (self.batch, state, self.group[:3]), 'raw state off': (self.batch, other_state, self.group),
                           'padding': (wide, state, self.group), 'nonfinite': (nan, state, self.group)}.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                self.c.check_model_inputs(self.policy, *args)

    def test_the_real_admission_path_on_real_rows_of_both_sources_and_on_masked_windows(self):
        """`runner.processor_check` is what `--check` runs; here on every group it runs on, without the 33 GB fingerprint."""
        r = runner()
        for group in (*self.c.checked_rows(self.starts), self.c.flagged_rows(self.ds, self.starts)):
            evidence = r.processor_check(self.ds, group, self.stats)
            self.assertTrue(evidence['physical_action_roundtrip'])
            self.assertEqual((evidence['real_state_dim'], evidence['extra_state_dim']), (17, 8))
            self.assertEqual(evidence['dataset_rows'], [list(x) for x in group])
            json.dumps(evidence)
        masked = r.processor_check(self.ds, self.c.flagged_rows(self.ds, self.starts), self.stats)
        self.assertGreater(masked['gripper_steps_masked'], 0)
        self.assertGreater(masked['joint_steps_masked'], 0)


class FilesTests(unittest.TestCase):
    def test_no_simulator_is_imported_and_no_rollout_side_is_bound(self):
        import ast
        package = Path(__file__).parents[1]
        for name in ('contract.py', 'forces.py', 'masking.py', 'runner.py'):
            for node in ast.walk(ast.parse((package/name).read_text())):
                modules = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                           [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
                for module in modules:
                    self.assertFalse(module.split('.')[0] in ('robosuite', 'mujoco', 'cv2', 'gen_eval'), (name, module))
                    self.assertNotIn('eval_adapter', module)
        for name in c().SOURCE_FILES:
            self.assertNotIn('eval_adapter', name)
            self.assertNotIn('eval_tests', name)

    def test_source_files_exist_and_are_unique(self):
        self.assertEqual(len(c().SOURCE_FILES), len(set(c().SOURCE_FILES)))
        for name in c().SOURCE_FILES:
            self.assertTrue(c().source_path(name).is_file(), name)


if __name__ == '__main__':
    unittest.main()
