"""The recipe is A1's (G1's), value by value, apart from the data, the budget and the masks. Admission image, CPU.

G1's contract and runner are read through the one bound name (`runner.REFERENCE_RUNNER`); nothing else of this package imports them.
What is compared: the recipe dict under the G1 profile (so the differences left are the ones the spec names), the constants, the
sampler's batches, and the code of every function the fork did not change.
"""
import ast
import importlib
import inspect
import textwrap
import unittest


def runner():
    return importlib.import_module('experiments.xvla_g2_recovery.runner')


def contract():
    return importlib.import_module('experiments.xvla_g2_recovery.contract')


def g1():
    return importlib.import_module(runner().REFERENCE_RUNNER)


def code_of(function):
    """The function's AST without its docstring: what runs, not what is said about it."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    node = tree.body[0]
    node.name = 'f'  # the name is not code
    if node.body and isinstance(node.body[0], ast.Expr) and isinstance(getattr(node.body[0], 'value', None), ast.Constant) \
            and isinstance(node.body[0].value.value, str):
        node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(node)


RUNNER_UNCHANGED = ('verify_precision_fast', 'LockedDataset', 'serial_fetch', 'Prefetcher', 'gpu_telemetry', 'parse_telemetry', 'too_hot',
                    'cool_down', 'should_pause', 'state_digest', 'require_disk', 'require_resources', 'failure', 'statistics_json',
                    'load_fresh_policy', 'adam_roundtrip', '_reload_and_verify', 'save_checkpoint', 'capture_rng', 'restore_rng',
                    'save_snapshot', 'load_snapshot', 'quarantine', 'compare_with_reference', 'equivalence', 'optimizer_digest')
CONTRACT_UNCHANGED = ('digest_json', 'approved_instruction', 'task_index_map', 'source_hashes', 'is_mountpoint', 'require_fields',
                      'joined_state', 'observation', 'set_learning_rate', 'checkpoint_directory', 'require_marker', 'verify_checkpoints',
                      'validate_scratch', 'validate_equivalence', 'validate_resume_proof')


class RecipeTests(unittest.TestCase):
    def setUp(self):
        self.c, self.g = contract(), g1().c

    def test_under_the_g1_profile_the_recipe_is_g1s_apart_from_the_purpose_and_the_masks(self):
        for preflight in (False, True):
            with self.c.g1_alone(self.g):
                ours = self.c.recipe(preflight)
            theirs = self.g.recipe(preflight)
            with self.subTest(preflight=preflight):
                self.assertEqual({k for k in ours} ^ {k for k in theirs}, {'masking'})
                self.assertEqual({k: v for k, v in ours.items() if k not in ('purpose', 'masking')},
                                 {k: v for k, v in theirs.items() if k != 'purpose'})
                self.assertEqual((ours['purpose'], theirs['purpose']), (('xvla_g2_recovery_preflight' if preflight else 'xvla_g2_recovery'),
                                                                        ('xvla_g1_rand_preflight' if preflight else 'xvla_g1_rand')))

    def test_what_differs_in_the_union_recipe_is_exactly_the_data_and_the_budget(self):
        ours, theirs = self.c.recipe(False), self.g.recipe(False)
        differing = {k for k in ours if k in theirs and ours[k] != theirs[k]}
        self.assertEqual(differing, {'purpose', 'max_optimizer_updates', 'schedule', 'train_episodes', 'validation_episodes', 'snapshot_updates'})
        self.assertEqual(ours['schedule'], dict(warmup=746, total=189290, floor_fraction=.1))
        for key in ('seed', 'microbatch', 'accumulation', 'effective_batch', 'chunk_size', 'n_action_steps', 'precision', 'optimizer',
                    'optimizer_storage', 'resume', 'keep_snapshots', 'autotune', 'retries'):
            self.assertEqual(ours[key], theirs[key], key)
        self.assertEqual(self.c.recipe(True)['snapshot_updates'], [1])

    def test_the_constants_are_g1s(self):
        c, g = self.c, self.g
        for name in ('CHUNK_SIZE', 'SEED', 'CAMERAS', 'REAL_STATE_DIM', 'JOINT_DIM', 'DATASET_OBS', 'OBS', 'INSTRUCTIONS', 'SNAPSHOT_EVERY',
                     'KEEP_SNAPSHOTS', 'IMAGE', 'CACHE'):
            self.assertEqual(getattr(c, name), getattr(g, name), name)
        r, gr = runner(), g1()
        for name in ('EXPECTED_PARAM_TENSORS', 'EXPECTED_PARAM_NUMEL', 'TELEMETRY_EVERY', 'HOT_C', 'COOL_C', 'HOT_LIMIT_S', 'SNAPSHOT_WRITE_S',
                     'SNAPSHOT_FILES'):
            self.assertEqual(getattr(r, name), getattr(gr, name), name)
        self.assertEqual(c.SEED, 20261007)
        self.assertEqual((c.SEAL_RECORDS['g1']['fingerprint'], self.g.SEAL), (c.SEAL['g1'], c.SEAL['g1']))
        self.assertEqual(c.SEAL_RECORDS['g1'], self.g.SEAL_RECORD)  # G1 is bound to the very record G1's contract is

    def test_the_output_directories_cannot_collide_with_g1s(self):
        c, g = self.c, self.g
        ours = {c.OUTPUT, c.SCRATCH, c.PROOF, c.EQUIVALENCE, c.G1_EQUALITY, c.ADMISSION}
        theirs = {g.OUTPUT, g.SCRATCH, g.PROOF, g.EQUIVALENCE, g.M2_EQUIVALENCE, g.ADMISSION}
        self.assertEqual(ours & theirs, set())
        self.assertEqual(c.OUTPUT.name, 'xvla_g2_recovery_v1')
        for path, suffix in ((c.SCRATCH, '_preflight'), (c.PROOF, '_resumeproof'), (c.EQUIVALENCE, '_equivalence'),
                             (c.G1_EQUALITY, '_g1equality'), (c.ADMISSION, '_admission')):
            self.assertEqual(path.name, c.OUTPUT.name+suffix)


class SamplerTests(unittest.TestCase):
    def test_under_the_g1_profile_the_sampler_draws_g1s_batches_in_g1s_order(self):
        c, g = contract(), g1().c
        with c.g1_alone(g):
            ours = c.sample_batches(c.complete_starts())
            mine = [next(ours) for _ in range(300)]
        starts = [i*452+j for i in range(2700) for j in range(423)]
        reference = g.sample_batches(starts)
        self.assertEqual([[row for _, row in batch] for batch in mine], [next(reference) for _ in range(300)])
        self.assertTrue(all(source == 0 for batch in mine for source, _ in batch))


class CodeTests(unittest.TestCase):
    def test_every_runner_function_the_fork_left_alone_is_g1s_code(self):
        r, gr = runner(), g1()
        for name in RUNNER_UNCHANGED:
            with self.subTest(function=name):
                self.assertEqual(code_of(getattr(r, name)), code_of(getattr(gr, name)))

    def test_every_contract_function_the_fork_left_alone_is_g1s_code(self):
        c, g = contract(), g1().c
        for name in CONTRACT_UNCHANGED:
            with self.subTest(function=name):
                self.assertEqual(code_of(getattr(c, name)), code_of(getattr(g, name)))

    def test_the_comparison_can_tell_code_from_docstrings(self):
        def a():
            """one"""
            return 1

        def b():
            """two"""
            return 1

        def d():
            """one"""
            return 2
        self.assertEqual(code_of(a), code_of(b))
        self.assertNotEqual(code_of(a), code_of(d))

    def test_the_changed_functions_are_the_ones_the_spec_names(self):
        """one_update (the mask branch), processor_check and check (two parents, the masks), train (two gates, the starts), main."""
        r, gr = runner(), g1()
        for name in ('one_update', 'processor_check', 'check', 'train', 'main', 'parse_args', 'thirty_updates'):
            with self.subTest(function=name):
                self.assertNotEqual(code_of(getattr(r, name)), code_of(getattr(gr, name)))
        # thirty_updates differs only in the name of its update-count constant
        self.assertEqual(code_of(r.thirty_updates).replace('G1_EQUALITY_UPDATES', 'M2_EQUIVALENCE_UPDATES'), code_of(gr.thirty_updates))
        # one_update takes the masked branch only when a microbatch holds a masked element
        source = inspect.getsource(r.one_update)
        self.assertIn('masked = bool(joint_mask.any() or gripper_mask.any())', source)
        self.assertIn('loss, _ = policy(batch)', source)
        self.assertEqual(source.count('masking.masked_loss('), 1)


if __name__ == '__main__':
    unittest.main()
