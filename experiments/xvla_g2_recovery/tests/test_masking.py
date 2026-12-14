"""The masks reach the loss, through the runner's real update function, and the masked loss is X-VLA's own loss when nothing is masked.

The policy is X-VLA's own `XVLAPolicy.forward` and `XVLAModel.forward` and the real `auto` action space (so the loss composition, the
noising, the padding and `compute_loss` are the library's), with the vision-language backbone and the transformer replaced by a tiny
network that reads every element of the noised chunk. The update function is `runner.one_update` itself. Admission image, CPU.
A GPU test on the real model and real rows runs when CUDA and the base bundle are present (skipped otherwise).
"""
import importlib
import inspect
import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

CHUNK, WIDTH, BATCH = 30, 20, 4


def runner():
    return importlib.import_module('experiments.xvla_g2_recovery.runner')


def masking():
    return importlib.import_module('experiments.xvla_g2_recovery.masking')


def g1_runner():
    """G1's runner, by the name the bound reference gate uses: the update function the masks must NOT reach."""
    return importlib.import_module(runner().REFERENCE_RUNNER)


class TinyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.action = torch.nn.Linear(WIDTH, 16)
        self.state = torch.nn.Linear(WIDTH, 16)
        self.out = torch.nn.Linear(16, WIDTH)
        self.seen = []

    def forward(self, domain_id, action_with_noise, t, proprio, vlm_features, aux_visual_inputs):
        hidden = torch.tanh(self.action(action_with_noise)+self.state(proprio)[:, None, :]+t.view(-1, 1, 1))
        out = self.out(hidden)
        self.seen.append(out.detach().clone())
        return out


def tiny_policy(seed=0):
    """An `XVLAPolicy` whose `forward` and whose model's `forward` are the library's, around a tiny transformer."""
    from lerobot.policies.xvla.action_hub import AutoActionSpace
    from lerobot.policies.xvla.modeling_xvla import XVLAModel, XVLAPolicy
    torch.manual_seed(seed)
    model = XVLAModel.__new__(XVLAModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(dtype='float32')
    model.dim_action = WIDTH
    model.action_space = AutoActionSpace(real_dim=8, max_dim=WIDTH)
    model.transformer = TinyTransformer()
    model.forward_vlm = lambda input_ids, image_input, image_mask: {'vlm_features': torch.zeros(1), 'aux_visual_inputs': torch.zeros(1)}
    policy = XVLAPolicy.__new__(XVLAPolicy)
    torch.nn.Module.__init__(policy)
    policy.config = SimpleNamespace(chunk_size=CHUNK, use_proprio=True)
    policy.model = model

    def build_inputs(batch):
        size = batch['action'].shape[0]
        return dict(input_ids=torch.zeros(size, 1, dtype=torch.long), image_input=torch.zeros(size, 1),
                    image_mask=torch.ones(size, 1, dtype=torch.bool), domain_id=torch.zeros(size, dtype=torch.long),
                    proprio=torch.nn.functional.pad(batch['observation.state'], (0, WIDTH-batch['observation.state'].shape[1])))

    policy.__dict__['_build_model_inputs'] = build_inputs
    return policy


def optimizer_of(policy):
    """The three named groups the contract's learning-rate setter requires; the dummies hold the groups the tiny model lacks."""
    params = dict(policy.model.transformer.named_parameters())
    dummies = [torch.nn.Parameter(torch.zeros(1)), torch.nn.Parameter(torch.zeros(1))]
    groups = [{'params': [dummies[0]], 'name': 'vlm', 'weight_decay': 1e-5}, {'params': [dummies[1]], 'name': 'soft_prompts', 'weight_decay': 1e-4},
              {'params': list(params.values()), 'name': 'other', 'weight_decay': 1e-4}]
    return params, torch.optim.AdamW(groups, lr=1e-4, betas=(.9, .95), eps=1e-8)


def batch_of(seed=3):
    """A raw microbatch: actions, a 17-value state, and masks at known places."""
    generator = torch.Generator().manual_seed(seed)
    action = torch.randn(BATCH, CHUNK, 8, generator=generator)
    joint = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
    gripper = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
    gripper[0, 3] = gripper[0, 4] = gripper[2, 29] = True  # forced_open steps
    joint[1, 10] = joint[1, 11] = joint[3, 0] = True  # noise_burst steps
    return {'action': action, 'observation.state': torch.randn(BATCH, 17, generator=generator), 'joint_mask': joint, 'gripper_mask': gripper}


def clone(raw):
    return {k: v.clone() for k, v in raw.items()}


class Fetch:
    """Two microbatches per update, as the runner's fetch yields them: (the selected starts, the raw batch)."""

    def __init__(self, first, second):
        self.items = iter([([(0, i) for i in range(4)], first), ([(0, i) for i in range(4, 8)], second)])

    def __next__(self):
        return next(self.items)


def run_update(module, raw_first, raw_second=None, seed=11, update=1):
    """One `module.one_update` from the same fresh tiny state: (row, gradients, weights afterwards)."""
    policy = tiny_policy()
    params, optimizer = optimizer_of(policy)
    grads = []

    def verify(params_, optimizer_=None, require_gradients=False):
        grads.append([p.grad.clone() for p in params_.values()])
        module.verify_precision_fast(params_, optimizer_, require_gradients)

    raw_second = raw_first if raw_second is None else raw_second
    torch.manual_seed(seed)
    with patch.object(torch, 'autocast', side_effect=lambda *a, **k: nullcontext()), patch.object(torch.cuda, 'synchronize'):
        row = module.one_update(update, policy, params, optimizer, lambda raw: raw, Fetch(clone(raw_first), clone(raw_second)), verify)
    return row, grads[0], [p.detach().clone() for p in params.values()]


def same(a, b):
    return a[0]['loss'] == b[0]['loss'] and all(torch.equal(x, y) for x, y in zip(a[1], b[1])) and all(torch.equal(x, y) for x, y in zip(a[2], b[2]))


def perturbed(raw, entries, amount=.37):
    out = clone(raw)
    for b, j, dims in entries:
        out['action'][b, j, dims] += amount
    return out


MASKED_GRIPPER = [(0, 3, 7), (0, 4, 7), (2, 29, 7)]
MASKED_JOINT = [(1, 10, slice(0, 7)), (1, 11, slice(0, 7)), (3, 0, slice(0, 7))]
UNMASKED = {'a gripper label at a step that is only joint-masked': [(1, 10, 7)],
            'a joint label at a step that is only gripper-masked': [(0, 3, 0)],
            'a gripper label at an unmasked step': [(0, 5, 7)],
            'a joint label at an unmasked step': [(2, 7, 2)]}


class MaskReachesLossTests(unittest.TestCase):
    def test_mask_reaches_loss(self):
        """On `runner.one_update`: a masked label changes neither the loss, nor any gradient, nor the weights; an unmasked one does."""
        r, raw = runner(), batch_of()
        base = run_update(r, raw)
        self.assertEqual(run_update(r, raw)[0]['loss'], base[0]['loss'])  # the harness is deterministic
        self.assertTrue(same(base, run_update(r, raw)))
        for name, entries in (('gripper@forced_open', MASKED_GRIPPER), ('joints@noise_burst', MASKED_JOINT)):
            with self.subTest(masked=name):
                self.assertTrue(same(base, run_update(r, perturbed(raw, entries))), 'a masked label reached the loss or a gradient')
                big = run_update(r, perturbed(raw, entries, amount=50.))
                self.assertTrue(same(base, big))
        for name, entries in UNMASKED.items():
            with self.subTest(unmasked=name):
                moved = run_update(r, perturbed(raw, entries))
                self.assertNotEqual(base[0]['loss'], moved[0]['loss'])
                self.assertTrue(any(not torch.equal(x, y) for x, y in zip(base[1], moved[1])))
        self.assertEqual(base[0].get('masked'), {'joint': 3*7*2, 'gripper': 3*2})  # both microbatches carry the same masks

    def test_mask_reaches_loss_fails_on_g1s_update_function(self):
        """The same perturbations through G1's `one_update`: the masked labels change its loss. The test above would fail on G1."""
        g1, raw = g1_runner(), batch_of()
        self.assertIsNot(g1, runner())
        base = run_update(g1, raw)
        self.assertNotIn('masked', base[0])
        for name, entries in (('gripper@forced_open', MASKED_GRIPPER), ('joints@noise_burst', MASKED_JOINT)):
            with self.subTest(masked=name):
                moved = run_update(g1, perturbed(raw, entries))
                self.assertNotEqual(base[0]['loss'], moved[0]['loss'], 'G1 ignores the masks, so its loss moves')
                self.assertFalse(same(base, moved))

    def test_a_batch_without_a_masked_element_takes_policy_batch_unchanged(self):
        r = runner()
        raw = batch_of()
        raw['joint_mask'].zero_()
        raw['gripper_mask'].zero_()
        with patch.object(masking(), 'masked_loss', side_effect=AssertionError('masked path used')):
            row = run_update(r, raw)[0]
        self.assertNotIn('masked', row)
        # and, on G1's budget, it is exactly G1's update: loss, gradients and weights
        g1 = g1_runner()
        with r.c.g1_alone(g1.c):
            ours = run_update(r, raw)
        self.assertTrue(same(ours, run_update(g1, raw)))
        self.assertEqual(ours[0], {**run_update(g1, raw)[0], 'dataset_rows': ours[0]['dataset_rows']})

    def test_only_the_microbatch_with_a_mask_takes_the_masked_path(self):
        r, raw = runner(), batch_of()
        clean = clone(raw)
        clean['joint_mask'].zero_()
        clean['gripper_mask'].zero_()
        calls = []
        real = masking().masked_loss
        with patch.object(masking(), 'masked_loss', side_effect=lambda *a: calls.append(1) or real(*a)):
            row = run_update(r, raw, clean)[0]
        self.assertEqual(len(calls), 1)
        self.assertEqual(row['masked'], {'joint': 3*7, 'gripper': 3})


class MaskedLossTests(unittest.TestCase):
    def loss(self, joint, gripper, raw=None, seed=5, backward=True):
        policy = tiny_policy()
        raw = raw or batch_of()
        batch = {'action': raw['action'].clone(), 'observation.state': raw['observation.state']}
        torch.manual_seed(seed)
        loss = masking().masked_loss(policy, batch, joint, gripper)
        if backward:
            loss.backward()
        return loss.detach(), [p.grad.clone() for p in policy.parameters() if p.grad is not None], policy

    def plain(self, seed=5):
        policy, raw = tiny_policy(), batch_of()
        torch.manual_seed(seed)
        loss, _ = policy({'action': raw['action'].clone(), 'observation.state': raw['observation.state']})
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in policy.parameters()]

    def test_with_no_element_masked_it_equals_policy_batch_bit_for_bit_loss_and_gradients(self):
        zeros = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
        masked = self.loss(zeros, zeros)
        plain = self.plain()
        self.assertTrue(torch.equal(masked[0], plain[0]))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(masked[1], plain[1])))

    def test_with_every_element_masked_the_loss_and_all_gradients_are_exactly_zero(self):
        ones = torch.ones(BATCH, CHUNK, dtype=torch.bool)
        loss, grads, _ = self.loss(ones, ones)
        self.assertEqual(float(loss), 0.)
        self.assertTrue(all(not g.any() for g in grads))

    def test_each_term_removed_is_exactly_its_elements_and_the_denominator_is_unchanged(self):
        """loss = (sum of the kept elements' squared errors) / (batch x steps x 8), the library's mean with removed terms at zero."""
        raw = batch_of()
        loss, _, policy = self.loss(raw['joint_mask'], raw['gripper_mask'], backward=False)
        pred = policy.model.transformer.seen[-1][:, :, :8].double()
        target = raw['action'].double().clone()
        keep = torch.ones(BATCH, CHUNK, 8, dtype=torch.bool)
        keep[:, :, :7] &= ~raw['joint_mask'][:, :, None]
        keep[:, :, 7] &= ~raw['gripper_mask']
        self.assertEqual(int((~keep).sum()), 3*7+3)
        expected = (((pred-target)**2)*keep).sum()/(BATCH*CHUNK*8)
        target[~keep] = 0.  # the removed labels are replaced in the model's input only; their terms are zero either way
        self.assertAlmostEqual(float(loss), float(expected), places=5)

    def test_each_mask_removes_only_its_own_dimensions(self):
        raw = batch_of()
        zeros = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
        for joint, gripper, perturb, equal in (
                (raw['joint_mask'], zeros, [(1, 10, 7)], False),   # a joint mask does not remove the gripper dimension
                (zeros, raw['gripper_mask'], [(0, 3, 0)], False),  # a gripper mask does not remove the joints
                (raw['joint_mask'], zeros, [(1, 10, slice(0, 7))], True),
                (zeros, raw['gripper_mask'], [(0, 3, 7)], True)):
            base = self.loss(joint, gripper)
            other = self.loss(joint, gripper, raw={**raw, 'action': perturbed(raw, perturb)['action']})
            with self.subTest(perturb=perturb):
                self.assertEqual(float(base[0]) == float(other[0]), equal)

    def test_the_random_draws_and_the_library_forward_are_unchanged(self):
        """The noise `t` and `randn_like` come from the same call with the same shapes: same seed, same model input except at removed elements."""
        zeros = torch.zeros(BATCH, CHUNK, dtype=torch.bool)
        a = self.loss(zeros, zeros, backward=False)[2].model.transformer.seen[-1]
        policy, raw = tiny_policy(), batch_of()
        torch.manual_seed(5)
        policy({'action': raw['action'].clone(), 'observation.state': raw['observation.state']})
        self.assertTrue(torch.equal(a, policy.model.transformer.seen[-1]))

    def test_the_action_spaces_compute_loss_is_restored_after_the_call_and_after_a_failure(self):
        policy, raw = tiny_policy(), batch_of()
        space = policy.model.action_space
        batch = {'action': raw['action'], 'observation.state': raw['observation.state']}
        masking().masked_loss(policy, batch, raw['joint_mask'], raw['gripper_mask'])
        self.assertNotIn('compute_loss', vars(space))
        policy.model.transformer.forward = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom'))
        with self.assertRaises(RuntimeError):
            masking().masked_loss(policy, batch, raw['joint_mask'], raw['gripper_mask'])
        self.assertNotIn('compute_loss', vars(space))

    def test_malformed_masks_and_other_action_spaces_are_refused(self):
        policy, raw = tiny_policy(), batch_of()
        batch = {'action': raw['action'], 'observation.state': raw['observation.state']}
        good = raw['joint_mask']
        for joint, gripper in ((good[:, :5], raw['gripper_mask'][:, :5]), (good, raw['gripper_mask'][:2]), (good[0], raw['gripper_mask'][0])):
            with self.subTest(shape=tuple(joint.shape)), self.assertRaises(ValueError):
                masking().masked_loss(policy, batch, joint, gripper)
        policy.model.action_space = type('Other', (torch.nn.Module,), {'real_dim': 14})()
        with self.assertRaises(ValueError):
            masking().masked_loss(policy, batch, good, raw['gripper_mask'])

    def test_counts_are_seven_joint_elements_per_masked_step_and_one_gripper_element(self):
        raw = batch_of()
        self.assertEqual(masking().counts(raw['joint_mask'], raw['gripper_mask']), {'joint': 21, 'gripper': 3})


class LossCompositionTests(unittest.TestCase):
    def test_the_library_loss_in_this_recipe_is_one_mean_squared_error_term_over_the_8_real_dimensions(self):
        """What the masks remove from: read from the installed library, so a library change that adds a term (e.g. a BCE on the gripper)
        fails here instead of silently leaving the gripper mask without effect."""
        from lerobot.policies.xvla import action_hub, modeling_xvla
        source = inspect.getsource(action_hub.AutoActionSpace.compute_loss)
        self.assertIn('"joints_loss"', source)
        self.assertEqual(source.count('self.mse('), 1)
        self.assertNotIn('bce', source.lower())
        self.assertNotIn('gripper', source.lower())
        self.assertIn('total_loss = sum(losses.values())', inspect.getsource(modeling_xvla.XVLAPolicy.forward))
        policy = tiny_policy()
        losses = policy.model(action=torch.zeros(2, CHUNK, WIDTH), input_ids=torch.zeros(2, 1, dtype=torch.long),
                              image_input=torch.zeros(2, 1), image_mask=torch.ones(2, 1, dtype=torch.bool),
                              domain_id=torch.zeros(2, dtype=torch.long), proprio=torch.zeros(2, WIDTH))
        self.assertEqual(list(losses), ['joints_loss'])
        config = importlib.import_module('experiments.xvla_trial.preflight').make_config
        self.assertIn("cfg.action_mode, cfg.dtype, cfg.device = 'auto'", inspect.getsource(config))


@unittest.skipUnless(torch.cuda.is_available(), 'needs CUDA')
class RealModelTests(unittest.TestCase):
    """The masks on the real X-VLA model and real G2 rows (GPU; the controller's gate image has CUDA, the unit-test image does not)."""

    def test_real_model_real_rows(self):
        from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
        r, c = runner(), importlib.import_module('experiments.xvla_g2_recovery.contract')
        if not (c.CACHE/'model/model.safetensors').is_file():
            self.skipTest('base bundle not mounted')
        ds, starts, stats = c.load_data()
        collated = c.collate_rows([ds[i] for i in c.flagged_rows(ds, starts)])
        raw, joint, gripper = c.split_masks(collated)
        config = c.make_config('cpu')
        policy, params = r.load_fresh_policy(config)
        policy, config.device = policy.to('cuda'), 'cuda'
        pre, _ = make_xvla_pre_post_processors(config, stats)
        policy.train()

        def run(fn, raw_in):
            torch.manual_seed(7)
            policy.zero_grad(set_to_none=True)
            batch = pre({k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in raw_in.items()})
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = fn(batch)
            loss.backward()
            return loss.detach().clone(), [p.grad.clone() for p in params.values()]

        eq = lambda a, b: torch.equal(a[0], b[0]) and all(torch.equal(x, y) for x, y in zip(a[1], b[1]))
        plain = lambda batch: policy(batch)[0]
        masked = lambda batch: masking().masked_loss(policy, batch, joint, gripper)
        zeros = torch.zeros_like(joint)
        base = run(plain, raw)
        self.assertTrue(eq(base, run(lambda b: masking().masked_loss(policy, b, zeros, zeros), raw)))
        real = run(masked, raw)
        self.assertFalse(eq(base, real))
        for mask, dims in ((gripper, [7]), (joint, list(range(7)))):
            moved = {**raw, 'action': raw['action'].clone()}
            for b, j in mask.nonzero().tolist():
                moved['action'][b, j, dims] += .37
            self.assertTrue(eq(real, run(masked, moved)))
            self.assertFalse(eq(base, run(plain, moved)))


if __name__ == '__main__':
    unittest.main()
