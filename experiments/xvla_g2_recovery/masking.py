"""Masked X-VLA loss: which target elements of a training chunk contribute nothing (spec T4, U4, U9).

X-VLA (LeRobot 0.4.4) in this recipe uses the `auto` action space: the policy returns `sum(losses.values())` of one term,
`joints_loss = MSELoss()(pred[:, :, :8], target[:, :, :8])`, the mean over every element of the (batch, 30, 8) chunk. Action
dimensions 0-6 are the arm joints and 7 is the gripper. So there is exactly one loss term and the masks remove elements from it:

* `gripper_mask[b, j]` (the chunk step j is at a `forced_open` frame): element (b, j, 7) is removed;
* `joint_mask[b, j]` (the chunk step j is at a `noise_burst` frame): elements (b, j, 0..6) are removed.

Every other element is unchanged. The mean keeps its denominator, the count of all elements, so a kept element's gradient is exactly what
the unmasked loss gives it, and a batch whose masks remove everything has loss 0 and zero gradients.

The label is also an input of X-VLA: the noised chunk `noise*t + label*(1-t)` goes through the transformer, so a masked label that stayed in
the input would still reach the loss through every other element. A removed element's label is therefore replaced by 0.0 (the mean in the
normalised action space, and the value of the padding dimensions) before the model sees it. With that, perturbing a masked label changes
neither the loss nor any gradient, bit for bit. The random draws are unchanged (same shapes), so the run stays reproducible.

`masked_loss` runs the policy's own `forward` code: it only swaps `compute_loss` of the action space for the duration of the call.
"""
import torch

JOINT_DIMS = 7
GRIPPER_DIM = 7
REPLACEMENT = 0.0


def element_mask(joint_mask, gripper_mask, width, device):
    """(batch, steps, width) bool, True where the label contributes nothing; `width` is the model's action width (20)."""
    joint = torch.as_tensor(joint_mask, dtype=torch.bool, device=device)
    gripper = torch.as_tensor(gripper_mask, dtype=torch.bool, device=device)
    if joint.ndim != 2 or joint.shape != gripper.shape or width <= GRIPPER_DIM:
        raise ValueError('Masks must be two (batch, steps) boolean arrays of one shape')
    drop = torch.zeros(*joint.shape, width, dtype=torch.bool, device=device)
    drop[:, :, :JOINT_DIMS] = joint[:, :, None]
    drop[:, :, GRIPPER_DIM] = gripper
    return drop


def counts(joint_mask, gripper_mask):
    """Removed elements of a batch: joint elements (7 per masked step) and gripper elements, for the metrics."""
    return dict(joint=int(torch.as_tensor(joint_mask).sum())*JOINT_DIMS, gripper=int(torch.as_tensor(gripper_mask).sum()))


def masked_loss(policy, batch, joint_mask, gripper_mask):
    """The loss of `policy(batch)` with the masked target elements removed (see the module docstring)."""
    space = policy.model.action_space
    if not hasattr(space, 'real_dim') or space.real_dim != GRIPPER_DIM+1:
        raise ValueError('Masking is defined for the auto action space of 7 joints and a gripper')
    inputs = policy._build_model_inputs(batch)
    targets = policy._prepare_action_targets(batch)
    drop = element_mask(joint_mask, gripper_mask, targets.shape[-1], targets.device)
    if drop.shape[:2] != targets.shape[:2]:
        raise ValueError('Masks do not match the action chunk')
    targets = targets.masked_fill(drop, REPLACEMENT)

    def compute_loss(pred, target):
        pred, target = space._pad_to_model_dim(pred), space._pad_to_model_dim(target)
        if pred.shape != target.shape:
            raise ValueError(f'Shape mismatch: pred {tuple(pred.shape)} vs target {tuple(target.shape)}')
        # A removed element's prediction is replaced by its (label-free) target: zero difference, zero gradient.
        pred = torch.where(drop, target, pred)
        real = space.real_dim
        return {'joints_loss': space.mse(pred[:, :, :real], target[:, :, :real])*space.JOINTS_SCALE}

    space.compute_loss = compute_loss  # shadows the class method for this call only
    try:
        losses = policy.model(action=targets, **inputs)
    finally:
        del space.compute_loss
    return sum(losses.values())
