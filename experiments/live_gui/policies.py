"""The policies the live GUI can load, and the raw free-text instruction path. Robosuite image; a real policy needs a GPU.

`LivePolicy.act` is the arm adapter's own `act`, unchanged: the instruction must be one of the evaluated templates. `act_raw` runs
the same steps with one difference: instead of `protocol.eval_instruction` (which refuses any text outside the 12 templates), the
approved instruction `xvla_single_task.contract.TASK` is set to the given text for the duration of the call (`raw_instruction`),
and `xvla_g2_recovery.contract.observation` still runs, so its shape, dtype, finiteness and range checks are kept and only the
text gate is matched to the given text. Raw text is untrained wording: nothing produced through it is an evaluation.
"""
from contextlib import contextmanager
from dataclasses import dataclass

import torch

from experiments.vla_inputs_arm_xvla.adapter import IMAGE_KEYS
from experiments.vla_inputs_eval.adapters import check_action, check_observation, load_adapter
from experiments.xvla_g2_recovery import contract
from experiments.xvla_single_task import contract as single_task


@dataclass(frozen=True)
class PolicySpec:
    key: str
    label: str
    adapter: str
    checkpoint: str
    description: str


REGISTRY = {spec.key: spec for spec in (
    PolicySpec(key="g2_189290", label="G2 (A4) · 189,290",
               adapter="experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter",
               checkpoint="/ckpt/step_189290",
               description="X-VLA trained on G1's randomized data plus G2's recovery episodes, 17-value state (joints, wrist "
                           "wrench, finger forces); the checkpoint evaluated as arm A4 on G0's benchmark."),
)}


def validate_raw(text):
    """The raw instruction, stripped; empty or whitespace-only text is refused. Long text is passed through unchanged."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Raw instruction is empty")
    return stripped


@contextmanager
def raw_instruction(text):
    """Set the approved instruction `xvla_single_task.contract.observation` compares against to `text`; restored even on error."""
    original = single_task.TASK
    single_task.TASK = text
    try:
        yield
    finally:
        single_task.TASK = original


class LivePolicy:
    def __init__(self, spec):
        self.spec = spec
        self.adapter = load_adapter(spec.adapter, spec.checkpoint)

    @property
    def state_builder(self):
        return self.adapter.state_builder

    def reset(self):
        self.adapter.reset()

    def act(self, obs):
        return self.adapter.act(obs)

    def act_raw(self, obs):
        check_observation(obs)
        text = validate_raw(obs["instruction"])
        frame = {"observation.state": torch.tensor(obs["state"], dtype=torch.float32), "task": text}
        for key, image in zip(IMAGE_KEYS, obs["images"]):
            frame[key] = torch.from_numpy(image).permute(2, 0, 1).float() / 255
        with raw_instruction(text):
            processed = self.adapter.pre(contract.observation(frame))
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            action = self.adapter.post(self.adapter.policy.select_action(processed)).squeeze(0).float().cpu().numpy()
        check_action(action)
        return action

    def close(self):
        del self.adapter
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class RawInstructionAdapter:
    """A `LivePolicy` seen through its raw path, so `session.run_episode` takes it like any adapter."""
    name = "raw"

    def __init__(self, live):
        self.live = live

    @property
    def state_builder(self):
        return self.live.state_builder

    def reset(self):
        self.live.reset()

    def act(self, obs):
        return self.live.act_raw(obs)
