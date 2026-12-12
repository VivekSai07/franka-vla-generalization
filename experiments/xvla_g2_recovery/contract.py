"""X-VLA G2 training contract: G1's 3,000 randomized episodes plus G2's 1,200 recovery episodes, signals joined to the state.

Forked from `experiments.xvla_g1_rand` (G1, which trained A1). Training needs no simulator and runs in the admission image. The recipe
is A1's: microbatch 4 x accumulation 2, chunk 30, ten executed actions, the base checkpoint, the seed, the 17-value state, the optimiser,
the snapshots and the disk guard. What differs from the fork source:

* **Two sealed parents** (`forces.SEAL_RECORDS`): G1's `outputs/gen_g1_data/g1_20261110` (3,000 episodes of 452 frames, 2,700 train) and
  G2's `outputs/gen_g2_data/g2_20261211` (1,200 recovery episodes of 368-964 frames, 1,080 train, 120 validation, read from each plan).
  Each is bound by its `seal.json`, `plan.json`, `substitutions.json`, `provenance.json` against a fresh `provenance()` of its collection
  package, and `validation.json`; `--check` recomputes both fingerprints.
* **Variable length**: complete chunk starts are the sum over the training episodes of (length - 29); no chunk crosses an episode.
  Union order: G1's 2,700 training episodes, then G2's 1,080. A start is `(source, row)` with source 0 = G1 and 1 = G2.
* **Budget**: N = ceil10(starts / 9) updates of effective batch 8 (8/9 of an epoch, as A1's 126,900 of 1,142,100); the checkpoint grid
  is at A1's fractions of N and the warm-up is A1's 500 stretched by N / 126,900. Nothing is typed twice: everything derives from the
  starts, and `tests/test_starts.py` asserts the agreement.
* **Constants re-derived** from the union's training rows (spec U5): `forces.CONSTANTS_SHA256`. "The data differs."
* **Masks** (spec T4): the loader carries each chunk step's `forced_open` and `noise_burst` flag into the batch (`joint_mask`,
  `gripper_mask`); `masking.py` removes the masked elements from the loss. A batch without a masked element goes through
  `policy(batch)` unchanged, so with no mask the run is A1's, bit for bit (`--g1-equality`).
* `--g1-equality` replaces G1's `--m2-equivalence`: G1's own runner (bound as `REFERENCE_FILES`) and this one, pointed at G1's data alone
  with G1's constants and N = 126,900 (`g1_alone`), agree byte for byte over 30 updates.

Frozen for this run's lifetime: both collection packages and everything their `provenance()` hashes, S0's package, G1's training package.
"""
import hashlib
import json
import math
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from experiments.fixed_layout.contract import IMAGE, _same
from experiments.gen_g1_data import contract as g1_data_contract
from experiments.gen_g1_data import plan as g1_plan
from experiments.gen_g1_data import validate as g1_validate
from experiments.gen_g2_data import contract as g2_data_contract
from experiments.gen_g2_data import plan as g2_plan
from experiments.gen_g2_data import validate as g2_validate
from experiments.xvla_g2_recovery import forces
from experiments.xvla_trial import preflight as p
from experiments.xvla_trial.assets import claim_directory, require_assets, sha256, write_json
from experiments.xvla_single_task import contract as single_task
from experiments.xvla_single_task.contract import (
    make_config as _make_config, backward_microbatch, inventory, source_path,
)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = forces.SOURCE_NAMES  # ('g1', 'g2'): a start's first element is the position in this tuple
PARENTS = forces.ROOTS
CACHE = ROOT/'.cache/xvla_trial/bundle'
OUTPUT = ROOT/'outputs/train/xvla_g2_recovery_v1'
SCRATCH = OUTPUT.with_name(OUTPUT.name+'_preflight')
PROOF = OUTPUT.with_name(OUTPUT.name+'_resumeproof')
EQUIVALENCE = OUTPUT.with_name(OUTPUT.name+'_equivalence')
G1_EQUALITY = OUTPUT.with_name(OUTPUT.name+'_g1equality')
ADMISSION = OUTPUT.with_name(OUTPUT.name+'_admission')
CPU_ADMISSION = ADMISSION/'result.json'
SEAL_RECORDS = forces.SEAL_RECORDS
SEALS = tuple(SEAL_RECORDS[s] for s in SOURCE_NAMES)  # (G1's record, G2's record)
SEAL = {s: SEAL_RECORDS[s]['fingerprint'] for s in SOURCE_NAMES}
VALIDATION_RECORDS = {
    'g1': {'episodes': 3000, 'train': 2700, 'validation': 300,
           'distractor_counts': {'0': 150, '1': 450, '2': 750, '3': 750, '4': 600, '5': 300},
           'height_strata': {'0': 600, '1': 600, '2': 600, '3': 600, '4': 600},
           'start_regions': {'outer': 900, 'p2': 2100}, 'substituted_slots': 9,
           'held_out_pairs_collected': 0, 'signals_checked': True},
    'g2': {'episodes': 1200, 'frames': 658764, 'train': 1080, 'validation': 120,
           'kinds': {'drop': 480, 'move': 480, 'noise': 240},
           'distractor_counts': {'0': 60, '1': 180, '2': 300, '3': 300, '4': 240, '5': 120},
           'height_strata': {'0': 240, '1': 240, '2': 240, '3': 240, '4': 240},
           'start_regions': {'outer': 360, 'p2': 840}, 'substituted_slots': 63,
           'held_out_pairs_collected': 0, 'signals_checked': True},
}
CHUNK_SIZE = 30
SEED = 20261007  # A1's, M2's
# Pinned per source and checked against the sealed data (`_starts`, `tests/test_starts.py`): a G1 episode of 452 frames gives 423
# starts; G2's episodes give (length - 29) each, from the lengths pinned in `forces`.
FRAMES = {'g1': 1356000, 'g2': forces.G2_FRAMES}
TRAINING_ROWS_OF = {'g1': 2700*452, 'g2': 592796}
STARTS_OF = {'g1': 2700*(452-CHUNK_SIZE+1), 'g2': 561476}
TRAIN = tuple(range(2700))+tuple(range(3000, 3000+1080))  # global episode ids: G2's follow G1's
VAL = tuple(range(2700, 3000))+tuple(range(3000+1080, 3000+1200))
EPISODES = sum(forces.EPISODES.values())
TRAINING_ROWS = sum(TRAINING_ROWS_OF.values())
COMPLETE_STARTS = sum(STARTS_OF.values())  # 1142100 (G1) + 561476 (G2)
TOTAL_FRAMES = sum(FRAMES.values())
CAMERAS = ('observation.images.image', 'observation.images.image2')
REAL_STATE_DIM, JOINT_DIM = 17, 9  # 9 joint positions, then the 8 extras
DATASET_OBS = {'observation.state': (JOINT_DIM,), **{key: (3, 512, 512) for key in CAMERAS}}
OBS = {'observation.state': (REAL_STATE_DIM,), **{key: (3, 512, 512) for key in CAMERAS}}
MASK_KEYS = ('joint_mask', 'gripper_mask')  # (30,) bool per row: True where the chunk step is at a noise_burst / forced_open frame
MASKING = dict(gripper='forced_open', joints='noise_burst', elements='removed from the one joints_loss mean, denominator unchanged',
               label_in_model_input=0.0)

# The reference loop of the G1-equality gate: G1's runner and contract, imported only inside `runner.g1_equality`. Bound, so the proof
# is of equality with exactly these bytes; `tests/test_fork_hygiene.py` checks that importing it loads exactly these files.
REFERENCE_FILES = ('experiments/xvla_g1_rand/__init__.py', 'experiments/xvla_g1_rand/contract.py',
                   'experiments/xvla_g1_rand/forces.py', 'experiments/xvla_g1_rand/runner.py')

# Explicit consumed helpers; X-VLA base weights binding is via require_assets from xvla_trial.
# The list is exact: `tests/test_fork_hygiene.py` asserts it equals the repo modules that importing the contract and the runner
# load (plus this package's tests and README and the reference files). The rollout side (`eval_adapter.py`, `eval_tests/`) is
# deliberately absent: fixing an evaluation adapter after training must not invalidate the training binding.
SOURCE_FILES = (
    'experiments/xvla_trial/contract.py', 'experiments/xvla_trial/preflight.py',
    'experiments/xvla_trial/assets.py', 'experiments/xvla_single_task/contract.py',
    'experiments/gen_g1_data/__init__.py', 'experiments/gen_g1_data/plan.py',
    'experiments/gen_g1_data/contract.py', 'experiments/gen_g1_data/validate.py',
    'experiments/gen_g2_data/__init__.py', 'experiments/gen_g2_data/plan.py',
    'experiments/gen_g2_data/contract.py', 'experiments/gen_g2_data/validate.py',
    'experiments/gen_scene/__init__.py', 'experiments/gen_scene/conditions.py',
    'experiments/gen_scene/levels.py', 'experiments/gen_scene/pools.py',
    'experiments/props_p2_data/__init__.py', 'experiments/props_p2_data/plan.py',
    'experiments/props_scene/__init__.py', 'experiments/props_scene/constants.py',
    'experiments/fixed_layout/__init__.py', 'experiments/fixed_layout/contract.py',
    'experiments/vla_inputs_signals/__init__.py', 'experiments/vla_inputs_signals/contract.py',
    'experiments/vla_inputs_signals/sidecar.py',
    'experiments/xvla_g2_recovery/__init__.py', 'experiments/xvla_g2_recovery/contract.py',
    'experiments/xvla_g2_recovery/forces.py', 'experiments/xvla_g2_recovery/masking.py',
    'experiments/xvla_g2_recovery/runner.py',
    'experiments/xvla_g2_recovery/tests/test_contract.py',
    'experiments/xvla_g2_recovery/tests/test_runner.py',
    'experiments/xvla_g2_recovery/tests/test_fork_hygiene.py',
    'experiments/xvla_g2_recovery/tests/test_forces.py',
    'experiments/xvla_g2_recovery/tests/test_starts.py',
    'experiments/xvla_g2_recovery/tests/test_masking.py',
    'experiments/xvla_g2_recovery/tests/test_g1_equality.py',
    'experiments/xvla_g2_recovery/tests/test_g1_reference.py',
    'experiments/xvla_g2_recovery/tests/test_loader.py',
    'experiments/xvla_g2_recovery/README.md',
) + REFERENCE_FILES + tuple('installed/lerobot/'+name for name in (
    'policies/xvla/__init__.py', 'policies/xvla/action_hub.py', 'policies/xvla/configuration_florence2.py',
    'policies/xvla/configuration_xvla.py', 'policies/xvla/modeling_florence2.py',
    'policies/xvla/modeling_xvla.py', 'policies/xvla/processor_xvla.py',
    'policies/xvla/soft_transformer.py', 'policies/xvla/utils.py',
    'processor/__init__.py', 'processor/batch_processor.py', 'processor/converters.py',
    'processor/core.py', 'processor/delta_action_processor.py', 'processor/device_processor.py',
    'processor/env_processor.py', 'processor/factory.py', 'processor/gym_action_processor.py',
    'processor/hil_processor.py', 'processor/migrate_policy_normalization.py',
    'processor/normalize_processor.py', 'processor/observation_processor.py', 'processor/pipeline.py',
    'processor/policy_robot_bridge.py', 'processor/rename_processor.py', 'processor/tokenizer_processor.py',
    'policies/pretrained.py', 'policies/utils.py', 'policies/factory.py', 'optim/optimizers.py',
    'configs/policies.py', 'configs/types.py', 'datasets/lerobot_dataset.py',
    'datasets/utils.py', 'datasets/video_utils.py', 'utils/constants.py',
))

# 10 trained instructions, derived from the plan's TRAINED_CELLS (G2's plan reuses G1's). Held-out `milk->blue`/`bread->orange` are
# deliberately absent; the evaluation package approves them separately.
INSTRUCTIONS = tuple(sorted({g1_plan.instruction(obj, bin_colour) for obj, bin_colour, _ in g1_plan.TRAINED_CELLS}))


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sources():
    """The sources in use, as (position in SOURCE_NAMES, name)."""
    return [(SOURCE_NAMES.index(s), s) for s in forces.ACTIVE]


@lru_cache(maxsize=4)
def _planned(active):
    out = []
    for s in active:
        plan = json.loads((PARENTS[s]/'plan.json').read_text())
        out += [episode['instruction'] for episode in plan['episodes']]
    return tuple(out)


def planned_instructions():
    """Global episode id -> instruction, from the sealed plan.json files (G1's then G2's); the datasets must agree episode by episode."""
    return _planned(tuple(forces.ACTIVE))


def task_index_map(ds):
    """LeRobot numbers tasks by first appearance, not by the plan's sorted order: match by text."""
    table = {str(k): int(v) for k, v in zip(ds.meta.tasks.index, ds.meta.tasks['task_index'])}
    if set(table) != set(INSTRUCTIONS) or sorted(table.values()) != list(range(len(INSTRUCTIONS))):
        raise ValueError(f'Dataset tasks {sorted(table)} are not a bijection over the planned instructions')
    return table


@contextmanager
def approved_instruction(instruction):
    """Swap the approved instruction that `xvla_single_task.contract.observation` compares against.

    That module hardcodes a single `TASK` and is bound by several contracts, so it cannot be edited. The membership check keeps the
    guarantee the original provides: only a trained instruction is ever accepted (the held-out ones are not in `INSTRUCTIONS`).
    """
    if instruction not in INSTRUCTIONS:
        raise ValueError(f'Unapproved instruction: {instruction!r}')
    original = single_task.TASK
    single_task.TASK = instruction
    try:
        yield
    finally:
        single_task.TASK = original


def source_hashes():
    return {name: sha256(source_path(name)) for name in SOURCE_FILES}


def is_mountpoint(path):
    # os.path.ismount misses same-filesystem bind mounts. These fixed paths have no escapes.
    return str(path) in {line.split()[4] for line in Path('/proc/self/mountinfo').read_text().splitlines()}


def claim_output(path):
    """Exclusive token permits a newly created empty Docker output bind mount only."""
    path = Path(path).absolute()
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError('Symlink output forbidden')
    if path.exists():
        if not path.is_dir() or not is_mountpoint(path) or any(path.iterdir()):
            raise FileExistsError('Preserve existing output; no overwrite; resume only via --resume')
    else:
        claim_directory(path)
    with (path/'run_claim.json').open('x') as stream:
        json.dump({'purpose': 'xvla_g2_recovery', 'resume': False, 'required_image': IMAGE}, stream)


def claim_resume(path):
    """Resume only the bind-mounted output that a fresh claim created; every resume leaves a token."""
    path = Path(path).absolute()
    if any(item.is_symlink() for item in (path, *path.parents)):
        raise ValueError('Symlink output forbidden')
    claim = path/'run_claim.json'
    if not path.is_dir() or not is_mountpoint(path) or not claim.is_file():
        raise FileExistsError('Resume needs the original bind-mounted output holding run_claim.json')
    if json.loads(claim.read_text()) != {'purpose': 'xvla_g2_recovery', 'resume': False,
                                         'required_image': IMAGE}:
        raise ValueError('run_claim.json is not this package\'s claim')
    number = len(list(path.glob('resume_claim_*.json')))+1
    with (path/f'resume_claim_{number:02d}.json').open('x') as stream:
        json.dump({'purpose': 'xvla_g2_recovery', 'resume': number, 'required_image': IMAGE}, stream)
    return number


def require_fields(actual, expected, message):
    if any(not _same(actual.get(key), value) for key, value in expected.items()):
        raise ValueError(message)


# --- starts: variable-length episodes ------------------------------------------------------------

def starts_from_lengths(lengths, source=0, base=0):
    """Complete chunk starts of consecutive episodes of the given lengths: (source, row) for every row t with t+29 in its episode.

    An episode of L frames gives L - 29 starts and none crosses into the next episode; an episode shorter than a chunk gives none, which
    is refused (every sealed episode is far longer).
    """
    out, offset = [], int(base)
    for length in lengths:
        if length < CHUNK_SIZE:
            raise ValueError(f'An episode of {length} frames holds no complete chunk of {CHUNK_SIZE}')
        out += [(source, offset+j) for j in range(length-CHUNK_SIZE+1)]
        offset += length
    return out


@lru_cache(maxsize=4)
def _starts(active):
    lay = forces.layout(active)
    out = []
    for s in active:
        train_lengths = lay.source_lengths[s][:forces.TRAIN_EPISODES[s]]
        found = starts_from_lengths(train_lengths, SOURCE_NAMES.index(s))
        if (len(found), sum(train_lengths)) != (STARTS_OF[s], TRAINING_ROWS_OF[s]):
            raise ValueError(f'{s.upper()} training rows or complete starts differ from the pinned counts')
        out += found
    return tuple(out)


def complete_starts():
    """Every complete training chunk start, G1's 2,700 training episodes first, then G2's 1,080, each in file order."""
    return list(_starts(tuple(forces.ACTIVE)))


def flags_of_chunk(flags, row):
    """The flags of the 30 chunk steps starting at dataset row `row` (a (rows,) bool array of a source)."""
    chunk = flags[row:row+CHUNK_SIZE]
    if len(chunk) != CHUNK_SIZE:
        raise ValueError('Chunk runs past the end of the dataset')
    return chunk


# --- the loader ----------------------------------------------------------------------------------

def joined_state(state, episode_index, frame_index):
    """(17,) float32: the dataset's 9 joint positions, then the 8 standardised extras of the same (global episode, frame)."""
    state = torch.as_tensor(state)
    if state.dtype != torch.float32 or state.shape != (JOINT_DIM,) or not torch.isfinite(state).all():
        raise ValueError('Finite float32 dataset state of exactly 9 joint positions required')
    return torch.cat([state, torch.from_numpy(forces.extra_state(episode_index, frame_index))])


class JoinedDataset:
    """The datasets of the active sources, indexed by `(source, row)`, each row's state joined to the sealed signals' extras and each
    chunk's step flags attached.

    The seals and the derived constants are verified when it is built. A row that is not at its sealed position (the dataset's own
    `episode_index`, `frame_index` against the pinned lengths) is an error, so a shifted, duplicated or missing signal row cannot be
    joined. The row's `episode_index` becomes the global episode id (G2's follow G1's), so the identity checks see one namespace.
    `joint_mask[j]` is the `noise_burst` flag of the dataset row `row + j` and `gripper_mask[j]` its `forced_open` flag, j = 0..29:
    the flags of the *target* chunk steps, not of the observation frame.
    """

    def __init__(self, datasets, flags):
        forces.table()  # verifies the sealed records and the pinned constants before a single row is read
        self.lay = forces.layout()
        self.datasets, self.flags = dict(datasets), dict(flags)
        if set(self.datasets) != {i for i, _ in sources()} or set(self.flags) != set(self.datasets):
            raise ValueError('A dataset and its flags are needed for every active source')

    def __len__(self):
        return sum(len(ds) for ds in self.datasets.values())

    def __getitem__(self, key):
        source, i = key
        name = SOURCE_NAMES[source]
        row = dict(self.datasets[source][i])
        episode, frame = int(row['episode_index']), int(row['frame_index'])
        global_episode, expected_frame = self.lay.locate(self.lay.global_row(name, i))
        if (self.lay.episode_base[name]+episode, frame) != (global_episode, expected_frame):
            raise ValueError(f'Dataset row {int(i)} is at (episode, frame) ({episode}, {frame}), not its sealed position')
        if frame+CHUNK_SIZE > int(self.lay.lengths[global_episode]):
            raise ValueError('A training chunk must lie inside its episode')
        forced, noise = self.flags[source]
        for column, table in (('forced_open', forced), ('noise_burst', noise)):
            if column in row and bool(torch.as_tensor(row[column]).reshape(-1)[0]) != bool(table[i]):
                raise ValueError(f'Dataset row {int(i)}: {column} differs from the flag table')
        row['episode_index'] = torch.tensor(global_episode, dtype=torch.int64)
        row['observation.state'] = joined_state(row['observation.state'], global_episode, frame)
        row['joint_mask'] = torch.from_numpy(flags_of_chunk(noise, i).copy())
        row['gripper_mask'] = torch.from_numpy(flags_of_chunk(forced, i).copy())
        return row


def _summary(stacked):
    return {'mean': stacked.mean(0), 'std': stacked.std(0, unbiased=False), 'min': stacked.amin(0), 'max': stacked.amax(0)}


def selected_stats(columns):
    """Training-row statistics: 17 state values (the 9 as G1 computes them, then the standardised extras), 8 action values.

    `columns[source_position]` holds the raw dataset columns (`state` (n, 9), `action` (n, 8), float32) of every row of a source in
    file order. The statistics are of the training rows, in union order; the first 9 state entries are computed on their own, exactly
    as G1's, and the extras' are of the standardised rows as the model receives them.
    """
    lay = forces.layout()
    states, actions, extras = [], [], []
    for position, name in sources():
        n = sum(lay.source_lengths[name][:forces.TRAIN_EPISODES[name]])
        if n != TRAINING_ROWS_OF[name]:
            raise ValueError('Statistics require every training row exactly once')
        states.append(columns[position]['state'][:n])
        actions.append(columns[position]['action'][:n])
        first = lay.source_base[name]
        extras.append(forces.table()[first:first+n])
    stacked = {'observation.state': torch.from_numpy(np.concatenate(states)), 'action': torch.from_numpy(np.concatenate(actions)),
               'extras': torch.from_numpy(np.concatenate(extras))}
    for key, size in (('observation.state', JOINT_DIM), ('action', 8), ('extras', forces.N_EXTRA)):
        value = stacked[key]
        if value.dtype != torch.float32 or value.shape != (TRAINING_ROWS, size) or not torch.isfinite(value).all():
            raise ValueError('Finite unpadded real FP32 state9/action8 required')
    state, extra = _summary(stacked['observation.state']), _summary(stacked['extras'])
    return {'observation.state': {name: torch.cat([state[name], extra[name]]) for name in state},
            'action': _summary(stacked['action'])}


def observation(frame):
    """The shared `observation` check for the 17-value state: real inputs and the approved instruction only."""
    if set(frame) != set(OBS)|{'task'} or frame['task'] != single_task.TASK:
        raise ValueError('Inference accepts only real observations and the approved instruction')
    for key, shape in OBS.items():
        value = frame[key]
        if value.shape != shape or value.dtype != torch.float32 or not torch.isfinite(value).all():
            raise ValueError('Invalid physical observation')
        if key in CAMERAS and (value.min() < 0 or value.max() > 1):
            raise ValueError('RGB must be float32 [0,1], without LIBERO rotation')
    return dict(frame)


def global_rows(rows):
    """Global row indices (for `forces.expected_extras`) of `(source, row)` starts."""
    lay = forces.layout()
    return [lay.global_row(SOURCE_NAMES[source], row) for source, row in rows]


def check_model_inputs(policy, batch, raw_state, rows):
    """What the model will actually see: 17 real state values, the rest zero padding, the extras exactly as standardised.

    `raw_state` is the (n, 17) state of the collated rows and `rows` their `(source, row)` starts. The expected extras are
    recomputed from the sealed signals for those rows, so a loader that left them raw, shifted or truncated them fails.
    """
    inputs = policy._build_model_inputs(batch)
    size = raw_state.shape[0]
    if raw_state.shape != (size, REAL_STATE_DIM) or len(rows) != size:
        raise ValueError('Model input precheck needs one 17-value state and one dataset row index per sample')
    expected = torch.from_numpy(forces.expected_extras(global_rows(rows)))
    expected_mask = torch.tensor([[True, True, False]]*size, device=inputs['image_mask'].device)
    if (inputs['image_input'].shape != (size, 3, 3, 224, 224)
            or inputs['proprio'].shape != (size, 20) or inputs['input_ids'].shape != (size, 64)
            or not torch.equal(inputs['image_mask'], expected_mask)
            or torch.count_nonzero(inputs['image_input'][:, 2]) != 0
            or torch.count_nonzero(inputs['domain_id']) != 0
            or not torch.equal(inputs['proprio'][:, :JOINT_DIM].cpu(), raw_state[:, :JOINT_DIM].cpu())
            or not torch.equal(inputs['proprio'][:, JOINT_DIM:REAL_STATE_DIM].cpu(), expected)
            or not torch.equal(raw_state[:, JOINT_DIM:].cpu(), expected)
            or torch.count_nonzero(inputs['proprio'][:, REAL_STATE_DIM:]) != 0
            or any(not torch.isfinite(x).all() for x in inputs.values())):
        raise ValueError('Model image/proprio/token/domain precheck failed')
    if batch.get('action') is not None and batch['action'].shape != (size, 30, 8):
        raise ValueError('Real action batch shape changed')
    return dict(image_shape=list(inputs['image_input'].shape), image_mask=inputs['image_mask'].tolist(),
                proprio_shape=list(inputs['proprio'].shape), real_state_dim=REAL_STATE_DIM,
                extra_state_dim=REAL_STATE_DIM-JOINT_DIM, real_action_dim=8,
                state_identity_exact=True, extras_standardised_exact=True,
                domain=0, token_shape=list(inputs['input_ids'].shape),
                privileged_inputs=False, libero_rotation=False)


def policy_row(row, training):
    ids = TRAIN if training else TRAIN+VAL
    episode = row.get('episode_index')
    if isinstance(episode, torch.Tensor):
        if episode.ndim != 0 or episode.dtype != torch.int64:
            raise ValueError('Episode identity must be a scalar integer')
        episode = episode.item()
    if (type(episode) is not int or episode not in ids
            or row.get('task') != planned_instructions()[episode]
            or {key for key in row if key.startswith('observation.')} != set(OBS)):
        raise ValueError('Unapproved episode/instruction/observation')
    with approved_instruction(planned_instructions()[episode]):
        observation({key: row[key] for key in (*OBS, 'task')})
    action, pad = row.get('action'), row.get('action_is_pad')
    if (not isinstance(action, torch.Tensor) or action.shape != (CHUNK_SIZE, 8)
            or action.dtype != torch.float32 or not torch.isfinite(action).all()
            or not isinstance(pad, torch.Tensor) or pad.shape != (CHUNK_SIZE,)
            or pad.dtype != torch.bool or pad.any()):
        raise ValueError('Finite real chunk actions and complete unpadded chunk required')
    for key in MASK_KEYS:
        if not isinstance(row.get(key), torch.Tensor) or row[key].shape != (CHUNK_SIZE,) or row[key].dtype != torch.bool:
            raise ValueError(f'{key} must be a boolean flag for each of the {CHUNK_SIZE} chunk steps')
    return {key: row[key] for key in (*OBS, 'task', 'action', 'action_is_pad', *MASK_KEYS)}


def collate_rows(rows):
    if len(rows) != 4:
        raise ValueError('Exactly four training rows per microbatch')
    return default_collate([policy_row(row, True) for row in rows])


def split_masks(raw):
    """(raw without the masks, joint_mask, gripper_mask): the masks never go through the model's processors."""
    rest = {key: value for key, value in raw.items() if key not in MASK_KEYS}
    return rest, raw['joint_mask'], raw['gripper_mask']


def sample_batches(starts):
    expected = complete_starts()
    if starts != expected:
        raise ValueError(f'Exactly {len(expected)} complete ordered training starts required')
    generator = torch.Generator().manual_seed(SEED)
    while True:
        order = torch.randperm(len(starts), generator=generator).tolist()
        for offset in range(0, len(order), 4):
            yield [starts[j] for j in order[offset:offset+4]]


def checked_rows(starts):
    """Groups of four starts the admission and the first update check by hand, per source in use: its first start, the last start of
    its first episode, the first start of its second and its last."""
    lay, groups, base = forces.layout(), [], 0
    for _, name in sources():
        first = lay.source_lengths[name][0]-CHUNK_SIZE+1  # starts of the source's first episode
        groups.append([starts[base], starts[base+first-1], starts[base+first], starts[base+STARTS_OF[name]-1]])
        base += STARTS_OF[name]
    return groups


def check_masks(ds, rows, collated):
    """The collated batch's masks are the flag tables' values at rows `row .. row+29` of each start, in order."""
    for k, (source, row) in enumerate(rows):
        forced, noise = ds.flags[source]
        if (not np.array_equal(collated['gripper_mask'][k].numpy(), forced[row:row+CHUNK_SIZE])
                or not np.array_equal(collated['joint_mask'][k].numpy(), noise[row:row+CHUNK_SIZE])):
            raise ValueError('The batch masks are not the flags of the chunk steps')
    return dict(gripper_steps_masked=int(collated['gripper_mask'].sum()), joint_steps_masked=int(collated['joint_mask'].sum()))


def flagged_rows(ds, starts):
    """Four starts whose chunks hold masked steps: the first and the last start with a `forced_open` step and with a `noise_burst`
    step (G2's flags; the admission checks the loader on exactly the windows the masks exist for)."""
    picks = []
    for index in (0, 1):
        flags = ds.flags[1][index]
        rows = np.array([row for source, row in starts if source == 1], dtype=np.int64)
        cumulative = np.concatenate([[0], np.cumsum(flags, dtype=np.int64)])
        hit = np.flatnonzero(cumulative[rows+CHUNK_SIZE]-cumulative[rows] > 0)
        if not len(hit):
            raise ValueError('No complete start holds a masked step')
        picks += [(1, int(rows[hit[0]])), (1, int(rows[hit[-1]]))]
    return picks


@contextmanager
def g1_alone(reference):
    """Point this contract at G1's data alone, with G1's own numbers read from `reference` (G1's contract): the sources, the split, the
    counts and N = 126,900. Only the data and the budget are rebound; anything else that differs (instructions, chunk, seed) refuses.
    Restored on exit, also when the body raises.
    """
    if (INSTRUCTIONS != reference.INSTRUCTIONS or CHUNK_SIZE != reference.CHUNK_SIZE or SEED != reference.SEED
            or STARTS_OF['g1'] != reference.COMPLETE_STARTS or TRAINING_ROWS_OF['g1'] != reference.TRAINING_ROWS
            or FRAMES['g1'] != reference.TOTAL_FRAMES or forces.TRAIN_EPISODES['g1'] != reference.TRAIN_EPISODES):
        raise ValueError('The reference differs from G1 in more than the data and the budget')
    names = ('TRAIN', 'VAL', 'TOTAL_UPDATES', 'COMPLETE_STARTS', 'TRAINING_ROWS', 'EPISODES', 'TOTAL_FRAMES')
    saved = {name: globals()[name] for name in names}
    try:
        with forces.profile(['g1']):
            globals().update(TRAIN=reference.TRAIN, VAL=reference.VAL, TOTAL_UPDATES=reference.TOTAL_UPDATES,
                             COMPLETE_STARTS=reference.COMPLETE_STARTS, TRAINING_ROWS=reference.TRAINING_ROWS,
                             EPISODES=reference.EPISODES, TOTAL_FRAMES=reference.TOTAL_FRAMES)
            yield
    finally:
        globals().update(saved)


# --- binding -------------------------------------------------------------------------------------

def parent_fingerprints():
    """Full recomputation over every file of each parent; `--check` only (about 33 GB of G1 and 16 GB of G2)."""
    return {'g1': g1_validate.fingerprint(PARENTS['g1']), 'g2': g2_validate.fingerprint(PARENTS['g2'])}


def _source_binding(name, plan_module, data_contract, validate_plan):
    parent, record = PARENTS[name], SEAL_RECORDS[name]
    if json.loads((parent/'seal.json').read_text()) != record:
        raise ValueError(f'Approved {name.upper()} parent seal record changed')
    plan = json.loads((parent/'plan.json').read_text())
    validate_plan(plan)
    if plan_module.digest(plan) != record['plan_sha256']:
        raise ValueError(f'{name.upper()} plan of record differs from the sealed plan digest')
    substitutions = json.loads((parent/'substitutions.json').read_text())
    if plan_module.digest(substitutions) != record['substitutions_sha256']:
        raise ValueError(f'{name.upper()} substitutions are not the sealed record')
    recorded = json.loads((parent/'provenance.json').read_text())
    current = data_contract.provenance()
    if recorded != current or plan_module.digest(recorded) != record['provenance_sha256']:
        raise ValueError(f'{name.upper()} source provenance drifted from the sealed snapshot')
    validation = json.loads((parent/'validation.json').read_text())
    if set(validation) != set(VALIDATION_RECORDS[name]):
        raise ValueError(f'{name.upper()} validation record has other fields than the sealed one')
    require_fields(validation, VALIDATION_RECORDS[name], f'{name.upper()} validation proof changed')
    return dict(dataset_fingerprint=record['fingerprint'], seal_sha256=sha256(parent/'seal.json'),
                plan_sha256=record['plan_sha256'], provenance_sha256=record['provenance_sha256'],
                validation_sha256=digest_json(validation), provenance=current)


def current_binding():
    """Cheap, repeatable rehash of both parents' small files, their collection sources, the signals and the assets.

    Each `provenance.json` must equal a fresh `provenance()` of its collection package (`gen_g1_data`, `gen_g2_data`) and hash to the
    digest its seal recorded, so editing any file a collection depended on is caught here. The signals entry pins the sealed records,
    their file digests, G2's episode lengths and the derived extra-state constants.
    """
    datasets = {'g1': lambda: _source_binding('g1', g1_plan, g1_data_contract, g1_plan.validate_plan),
                'g2': lambda: _source_binding('g2', g2_plan, g2_data_contract, g2_plan.validate_plan)}
    return dict(datasets={s: datasets[s]() for s in forces.ACTIVE}, signals=forces.binding(),
                sources=source_hashes(), assets=require_assets(), required_image=IMAGE)


def semantic_gate():
    """The collections' own semantic proofs (counts, balance, no held-out pair), bound by digest."""
    return {s: json.loads((PARENTS[s]/'validation.json').read_text()) for s in forces.ACTIVE}


def cpu_proof(binding, semantic, stats, processor, parent_fingerprints, census):
    return dict(status='passed', gpu_executed=False, optimizer_updates=0, binding=binding,
                semantic_gate=semantic, training_rows=TRAINING_ROWS,
                complete_training_chunks=COMPLETE_STARTS,
                train_episodes=list(TRAIN), validation_episodes=list(VAL),
                parent_fingerprints_recomputed={s: parent_fingerprints[s] == SEAL[s] for s in forces.ACTIVE},
                extra_constants=forces.constants_json(forces.constants()),
                extra_clipping_rates=forces.clipping_rates(),
                masking_census=census,
                training_stats=stats, training_stats_digest=digest_json(stats),
                processor_check=processor, processor_digest=digest_json(processor))


def validate_cpu(report, binding):
    require_fields(report, dict(status='passed', gpu_executed=False, optimizer_updates=0,
                   binding=binding, training_rows=TRAINING_ROWS,
                   complete_training_chunks=COMPLETE_STARTS,
                   train_episodes=list(TRAIN), validation_episodes=list(VAL),
                   parent_fingerprints_recomputed={s: True for s in forces.ACTIVE},
                   extra_constants=forces.constants_json(forces.constants())),
                   'Current full CPU admission required')
    validations = {s: binding['datasets'][s]['validation_sha256'] for s in forces.ACTIVE}
    if (set(report.get('semantic_gate') or {}) != set(validations)
            or any(digest_json(report['semantic_gate'][s]) != validations[s] for s in validations)
            or not report.get('training_stats') or not report.get('processor_check')
            or digest_json(report['training_stats']) != report.get('training_stats_digest')
            or digest_json(report['processor_check']) != report.get('processor_digest')):
        raise ValueError('CPU semantic/statistics/processor proof changed')


def admission():
    binding = current_binding()
    validate_cpu(json.loads(CPU_ADMISSION.read_text()), binding)
    return binding


def read_columns(data_root, names):
    """Whole columns of a LeRobot v3 dataset's parquet files, in file order: list columns as (rows, width), the rest as (rows,)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    files = sorted((Path(data_root)/'data').rglob('*.parquet'))
    table = pa.concat_tables([pq.read_table(path, columns=list(names)) for path in files])
    out = {}
    for name in names:
        column = table.column(name).combine_chunks()
        if pa.types.is_list(column.type):
            out[name] = column.flatten().to_numpy(zero_copy_only=False).reshape(len(column), -1)
        else:
            out[name] = column.to_numpy(zero_copy_only=False)
    return out


def verify_columns(name, cols, task_of_episode):
    """Every row of the source is at its sealed position, in its planned episode, with its planned instruction."""
    lengths = np.array(forces.layout().source_lengths[name])
    episode = np.repeat(np.arange(len(lengths)), lengths)
    frame = np.arange(int(lengths.sum()))-np.repeat(np.concatenate([[0], np.cumsum(lengths)[:-1]]), lengths)
    if (len(cols['index']) != lengths.sum() or not np.array_equal(cols['index'], np.arange(len(episode)))
            or not np.array_equal(cols['episode_index'], episode) or not np.array_equal(cols['frame_index'], frame)
            or not np.array_equal(cols['task_index'], np.asarray(task_of_episode)[episode])):
        raise ValueError('Raw episode/frame/instruction membership mismatch')


def check_flags_against_traces(root, lengths, flags):
    """The dataset's `forced_open` and `noise_burst` columns equal the sealed `episodes/episode_NNNN.npz` traces, episode by episode."""
    start = 0
    for i, length in enumerate(lengths):
        with np.load(Path(root)/'episodes'/f'episode_{i:04d}.npz', allow_pickle=False) as trace:
            if (not np.array_equal(trace['forced_open'], flags[0][start:start+length])
                    or not np.array_equal(trace['noise_burst'], flags[1][start:start+length])):
                raise ValueError(f'Episode {i}: the dataset flags differ from the sealed trace')
        start += length


def load_source(name):
    """One sealed dataset: the LeRobot dataset, its verified columns and its flags (all False where it records none)."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.utils import dataset_to_policy_features
    data = PARENTS[name]/'dataset'
    lay = forces.layout()
    info = json.loads((data/'meta/info.json').read_text())
    # LeRobot's own split metadata calls every episode "train"; the real split is the plan's.
    require_fields(info, dict(total_episodes=forces.EPISODES[name], total_frames=FRAMES[name], total_tasks=len(INSTRUCTIONS),
                              fps=30, splits={'train': f'0:{forces.EPISODES[name]}'}),
                   f'{name.upper()} dataset metadata mismatch')
    ds = LeRobotDataset(repo_id=data.name, root=data, delta_timestamps={'action': [i/30 for i in range(CHUNK_SIZE)]})
    features = dataset_to_policy_features(ds.features)
    if ({k: tuple(v.shape) for k, v in features.items() if k.startswith('observation.')} != DATASET_OBS
            or tuple(features['action'].shape) != (8,) or len(ds) != FRAMES[name]):
        raise ValueError('Real dataset state/action/task schema mismatch')
    planned = planned_instructions()[lay.episode_base[name]:lay.episode_base[name]+forces.EPISODES[name]]
    table = task_index_map(ds)
    task_of_episode = tuple(table[x] for x in planned)
    episodes = ds.meta.episodes
    if len(episodes) != forces.EPISODES[name]:
        raise ValueError(f'Exactly {forces.EPISODES[name]} {name.upper()} episodes; other packages\' metadata forbidden')
    first = 0
    for i, length in enumerate(lay.source_lengths[name]):
        require_fields(episodes[i], dict(episode_index=i, length=length, tasks=[planned[i]],
                       dataset_from_index=first, dataset_to_index=first+length),
                       f'{name.upper()} episode identity/instruction/length/boundary mismatch')
        first += length
    flag_names = ['forced_open', 'noise_burst'] if name == 'g2' else []
    cols = read_columns(data, ['index', 'episode_index', 'frame_index', 'task_index', 'observation.state', 'action']+flag_names)
    verify_columns(name, cols, task_of_episode)
    flags = tuple(cols[k].astype(bool) if k in cols else np.zeros(FRAMES[name], dtype=bool) for k in ('forced_open', 'noise_burst'))
    if name == 'g2':
        check_flags_against_traces(PARENTS[name], lay.source_lengths[name], flags)
    columns = dict(state=cols['observation.state'].astype(np.float32, copy=False),
                   action=cols['action'].astype(np.float32, copy=False))
    return ds, columns, flags


def masking_census(flags_by_source):
    """What the masks remove over one epoch of complete starts: flagged training frames, the chunk steps they fill and the starts
    that contain one, per source in use."""
    lay, out = forces.layout(), {}
    for position, name in sources():
        lengths = lay.source_lengths[name][:forces.TRAIN_EPISODES[name]]
        offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        starts = np.concatenate([o+np.arange(length-CHUNK_SIZE+1) for o, length in zip(offsets, lengths)])
        n = int(sum(lengths))
        entry = dict(training_frames=n, complete_starts=len(starts))
        for key, flags in zip(('forced_open', 'noise_burst'), flags_by_source[position]):
            cumulative = np.concatenate([[0], np.cumsum(flags[:n], dtype=np.int64)])
            inside = cumulative[starts+CHUNK_SIZE]-cumulative[starts]
            entry[key] = dict(frames=int(flags[:n].sum()), chunk_steps=int(inside.sum()), starts_touched=int((inside > 0).sum()))
        out[name] = entry
    return out


def load_data():
    """Dataset-only reader of the active sources. Never library/global stats, pilot manifest or old adapter.

    Returns the joined dataset, the complete starts and the training statistics."""
    datasets, flags, columns = {}, {}, {}
    for position, name in sources():
        datasets[position], columns[position], flags[position] = load_source(name)
    return JoinedDataset(datasets, flags), complete_starts(), selected_stats(columns)


def statistics_json(stats):
    return {key: {name: value.tolist() for name, value in values.items()} for key, values in stats.items()}


def prepare_data():
    gate = admission()
    ds, starts, stats = load_data()
    if statistics_json(stats) != json.loads(CPU_ADMISSION.read_text())['training_stats']:
        raise ValueError('Fresh train-only statistics differ from current CPU admission')
    return ds, starts, stats, gate


# --- budget: everything derives from the starts --------------------------------------------------

def ceil_to_ten(value):
    return -(-value//10)*10


def total_updates_for(starts):
    """N = the starts / 9 rounded up to a multiple of 10: N x 8 starts drawn are 8/9 of an epoch (A1's 126,900 of 1,142,100)."""
    return ceil_to_ten(-(-starts//9))


A1_UPDATES, A1_WARMUP = 126900, 500
FRACTIONS = (0.4, 0.6, 0.7, 0.8, 0.9, 1.0)  # of N, as A1's grid 50,760 .. 126,900
TOTAL_UPDATES = total_updates_for(COMPLETE_STARTS)  # 189,290
# Disk: 7 checkpoints (6x3.3 + 9.9 = 29.7 GB) plus the resume snapshot working set (2 kept + 1 being written = 3x~10.5 GB = 31.5 GB)
# peaks at ~61.2 GB; the runner's disk guard is 65 GiB (A1's; the checkpoint count and sizes are the same).
# Resume snapshot (model + Adam + RNG, ~10.5 GB, ~16 s to write) every 2,600 updates, as A1.
SNAPSHOT_EVERY = 2600
KEEP_SNAPSHOTS = 2


def checkpoint_grid(total):
    return (1, *[round(fraction*total) for fraction in FRACTIONS])


def warmup_updates(total=None):
    return round(A1_WARMUP*(TOTAL_UPDATES if total is None else total)/A1_UPDATES)


def snapshot_updates(preflight):
    """Updates after which a resume snapshot is written; the final update has the final checkpoint."""
    every, maximum = (1, 2) if preflight else (SNAPSHOT_EVERY, TOTAL_UPDATES)
    return list(range(every, maximum, every))


def learning_rate(update):
    """A1's schedule, stretched to this horizon: linear warm-up to 1e-4, then cosine decay to 1e-5 over the rest.

    The shared helper hard-caps `update` at 5000 and `make_config` fixes `scheduler_decay_steps` at 5000, so a longer run would raise at
    update 5001. That file is bound by several contracts, so it cannot be edited. The warm-up is A1's 500 x N / 126,900, rounded
    (it is 500 at N = 126,900, so this reduces to A1's schedule bit for bit).
    """
    if type(update) is not int or not 1 <= update <= TOTAL_UPDATES:
        raise ValueError(f'Update must be integer in [1,{TOTAL_UPDATES}]')
    warmup = warmup_updates()
    if update <= warmup:
        return 1e-4*update/warmup
    span = TOTAL_UPDATES-warmup
    return 1e-5+.5*(1e-4-1e-5)*(1+math.cos(math.pi*(update-warmup)/span))


def set_learning_rate(optimizer, update):
    """Port of the shared setter bound to the local schedule; same group checks and vlm scale."""
    lr = learning_rate(update)
    if [g['name'] for g in optimizer.param_groups] != ['vlm', 'soft_prompts', 'other']:
        raise ValueError('Expected all three native named optimizer groups')
    for group in optimizer.param_groups:
        scale = .1 if group['name'] == 'vlm' else 1.
        if (not math.isclose(group['weight_decay'], 1e-4*scale, rel_tol=0, abs_tol=1e-15)
                or tuple(group['betas']) != (.9, .95) or group['eps'] != 1e-8):
            raise ValueError('Native optimizer recipe changed')
        group['lr'] = lr*scale


def make_config(device):
    """Shared config with the decay horizon stretched to the local schedule and the state feature widened to 17.

    LeRobot's state normalisation stays `IDENTITY` (the shared `make_config` raises otherwise): the extras are standardised by
    `forces`, not by the normaliser, and the first 9 values stay raw radians.
    """
    from lerobot.configs.types import FeatureType, PolicyFeature
    config = _make_config(device)
    config.scheduler_decay_steps = TOTAL_UPDATES
    config.input_features = {**config.input_features,
                             'observation.state': PolicyFeature(type=FeatureType.STATE, shape=OBS['observation.state'])}
    config.validate_features()
    if config.normalization_mapping['STATE'].value != 'IDENTITY' or REAL_STATE_DIM > config.max_state_dim:
        raise ValueError('The 17 real state values must pass through IDENTITY normalisation into the 20 proprio slots')
    return config


def recipe(preflight):
    return dict(purpose='xvla_g2_recovery_preflight' if preflight else 'xvla_g2_recovery',
                seed=SEED, max_optimizer_updates=2 if preflight else TOTAL_UPDATES,
                microbatch=4, accumulation=2, effective_batch=8, chunk_size=CHUNK_SIZE, n_action_steps=10,
                precision='fp32_parameters_gradients_adam_bf16_autocast',
                optimizer=dict(peak_lr=1e-4, vlm_scale=.1, soft_prompt_scale=1., weight_decay=1e-4,
                               vlm_weight_decay=1e-5, betas=[.9, .95], eps=1e-8, clip=10.),
                schedule=dict(warmup=warmup_updates(), total=TOTAL_UPDATES, floor_fraction=.1),
                masking=MASKING,
                train_episodes=list(TRAIN), validation_episodes=list(VAL),
                optimizer_storage='final_only', resume='manual_from_verified_snapshot',
                snapshot_updates=snapshot_updates(preflight), keep_snapshots=KEEP_SNAPSHOTS,
                autotune=False, retries=False)


def checkpoint_updates(preflight):
    # Update 1 and A1's fractions of N. Disk-bound: 6x3.3 + 9.9 = 29.7 GB plus snapshots.
    return [1, 2] if preflight else list(checkpoint_grid(TOTAL_UPDATES))


def checkpoint_directory(update):
    if type(update) is not int or update < 1:
        raise ValueError('Positive integer update required')
    return f'step_{update:06d}'


def require_marker(marker, update):
    require_fields(marker, dict(status='complete', update=update, reload_fp32_weights_exact=True),
                   'Strict FP32 checkpoint marker required')
    error = marker.get('reload_max_action_error')
    if type(error) not in (int, float) or not 0 <= error <= 1e-5:
        raise ValueError('Absolute reload action error must be finite and <=1e-5')


def verify_checkpoints(report, output, preflight):
    updates = checkpoint_updates(preflight)
    keys = [checkpoint_directory(i) for i in updates]
    if [m.get('update') for m in report.get('checkpoints', [])] != updates:
        raise ValueError('Checkpoint schedule changed')
    if set(report.get('checkpoint_files', {})) != set(keys):
        raise ValueError('All checkpoint inventories required')
    present = {p.name for p in (output/'checkpoints').iterdir()}
    # Legacy `{update:06d}` naming is a regression; keys carry the required step_ prefix.
    if present & {f'{i:06d}' for i in updates}:
        raise ValueError('Legacy checkpoint directory naming forbidden; expected step_ prefix')
    if present != set(keys):
        raise ValueError('Unlisted/missing checkpoint')
    for marker in report['checkpoints']:
        update = marker['update']
        require_marker(marker, update)
        key = checkpoint_directory(update)
        directory = output/'checkpoints'/key
        files = inventory(directory)
        required = {'model.safetensors', 'config.json', 'checkpoint_result.json',
                    'policy_preprocessor.json', 'policy_postprocessor.json'}
        # X-VLA optimizer_storage='final_only': training_state.pt lives only on the final update.
        if update == updates[-1]:
            required = required | {'training_state.pt'}
        if (files != report['checkpoint_files'][key] or not required <= files.keys()
                or files['model.safetensors'] != marker.get('model_sha256')
                or json.loads((directory/'checkpoint_result.json').read_text()) != marker):
            raise ValueError('Checkpoint/processor/training-state byte inventory changed')
        if update != updates[-1] and 'training_state.pt' in files:
            raise ValueError('Intermediate checkpoint must not persist optimizer state (final_only)')
        if preflight and update == updates[-1]:
            if 'adam_reload.json' not in files:
                raise ValueError('Scratch Adam roundtrip evidence missing on final preflight checkpoint')
            evidence = json.loads((directory/'adam_reload.json').read_text())
            require_fields(evidence, dict(adam_reload_fp32_exact=True, update=update,
                           training_state_sha256=files['training_state.pt']),
                           'Scratch Adam proof changed')


def validate_scratch(report, binding, output, stats, cpu_hash):
    require_fields(report, {**recipe(True), 'status': 'complete', 'completed_updates': 2,
                   'binding': binding, 'training_rows': TRAINING_ROWS,
                   'complete_training_chunks': COMPLETE_STARTS,
                   'cpu_admission_sha256': cpu_hash, 'final_data_binding_passed': True,
                   'adam_reload_fp32_exact': True, 'selected_checkpoint_update': None, 'rollouts': 0},
                   'Exact current two-update scratch proof required')
    if (report.get('training_stats_sha256') != sha256(output/'training_stats.json')
            or json.loads((output/'training_stats.json').read_text()) != stats):
        raise ValueError('Scratch training statistics changed')
    verify_checkpoints(report, output, True)


def validate_equivalence(report, binding):
    """The fast loop reproduced the serial loop bit for bit: per-update metrics, weights and Adam state."""
    require_fields(report, dict(status='complete', binding=binding, updates=30, metrics_equal=True,
                                model_state_equal=True, optimizer_state_equal=True),
                   'Byte-exact loop equivalence proof required before --train')


def validate_g1_equality(report, binding):
    """G1's own runner (bound; fed G1's data) and this runner (pointed at G1's data alone, G1's constants, N = 126,900) agree bit for
    bit over 30 updates, on identical statistics and identical sampled starts."""
    require_fields(report, dict(status='complete', binding=binding, updates=30, statistics_equal=True, starts_equal=True,
                                metrics_equal=True, model_state_equal=True, optimizer_state_equal=True,
                                reference='experiments.xvla_g1_rand.runner'),
                   'Byte-exact equality with G1\'s runner required before --train')


def validate_resume_proof(report, binding, scratch_report, output):
    """A resumed run reproduced the uninterrupted run's second update bit for bit."""
    require_fields(report, {**recipe(True), 'status': 'complete', 'completed_updates': 2,
                   'binding': binding, 'final_data_binding_passed': True,
                   'adam_reload_fp32_exact': True, 'rollouts': 0},
                   'Exact current resume proof required')
    scratch_model = scratch_report['checkpoints'][-1]['model_sha256']
    require_fields(report.get('resume_proof') or {},
                   dict(from_update=1, compared_update=2, metrics_equal=True,
                        model_sha256_equal=True, training_state_sha256_equal=True,
                        scratch_model_sha256=scratch_model),
                   'Resumed run must reproduce the uninterrupted second update exactly')
    if report['checkpoints'][-1]['model_sha256'] != scratch_model:
        raise ValueError('Resumed final weights differ from the uninterrupted run')
    if report.get('training_stats_sha256') != sha256(output/'training_stats.json'):
        raise ValueError('Resume-proof training statistics changed')
    verify_checkpoints(report, output, True)
