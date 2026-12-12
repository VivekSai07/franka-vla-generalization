"""The 8 extra state values of G2: the sealed signals of both datasets (G1's and G2's), the clip and the standardisation.

Pure: numpy and S0's array checker only; imports no simulator or model stack, so the admission image (training) and the robosuite
image (rollout) run the very same code.

Each frame's extras are `wrist_wrench` (Fx, Fy, Fz, Tx, Ty, Tz) then `finger_force` (left, right), taken from the per-episode
`signals/episode_NNNN.npz` of each sealed dataset by explicit (episode, frame) keys. They are clipped to the 0.1 / 99.9 percentiles
of the **union's** training rows (G1's episodes 0-2699, then G2's 0-1079), then standardised with the mean and standard deviation of
those clipped rows. The constants are derived here from the sealed signals (every call checks the seal records first) and pinned by
`CONSTANTS_SHA256`: they come from demonstrations, never from rollouts, and are fixed before training. They are not G1's: the data
differs (spec U5). G1's own constants stay pinned as `G1_CONSTANTS_SHA256` because the equality gate runs this code on G1 alone and
must reproduce G1's derivation byte for byte.

G1's episodes all have 452 frames; G2's have 368-964 (the recovery attempts), so the layout is a table of episode lengths, not a
constant. G2's lengths are read from its sealed journal and pinned by digest; each signals file must then have exactly that many frames.
"""
import hashlib
import json
import math
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np

from experiments.vla_inputs_signals import sidecar as s0_sidecar

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ('g1', 'g2')
ROOTS = {'g1': ROOT/'outputs/gen_g1_data/g1_20261110', 'g2': ROOT/'outputs/gen_g2_data/g2_20261211'}
SEAL_RECORDS = {
    'g1': {
        'fingerprint': '845ac94063fd367cc315b8d287fc141df76ea171f9227f5794eef0bd8e4e161e',
        'provenance_sha256': '350bf9fdf8b2084e33f234d02274c098b303be6630db381f09e8e6c793a2139d',
        'plan_sha256': '3b57cfac88ee5f828a4dc35103addf0d9a90e3a75591e9da6460cf31f9061bc3',
        'substitutions_sha256': '807b504ddcf8c291ec785e9085fe9542dcc2642edc507f2c08b6a18566ce7d35',
        'image': 'sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e',
        'episodes': 3000,
    },
    'g2': {
        'fingerprint': 'eec00305fe8d501b819a65d6ad1d4b9f5389a991d61d7362dd716b1909b14645',
        'provenance_sha256': '654771aebe9cd7cb16cf46021e99324419d2feb1ac7ae3d454cfb5b8542a0443',
        'plan_sha256': 'e8ca698fdf2dfdc40ae88fcbb59d709479ca4dae1aebe79ce53bb302133b99b7',
        'substitutions_sha256': '2af04e6997e241f1fc20417f9240e77b6a2a6a1de4b017a47509589835fe0f5d',
        'image': 'sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e',
        'episodes': 1200,
    },
}
EPISODES = {'g1': 3000, 'g2': 1200}
TRAIN_EPISODES = {'g1': 2700, 'g2': 1080}
G1_FRAMES = 452
G2_FRAMES = 658764  # the sum of G2's 1,200 episode lengths
G2_LENGTHS_SHA256 = '9641e5144053bb0d2a0aba51df5aea93f607cd29bededd0c844ed2a914e71062'  # sha256 of the json list of G2's episode lengths, in episode order
# Pinned 2026-12-12 from the sealed signals, before any training: the union's training rows (G1 episodes 0-2699, G2 0-1079); G1's own.
CONSTANTS_SHA256 = '84e83b1140c808cdc2d4483d03269c0000046a52f163a73850d0810ac713fa96'
G1_CONSTANTS_SHA256 = 'b6e229658c04d6462cfe96bf71425b314608066835a4d21b33054ce5df2a2d15'
N_EXTRA = 8
EXTRA_NAMES = tuple(s0_sidecar.FORCE_NAMES)
PERCENTILES = (0.1, 99.9)
ACTIVE = ['g1', 'g2']  # the sources in use; `profile` narrows it for the equality gate only


def pinned_constants():
    return {('g1', 'g2'): CONSTANTS_SHA256, ('g1',): G1_CONSTANTS_SHA256}


def _journal_lengths(root):
    """G2's episode lengths: the `frames` of each slot's admitted journal line, in slot order (each slot admitted exactly once)."""
    lines = [json.loads(line) for line in (Path(root)/'journal.jsonl').read_text().splitlines() if line.strip()]
    admitted = [line for line in lines if line.get('admitted')]
    if [line['slot'] for line in admitted] != list(range(EPISODES['g2'])):
        raise ValueError('G2 journal does not admit every slot exactly once, in plan order')
    return tuple(int(line['frames']) for line in admitted)


def lengths_digest(lengths):
    return hashlib.sha256(json.dumps([int(x) for x in lengths]).encode()).hexdigest()


def episode_lengths(source):
    """Frames of each episode of `source`, in episode order: G1's are all 452; G2's come from its journal, pinned by digest."""
    if source == 'g1':
        return (G1_FRAMES,)*EPISODES['g1']
    lengths = _journal_lengths(ROOTS['g2'])
    if lengths_digest(lengths) != G2_LENGTHS_SHA256 or sum(lengths) != G2_FRAMES:
        raise ValueError('G2 episode lengths differ from the pinned ones')
    return lengths


class Layout:
    """Where every episode and row of the active sources lies: episode ids and rows run G1's then G2's, in file order.

    A global episode id is the source's `episode_base` plus its own episode index (G1: 0-2999, G2: 3000-4199 in the union); a global
    row is the source's `source_base` plus its own dataset row (`index`).
    """

    def __init__(self, sources, lengths):
        self.sources = tuple(sources)
        self.source_lengths = {s: tuple(int(x) for x in lengths[s]) for s in self.sources}
        self.episode_base, self.source_base = {}, {}
        flat, train = [], []
        for s in self.sources:
            self.episode_base[s], self.source_base[s] = len(flat), sum(flat)
            flat += self.source_lengths[s]
            train += [i < TRAIN_EPISODES[s] for i in range(EPISODES[s])]
        self.lengths = np.array(flat, dtype=np.int64)
        self.offsets = np.concatenate([[0], np.cumsum(self.lengths)])
        self.train_episode = np.array(train, dtype=bool)
        self.train_rows = np.repeat(self.train_episode, self.lengths)

    @property
    def rows(self):
        return int(self.offsets[-1])

    @property
    def episodes(self):
        return len(self.lengths)

    def locate(self, row):
        """(global episode, frame) of a global row."""
        row = _index(row, self.rows)
        episode = int(np.searchsorted(self.offsets, row, side='right'))-1
        return episode, row-int(self.offsets[episode])

    def global_row(self, source, row):
        return self.source_base[source]+_index(row, sum(self.source_lengths[source]))


@lru_cache(maxsize=4)
def _layout(sources):
    return Layout(sources, {s: episode_lengths(s) for s in sources})


def layout(sources=None):
    return _layout(tuple(ACTIVE if sources is None else sources))


@contextmanager
def profile(sources):
    """Narrow the active sources (the equality gate runs this code on G1 alone); restored on exit, also when the body raises."""
    sources = list(sources)
    if not sources or any(s not in SOURCE_NAMES for s in sources) or sources != [s for s in SOURCE_NAMES if s in sources]:
        raise ValueError(f'Sources must be an ordered subset of {SOURCE_NAMES}')
    saved = list(ACTIVE)
    ACTIVE[:] = sources
    try:
        yield
    finally:
        ACTIVE[:] = saved


def verify_seal(source, root=None):
    """The sealed root's `seal.json` is the one this package is bound to (its full fingerprint is recomputed by `--check`)."""
    sealed = json.loads((Path(root or ROOTS[source])/'seal.json').read_text())
    if sealed != SEAL_RECORDS[source]:
        raise ValueError(f'The {source.upper()} dataset is not the pinned sealed one')
    return sealed


def load_raw(sources=None, verify=True):
    """{'values': (rows, 8) float64, 'train': (rows,) bool, 'layout': Layout} from the sealed signals; any structural defect raises.

    Wrist wrench then finger force, G1's rows then G2's. Every file is checked by S0's own validator against the episode's own
    length (identity, frame index 0..L-1, shapes, finiteness), so a missing, duplicated, shifted or short row cannot be joined; the
    split recorded in each file must be the plan's (each source's first episodes train, the rest validate).
    """
    sources = tuple(ACTIVE if sources is None else sources)
    lay = layout(sources)
    values = np.empty((lay.rows, N_EXTRA))
    for s in sources:
        root = Path(ROOTS[s])
        if verify:
            verify_seal(s)
        names = sorted(path.name for path in (root/'signals').iterdir())
        if names != [f'episode_{i:04d}.npz' for i in range(EPISODES[s])]:
            raise ValueError(f'{s.upper()} signal files are missing, duplicated or unexpected')
        for index, name in enumerate(names):
            frames = lay.source_lengths[s][index]
            with np.load(root/'signals'/name, allow_pickle=False) as stored:
                arrays = {key: stored[key] for key in stored.files}
            s0_sidecar.check_arrays(arrays, index, frames)
            split = str(arrays['split'])
            if split != ('train' if index < TRAIN_EPISODES[s] else 'validation'):
                raise ValueError(f'{s.upper()} signal episode {index} has split {split!r}')
            start = int(lay.offsets[lay.episode_base[s]+index])
            values[start:start+frames] = np.concatenate([arrays['wrist_wrench'], arrays['finger_force']], axis=1)
    return dict(values=values, train=lay.train_rows, layout=lay)


def clip_bounds(raw, train):
    """(low, high), (8,) float64 each: the 0.1 and 99.9 percentiles of the training rows."""
    rows = np.asarray(raw, dtype=np.float64)[np.asarray(train, dtype=bool)].reshape(-1, N_EXTRA)
    if not len(rows):
        raise ValueError('No training rows')
    low, high = (np.percentile(rows, q, axis=0) for q in PERCENTILES)
    return low, high


def derive_constants(raw, train, low, high):
    """Clip bounds with the mean and standard deviation of the clipped training rows (sums are exactly rounded).

    `math.fsum` makes the bytes independent of numpy's reduction order, so every image derives the same constants. `raw` is
    (rows, 8) and `train` a mask over the rows.
    """
    raw, train = np.asarray(raw, dtype=np.float64), np.asarray(train, dtype=bool)
    low, high = np.asarray(low, dtype=np.float64), np.asarray(high, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[-1] != N_EXTRA or train.shape != raw.shape[:1] or not train.any():
        raise ValueError('Expected (rows, 8) values and a training mask over the rows')
    if (low.shape, high.shape) != ((N_EXTRA,), (N_EXTRA,)) or not (np.isfinite(low).all() and np.isfinite(high).all()
                                                                     and (low < high).all()):
        raise ValueError('Clip bounds must be finite and ordered, one pair per extra')
    rows = np.clip(raw[train], low, high)
    if not np.isfinite(rows).all():
        raise ValueError('Training rows must be finite')
    mean = np.array([math.fsum(rows[:, j].tolist())/len(rows) for j in range(N_EXTRA)])
    std = np.array([math.sqrt(math.fsum(((rows[:, j]-mean[j])**2).tolist())/len(rows)) for j in range(N_EXTRA)])
    if not (std > 0).all():
        raise ValueError('An extra has no spread over the training rows')
    return dict(low=low.copy(), high=high.copy(), mean=mean, std=std)


def constants_digest(constants):
    exact = {key: [x.hex() for x in np.asarray(constants[key], dtype=np.float64).tolist()]
             for key in ('low', 'high', 'mean', 'std')}
    return hashlib.sha256(json.dumps(exact, sort_keys=True).encode()).hexdigest()


def constants_json(constants):
    return {key: np.asarray(constants[key], dtype=np.float64).tolist() for key in ('low', 'high', 'mean', 'std')}


def standardise(values, constants):
    """Clip to the training range, then (x - mean) / std, as float32. Raw values are float64, finite, width 8."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim < 1 or values.shape[-1] != N_EXTRA or not np.isfinite(values).all():
        raise ValueError('Expected finite values with 8 extras per row')
    clipped = np.clip(values, constants['low'], constants['high'])
    return ((clipped-constants['mean'])/constants['std']).astype(np.float32)


def derived(sources=None, verify=True):
    """(raw, constants) derived from the signals of `sources`; the caller compares the digest with the pinned one."""
    raw = load_raw(sources, verify)
    low, high = clip_bounds(raw['values'], raw['train'])
    return raw, derive_constants(raw['values'], raw['train'], low, high)


@lru_cache(maxsize=2)
def _loaded(sources):
    raw, constants = derived(sources)
    if constants_digest(constants) != pinned_constants()[sources]:
        raise ValueError('Derived extra-state constants differ from the pinned ones')
    table = standardise(raw['values'], constants)
    for array in (*constants.values(), table):
        array.flags.writeable = False
    return constants, table


def constants():
    return _loaded(tuple(ACTIVE))[0]


def table():
    """(rows, 8) float32: every sealed frame's standardised extras, G1's rows then G2's."""
    return _loaded(tuple(ACTIVE))[1]


def clipping_rates():
    """Per extra, the fraction of rows outside the clip range, for training and validation rows.

    Reported, never used to move the ranges: they are fixed by the training rows before any policy is trained.
    """
    raw, k = load_raw(verify=False), constants()
    out = {}
    for split, mask in (('train', raw['train']), ('validation', ~raw['train'])):
        rows = raw['values'][mask]
        out[split] = dict(rows=len(rows), fraction_clipped=((rows < k['low']).mean(0)+(rows > k['high']).mean(0)).tolist())
    return out


def _index(value, bound):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or not 0 <= value < bound:
        raise ValueError(f'Index {value!r} is outside 0..{bound-1}')
    return int(value)


def extra_state(episode_index, frame_index):
    """(8,) float32: the standardised extras of one sealed frame, by global episode id and frame."""
    lay = layout()
    episode = _index(episode_index, lay.episodes)
    frame = _index(frame_index, int(lay.lengths[episode]))
    return table()[int(lay.offsets[episode])+frame].copy()


def expected_extras(rows):
    """(n, 8) float32 for global row indices."""
    flat, bound = table(), layout().rows
    return np.stack([flat[_index(row, bound)] for row in rows])


def binding():
    """What the training binding records about the signals: the pinned seals, their file digests, the lengths and the constants."""
    seals = {s: verify_seal(s) for s in ACTIVE}
    return dict(seals=seals,
                seal_sha256={s: hashlib.sha256((ROOTS[s]/'seal.json').read_bytes()).hexdigest() for s in ACTIVE},
                sources=list(ACTIVE),
                lengths_sha256={s: lengths_digest(episode_lengths(s)) for s in ACTIVE},
                constants_sha256=constants_digest(constants()))
