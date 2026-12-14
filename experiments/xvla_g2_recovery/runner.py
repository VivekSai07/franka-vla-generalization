"""CPU admission, two-update scratch, resume proof, loop equivalence, G1 equality, or X-VLA fine-tune on G1 + G2 (recovery) data.

The update math is G1's (A1's) in `one_update`, plus one branch: a batch with a masked target element (a `forced_open` gripper step
or a `noise_burst` joint step, `masking.py`) takes the masked loss; every other batch takes `policy(batch)` exactly as G1's runner
does. The run differs from A1's in its data (`contract.py`: G1's and G2's sealed datasets, their force/torque signals in the 17-value
state, variable-length episodes) and its budget (8/9 of an epoch of the union). `--g1-equality` proves the rest: G1's own runner and
this one, pointed at G1's data alone with G1's constants and N = 126,900, agree byte for byte over 30 updates. The loop is G1's faster
loop (`verify_precision_fast` runs the same checks with one fused GPU pass, `Prefetcher` decodes the next update's rows in a
background thread, in the sampler's order); `--equivalence` proves it gives byte-identical weights to the serial loop before `--train`
is allowed. `--stop-at` pauses cleanly at a snapshot before a deadline; a thermal guard sleeps (no effect on the math) when the GPU
runs hot.
"""
import argparse
import contextlib
import gc
import hashlib
import importlib
import json
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from experiments.xvla_trial.assets import safe_error
from . import contract as c
from . import masking

EXPECTED_PARAM_TENSORS = 901
EXPECTED_PARAM_NUMEL = 879482456
EQUIVALENCE_UPDATES = 30
G1_EQUALITY_UPDATES = 30
# G1's runner: the reference loop of `--g1-equality`, imported only there. Its files are bound (`contract.REFERENCE_FILES`).
REFERENCE_RUNNER = 'experiments.xvla_g1_rand.runner'
TELEMETRY_EVERY = 20
HOT_C, COOL_C, HOT_LIMIT_S = 83, 75, 1800  # firmware target is 85 C on this card (300 W hard cap)
SNAPSHOT_WRITE_S = 60  # measured ~16 s; margin for the pause decision


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ('check', 'preflight', 'resume-proof', 'equivalence', 'g1-equality', 'train'):
        mode.add_argument('--'+name, action='store_true')
    parser.add_argument('--resume', action='store_true',
                        help='continue a paused or failed --train from its newest verified snapshot')
    parser.add_argument('--stop-at', type=float, default=None,
                        help='unix time by which --train must have paused at a snapshot')
    args = parser.parse_args(argv)
    if args.resume and not args.train:
        parser.error('--resume only continues --train')
    if args.stop_at is not None and not args.train:
        parser.error('--stop-at only applies to --train')
    return args


# --- plumbing that does not touch the math ------------------------------------------------------

def verify_precision_fast(params, optimizer=None, require_gradients=False):
    """Exactly `xvla_trial.preflight.verify_precision`'s checks, with one GPU sync instead of one per tensor.

    Presence, dtype and requires_grad are host-side; finiteness is one fused max-abs pass (NaN and inf
    propagate through it; max-abs cannot overflow the way an L2 norm can).
    """
    tensors, grads, moments = [], [], []
    for p in params.values():
        if not p.requires_grad or p.dtype != torch.float32:
            raise ValueError('All parameters must be finite FP32 and trainable')
        tensors.append(p)
        if require_gradients:
            if p.grad is None or p.grad.dtype != torch.float32:
                raise ValueError('Missing/nonfinite/non-FP32 gradient')
            grads.append(p.grad)
        if optimizer is not None:
            state = optimizer.state[p]
            for key in ('exp_avg', 'exp_avg_sq'):
                if key not in state or state[key].dtype != torch.float32:
                    raise ValueError('Missing/nonfinite/non-FP32 Adam moment')
                moments.append(state[key])
    for group, message in ((tensors, 'All parameters must be finite FP32 and trainable'),
                           (grads, 'Missing/nonfinite/non-FP32 gradient'),
                           (moments, 'Missing/nonfinite/non-FP32 Adam moment')):
        if group and not bool(torch.isfinite(torch.stack(torch._foreach_norm(group, float('inf')))).all()):
            raise ValueError(message)


class LockedDataset:
    """One re-entrant lock for every dataset read and every `approved_instruction` swap of the shared global."""

    def __init__(self, ds):
        self.ds, self.lock = ds, threading.RLock()

    def __getitem__(self, i):
        with self.lock:
            return self.ds[i]

    def __getattr__(self, name):
        return getattr(self.ds, name)


def serial_fetch(ds, samples):
    """P1's fetch: decode a microbatch right before it is used."""
    lock = getattr(ds, 'lock', None) or contextlib.nullcontext()
    for selected in samples:
        with lock:
            raw = c.collate_rows([ds[i] for i in selected])
        yield selected, raw


class Prefetcher:
    """Decodes microbatches ahead in a thread, in exactly the sampler's order; errors re-raise in the caller."""

    def __init__(self, ds, samples, depth=4):
        self.queue, self.stop = queue.Queue(maxsize=depth), threading.Event()
        self.thread = threading.Thread(target=self._run, args=(ds, samples), daemon=True)
        self.thread.start()

    def _run(self, ds, samples):
        try:
            for item in serial_fetch(ds, samples):
                if not self._put(item):
                    return
            self._put(StopIteration())
        except BaseException as exc:
            self._put(exc)

    def _put(self, item):
        while not self.stop.is_set():
            try:
                self.queue.put(item, timeout=1)
                return True
            except queue.Full:
                continue
        return False

    def __iter__(self):
        return self

    def __next__(self):
        item = self.queue.get()
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.stop.set()
        self.thread.join(timeout=30)


def one_update(update, policy, params, optimizer, pre, fetch, verify):
    """G1's update: two microbatches of 4, bf16 autocast, two verifies, clip 10, AdamW.

    A microbatch with no masked target element goes through `policy(batch)` exactly as in G1; one with a masked element goes through
    `masking.masked_loss` (the same forward, the masked elements removed from the loss). Only such an update's row has a `masked` entry.
    """
    c.set_learning_rate(optimizer, update)
    optimizer.zero_grad(set_to_none=True)
    losses, indices, removed = [], [], dict(joint=0, gripper=0)
    for _ in range(2):
        selected, raw = next(fetch)
        raw, joint_mask, gripper_mask = c.split_masks(raw)
        batch = pre(raw)
        if batch['action'].shape != (4, 30, 8):
            raise ValueError('Processed microbatch shape changed')
        masked = bool(joint_mask.any() or gripper_mask.any())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if masked:
                loss = masking.masked_loss(policy, batch, joint_mask, gripper_mask)
            else:
                loss, _ = policy(batch)
        if masked:
            for key, value in masking.counts(joint_mask, gripper_mask).items():
                removed[key] += value
        c.backward_microbatch(loss)
        losses.append(float(loss.detach()))
        indices.append(selected)
    verify(params, require_gradients=True)
    norm = torch.nn.utils.clip_grad_norm_(list(params.values()), 10., error_if_nonfinite=True)
    optimizer.step()
    verify(params, optimizer, require_gradients=True)
    torch.cuda.synchronize()
    row = dict(update=update, loss=sum(losses)/2, grad_norm=float(norm), dataset_rows=indices,
               learning_rates={g['name']: g['lr'] for g in optimizer.param_groups})
    if removed['joint'] or removed['gripper']:
        row['masked'] = removed
    return row


def gpu_telemetry():
    """Temperature, power and thermal-throttle flags from nvidia-smi; None if it cannot be read."""
    fields = ('temperature.gpu', 'power.draw', 'power.limit', 'clocks_throttle_reasons.hw_thermal_slowdown',
              'clocks_throttle_reasons.sw_thermal_slowdown', 'utilization.gpu')
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu='+','.join(fields), '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=10, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_telemetry(out)


def parse_telemetry(line):
    values = [v.strip() for v in line.strip().splitlines()[0].split(',')]
    return dict(temperature_c=int(values[0]), power_w=float(values[1]), power_limit_w=float(values[2]),
                thermal_slowdown=values[3] == 'Active' or values[4] == 'Active', utilization=int(values[5]))


def too_hot(telemetry):
    return telemetry is not None and (telemetry['temperature_c'] >= HOT_C or telemetry['thermal_slowdown'])


def cool_down(read=gpu_telemetry, sleep=time.sleep, clock=time.monotonic):
    """Sleep until the GPU is at or below COOL_C; returns seconds slept, or None after HOT_LIMIT_S hot."""
    began = clock()
    while True:
        telemetry = read()
        if telemetry is None or (telemetry['temperature_c'] <= COOL_C and not telemetry['thermal_slowdown']):
            return clock()-began
        if clock()-began >= HOT_LIMIT_S:
            return None
        sleep(30)


def should_pause(now, stop_at, seconds_per_update, updates_to_next_snapshot):
    """Pause now unless the next snapshot can be written before the deadline."""
    if stop_at is None:
        return False
    return now+seconds_per_update*updates_to_next_snapshot+SNAPSHOT_WRITE_S > stop_at


def state_digest(policy):
    hasher = hashlib.sha256()
    for name, tensor in sorted(policy.state_dict().items()):
        hasher.update(name.encode())
        hasher.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return hasher.hexdigest()


def require_disk(output, gib):
    if shutil.disk_usage(output).free < gib*1024**3:
        raise RuntimeError(f'Require {gib} GiB free; no deletion/fallback')


def require_resources(output, preflight):
    # Train: 7 checkpoints (6x3.3 + 9.9 = 29.7 GB), plus the resume snapshot working set (2 kept +
    # 1 being written = 3x~10.5 GB = 31.5 GB) peaks at ~61.2 GB: require 65 GiB. Preflight / resume
    # proof: step 1 and 2 plus one snapshot, well under 28 GiB.
    require_disk(output, 28 if preflight else 65)
    free, total = torch.cuda.mem_get_info()
    if free < 28*1024**3:
        raise RuntimeError('Require 28 GiB GPU free; do not interfere with other workloads')
    return dict(disk_free=shutil.disk_usage(output).free, gpu_free=free, gpu_total=total)


def failure(output, report, exc):
    report.update(status='failed', **safe_error(exc), error=str(exc), retries=False)
    if torch.cuda.is_initialized():
        report['failure_memory'] = c.p.memory()
    try:
        path, number = output/'failure.json', 1
        while path.exists():  # a resumed run that fails again must not lose its own traceback
            number += 1
            path = output/f'failure_{number}.json'
        with path.open('x') as stream:
            json.dump(report, stream, allow_nan=False)
        c.write_json(output/'result.json', report)
    except (OSError, ValueError):
        pass  # Preserve original failure, never cleanup/retry.
    print(json.dumps(dict(status='failed', stage=report.get('stage'), **safe_error(exc))), flush=True)


def statistics_json(stats):
    return {key: {name: value.tolist() for name, value in values.items()} for key, values in stats.items()}


def processor_check(ds, selected, stats):
    """Real CPU processor + native input preparation; no backbone allocation/forward. The masks are checked against the flag tables."""
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
    config = c.make_config('cpu')
    policy = XVLAPolicy.__new__(XVLAPolicy)
    torch.nn.Module.__init__(policy)
    policy.config, policy.model = config, SimpleNamespace(dim_proprio=20, dim_action=20)
    pre, post = make_xvla_pre_post_processors(config, stats)
    collated = c.collate_rows([ds[i] for i in selected])
    evidence_masks = c.check_masks(ds, selected, collated)
    raw, _, _ = c.split_masks(collated)
    batch = pre(raw)
    evidence = c.check_model_inputs(policy, batch, raw['observation.state'], selected)
    if not torch.allclose(post(batch['action']), raw['action'], rtol=1e-5, atol=1e-5):
        raise ValueError('Physical action normalization roundtrip failed')
    return {**evidence, **evidence_masks, 'physical_action_roundtrip': True, 'dataset_rows': [list(x) for x in selected],
            'whole_policy_constructed': False, 'backward_executed': False}


def check():
    c.claim_output(c.ADMISSION)
    report = dict(status='preparing', stage='full_cpu_semantic_admission')
    try:
        c.write_json(c.CPU_ADMISSION, report)
        recomputed = c.parent_fingerprints()  # first: nothing else is trusted until both seals reproduce
        if recomputed != c.SEAL:
            raise ValueError('A parent fingerprint differs from its seal')
        before = c.current_binding()
        semantic = c.semantic_gate()  # the collections' own proofs, bound by digest in `before`
        ds, starts, stats = c.load_data()
        evidence = [processor_check(ds, group, stats) for group in (*c.checked_rows(starts), c.flagged_rows(ds, starts))]
        if c.current_binding() != before:
            raise ValueError('Source/data/assets changed during CPU admission')
        report = c.cpu_proof(before, semantic, statistics_json(stats), evidence, parent_fingerprints=recomputed,
                             census=c.masking_census(ds.flags))
        c.validate_cpu(report, before)
        c.write_json(c.CPU_ADMISSION, report)
    except BaseException as exc:
        failure(c.ADMISSION, report, exc)
        raise
    print('CPU data/processor/semantic admission passed; no GPU work', flush=True)


def load_fresh_policy(config):
    """Fresh X-VLA base with strict safetensors FP32 load; verified before any Adam allocation."""
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    policy = c.p.load_weights(XVLAPolicy(config), c.CACHE/'model/model.safetensors')
    params = policy.get_optim_params()
    if (len(params) != EXPECTED_PARAM_TENSORS or len(dict(policy.named_parameters())) != EXPECTED_PARAM_TENSORS
            or sum(x.numel() for x in params.values()) != EXPECTED_PARAM_NUMEL
            or set(params) != set(dict(policy.named_parameters()))):
        raise ValueError('Expected all 901 named FP32 tensors / 879482456 trainable parameters')
    return policy, params


def adam_roundtrip(optimizer, path, update):
    """Byte-verify a saved X-VLA optimizer.state_dict roundtrip on CPU."""
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if len(saved['param_groups']) != len(optimizer.param_groups):
        raise ValueError('Adam parameter groups changed')
    current = optimizer.state_dict()
    if saved['param_groups'] != current['param_groups'] or set(saved['state']) != set(current['state']):
        raise ValueError('Adam parameter groups/state membership changed')
    for key, values in saved['state'].items():
        if set(values) != set(current['state'][key]):
            raise ValueError('Missing Adam state')
        for name, value in values.items():
            if isinstance(value, torch.Tensor):
                if value.dtype != torch.float32 or not torch.isfinite(value).all():
                    raise ValueError('Invalid saved FP32 Adam')
                if not torch.equal(value, current['state'][key][name].cpu()):
                    raise ValueError('Adam state bytes changed')
    # CPU-side load_state_dict roundtrip on empty parameters — no GPU allocation.
    parameters = [torch.nn.Parameter(torch.empty_like(p, device='cpu'))
                  for group in optimizer.param_groups for p in group['params']]
    restored = torch.optim.AdamW(parameters, lr=c.learning_rate(1))
    # Restore identical group structure (name/lr/betas/eps/weight_decay) before load_state_dict.
    restored.param_groups = []
    offset = 0
    for original, group in zip(optimizer.param_groups, saved['param_groups'], strict=True):
        count = len(group['params'])
        restored.add_param_group({**{k: original[k] for k in original if k != 'params'},
                                  'params': parameters[offset:offset+count]})
        offset += count
    restored.load_state_dict(saved)
    roundtrip = restored.state_dict()
    if roundtrip['param_groups'] != saved['param_groups']:
        raise ValueError('Adam group reload mismatch')
    for key, values in saved['state'].items():
        for name, value in values.items():
            if isinstance(value, torch.Tensor) and not torch.equal(value, roundtrip['state'][key][name]):
                raise ValueError('Adam reload mismatch')
    return dict(adam_reload_fp32_exact=True, update=update, training_state_sha256=c.sha256(path))


def _reload_and_verify(checkpoint, expected):
    """Local port of the X-VLA strict FP32 reload with byte-exact prediction equality."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.xvla.modeling_xvla import XVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    if json.loads((checkpoint/'config.json').read_text()).get('dtype') != 'float32':
        raise ValueError('Saved precision must remain float32')
    config = PreTrainedConfig.from_pretrained(checkpoint, local_files_only=True)
    config.device = 'cpu'
    if config.dtype != 'float32' or config.chunk_size != 30 or tuple(config.action_feature.shape) != (8,):
        raise ValueError('Saved dtype/chunk/action feature changed')
    reloaded = c.p.load_weights(XVLAPolicy(config), checkpoint/'model.safetensors').to('cuda')
    reloaded.config.device = 'cuda'
    reloaded.eval()
    rpre, rpost = make_pre_post_processors(reloaded.config, pretrained_path=str(checkpoint))
    torch.manual_seed(c.SEED)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        actual = rpost(reloaded.predict_action_chunk(rpre(expected['observation']))).cpu()
    if actual.shape != (1, 30, 8) or not torch.isfinite(actual).all():
        raise ValueError('Invalid reload prediction shape/values')
    if not torch.equal(actual, expected['prediction']):
        raise ValueError('Strict reload prediction must match training-time prediction bytewise')
    error = float((actual-expected['prediction']).abs().max())
    del reloaded, rpre, rpost
    gc.collect()
    torch.cuda.empty_cache()
    return error


def save_checkpoint(policy, pre, post, optimizer, ds, probe, output, update, final):
    """Local port: step_ prefix, per-checkpoint FP32 byte-exact reload, optimizer only on final."""
    require_disk(output, 12 if final else 5)
    checkpoint = output/'checkpoints'/c.checkpoint_directory(update)
    checkpoint.mkdir(parents=True, exist_ok=False)
    was_training = policy.training
    policy.eval()
    with getattr(ds, 'lock', None) or contextlib.nullcontext():
        sample = ds[probe]
        with c.approved_instruction(c.planned_instructions()[int(sample['episode_index'])]):
            obs = c.observation({key: sample[key] for key in (*c.OBS, 'task')})
    torch.manual_seed(c.SEED)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        expected = post(policy.predict_action_chunk(c.p.process_row(pre, obs))).cpu()
    if expected.shape != (1, 30, 8) or not torch.isfinite(expected).all():
        raise ValueError('Invalid pre-save prediction')
    policy.save_pretrained(checkpoint)
    pre.save_pretrained(checkpoint)
    post.save_pretrained(checkpoint)
    if final:
        torch.save(optimizer.state_dict(), checkpoint/'training_state.pt')
    torch.cuda.synchronize()
    error = _reload_and_verify(checkpoint, {'observation': obs, 'prediction': expected})
    policy.train(was_training)
    marker = {'status': 'complete', 'update': update, 'reload_fp32_weights_exact': True,
              'reload_max_action_error': error, 'model_sha256': c.sha256(checkpoint/'model.safetensors'),
              'optimizer_saved': final,
              'learning_rates': {g['name']: g['lr'] for g in optimizer.param_groups},
              'completed_microbatches': update*2, 'sampled_chunks': update*8}
    c.write_json(checkpoint/'checkpoint_result.json', marker)
    print('CHECKPOINT', json.dumps(marker), flush=True)
    return marker


SNAPSHOT_FILES = ('model.pt', 'optimizer.pt', 'rng.pt', 'report.json')


class BindingChanged(Exception):
    """The sources or data differ from what the snapshot was written under; no snapshot is usable."""


def capture_rng():
    numpy_state = np.random.get_state()
    return dict(python=random.getstate(), numpy=numpy_state, torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state() if torch.cuda.is_initialized() else None)


def restore_rng(python, numpy, tensors):
    random.setstate((python[0], tuple(python[1]), python[2]))
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))
    torch.set_rng_state(tensors['torch'])
    if 'cuda' in tensors:
        torch.cuda.set_rng_state(tensors['cuda'])


def save_snapshot(policy, optimizer, report, output, update, binding):
    """Atomic: written under tmp_, hashed, renamed; only the newest KEEP_SNAPSHOTS survive."""
    require_disk(output, 12)
    began = time.monotonic()
    root = output/'resume'
    root.mkdir(exist_ok=True)
    tmp = root/f'tmp_{update:06d}'
    tmp.mkdir()
    torch.save(policy.state_dict(), tmp/'model.pt')
    torch.save(optimizer.state_dict(), tmp/'optimizer.pt')
    rng = capture_rng()
    torch.save({'torch': rng['torch'], **({'cuda': rng['cuda']} if rng['cuda'] is not None else {})},
               tmp/'rng.pt')
    c.write_json(tmp/'report.json', report)
    meta = dict(update=update, binding_digest=c.digest_json(binding),
                files={name: c.sha256(tmp/name) for name in SNAPSHOT_FILES},
                python_rng=[rng['python'][0], list(rng['python'][1]), rng['python'][2]],
                numpy_rng=[rng['numpy'][0], rng['numpy'][1].tolist(), *rng['numpy'][2:]])
    c.write_json(tmp/'snapshot.json', meta)
    tmp.rename(root/f'snap_{update:06d}')
    for old in sorted(root.glob('snap_*'))[:-c.KEEP_SNAPSHOTS]:
        shutil.rmtree(old)  # own regenerable intermediate; the newer snapshots cover it
    seconds = time.monotonic()-began
    print('SNAPSHOT', json.dumps(dict(update=update, seconds=seconds,
          bytes=sum(f.stat().st_size for f in (root/f'snap_{update:06d}').iterdir()))), flush=True)
    return seconds


def load_snapshot(source, binding):
    """Newest snapshot whose bytes still hash to its record; a damaged newest one falls back."""
    problems = []
    for directory in sorted((source/'resume').glob('snap_*'), reverse=True):
        try:
            meta = json.loads((directory/'snapshot.json').read_text())
            if meta['binding_digest'] != c.digest_json(binding):
                raise BindingChanged(directory.name)
            if meta['update'] != int(directory.name[len('snap_'):]) or set(meta['files']) != set(SNAPSHOT_FILES):
                raise ValueError('snapshot record does not match its directory')
            for name, digest in meta['files'].items():
                if c.sha256(directory/name) != digest:
                    raise ValueError(f'{name} does not hash to its record')
            return directory, meta, problems
        except BindingChanged:
            raise ValueError('Sources/data differ from the run the snapshot belongs to; refusing to resume')
        except (OSError, ValueError, KeyError) as exc:
            problems.append(f'{directory.name}: {exc}')
    raise RuntimeError(f'No verifiable snapshot in {source/"resume"}: {problems}')


def quarantine(output, number, restored, update):
    """Move aside, never delete, whatever the chosen snapshot does not vouch for."""
    where = output/'quarantine'/f'resume_{number:02d}'
    where.mkdir(parents=True, exist_ok=True)

    def move(path, group=''):
        target = where/group
        target.mkdir(parents=True, exist_ok=True)
        path.rename(target/path.name)
        return f'{group}/{path.name}'.strip('/')

    moved = []
    kept = {c.checkpoint_directory(m['update']) for m in restored['checkpoints']}
    for directory in sorted((output/'checkpoints').glob('*')):
        if directory.name not in kept:
            moved.append(move(directory, 'checkpoints'))
    for directory in sorted((output/'resume').glob('*')):
        if directory.name.startswith('tmp_') or (directory.name.startswith('snap_')
                                                 and int(directory.name[len('snap_'):]) > update):
            moved.append(move(directory, 'resume'))
    for name in ('failure.json', 'result.json'):
        if (output/name).exists():
            moved.append(move(output/name))
    metrics = output/'metrics.jsonl'
    rows = metrics.read_text().splitlines()
    if len(rows) < update or [json.loads(row)['update'] for row in rows[:update]] != list(range(1, update+1)):
        raise ValueError('metrics.jsonl does not cover updates 1..snapshot update')
    moved.append(move(metrics))
    metrics.write_text(''.join(row+'\n' for row in rows[:update]))
    return moved


def compare_with_reference(output, reference, update):
    """Resume proof: the resumed run's logged updates and final files equal the uninterrupted run's."""
    def rows(root):
        return [json.loads(line) for line in (root/'metrics.jsonl').read_text().splitlines()]
    keys = ('update', 'loss', 'grad_norm', 'dataset_rows', 'learning_rates')
    resumed, original = rows(output), rows(reference)
    key = c.checkpoint_directory(update)
    sha = lambda root, name: c.sha256(root/'checkpoints'/key/name)
    return dict(from_update=update-1, compared_update=update,
                metrics_equal=(len(resumed) == len(original) == update
                               and all({k: a[k] for k in keys} == {k: b[k] for k in keys}
                                       for a, b in zip(resumed, original))),
                model_sha256_equal=sha(output, 'model.safetensors') == sha(reference, 'model.safetensors'),
                training_state_sha256_equal=sha(output, 'training_state.pt') == sha(reference, 'training_state.pt'),
                scratch_model_sha256=sha(reference, 'model.safetensors'))


def train(output, preflight, report, resume=0, reference=None, stop_at=None):
    """Training loop shared with the other X-VLA packages, bound to the two sealed datasets (G1 and G2).

    `resume` is the resume number (0 = fresh). The snapshot is read from `output`. `stop_at` (unix time)
    pauses at the first snapshot after which the next one could not finish in time.
    """
    from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors

    def progress(**fields):
        report.update(fields)
        c.write_json(output/'result.json', report)

    ds, starts, stats, binding = c.prepare_data()
    encoded_stats, cpu_hash = statistics_json(stats), c.sha256(c.CPU_ADMISSION)
    scratch_hash = proof_hash = None
    if not preflight:
        scratch_hash = c.sha256(c.SCRATCH/'result.json')
        proof = json.loads((c.SCRATCH/'result.json').read_text())
        c.validate_scratch(proof, binding, c.SCRATCH, encoded_stats, cpu_hash)
        proof_hash = c.sha256(c.PROOF/'result.json')
        c.validate_resume_proof(json.loads((c.PROOF/'result.json').read_text()), binding, proof, c.PROOF)
        c.validate_equivalence(json.loads((c.EQUIVALENCE/'result.json').read_text()), binding)
        c.validate_g1_equality(json.loads((c.G1_EQUALITY/'result.json').read_text()), binding)
        if json.loads((c.SCRATCH/'training_stats.json').read_text()) != encoded_stats:
            raise ValueError('Scratch training statistics changed')
    elif reference is not None:
        c.validate_scratch(json.loads((reference/'result.json').read_text()), binding, reference,
                           encoded_stats, cpu_hash)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('CUDA BF16 required; no fallback')
    resources = require_resources(output, preflight)
    torch.cuda.reset_peak_memory_stats()
    random.seed(c.SEED)
    np.random.seed(c.SEED)
    torch.manual_seed(c.SEED)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if starts != c.complete_starts() or len(starts) != c.COMPLETE_STARTS:
        raise ValueError('Derived training counts changed')
    snapshot = None
    if resume:
        snapshot, meta, skipped = load_snapshot(output, binding)
        restored = json.loads((snapshot/'report.json').read_text())
        if (restored.get('binding') != binding or restored['completed_updates'] != meta['update']
                or json.loads((output/'training_stats.json').read_text()) != encoded_stats):
            raise ValueError('Snapshot report does not belong to this binding/statistics')
        moved = quarantine(output, resume, restored, meta['update'])
        report.clear()
        report.update(restored)
        report.setdefault('resumes', []).append(dict(
            number=resume, from_update=meta['update'], snapshot=snapshot.name, skipped_snapshots=skipped,
            quarantined=moved, resource_admission=resources, resumed_at=time.strftime('%Y-%m-%dT%H:%M:%S%z')))
        progress(status='training', stage='resumed', scratch_result_sha256=scratch_hash,
                 resume_proof_sha256=proof_hash)
    else:
        c.write_json(output/'training_stats.json', encoded_stats)
        progress(status='training', stage='fresh_base_load', binding=binding, cpu_admission_sha256=cpu_hash,
                 scratch_result_sha256=scratch_hash, resume_proof_sha256=proof_hash,
                 scratch_used_for_initialization=False,
                 training_rows=c.TRAINING_ROWS, complete_training_chunks=len(starts),
                 resource_admission=resources,
                 training_stats_sha256=c.sha256(output/'training_stats.json'),
                 checkpoints=[], checkpoint_files={}, completed_updates=0, rollouts=0,
                 device=dict(name=torch.cuda.get_device_name(),
                             properties=str(torch.cuda.get_device_properties(0))),
                 initial_memory=c.p.memory(),
                 base_weights_sha256=c.sha256(c.CACHE/'model/model.safetensors'))
    config = c.make_config('cpu')
    policy, params = load_fresh_policy(config)
    policy = policy.to('cuda')
    config.device = 'cuda'
    config.save_pretrained(output/'initial_config')
    c.p.verify_precision(params)
    pre, post = make_xvla_pre_post_processors(config, stats)
    optimizer = config.get_optimizer_preset().build(params)
    c.set_learning_rate(optimizer, 1)
    grouped = [x for group in optimizer.param_groups for x in group['params']]
    if len(grouped) != EXPECTED_PARAM_TENSORS or {id(x) for x in grouped} != {id(x) for x in params.values()}:
        raise ValueError('Missing/duplicated optimizer parameter')
    del grouped
    prechecks = []
    for group in (*c.checked_rows(starts), c.flagged_rows(ds, starts)):
        collated = c.collate_rows([ds[i] for i in group])
        c.check_masks(ds, group, collated)
        raw, _, _ = c.split_masks(collated)
        checked = pre(raw)
        prechecks.append(c.check_model_inputs(policy, checked, raw['observation.state'], group))
    progress(model_input_precheck=prechecks,
             parameter_tensors=len(params), parameter_count=sum(x.numel() for x in params.values()),
             optimizer_groups=[dict(name=g['name'], parameter_tensors=len(g['params']),
                                    weight_decay=g['weight_decay']) for g in optimizer.param_groups],
             after_load_memory=c.p.memory(), stage='training')
    del collated, raw, checked
    samples = c.sample_batches(starts)
    done, rng_tensors = 0, None
    if resume:
        done = meta['update']
        policy.load_state_dict(torch.load(snapshot/'model.pt', map_location='cpu', weights_only=True), strict=True)
        saved = torch.load(snapshot/'optimizer.pt', map_location='cpu', weights_only=True)
        optimizer.load_state_dict(saved)
        c.p.verify_precision(params, optimizer)
        for group, stored in zip(optimizer.param_groups, saved['param_groups'], strict=True):
            for p, index in zip(group['params'], stored['params'], strict=True):
                if any(not torch.equal(optimizer.state[p][key].cpu(), saved['state'][index][key])
                       for key in ('exp_avg', 'exp_avg_sq', 'step')):
                    raise ValueError('Restored Adam state differs from the snapshot')
        del saved
        rng_tensors = torch.load(snapshot/'rng.pt', map_location='cpu', weights_only=True)
        for _ in range(2*done):  # the sampler is a pure function of the seed: replay to the position
            next(samples)
    began = time.monotonic()
    elapsed_before = report.get('elapsed_seconds', 0.)
    policy.train()
    if resume:  # last: nothing after this may draw from the RNG before the first update
        restore_rng(meta['python_rng'], meta['numpy_rng'], rng_tensors)
    # Horizon comes from the contract; hardcoding it here silently truncated a 16700-update run.
    maximum = 2 if preflight else c.recipe(False)['max_optimizer_updates']
    snapshots = c.snapshot_updates(preflight)
    data = LockedDataset(ds)
    fetch = Prefetcher(data, samples)
    session_began, session_updates = time.monotonic(), 0
    try:
        with (output/'metrics.jsonl').open('a' if resume else 'x') as log:
            for update in range(done+1, maximum+1):
                tick = time.monotonic()
                row = one_update(update, policy, params, optimizer, pre, fetch, verify_precision_fast)
                row.update(seconds=time.monotonic()-tick, memory=c.p.memory(), sampled_chunks=update*8)
                if update == done+1 or update % TELEMETRY_EVERY == 0:
                    row['gpu'] = gpu_telemetry()
                    if too_hot(row['gpu']):
                        slept = cool_down()
                        if slept is None:
                            raise RuntimeError(f'GPU above {COOL_C} C for {HOT_LIMIT_S} s; resume from the last snapshot')
                        row['thermal_pause_seconds'] = slept
                        print('THERMAL', json.dumps(dict(update=update, slept=slept, gpu=row['gpu'])), flush=True)
                log.write(json.dumps(row, allow_nan=False)+'\n')
                log.flush()
                session_updates += 1
                report['completed_updates'] = update
                if update == 1 or update % 20 == 0 or update == maximum:
                    progress(last_metrics=row, elapsed_seconds=elapsed_before+time.monotonic()-began)
                    print('TRAIN', json.dumps(row, allow_nan=False), flush=True)
                if update in c.checkpoint_updates(preflight):
                    marker = save_checkpoint(policy, pre, post, optimizer, data, starts[0], output, update,
                                             final=(update == maximum))
                    c.require_marker(marker, update)
                    key = c.checkpoint_directory(update)
                    directory = output/'checkpoints'/key
                    if preflight and update == maximum:
                        evidence = adam_roundtrip(optimizer, directory/'training_state.pt', update)
                        c.write_json(directory/'adam_reload.json', evidence)
                    report['checkpoints'].append(marker)
                    report['checkpoint_files'][key] = c.inventory(directory)
                    progress(startup_save_reload_passed=True)
                if update in snapshots:
                    report.setdefault('snapshot_updates_written', []).append(update)
                    progress(last_snapshot_seconds=save_snapshot(policy, optimizer, report, output, update, binding))
                    later = [u for u in snapshots if u > update]
                    pace = (time.monotonic()-session_began)/session_updates
                    if should_pause(time.time(), stop_at, pace, (later[0] if later else maximum)-update):
                        progress(status='paused', stage='paused_for_deadline', paused_at_update=update,
                                 session_updates=session_updates, session_seconds_per_update=pace,
                                 elapsed_seconds=elapsed_before+time.monotonic()-began)
                        print('PAUSED', json.dumps(dict(update=update, seconds_per_update=pace)), flush=True)
                        return
    finally:
        fetch.close()
    if c.admission() != binding or c.sha256(c.CPU_ADMISSION) != cpu_hash:
        raise ValueError('Post-training dataset/source/cache/CPU proof changed')
    if c.sha256(output/'training_stats.json') != report['training_stats_sha256']:
        raise ValueError('Training statistics bytes changed')
    if not preflight and (c.sha256(c.SCRATCH/'result.json') != scratch_hash
                          or c.sha256(c.PROOF/'result.json') != proof_hash):
        raise ValueError('Scratch or resume proof changed during main')
    if reference is not None:
        progress(resume_proof=compare_with_reference(output, reference, maximum))
    c.verify_checkpoints(report, output, preflight)
    if not preflight:
        final_config = json.loads((output/'checkpoints'/c.checkpoint_directory(maximum)/'config.json').read_text())
        initial_config = json.loads((output/'initial_config/config.json').read_text())
        if final_config != initial_config:
            raise ValueError('Final X-VLA config differs from initial saved config')
    progress(status='complete', stage='training_complete', completed_updates=maximum,
             final_data_binding_passed=True,
             selected_checkpoint_update=None if preflight else maximum,
             adam_reload_fp32_exact=preflight, rollouts=0,
             final_memory=c.p.memory())


def equivalence():
    """30 updates with P1's loop, then 30 with the fast loop from the same fresh state: byte-equal or fail."""
    from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
    c.claim_output(c.EQUIVALENCE)
    report = dict(status='preparing', stage='equivalence', updates=EQUIVALENCE_UPDATES)
    try:
        c.write_json(c.EQUIVALENCE/'result.json', report)
        ds, starts, stats, binding = c.prepare_data()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA BF16 required; no fallback')
        require_resources(c.EQUIVALENCE, True)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        runs = {}
        for name in ('p1_loop', 'fast_loop'):
            random.seed(c.SEED)
            np.random.seed(c.SEED)
            torch.manual_seed(c.SEED)
            config = c.make_config('cpu')
            policy, params = load_fresh_policy(config)
            policy = policy.to('cuda')
            config.device = 'cuda'
            pre, _ = make_xvla_pre_post_processors(config, stats)
            optimizer = config.get_optimizer_preset().build(params)
            policy.train()
            samples = c.sample_batches(starts)
            if name == 'p1_loop':
                fetch, verify, closer = serial_fetch(ds, samples), c.p.verify_precision, None
            else:
                fetch = closer = Prefetcher(LockedDataset(ds), samples)
                verify = verify_precision_fast
            rows, seconds = [], []
            try:
                for update in range(1, EQUIVALENCE_UPDATES+1):
                    tick = time.monotonic()
                    rows.append(one_update(update, policy, params, optimizer, pre, fetch, verify))
                    seconds.append(time.monotonic()-tick)
            finally:
                if closer is not None:
                    closer.close()
            optimizer_digest = hashlib.sha256()
            for group in optimizer.param_groups:
                for p in group['params']:
                    for key in ('exp_avg', 'exp_avg_sq'):
                        optimizer_digest.update(optimizer.state[p][key].cpu().numpy().tobytes())
            runs[name] = dict(rows=rows, model=state_digest(policy), optimizer=optimizer_digest.hexdigest(),
                              seconds_per_update=float(np.median(seconds[5:])))
            del policy, params, optimizer, pre
            gc.collect()
            torch.cuda.empty_cache()
        a, b = runs['p1_loop'], runs['fast_loop']
        report.update(status='complete', binding=binding,
                      metrics_equal=a['rows'] == b['rows'], model_state_equal=a['model'] == b['model'],
                      optimizer_state_equal=a['optimizer'] == b['optimizer'],
                      p1_loop_seconds_per_update=a['seconds_per_update'],
                      fast_loop_seconds_per_update=b['seconds_per_update'],
                      model_sha256=b['model'], final_loss=b['rows'][-1]['loss'])
        c.write_json(c.EQUIVALENCE/'result.json', report)
        c.validate_equivalence(report, binding)
    except BaseException as exc:
        failure(c.EQUIVALENCE, report, exc)
        raise
    print('EQUIVALENCE', json.dumps({k: v for k, v in report.items() if k != 'binding'}), flush=True)


def optimizer_digest(optimizer):
    digest = hashlib.sha256()
    for group in optimizer.param_groups:
        for p in group['params']:
            for key in ('exp_avg', 'exp_avg_sq'):
                digest.update(optimizer.state[p][key].cpu().numpy().tobytes())
    return digest.hexdigest()


def thirty_updates(mod, ds, starts, stats, wrap):
    """30 updates of `mod`'s own loop (its `one_update`, prefetcher, sampler and config) from a fresh seeded state."""
    from lerobot.policies.xvla.processor_xvla import make_xvla_pre_post_processors
    random.seed(mod.c.SEED)
    np.random.seed(mod.c.SEED)
    torch.manual_seed(mod.c.SEED)
    config = mod.c.make_config('cpu')
    policy, params = mod.load_fresh_policy(config)
    policy = policy.to('cuda')
    config.device = 'cuda'
    pre, _ = make_xvla_pre_post_processors(config, stats)
    pre = wrap(pre)
    optimizer = config.get_optimizer_preset().build(params)
    policy.train()
    fetch = mod.Prefetcher(mod.LockedDataset(ds), mod.c.sample_batches(starts))
    rows, seconds = [], []
    try:
        for update in range(1, G1_EQUALITY_UPDATES+1):
            tick = time.monotonic()
            rows.append(mod.one_update(update, policy, params, optimizer, pre, fetch, mod.verify_precision_fast))
            seconds.append(time.monotonic()-tick)
    finally:
        fetch.close()
    result = dict(rows=rows, model=state_digest(policy), optimizer=optimizer_digest(optimizer),
                  seconds_per_update=float(np.median(seconds[5:])))
    del policy, params, optimizer, pre
    gc.collect()
    torch.cuda.empty_cache()
    return result


def plain_rows(rows):
    """The metrics rows with each `(source, row)` start reduced to its row, for G1-only data (G1's rows are bare indices)."""
    out = []
    for row in rows:
        if any(source != 0 for batch in row['dataset_rows'] for source, _ in batch):
            raise ValueError('G1-equality rows must all come from G1')
        out.append({**row, 'dataset_rows': [[index for _, index in batch] for batch in row['dataset_rows']]})
    return out


def g1_equality():
    """G1's own loop and this loop, 30 updates each from the same fresh seeded state, byte-equal metrics, weights and Adam moments,
    or fail.

    G1's side is G1's runner and contract, fed G1's data (`reference.c.load_data()`). This side is this runner and contract pointed
    at G1's data alone (`contract.g1_alone`: its own loader, flags (all False), constants, statistics, sampler, N = 126,900), so the
    statistics and the sampled starts are compared too, not assumed. What is compared is everything but the data's second source:
    the loader, the masks' path (no masked element, so `policy(batch)` unchanged), the update math, the schedule, the processors,
    the config and the verification. The reference is G1's runner itself (`REFERENCE_RUNNER`, bound).
    """
    reference = importlib.import_module(REFERENCE_RUNNER)
    c.claim_output(c.G1_EQUALITY)
    report = dict(status='preparing', stage='g1_equality', updates=G1_EQUALITY_UPDATES, reference=REFERENCE_RUNNER)
    try:
        c.write_json(c.G1_EQUALITY/'result.json', report)
        binding = c.current_binding()
        ds, starts, stats = reference.c.load_data()
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError('CUDA BF16 required; no fallback')
        require_resources(c.G1_EQUALITY, True)
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)
        a = thirty_updates(reference, ds, starts, stats, lambda pre: pre)
        with c.g1_alone(reference.c):
            own_ds, own_starts, own_stats = c.load_data()
            same_starts = [index for _, index in own_starts] == starts and all(source == 0 for source, _ in own_starts)
            same_stats = statistics_json(own_stats) == reference.statistics_json(stats)
            b = thirty_updates(sys.modules[__name__], own_ds, own_starts, own_stats, lambda pre: pre)
        report.update(status='complete', binding=binding, starts_equal=same_starts, statistics_equal=same_stats,
                      metrics_equal=a['rows'] == plain_rows(b['rows']), model_state_equal=a['model'] == b['model'],
                      optimizer_state_equal=a['optimizer'] == b['optimizer'],
                      g1_loop_seconds_per_update=a['seconds_per_update'],
                      g2_loop_seconds_per_update=b['seconds_per_update'],
                      model_sha256=b['model'], final_loss=b['rows'][-1]['loss'])
        c.write_json(c.G1_EQUALITY/'result.json', report)
        c.validate_g1_equality(report, binding)
    except BaseException as exc:
        failure(c.G1_EQUALITY, report, exc)
        raise
    print('G1_EQUALITY', json.dumps({k: v for k, v in report.items() if k != 'binding'}), flush=True)


def main(argv=None):
    args = parse_args(argv)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8')
    torch.set_num_threads(4)
    if args.check:
        check()
        return
    if args.equivalence:
        equivalence()
        return
    if args.g1_equality:
        g1_equality()
        return
    preflight = args.preflight or args.resume_proof
    output = c.PROOF if args.resume_proof else c.SCRATCH if args.preflight else c.OUTPUT
    resume = 0
    if args.resume:
        resume = c.claim_resume(output)
        # A hard kill leaves no failure.json; result.json is then the only record of where it stopped.
        shutil.copy2(output/'result.json', output/f'result_before_resume_{resume:02d}.json')
    else:
        c.claim_output(output)
        if args.resume_proof:  # a fresh dir seeded with the scratch run's files up to snapshot 1
            shutil.copytree(c.SCRATCH, output, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
                'step_000002', 'failure*.json', 'result.json', 'run_claim.json', 'resume_claim_*.json'))
            resume = c.claim_resume(output)
    report = dict(status='preparing', stage='admission', **c.recipe(preflight))
    try:
        if not resume:
            c.write_json(output/'result.json', report)
        train(output, preflight, report, resume=resume, reference=c.SCRATCH if args.resume_proof else None,
              stop_at=args.stop_at)
    except BaseException as exc:
        failure(output, report, exc)
        raise
    gc.collect()
    torch.cuda.empty_cache()
    # Evaluation/rollout is a separate protocol; --train never launches it.


if __name__ == '__main__':
    raise SystemExit(main())
