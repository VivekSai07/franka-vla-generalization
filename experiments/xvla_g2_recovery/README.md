# X-VLA fine-tune on G1's randomized episodes plus G2's recovery episodes (G2)

Training package for G2 of the generalization programme: X-VLA fine-tuned from the base checkpoint on **two sealed datasets**,
G1's `outputs/gen_g1_data/g1_20261110` (seal `845ac94063fd367cc315b8d287fc141df76ea171f9227f5794eef0bd8e4e161e`: 3,000 randomized
episodes of 452 frames, 2,700 train and 300 validation) and G2's `outputs/gen_g2_data/g2_20261211` (seal
`eec00305fe8d501b819a65d6ad1d4b9f5389a991d61d7362dd716b1909b14645`: 1,200 recovery episodes of 368-964 frames, 658,764 frames,
480 `drop`, 480 `move`, 240 DART-noise; 1,080 train and 120 validation). The splits are read from each plan; G2's episodes are numbered
after G1's (global ids 3000-4199). Design: [spec](../../docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md), decisions T1-T5;
the collection packages are `experiments/gen_g1_data/` and `experiments/gen_g2_data/`.

A fork of `experiments/xvla_g1_rand/` (G1, which trained A1). **The recipe is A1's**: base checkpoint, microbatch 4 x accumulation 2,
chunk 30, ten executed actions, seed 20261007, peak LR 1e-4 to a 1e-5 floor, the 17-value state, the optimiser, snapshots and disk guard.
`tests/test_g1_reference.py` compares G1's contract and runner with this one (the recipe under the G1 profile value by value, the
constants, the sampler's batches, and the code of every function the fork left alone), and `--g1-equality` proves the whole loop. What
changes is the data, the budget that follows from it, and the masked loss.

## "The data differs" - three things at once, and the budget

This package cannot separate them; every figure from the run carries the caveat that the data differs, in the words "the data differs" and these
three: (1) **Recovery episodes**: the treatment. (2) **Variable
length**: G2's episodes average 549 frames against G1's 452, and a start is drawn per chunk, so G2's 1,080 training episodes are 29% of the
training episodes and 33% of the starts. (3) **Constants re-derived**: the force/torque clip and standardisation come from the union's
training rows, not G1's (spec U5), so even a G1 frame's 17-value state differs from A1's. Also, exposure is matched (G2-f), not updates:
189,290 updates are 1.49 times A1's 126,900, with the warm-up and the checkpoint grid stretched in proportion.

## The data and the 17-value state

| columns | content | source | transform |
|---|---|---|---|
| 0-8 | the 9 joint positions (7 arm joints, 2 finger joints) | dataset `observation.state` | none (raw radians) |
| 9-14 | `wrist_wrench`: Fx, Fy, Fz (N), Tx, Ty, Tz (N·m) | `signals/episode_NNNN.npz` of each sealed dataset | clip, then standardise |
| 15-16 | `finger_force`: left, right normal force (N) | same | clip, then standardise |

The signals are the datasets' own sealed files, joined by explicit (episode, frame) keys (`contract.JoinedDataset`, a start is
`(source, row)`, source 0 = G1 and 1 = G2). X-VLA takes 20 proprioception values: 17 real and 3 zeros.

* **Signals** (`forces.py`, numpy only): every file is checked by S0's episode validator against the episode's own length; a missing,
  duplicated, unexpected, short or shifted episode, a wrong split, a seal that is not the pinned record, and G2 lengths (read from its
  sealed journal) that are not the pinned digest `forces.G2_LENGTHS_SHA256` (`9641e5144053bb0d2a0aba51df5aea93f607cd29bededd0c844ed2a914e71062`)
  are errors. Values are clipped to the 0.1 and 99.9 percentiles of the **union's training rows** (G1 episodes 0-2699, then G2's 0-1079:
  1,813,196 rows), then standardised with the mean and standard deviation of the clipped rows (exactly rounded sums, so every image derives
  the same bytes). They are pinned by `forces.CONSTANTS_SHA256` (`84e83b1140c808cdc2d4483d03269c0000046a52f163a73850d0810ac713fa96`, derived from
  the sealed data and pinned before any training). G1's own digest (`b6e229658c04d6462cfe96bf71425b314608066835a4d21b33054ce5df2a2d15`) stays pinned
  as `forces.G1_CONSTANTS_SHA256`: the equality gate runs this code on G1 alone and must reproduce it.
* **Normalisation stays `IDENTITY`** for the state: the loader applies the transform, LeRobot's normaliser does not. The action keeps
  `MEAN_STD`, with statistics of the union's training rows (all of them, masked labels included).
* **Statistics** (`contract.selected_stats`): 17 values for the state, 8 for the action, read from the datasets' parquet columns; every
  row is checked to be at its sealed position, in its planned episode, with its planned instruction.
* **Model-input check** (`contract.check_model_inputs`): proprio is (n, 20); `[:, :9]` is the raw state; `[:, 9:17]` equals the standardised
  extras recomputed from the sealed signals for the rows being checked; `[:, 17:]` is zero.

## Starts, budget and schedule (everything derives from the starts)

Complete chunk starts are the sum over the training episodes of (length - 29); none crosses an episode. G1: 2,700 x 423 = **1,142,100**;
G2: **561,476** from its 1,080 training episodes (592,796 rows); union **S = 1,703,576**, in that order. Both per-source totals and
the lengths are pinned in the contract and recomputed from the sealed data by `tests/test_starts.py`. **N = S / 9 rounded up to a multiple
of 10 = 189,290** updates of effective batch 8 = 1,514,320 starts drawn = **8/9 of an epoch** (A1: 126,900 of 1,142,100, the same
fraction; no start repeats within an epoch). Checkpoints at 1 and A1's fractions of N: 75,716, 113,574, 132,503, 151,432, 170,361, 189,290
(about 29.7 GB); snapshots every 2,600 updates, two kept; disk guard 65 GiB (peak about 61 GB). Learning rate: linear warm-up of **746**
updates (A1's 500 x N / 126,900, rounded) to 1e-4, then cosine to 1e-5 at N. `contract.TOTAL_UPDATES`, the grid and the warm-up are
functions of S; the runner reads `recipe(False)['max_optimizer_updates']`, and a test asserts it equals the last checkpoint. Offline
metrics never select a checkpoint, stop a run early or support a claim.

## Masking (spec T4, U4, U9)

LeRobot's X-VLA in this recipe (`action_mode='auto'`) returns `sum(losses.values())` of **one** term, `joints_loss`, the mean squared
error over every element of the (batch, 30, 8) chunk; dimensions 0-6 are the arm joints, 7 the gripper (there is no BCE or gripper term;
`tests/test_masking.py` reads the installed library to fail if that changes). The loader attaches to each row `gripper_mask[j]` = the
`forced_open` flag and `joint_mask[j]` = the `noise_burst` flag of dataset row t+j, for the 30 target steps of the chunk starting at t
(`episode_index`-bounded: a chunk never reads another episode's flags; the dataset's columns are checked equal to the sealed traces).
`masking.masked_loss` removes the elements: **at a `forced_open` step the gripper element (dimension 7) and at a `noise_burst` step the
seven joint elements (dimensions 0-6)**; every other element is unchanged. The mean keeps its denominator (all batch x 30 x 8 elements),
so a kept element's gradient is exactly the unmasked loss's, and a batch whose elements are all removed has loss 0 and zero gradients.
X-VLA also feeds the noised label to the transformer, so a removed label is replaced by 0.0 (the mean in normalised action space, and the
value of the padding dimensions) in the model's input too; otherwise it would still reach the loss through the other elements. Random draws are
unchanged. `masked_loss` runs the library's own `forward` with `compute_loss` swapped for the call.

**The runner uses `policy(batch)` unchanged for a microbatch with no removed element** (`one_update`; a design decision, recorded here), and the masked
path only for a microbatch with one, so with no mask the run is A1's bit for bit and the equality gate is exact. Only an update with a removed
element has a `masked` entry in its metrics row. Census over one epoch of starts, from the sealed flags (recorded by `--check`): 4,369 `forced_open`
training frames fill 131,070 chunk steps (16,897 starts, 0.26% of all gripper elements); 7,925 `noise_burst` frames fill 237,750 chunk steps
(32,227 starts, 0.47% of all joint elements). Tested on `runner.one_update` itself, on the real X-VLA model and real rows, and shown to fail on
G1's update function (`tests/test_masking.py`).

## What it binds

`current_binding()` checks on every admission, for each parent: the `seal.json` equals the pinned record; `plan.json` is the canonical plan and
hashes to the sealed digest; `substitutions.json` and `validation.json` are the sealed ones; `provenance.json` equals a fresh `provenance()`
of its collection package (`gen_g1_data`, `gen_g2_data`) and hashes to the sealed digest; and the signals' seals, lengths and constants digest, every
file in `SOURCE_FILES` and the base model bundle. `--check` also recomputes both parents' fingerprints over every file (about 33 GB and 16 GB)
and refuses unless each equals its seal.

`SOURCE_FILES` lists exactly the repository modules that importing `contract` and `runner` load, this package's files and tests, and
`REFERENCE_FILES`: G1's `__init__`, contract, forces and runner, loaded only by the equality gate, so that proof is of equality with exactly
those bytes. `tests/test_fork_hygiene.py` checks all of it. There is no `eval_adapter.py` here: the rollout side is never bound by the training
contract, so fixing it after training cannot invalidate a run.

## Gates

In order, each with its own output directory, in the admission image (`sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc`), with both sealed
datasets and the base bundle mounted read-only, `--ulimit nofile=65536:65536` on GPU runs and a large `/tmp`. Durations are G1's records (the
same gates, one dataset): `--check` 7 min there, about 10-12 min here for the 49 GB of fingerprints plus the 21 s data load; preflight 8 min;
resume proof 8 min; equivalence 8 min; the equality gate loads G1's data twice (G1's own loader 389 s, then this one 8 s) and runs 60 updates (about 35 s per
side; a rehearsal without the claim measured about 11 min in all, with every comparison equal).

| gate | output | proves |
|---|---|---|
| `--check` | `outputs/train/xvla_g2_recovery_v1_admission` | both fingerprints, binding, train-only statistics, the 17-value input check, clipping rates, the masks on real rows, the masking census (CPU) |
| `--preflight` | `outputs/train/xvla_g2_recovery_v1_preflight` | 2 GPU updates, FP32 weight and Adam round trip, one snapshot |
| `--resume-proof` | `outputs/train/xvla_g2_recovery_v1_resumeproof` | a resumed process reproduces update 2 exactly |
| `--equivalence` | `outputs/train/xvla_g2_recovery_v1_equivalence` | the fast loop equals the serial loop byte for byte over 30 updates |
| `--g1-equality` | `outputs/train/xvla_g2_recovery_v1_g1equality` | G1's runner and this one, pointed at G1's data alone (G1's constants, N = 126,900), agree byte for byte over 30 updates: metrics, weights, Adam moments, and the statistics and sampled starts |
| `--train [--resume] [--stop-at T]` | `outputs/train/xvla_g2_recovery_v1` | the run; refuses without the other proofs, each bound to the same sources and data |

`--g1-equality` replaces the M2 gate of G1's package. G1's side is G1's own runner and contract fed G1's data. This side runs under `contract.g1_alone`,
which rebinds exactly the sources, the split, the counts and N to G1's values read from G1's contract (and refuses if instructions, chunk or seed
differ), restores them on exit even on error, and uses this package's own loader and constants. `--equivalence` is G1's, unchanged: it compares the
serial loop with the fast loop on this package's data.

```bash
python -m experiments.xvla_g2_recovery.runner --check | --preflight | --resume-proof | --equivalence | --g1-equality | --train [--resume] [--stop-at T]
scripts/xvla_g2_chain.sh "tomorrow 08:00"   # the five gates, then the first batch; stops at the first failing gate
scripts/xvla_g2_night.sh fresh|resume|check|status  "tomorrow 08:00"
```

## Overnight batches and resuming

`--train --stop-at <unix time>` pauses cleanly (status `paused`) at a snapshot after which the next one could not be written before the deadline; a crash,
or a GPU that stays hot for 30 minutes (the guard sleeps from 83 C until 75 C), leaves `failure.json`. `--train --resume` continues from the newest
verified snapshot in the original bind-mounted output (`run_claim.json`; each resume leaves `resume_claim_NN.json`). A snapshot whose bytes no longer
hash to its record falls back to the previous one; what the chosen snapshot does not vouch for is moved to `quarantine/`, never deleted; a changed source
or dataset binding refuses. A fix that touches a file in `SOURCE_FILES` is a different run, not a resume. About 27 h of updates at A1's 0.514 s each, about
46 h wall at A1's 0.87 s per update including snapshots, checkpoints and thermal pauses.

## Files

| file | content |
|---|---|
| `forces.py` | both signals sets, the layout of variable-length episodes, the clip and the standardisation, the constants and their pins, the profile; numpy only |
| `masking.py` | `masked_loss`: the removed elements, the loss's denominator, the label replacement |
| `contract.py` | the two bindings, starts, `JoinedDataset` and its masks, 17-value `observation`, statistics, `check_model_inputs`, horizon and schedule from the starts, `g1_alone`, `SOURCE_FILES` |
| `runner.py` | the gates, `one_update`, `verify_precision_fast`, `Prefetcher`, the pause and the thermal guard |
| `tests/` | contract, runner, signals, starts and budget, loader and flag alignment, masking, G1 reference and equality gate, fork hygiene; no simulator (the GPU test skips without CUDA) |
