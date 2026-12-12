# gen_g2_compare — G2's arm A4 against A1 (outside the frozen core)

Arm A4 (X-VLA trained on G1's randomized episodes plus G2's recovery episodes, `experiments/vla_inputs_arm_xvla_g2/`) read against **A1 at
126,900** (X-VLA on G1's episodes, `experiments/vla_inputs_arm_xvla_g1/`) on G0's benchmark tier. Design: [G2 spec](../../docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md)
(G2-g, G2-h, E4-E6, U2, U10). A fork of `experiments/gen_g1_compare/` (A1 against A2), without its M0 comparison (G2 has no M0 tier, U6). Nothing
here is hash-bound: `gen_eval` (core `512806282b1f…`) is imported read-only and the core is pinned in `compare.py`. It reads a campaign directory
(`outputs/gen_g0/g0_20261109`) and writes only `arms/A4/compare_A1_step_<checkpoint>.json`, once.

`python -m experiments.gen_g2_compare.compare g0 --root <G0 campaign> --checkpoint <update>`, run in the robosuite image by
`scripts/gen_g2_eval.sh compare <update>` (no GPU).

## What it computes

* **Per axis 1-5** (background, lighting, distractors, disturbance, spatial), on the axis's perturbed trials paired by layout: A4 against A1,
  exact McNemar of the discordant pairs, **Holm over the five axes**, alpha 0.05. **Held** (G0 D13): an arm's own paired drop (its nominal minus its
  perturbed success, 95% bootstrap interval stratified by object) has an upper bound of at most 10 points; reported for A4 *and* for A1 on the same
  layouts. **Beats A1**: more successes on the axis's perturbed trials *and* Holm p below 0.05. **Criterion** per axis: A4 holds and beats A1.
  **The primary criterion (G2-g) is the disturbance axis's.** Levels (disturbance: `drop`, `move`; the others by their own levels) are descriptive and unadjusted.
* **Nominal**: A4 against A1 on G0's nominal trials (142 layouts), the paired gain with its interval and McNemar p; A4 **more than 5 points below A1**
  is flagged `COST` (exactly 5 is not).
* **Recovered of fired**: for each arm, the `disturbance` trials whose disturbance fired and how many of them ended in success, pooled and per level.
* **The diagnosis's classifier** (`experiments/gen_g2_diagnosis/classify.py` and `features.py`, read-only) on the stored trials of *both* arms: the
  first cause of each failed recovery per level (`no_reclose`, `reclose_no_contact`, `contact_no_lift`, `relifted_then_lost`), the `drop` trials
  toppled (target centre more than 1.5 cm below its start 40 ticks after the release) with how many recovered, upright likewise, and the first cause of
  each distractor failure whose nominal twin succeeded.
* **U2's flat-cereal annotation**: the fired `drop` trials of the cereal whose target centre is more than 5 cm below its start 40 ticks after the
  release (the diagnosis's rule) are **annotated as expert-infeasible** (G2's expert cannot demonstrate a cereal lying flat). It is an annotation only: every
  count above includes these trials, and none is rescored or removed.
* **The G2-h seed rule**, pre-registered, computed before any claim. Triggered when A4 beats A1 on disturbance by **less than 10 points** (the paired gain's
  estimate below 0.10; a gain at or below zero is below 10 points), or **flips an axis across the held line by fewer than 5 layouts**: A4's held verdict
  differs from A1's on an axis and the distance of A4's drop upper bound to the held line, `(0.10 − upper bound) × layouts`, is under 5 layouts in absolute
  value. "About 10 points" and "about 5 layouts" are read as exactly those numbers, fixed before any A4 trial exists. When it triggers, no claim is made and
  an extra A1 seed is run (E6); `u10_rule` then decides per U10: A4 beats A1 on an axis only if it beats **each** A1 seed (each analysis is an exact
  McNemar with Holm over five for its own seed), held is reported per seed, no further seeds.

## What it prints

One block per run, in this order (`render` builds the lines from the file it writes):

```
COMPARE_A4_VS_A1 <ckpt> <role> criterion {axis: bool, ...} nominal <A4>/<layouts> vs <A1> holm {axis: p, ...}
PRIMARY (G2-g) disturbance: A4 holds <bool>, beats A1 <bool> -> criterion MET | NOT met
AXIS <axis>: A4 s/n vs A1 s; discordant b/c; p; holm; gain [lo, hi]; drop A4 [..] held <bool>, A1 [..] held <bool>; beats <bool>     (five lines)
LEVEL disturbance <level>: A4 s/n vs A1 s; discordant; p; drop A4 [..] held                                                        (drop, move)
NOMINAL: A4 s/n vs A1 s; gain [lo, hi]; p; COST: more than 5 points below A1 | no cost (...)
RECOVERED A4: r/f fired (n not fired); drop r/f; move r/f           and the same line for A1
DIAGNOSIS A4: toppled drops recovered r/t, upright r/u; failed-recovery classes {...}; distractor failures n {...}    and for A1
FLAT_CEREAL A4: n fired drop trials (recovered r) annotated expert-infeasible, ordinals [...]; not rescored          and for A1
G2-H TRIGGERED: run one more A1 seed (E6) before any claim      then one `  reason:` line each, then the U10 rule line
   or: G2-H not triggered: disturbance gain <points> points (>= 10) and no held flip within 5 layouts (flips {...})
```

`<role>` is `primary and final` (the checkpoint is the selection winner and the last of the six), `primary` (the winner) or `final (matched phase) secondary`
(the last of the six, when the winner differs). Points are percentage points. Gains and drops are with 95% intervals (`gen_eval.stats.paired_drop`: 10,000
resamples of layouts within objects, seed 0).

## What it refuses

Both arms must carry the pinned core and the same plan, feasibility and dropped trials; the core, the manifests, the textures and both arms' closures and
input directories must still verify (deep hashes); A4's checkpoint must be the selection winner (`arms/A4/selection.json`) or the last of the checkpoints the arm
was prepared with; A1's is 126,900, its own final; every planned trial of both stages must be present, identical in key and unique. The benchmark tier never
chooses a checkpoint. An existing result file is never overwritten.

## Driver and chain

`scripts/gen_g2_eval.sh` (a fork of `scripts/gen_g1_eval.sh` for arm A4 only: the original of that fork, `scripts/gen_eval.sh`, names A0/A2/A3 and its tests, in
the frozen `gen_eval` package, refuse any other arm) and `scripts/gen_g2_chain.sh`, which runs the whole evaluation detached and resumable. The six candidates
come from the training run's own `result.json` (the updates the trainer recorded and verified against the contract), not from a number typed in the scripts.
G0's campaign is mounted at `/out` in every container and nowhere else; no step touches M0's campaign (FAILURES #74).

## Tests (`tests/`)

| file | image | what it proves |
|---|---|---|
| `test_compare.py` | admission | hand-built counts for the statistics, held / beats / criterion, Holm, direction (swapped arms differ), the nominal cost flag and its edge, levels, recovered of fired, the G2-h trigger at its thresholds, U10's rule, what is printed, every refusal, the diagnosis tables, the file written, and (when G0's campaign is mounted) that `analyse` reproduces G1's stored A1-against-A2 comparison number for number and the diagnosis wrapper reproduces the diagnosis report's counts for A1 |
| `test_driver.py` | host or any image | the driver's docker commands (dry run) and its polling, collecting, skipping and resuming against a fake `docker`; the grid follows `result.json`; the mounts of the campaign |
| `test_chain.py` | host (skips in a container's noexec `/tmp`) | order, skipping, resuming, stop at the first failing step, the GPU and disk guards, the winner deciding the second benchmark, the grid from the driver (fake driver) |
| `test_grid.py` | admission | the grid, the final checkpoint, the directory names and the run directory equal the training contract's; the control equals A1's final in G0's campaign |
| `test_fork_hygiene.py` | any | nothing imports or names the source package, M0, A2 or G1's training package; no function reads an unbound name (`symtable`); the scripts carry no G1 residue |

Caveat that goes with every figure: A4 saw 8/9 of an epoch of G1's and G2's episodes together (189,290 updates at effective batch 8), A1 8/9 of an epoch of G1's
(126,900 updates): the data differs (the recovery episodes are the treatment; the longer episodes and the re-derived force constants come with them), one training
seed per arm, and G0's `move` and `drop` lie inside G2's training ranges (interpolation, FAILURES #75).
