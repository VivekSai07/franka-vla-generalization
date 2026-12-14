# VLA fine-tuning on a Franka Panda: cube stacking, then real-life props (MuJoCo and robosuite)

Comparing [SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero) and X-VLA on a
Franka Panda, using sealed, hash-bound datasets collected from a scripted expert: cube stacking first in a
plain MuJoCo scene, then in a robosuite-composed scene, then sorting robosuite's real-life props (milk, bread, can, ...)
into colour-designated bins.
Everything runs inside digest-pinned Docker images (two for all runs so far, two more for pi0.5) — no conda, no host Python dependencies.

The central question: **how much and what kind of data does a VLA need to generalise?** Since 2026-10-30 a second one, with
the data held fixed: **what should the model see?** (the VLA inputs programme below).
Since 2026-11-06 a third: **does randomizing the training data make the policy robust?** (the generalization programme G0-G3, latest result below).
How a result is made, from collecting data to closing the branch: [the diagram below](#how-a-result-is-made).

## How a result is made

Every experiment in this repo follows the same path. The rule that holds it together: **data, code and model weights are fingerprinted (hashed),
and a run refuses to start if any of them changed.** That is what makes a number reproducible.

```mermaid
flowchart TD
    A["<b>1. Plan</b><br/>write the question and a prediction<br/>before any run<br/>open a new branch and worktree"]
    B["<b>2. Build the collector</b><br/>copy the last sealed package<br/>tests must fail on broken code"]
    C{"<b>Expert gate</b><br/>does the scripted expert<br/>succeed often enough?"}
    D["<b>3. Collect data</b><br/>16 parallel shards<br/>scripted expert demonstrates"]
    E["<b>Merge and seal</b><br/>every episode re-checked<br/>dataset gets a fingerprint"]
    F["<b>4. Train</b><br/>four safety gates first<br/>then one 30 hour run"]
    G["<b>5. Evaluate</b><br/>smoke test, then a selection tier<br/>picks the checkpoint, then the<br/>benchmark tier measures it"]
    H["<b>6. Analyse</b><br/>paired against a control model<br/>on the same layouts<br/>score the prediction"]
    I["<b>7. Update all docs</b><br/>every changed number fixed<br/>everywhere, mistakes logged"]
    J["<b>8. Close the branch</b><br/>merge into main, remove the worktree<br/>sealed data is never deleted"]
    K(["Fingerprint check<br/>a run refuses to start if<br/>code, data or weights changed"])

    A --> B --> C
    C -- "no, fix and retry" --> B
    C -- "yes" --> D --> E --> F --> G --> H --> I --> J
    K -.-> E
    K -.-> F
    K -.-> G

    classDef plan fill:#e8f0fe,stroke:#4a6fa5,color:#111;
    classDef data fill:#fff4e0,stroke:#c98a1b,color:#111;
    classDef model fill:#e6f6ea,stroke:#3d8b4f,color:#111;
    classDef close fill:#f3e8fd,stroke:#8a4fb3,color:#111;
    classDef guard fill:#fde8e8,stroke:#b34a4a,color:#111;
    class A,B plan;
    class C,D,E data;
    class F,G,H model;
    class I,J close;
    class K guard;
```

---

## Published datasets and checkpoints

| Experiment | Dataset | Published checkpoint |
|---|---|---|
| Fixed-layout baseline | [24 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-fixed-layout-24) | [SmolVLA step 5,000](https://huggingface.co/VivekSai07/smolvla-franka-stacking-fixed-layout); [X-VLA step 5,000](https://huggingface.co/VivekSai07/xvla-franka-stacking-fixed-layout) |
| Local-varied | [60 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-local-varied-60) | [SmolVLA step 5,000](https://huggingface.co/VivekSai07/smolvla-franka-stacking-local-varied) |
| Broad-workspace, matched exposure | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-broad-workspace-200) | [X-VLA step 16,700](https://huggingface.co/VivekSai07/xvla-franka-broad-workspace) |
| B1 language grounding | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b1-language-200) | [X-VLA step 33,400](https://huggingface.co/VivekSai07/xvla-franka-b1-language) |
| B2 distractors | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b2-distractors-200) | [X-VLA step 50,000](https://huggingface.co/VivekSai07/xvla-franka-b2-distractors-50000) |
| B3 robosuite cubes | [560 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b3-robosuite-560) | [X-VLA step 124,800](https://huggingface.co/VivekSai07/xvla-franka-b3-robosuite-124800) |
| Props P1 instruction sorting | [540 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p1-540) | [X-VLA step 126,900](https://huggingface.co/VivekSai07/xvla-franka-props-p1-126900) |
| Props P2 instruction sorting + distractors | [540 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p2-540) | [X-VLA step 101,520](https://huggingface.co/VivekSai07/xvla-franka-props-p2-101520) |

The [HF artifact index](docs/HUGGING_FACE_ARTIFACTS.md) lists earlier checkpoint directories,
exact revision pins, access, historical reports, and re-evaluation prerequisites.
The seven earlier dataset repositories and their published models are public as of 2026-10-09.
Props P2 was published **private** on 2026-10-17 after full bundle, reconstruction, and remote
manifest verification. No X-VLA local-varied or SmolVLA broad-workspace model publication was found.

---

## Latest (2026-12-14): G2, recovery demonstrations — no change on the disturbance axis

G1 left both disturbance levels failing (drop +15.7 points against its nominal). G2 added 1,200 scripted recovery episodes (re-grasp after a drop, re-approach after a move, DART noise) to G1's 3,000, with the forced-open and noise targets masked,
at the same exposure. On G0's benchmark (142 layouts, paired): **disturbance 105/140 against A1's 104 (+0.7 points, 95% CI [-7.9, +8.6], Holm p = 1.0); toppled targets recovered 0/12 (A1 0/12); nominal 128/142 each;** lighting, background and spatial unchanged and held;
distractors A4 holds where A1 did not (+7.1 points, raw p = 0.031, Holm 0.154: not a claim). The pre-registered prediction (disturbance drop 3-12 points) missed; the seed rule is triggered, so no positive claim stands.
One seed per arm. Report [docs/GEN_G2_20261214.md](docs/GEN_G2_20261214.md), data [docs/GEN_G2_COLLECTION_20261212.md](docs/GEN_G2_COLLECTION_20261212.md). The G2 dataset is on the Hub (private).

## Latest (2026-11-15): G1, randomized training data — spatial and lighting fixed, distractors and disturbance not

G0 showed that A2 (P2's data plus force in the state) collapses on spatial changes (4 of 142). G1 asks whether **randomizing the training data** helps. 3,000 expert
episodes were collected with randomized lighting, textures, table height, start region, bin position, 0-5 distractors and initial arm pose (46 rejected, sealed, 33 GB); a new
model, **A1**, was trained with exactly A2's recipe (126,900 updates, same inputs). Only the data differs. A1 and A2 then ran the same 144 layouts of G0's benchmark, six trials each, paired.

| axis | A1 (G1) | A2 | A1 minus A2, points [95% CI] | A1's own drop vs nominal, points | held (≤ 10) | criterion "held and beats A2" |
|---|---|---|---|---|---|---|
| nominal | 128/142 = 90.1% | 130/142 = 91.5% | −1.4 [−7.0, +4.2] | – | – | – |
| lighting | 129/142 | 106 | +16.2 [+9.2, +23.2] | −0.7 | yes | **met** |
| background | 126/142 | 120 | +4.2 [−2.8, +11.3] | 1.4 | yes | not met (met at checkpoint 101,520) |
| distractors (3-5) | 114/141 | 78 | +25.5 [+16.3, +34.8] | 9.2 (upper bound 15.6) | **no** | not met |
| **spatial** | **136/142** | **4/142** | **+93.0** [+88.7, +96.5] | −5.6 | yes | **met** |
| disturbance (moved or dropped) | 104/140 | 74 | +21.4 [+12.1, +31.4] | 15.7 (upper bound 22.9) | **no** | not met |

- **Checkpoint:** 126,900, picked on a separate selection tier (131 of 144 trials; 101,520 and 114,210 scored 129 and 130). Holm correction over the five axes; one training seed per arm.
- **What it answers:** randomization fixes spatial, lighting and background and costs nothing on the nominal task (also 511/573 against 523/573 on a second 573-layout tier). It does not fix
  distractors (`five` is worst, 17.4 points) or disturbances, though A1 recovers far more often (103 of 133 against 73). No recovery demonstration was in the data, so G2 (recovery data) is the logical next step.
- **Read with care:** A1 saw 0.89 epoch of its data, A2 5.0 epochs of P2's. Most spatial and lighting test levels lie **inside** the ranges G1 trained on, so those two results show
  interpolation within a trained range, not generalization beyond it. Only background textures, distractor shapes and disturbances were novel to A1.
- **Prediction** written before any run: 10 of 15 ranges hit; the 5 misses were all in A1's favour (mostly spatial).

Report [docs/GEN_G1_20261115.md](docs/GEN_G1_20261115.md), data [docs/GEN_G1_COLLECTION_20261111.md](docs/GEN_G1_COLLECTION_20261111.md). The G1 dataset and checkpoints are not published yet.

---

## Previous (2026-11-10): G0, the generalization benchmark — no axis held, spatial collapses to 4/142

P2's policy and A2 (P2's data plus force in the state) against five perturbation axes on 144 fresh layouts, six trials each, every perturbed
trial paired with the same layout at nominal; held = paired-drop upper bound at most 10 points. Nominal A2 91.5%, A0 79.6%.

| paired drop, points | A2 | A0 |
|---|---|---|
| background | 7.0 | 16.9 |
| lighting | 16.9 | 19.7 |
| distractors (3-5) | 36.2 | 31.9 |
| disturbance (object dropped or moved) | 38.6 | 31.4 |
| **spatial (table height, outer start)** | **88.7** (4/142) | **77.5** (3/142) |

The prediction missed 7 of 9 ranges: appearance hurts far less than expected, geometry far more. Report
[docs/GEN_G0_20261110.md](docs/GEN_G0_20261110.md).

## Previous (2026-11-05): VLA inputs programme — force in the robot state +12.6 points, the drawn target box on top +8.4 more

Same data as Props P2 (540 sealed episodes), new information for the model. Every arm is evaluated by one frozen protocol (M0):
573 fresh paired layouts disjoint from P2, one trial each, exact McNemar, a fixed Holm family. The extra signals (wrist
force/torque, finger contact forces, target boxes) were reconstructed for every sealed frame by exact action replay and sealed
as a sidecar (S0).

| arm | what changes | comparison tier (573 layouts) | vs control |
|---|---|---|---|
| A0 (control) | P2's X-VLA checkpoint 101,520: language, two cameras, 9 joint values | 451/573 = **78.7%** [75.4, 82.0] | – |
| A2 (M2) | state 9 → 17: + wrist force/torque (6) + finger forces (2), P2's recipe unchanged | **523/573 = 91.3%** at 88,830 (selected); 517/573 = 90.2% at 101,520 | **+12.6 points** [8.9, 16.4], p = 1.1e-10 |
| A3 (M3) | A2 + the target's box drawn on both camera images | **571/573 = 99.65%** at 101,520 (selection winner) | **+8.4 points against A2** [6.1, 10.6], p = 6.1e-13, Holm 2.4e-12; criterion met. +20.9 against A0 |

- **Force helps, far more than predicted** ("small or no effect is plausible"): milk 53% → 80%, held-out instruction pairs
  70% → 87.5%, carrying timeouts 36 → 8, wrong-bin 7 → 0. One training seed; exact simulator forces, not a real sensor.
- **A 10,000-update pilot measured only +3.2 points** and its rule dropped the idea; pilots may now promote, never drop
  ([pilot report](docs/VLA_INPUTS_PILOTS_20261102.md)).
- **The box helps on top of force, more than predicted** (prediction 0 to +4, probably not significant). Never-lifted 33 → 0,
  wrong-object 4 → 0, milk 80% → 99%, held-out pairs 87.5% → 99%; every one of A2's 50 failures became a pass, 2 new failures.
  The box is an oracle (simulator state, perfect), one training seed, box given force not box alone: an upper bound, not a
  deployable gain. A3 leaves 2 failures, so the layout set has almost no headroom left.
- **M3b, the box from pixels (2026-11-06):** A3's frozen policy fed a pixel-only detector's box (A5) scores 562/573 = 98.1%, recovering **R = 0.81 [0.65, 0.95]** of the 48-layout gap between A2 (523) and the oracle
  box (571). Noise on the oracle box: 6 px leaves 542, 18 px leaves 345 (worse than no box); a gripper box missing half the time leaves 545; a distractor's box is fatal (0/573). A5's 11 failures are front-camera detector misses.
  Forces still privileged, one seed, closed-set detector.
- **Next:** M4 (output side; little headroom left on this layout set) and pi0.5 on the same data last (M1); the user has set a different direction.

Reports: [M0](docs/VLA_INPUTS_M0_20261031.md) · [S0](docs/VLA_INPUTS_S0_20261030.md) · [M2](docs/VLA_INPUTS_M2_20261103.md) · [M3](docs/VLA_INPUTS_M3_20261105.md) · [M3b](docs/VLA_INPUTS_M3B_20261109.md) ·
[programme spec](docs/superpowers/specs/2026-10-30-vla-inputs-programme-design.md). Nothing from this programme is published.

## Earlier (2026-10-27): Props P3 — Food vs Drinks evaluated, failed, deleted

Checkpoint 101,520 (winner by the trained-only rule): **85.0% (68/80) on trained objects, 5.7% (9/159) on the two held-out objects**, 91.7% (22/24) on
fresh confirm layouts; trained-object bin choice 68/68 correct, held-out objects almost never reach a bin (bottle 0/79 never lifted, cereal 22 of 31
stable placements in the wrong bin). The user closed P3 as a failed attempt and deleted its dataset, checkpoints and evaluation outputs the same day (never
transferred or published); the numbers survive in [docs/RESULTS.md](docs/RESULTS.md), the code and docs on branch `feat/props-p3`.

## Earlier (2026-10-20): Props P3 — Food vs Drinks dataset sealed (later trained and evaluated, failed)

One object per episode, the fixed prompt `sort the item`, P0's two bins as containers (drinks orange, food blue, sides swap), trained
on can and milk (drinks) and bread and lemon (food), with bottle and cereal never collected. 544 episodes (480 train, 64 validation),
0 rejected, sealed 2026-10-20 (fingerprint `6430d34e…d151acf`), collected in 46 min 43 s by 16 parallel CPU-rendered shards.
Expert re-test 286/288 = 99.3%. No policy result yet: training and the evaluation package are the next plans
([docs/PROPS_P3_COLLECTION_20261020.md](docs/PROPS_P3_COLLECTION_20261020.md),
[spec](docs/superpowers/specs/2026-10-19-props-p3-food-drinks-design.md)).

## Previously (2026-10-20): Props P2 — instruction sorting with 1–2 distractors, evaluated, diagnosed, re-tested

P1's task (sort one object into a colour-designated bin, bins swap sides across
layouts) repeated
with 1–2 distractor objects present. Dataset sealed 2026-10-13, 540 episodes, collected in 54
minutes by 12 parallel shards
([docs/PROPS_P2_COLLECTION_20261013.md](docs/PROPS_P2_COLLECTION_20261013.md)).
X-VLA trained 126,900 updates (P1's recipe unchanged).
Evaluated 2026-10-16 on reserved layouts: a 20-trial screen for each of six checkpoints, a 120-trial report on
the survivors (the fixed rule advanced only 101,520 and 126,900; the other four are screen-only), one 20-trial confirm
on the winner, and a 20-trial no-distractor control.

| set | policy | checkpoint | trials | success | never lifted | wrong object | wrong bin | unstable in bin | timed out carrying | dropped outside |
|---|---|---|---|---|---|---|---|---|---|---|
| screen | P2 | 50,760 | 20 | 11 | 6 | 0 | 0 | 0 | 2 | 1 |
| screen | P2 | 76,140 | 20 | 10 | 3 | 1 | 0 | 1 | 4 | 1 |
| screen | P2 | 88,830 | 20 | 16 | 2 | 0 | 0 | 0 | 2 | 0 |
| screen | P2 | **101,520** | 20 | **19** | 1 | 0 | 0 | 0 | 0 | 0 |
| screen | P2 | 114,210 | 20 | 16 | 2 | 0 | 0 | 0 | 2 | 0 |
| screen | P2 | **126,900** | 20 | **18** | 2 | 0 | 0 | 0 | 0 | 0 |
| report | P2 | **101,520** | 120 | **90 (75.0%)** [65.0, 84.2] | 12 | 7 | 0 | 1 | 7 | 3 |
| report | P2 | 126,900 | 120 | 83 (69.2%) | 24 | 2 | 0 | 0 | 10 | 1 |
| report | P1 | 126,900 | 120 | **0** | 110 | 5 | 0 | 0 | 3 | 2 |
| confirm | P2 | 101,520 | 20 | 16 (80%) | 3 | 0 | 0 | 0 | 1 | 0 |
| control (no distractor) | P2 | 101,520 | 20 | 17 | 0 | 0 | 1 | 0 | 2 | 0 |
| control (no distractor) | P1 | 126,900 | 20 | 14 | 2 | 0 | 0 | 0 | 4 | 0 |

Successes by condition (successes / trials):

| set | checkpoint | 1 distractor | 2 distractors | trained cells | held-out cells |
|---|---|---|---|---|---|
| screen | 50,760 | 6/10 | 5/10 | 11/20 | – |
| screen | 76,140 | 4/10 | 6/10 | 10/20 | – |
| screen | 88,830 | 9/10 | 7/10 | 16/20 | – |
| screen | 101,520 | 10/10 | 9/10 | 19/20 | – |
| screen | 114,210 | 8/10 | 8/10 | 16/20 | – |
| screen | 126,900 | 10/10 | 8/10 | 18/20 | – |
| report | **101,520** | 48/60 | 42/60 | 68/80 (85.0%) | 22/40 (55.0%) |
| report | 126,900 | 46/60 | 37/60 | 61/80 (76.3%) | 22/40 (55.0%) |
| report | P1 126,900 | 0/60 | 0/60 | 0/80 | 0/40 |
| confirm | 101,520 | 8/10 | 8/10 | 16/20 | – |

P1's 126,900 checkpoint on the identical 120 report trials: **0/120** (110 never lifted anything). Control trials (no
distractor, trained cells only): 17/20 for P2 101,520 and 14/20 for P1.

Pre-registered criteria — 2 of 4 met:

| # | criterion | result |
|---|---|---|
| 1 | overall ≥ 70% | **pass** — 75.0% [65.0, 84.2] |
| 2 | wrong-object ≤ 5% | **fail** — 5.8% (7/120; 6/120 = 5.0% would pass) |
| 3 | trained vs held-out gap ≤ 10 points | **fail** — 30-point gap (85% vs 55%) |
| 4 | beats P1 with non-overlapping CIs | **pass** — P1 0/120 vs P2 90/120, McNemar p = 1.6e-27 |

- **Bin colour is read.** Zero wrong-bin outcomes in the 120 report trials, and one in all 400 trials of every P2
  checkpoint (a no-distractor control trial of 101,520); P1's checkpoint has none either. Bin identity generalises to held-out cells.
- **Object selection is largely solved, not fully** — 7 wrong-object in 120 (126,900: 2). Success by target object for 101,520
  over all four tiers: can 28/28, bottle 26/28, cereal 24/28, lemon 23/28, bread 27/34, **milk 14/34**; milk is the weak object.
- **Failures are motor, not selection.** The dominant cause is `never_lifted` (12 of the 30 report failures of 101,520; 24 of
  37 for 126,900). Replay diagnostics ([report](docs/PROPS_P2_DIAGNOSTICS_20261019.md), 2026-10-19; the pre-registered taxonomy
  could not be validated and was not produced): all 12 never-lifted trials closed the gripper, 9 held the target without lifting
  it, and milk fails at the hold, not the approach.
- **The 30-point trained/held-out gap is mostly which objects the cells contain.** A 2026-10-20 fresh-layout re-test on the same
  objects (milk, bread) and the same layouts under both bin instructions found a pooled unseen-pair penalty of 2.5 points
  [−4.2, +9.2] over 238 pairs (milk 57.6% trained / 56.8% held-out, bread 80.8% / 76.7%;
  [report](docs/PROPS_P2_RETEST_20261020.md)). Criterion 3 stays failed as pre-registered.
- 101,520 and 126,900 are statistically tied (McNemar p = 0.21); the pre-registered rule picked 101,520 as the earlier of the two.

Report: [docs/PROPS_P2_EVALUATION_20261016.md](docs/PROPS_P2_EVALUATION_20261016.md). Collection:
[docs/PROPS_P2_COLLECTION_20261013.md](docs/PROPS_P2_COLLECTION_20261013.md). Failure diagnostics (replay, no new
rollouts; the pre-registered taxonomy could not be validated and was not produced):
[docs/PROPS_P2_DIAGNOSTICS_20261019.md](docs/PROPS_P2_DIAGNOSTICS_20261019.md).
Bundle hash-verified on Windows and published private on 2026-10-17:
[dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p2-540) and
[model](https://huggingface.co/VivekSai07/xvla-franka-props-p2-101520). The model card contains the
two-repository reconstruction and verification recipe.

## Previous headline (2026-10-09): Props P1 — instruction sorting in the robosuite scene

X-VLA trained 126,900 updates (5 epochs) on 540 scripted episodes: one object, two bins that swap
left/right sides across layouts. Evaluated on reserved layouts, all 6 non-trivial checkpoints
screened and taken to the 80-trial report tier (protocol deviation, stated plainly in the report):

| checkpoint | report overall (80 trials) | trained | held-out | blue_slot L | blue_slot R | wrong_bin |
|---|---|---|---|---|---|---|
| 50,760 | 51.2% (41/80) | 42.5% | 60.0% | 40.0% | 62.5% | 0/80 |
| 76,140 | 43.8% (35/80) | 42.5% | 45.0% | 42.5% | 45.0% | 0/80 |
| 88,830 | 75.0% (60/80) | 70.0% | 80.0% | 70.0% | 80.0% | 0/80 |
| 101,520 | 62.5% (50/80) | 62.5% | 62.5% | 70.0% | 55.0% | 0/80 |
| 114,210 | 70.0% (56/80) | 65.0% | 75.0% | 75.0% | 65.0% | 0/80 |
| **126,900** | **75.0% (60/80)** | 72.5% | 77.5% | 85.0% | 65.0% | 0/80 |

- **Headline: 100% (20/20) on the confirm tier, checkpoint 126,900** — fixed by a pre-committed
  rule before the tying data existed (88,830 and 126,900 both 75.0%/60/80).
- **Zero `wrong_bin` outcomes across all 480 report trials** — every failure is motor/timing,
  never a colour/bin confusion. Held-out pairs at or above trained pairs on every checkpoint.
- Robosuite 1.5.2 / MuJoCo 3.4.0 — not comparable with the MuJoCo-scene numbers below.

Report: [docs/PROPS_P1_EVALUATION_20261009.md](docs/PROPS_P1_EVALUATION_20261009.md). Training:
[docs/PROPS_P1_TRAINING_20261009.md](docs/PROPS_P1_TRAINING_20261009.md). Published to Hugging Face
2026-10-09 (dataset and model, [docs/HUGGING_FACE_ARTIFACTS.md](docs/HUGGING_FACE_ARTIFACTS.md)).

## Previous headline (2026-10-05, robosuite scene): B3, the last cube experiment

X-VLA trained 156,000 updates (5 epochs) on 560 scripted episodes collected in the robosuite scene:
four cube colours with two of the twelve instruction pairs never collected, 0–2 distractors, extra
picks at the region edges. Evaluated on reserved layouts, 160 trials per checkpoint:

| checkpoint | overall | trained pairs | held-out pairs | no distractor | distractors |
|---|---|---|---|---|---|
| 62,400 | 68.8% | 68.8% | 68.8% | 70.0% | 67.5% |
| 93,600 | 72.5% | 72.5% | 72.5% | 78.8% | 66.3% |
| **124,800** | **88.1%** | 88.8% | 87.5% | 95.0% | 81.3% |
| 156,000 (final) | 65.6% | 70.0% | 61.3% | 71.3% | 60.0% |

- **The policy follows colour instructions it never trained on**: held-out pairs within 10 points of
  trained ones at every checkpoint, and 3 wrong-cube picks in 640 trials.
- **Quote 124,800 as about 85% overall and about 75% with distractors.** The report both chose and
  measured it; the independent screen gives 13/20 on the distractor condition.
- **The final checkpoint is the worst**, almost entirely on one side of the workspace, while the
  training loss kept falling. The persistent failures sit where B2's did: picks close to the robot
  base on the +y side.

Report: [docs/B3_XVLA_EVALUATION_20261005.md](docs/B3_XVLA_EVALUATION_20261005.md).

## The results arc

| date | experiment | headline |
|---|---|---|
| 2026-09-24 | broad workspace (spatial), MuJoCo | X-VLA 86.1% at matched exposure |
| 2026-09-26 | B1 language grounding, MuJoCo | 94.4%, no positional shortcut |
| 2026-09-30 | B2 distractors, MuJoCo | 91.9% at 50,000 updates; no detectable distractor effect |
| 2026-10-02 | sim2sim: the B2 policy on the robosuite scene | 3/20 against 19/20 on its own scene |
| 2026-10-05 | B3, robosuite (four colours, held-out pairs, harder distractors) | ~85% overall at the best checkpoint |
| 2026-10-09 | Props P1, robosuite (instruction sorting, bins swap sides) | confirm 100% (20/20), report 75% (60/80), checkpoint 126,900 |
| 2026-10-16 | Props P2, robosuite (instruction sorting + 1–2 distractors) | report 75.0% (90/120), confirm 80% (16/20), 2/4 criteria met, 0 wrong-bin |
| 2026-10-19 | P2 failure diagnostics (replay, no new rollouts) | replay exact; taxonomy not produced (validation gate failed); never-lifted trials closed the gripper, milk fails at the hold |
| 2026-10-20 | P2 fresh-layout re-test, milk and bread paired | unseen-pair penalty 2.5 points [−4.2, +9.2]: small, existence not shown |
| 2026-10-27 | Props P3, robosuite (Food vs Drinks, fixed prompt, two objects never collected) | 85% on trained objects, 5.7% on held-out: failed, data deleted |
| 2026-10-31 | VLA inputs M0: P2's checkpoint on 573 fresh paired layouts (control A0) | 78.7% [75.4, 82.0], milk 53% |
| 2026-11-03 | VLA inputs M2: wrist force/torque + finger forces in the state | 91.3%, +12.6 points over A0, p = 1.1e-10 (one seed) |
| 2026-11-05 | VLA inputs M3: the target's box drawn on both camera images, on top of M2 | 99.65% (571/573), +8.4 points over A2 |
| 2026-11-06 | VLA inputs M3b: the box predicted from pixels instead | 98.1% (562/573) |
| 2026-11-10 | G0: A2 and A0 against five perturbation axes | no axis held, spatial 4/142 |
| 2026-11-15 | G1: trained on 3,000 randomized episodes, same recipe | held on lighting, background, spatial (136/142); not on distractors or disturbance; nominal unchanged |

Every number with its protocol and caveats: [docs/RESULTS.md](docs/RESULTS.md).

---

## Previous headline (2026-09-26, MuJoCo scene)

**B1 language grounding: 94.4% (151/160), and no positional shortcut.** Every prior result on
this repo (including the 86.1% below) measured spatial capability only — the training data made
cube colour perfectly predictable from position, so a policy that never read the instruction
could score 100% ([FAILURES #27](docs/FAILURES.md)). B1 collected a fresh 200-episode 2×2
factorial dataset (instruction × colour/region arrangement) to break that confound, trained
X-VLA to 33,400 updates, and evaluated on 40 held-out layouts never used for checkpoint
selection:

| contrast | rate | Fisher p |
|---|---|---|
| overall | 151/160 = 94.4% | — |
| arrangement: familiar vs. swapped | 93.8% vs. 95.0% | 1.000 |
| pick colour: red vs. green | 96.2% vs. 92.5% | 0.495 |

Swapped is not worse than familiar — the signature a positional shortcut would leave, since
swapping relocates the correct-coloured cube to the region a shortcut would ignore. See
[RESULTS.md](docs/RESULTS.md) for the full breakdown and checkpoint-selection numbers.

## Prior headline (2026-09-24)

On the widest protocol to date — 36 reserved envelope-F7 layouts × 2 policy seeds:

| trained on | SmolVLA | X-VLA |
|---|---|---|
| `local_varied` (60 eps, ±1 cm) | 2.8% (2/72) | 2.8% (2/72) |
| `broad_workspace` (200 eps, F7), 0.50 epochs | 31.9% (23/72) | 68.1% (49/72) |
| `broad_workspace`, **matched exposure** (1.67 epochs) | not run | **86.1%** (62/72) |

Two things are now established. The 200-episode collection is what creates wide-workspace
capability at all — narrowly-trained policies score 2.8%, and their only successes are on the single
holdout layout nearest their training distribution. And the earlier 68.1% was **undertraining, not a
ceiling**: the same data at 1.67 epochs instead of 0.50 reaches 86.1% (Fisher p = 0.0165).

It still fails the 65/72 gate, by three trials. All ten remaining failures are the same failure —
the cube is carried across the workspace correctly, then set down roughly one cube width
(**+3.9 cm tangentially**, a ~5° bearing error) beside the target instead of on top of it. The
expert demonstrations contain no such offset (max 1.98 cm, zero episodes above 2 cm), and the
failure is **layout-specific**: a 128-trial measurement found control layouts at 64/64 while three
layouts draw the wrong mode 7 times in 8. It is a policy-side sampling property, not a data defect.

Full numbers, protocols and confidence intervals: **[docs/RESULTS.md](docs/RESULTS.md)**.

---

## Where things are

| I want to… | go to |
|---|---|
| see every benchmark number | [docs/RESULTS.md](docs/RESULTS.md) |
| know what broke and why | [docs/FAILURES.md](docs/FAILURES.md) |
| run training / evaluation | [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| see the plan and what's next | [TODO.md](TODO.md) |
| read the chronological log | [docs/BENCHMARK_STATUS.md](docs/BENCHMARK_STATUS.md) |
| download datasets / model checkpoints | [docs/HUGGING_FACE_ARTIFACTS.md](docs/HUGGING_FACE_ARTIFACTS.md) |
| find a dated report | [docs/INDEX.md](docs/INDEX.md) |
| browse the code as an interactive graph | [.github/skills/using-the-code-graph/SKILL.md](.github/skills/using-the-code-graph/SKILL.md) |
| understand dataset design | [DATASET_DESIGN.md](DATASET_DESIGN.md) |
| work on this as an agent | [AGENTS.md](AGENTS.md) → [.github/copilot-instructions.md](.github/copilot-instructions.md) |

---

## Layout

```
experiments/          one self-contained package per experiment
  <dataset>_data/       collection: plan, expert, scenes, validation, seal
  {smolvla,xvla}_<ds>/  training: contract.py (what is bound) + runner.py (what runs)
  *_eval/               evaluation protocols
outputs/              datasets, training runs, evaluations   (gitignored)
datasets/             pilot source episode + manifest        (gitignored, never delete)
src/                  robot model, controllers, IK, planners
data_collection/      shared simulation and benchmark helpers
validation/           replay, gates, rollout diagnostics
docs/                 see docs/INDEX.md
```

Each experiment package pins what it consumes: dataset seal, source file hashes, model weight
hashes. A run that cannot reproduce its binding refuses to start — this is deliberate and has
caught real corruption.

---

## Quick start

```bash
# tests for one package
docker run --rm --runtime runc --network none --read-only \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=4g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache \
  -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/vla -v "$PWD:/vla:ro" -w /vla \
  --entrypoint python sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/<pkg>/tests -t experiments/<pkg>/tests
```

Full flags, mounts, gate sequence and monitoring: [docs/OPERATIONS.md](docs/OPERATIONS.md).

---

## Prerequisites

Ubuntu 22.04 · NVIDIA GPU ≥ 24 GB VRAM (tested with a 48 GB card) · Docker ≥ 24 ·
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

The superseded `docker-compose` pipeline and its setup instructions are archived at
[docs/archive/docker-compose-pipeline.md](docs/archive/docker-compose-pipeline.md).
