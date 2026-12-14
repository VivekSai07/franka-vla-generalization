# Results

All benchmark numbers. Protocols differ in difficulty and are **not** comparable across
rows unless stated. Chronological narrative lives in [BENCHMARK_STATUS.md](BENCHMARK_STATUS.md);
failures and lessons in [FAILURES.md](FAILURES.md).

Download corresponding datasets/checkpoints: [HF artifact index](HUGGING_FACE_ARTIFACTS.md).

## G2, A4 (G1 plus 1,200 recovery episodes) against A1 on G0's benchmark (2026-12-14) — measured, not sealed

A4 = A2's inputs, trained on G1's 2,700 + G2's 1,080 training episodes, 189,290 updates (8/9 epoch), forced-open and noise-burst targets masked; checkpoint 189,290 (selection 139/144). Same 142 layouts as G0, paired by layout, Holm over five.

| axis | A4 perturbed | A1 | A4 minus A1, points [95% CI] | Holm p | A4's own drop | A1's own drop | held A4 / A1 |
|---|---|---|---|---|---|---|---|
| lighting | 126/142 | 129 | -2.1 [-7.7, +3.5] | 1.0 | +1.4 | -0.7 | yes / yes |
| background | 128/142 | 126 | +1.4 [-4.2, +7.0] | 1.0 | 0.0 | +1.4 | yes / yes |
| distractors | 124/141 | 114 | +7.1 [+1.4, +12.8] (raw p 0.031) | 0.154 | +2.1 | +9.2 | yes / no (4.1 layouts from the line) |
| spatial | 129/142 | 136 | -4.9 [-10.6, +0.7] | 0.57 | -0.7 | -5.6 | yes / yes |
| **disturbance** | 105/140 | 104 | **+0.7 [-7.9, +8.6]** | 1.0 | **+15.0 [+8.6, +22.1]** | +15.7 | **no / no** |
| nominal | 128/142 | 128 | 0.0 [-4.9, +4.9] | - | - | - | no cost |

**Primary criterion not met.** Recovered of fired: A4 105/134 (`drop` 50/66, `move` 55/68), A1 103/133; toppled `drop` targets recovered 0/12 for both. Seed rule G2-h triggered (gain +0.7 < 10 points; distractors
flip margin 4.1 < 5 layouts): no positive claim without an extra A1 seed (U10); **the user decided on 2026-12-14 not to run it, so no positive claim is made for G2**. The prediction (disturbance drop 3-12, toppled recovered 3-9) missed. Report: [docs/GEN_G2_20261214.md](GEN_G2_20261214.md). One seed per arm.

## G1, A1 (X-VLA trained on 3,000 randomized episodes) against A2 on G0's benchmark (2026-11-15) — measured, not sealed

Same 144 benchmark layouts and trials as G0 (core `512806282b1f…`); A1 at 126,900 (selection winner, 131/144 on the selection tier) against A2 at 88,830. **A1 saw 0.89 epoch of
its data, A2 5.0 epochs of P2's; spatial and lighting levels lie inside G1's training ranges by design.** One seed per arm. Per-level table, failure classes, the R4
scorecard and the 101,520 reading: [GEN_G1_20261115.md](GEN_G1_20261115.md).

| axis | A1 perturbed | A2 | A1 minus A2 [95% CI] (Holm p) | A1's own paired drop [95% CI] | held | criterion |
|---|---|---|---|---|---|---|
| nominal | 128/142 = 90.1% | 130/142 | -1.4 [-7.0, +4.2] (p 0.82) | | | |
| lighting | 129/142 | 106 | +16.2 [+9.2, +23.2] (1e-4) | -0.7 [-5.6, 4.2] | yes | met |
| background | 126/142 | 120 | +4.2 [-2.8, +11.3] (0.33) | 1.4 [-2.8, 5.6] | yes | not met (met at 101,520) |
| distractors | 114/141 | 78 | +25.5 [+16.3, +34.8] (8e-6) | 9.2 [2.8, 15.6] | no | not met |
| spatial | 136/142 | 4 | +93.0 [+88.7, +96.5] (2e-39) | -5.6 [-10.6, -0.7] | yes | met |
| disturbance | 104/140 | 74 | +21.4 [+12.1, +31.4] (1.5e-4) | 15.7 [9.3, 22.9] | no | not met |

M0 comparison tier (nominal, 573 layouts): A1 511 (89.2%) against A2 523 (91.3%), -2.1 points [-5.2, +1.0], McNemar p 0.24.

**Diagnosis of these trials (2026-12-07, stored traces, [GEN_G2_DIAGNOSIS_20261207.md](GEN_G2_DIAGNOSIS_20261207.md)).** `drop`: A1 recovered 51/54 upright
drops and 0/12 toppled ones (A2 and A0 also 0/12 each); of A1's 15 failed `drop` recoveries 12 toppled (cereal 4 lying flat, which the expert cannot grasp, 0/12 in a probe).
Held-out pairs on M0's tier: A1 78/96, A2 84/96 (p 0.31); milk → blue 31/48 against 40/48 (exploratory).

## G0, the generalization benchmark: A2 and A0 against five perturbation axes (2026-11-10) — measured, not sealed

144 benchmark layouts, six trials each (nominal plus one level per axis, paired on the layout); 849 of 864 trials expert-feasible (15 dropped, all lemon).
One checkpoint and one training seed per arm; core `512806282b1f…` shared. **Held** = the paired drop's 95% bootstrap interval upper bound at most 10 points
(pre-registered). Per-level table, failure classes and the prediction scorecard: [GEN_G0_20261110.md](GEN_G0_20261110.md).

| paired drop in points [95% CI] | A2 (88,830), nominal 130/142 = 91.5% | A0 (101,520), nominal 113/142 = 79.6% |
|---|---|---|
| background | 7.0 [2.1, 12.7] (120/142) | 16.9 [7.7, 26.1] (89/142) |
| lighting | 16.9 [10.6, 23.2] (106/142) | 19.7 [11.3, 28.2] (85/142) |
| distractors (3-5) | 36.2 [28.4, 44.0] (78/141) | 31.9 [23.4, 40.4] (67/141) |
| disturbance (drop, move) | 38.6 [30.7, 46.4] (74/140) | 31.4 [22.1, 40.7] (68/140) |
| spatial (table ±5 cm, +10 cm, outer start) | **88.7 [83.1, 93.7] (4/142)** | **77.5 [70.4, 83.8] (3/142)** |

- **No axis is held by either arm.** Spatial is a total collapse at every level (A2 0, 0, 2, 2 successes of about 35 each).
- Per level, A2 `tinted` (-2.9) and A0 `dark` (-5.6) pass the rule at about 35 layouts each; read as noise (the sign flips between arms on `dark`).
- Largest A2 levels: `five` distractors 50.0, `move` 49.3, `low_angle` 37.1; A0: `low_angle` 62.9, `four` distractors 51.1.
- `never_lifted` dominates every failure table; on `drop` trials it means the target was released by the harness and not re-lifted (grasp-and-lift 66/66).
- **Prediction (2026-11-06):** nominal held; 2 of 9 numeric ranges hit (spatial `table_up10`, `move`); appearance axes over-predicted, geometry under-predicted (FAILURES #72).
- Caveats: levels of an axis use different layouts (35-48 each); A2 and A0 are not matched-phase checkpoints; distractors 3-5 exceed P2's 1-2; the spatial
  mechanism (hand reaches the same absolute height at every table height) is exploratory.

## VLA inputs M3b, the box from pixels instead of the oracle, on A3's frozen policy (2026-11-06) — measured, not sealed

Arms A5-A9 on M0's frozen comparison tier (core `c4f6c303f2ae`), all A3's policy at 101,520 with M2's force state; **no policy trained**; only the drawn box differs. 573 feasible layouts, paired, one trial each.
Recovery **R = (S - 523) / 48** on the scale A2 (no box, 523) to A3 (oracle box, 571).

| arm | box drawn | successes | against A3's 571 (A3-only / arm-only, exact McNemar p) |
|---|---|---|---|
| **A5** | **predicted from pixels** (detector gate met) | **562 (98.1%)** | 11 / 2, p = 0.022 (descriptive) |
| A6 | oracle + 6 px noise | 542 (94.6%) | 31 / 2, p = 1.3e-7 |
| A7 | oracle + 18 px noise | 345 (60.2%) | 226 / 0, p = 1.9e-68 |
| A8 | oracle, gripper box missing half the time | 545 (95.1%) | 28 / 2, p = 8.7e-7 |
| A9 | a distractor's box instead of the target's | 0 (0.0%) | 571 / 0, p = 2.6e-172 |

- **R = 0.8125 [0.647, 0.952]** (matched-phase floor 517: 0.833 [0.694, 0.957]); the D10 rule (R >= 0.75) closes M3b by the point estimate, the interval straddles 0.75. **A5 against A2 (pre-registered): +6.8 points [4.4, 9.3], 46 / 7, p = 4.0e-8.**
  A5's 11 failures: never lifted 7, dropped outside 2, timeout carrying 2, wrong object 0; they are front-camera detector misses (front box absent for 77% of ticks in the failures against 0.3% in the successes), not imprecise boxes.
- Holm (A6-A9 against A3, exploratory) 2.6e-7, 5.6e-68, 8.7e-7, 1.0e-171. Almost all the loss in A6-A8 is "never lifted". A9's 0 is 446 never lifted and 126 wrong object, so the box wins over the language but the policy mostly stalls (mechanism untested).
- **Prediction (2026-11-05):** A5 R 0.6-0.95 and the A5 class ranges held; A6 (560-571) and A7 (500-565) were too optimistic; A8 inside; A9's direction right, its mechanism wrong.
- Caveats: the forces stay privileged (A5 needs a force sensor and a camera), closed-set detector in one scene, A3 never saw noise (A5's shortfall mixes poor information with an unseen input distribution), one training seed, the detector gate shares the 60 validation episodes with the checkpoint choice.
  Report: [VLA_INPUTS_M3B_20261109.md](VLA_INPUTS_M3B_20261109.md).

## VLA inputs M3, the target's box drawn on both cameras over force (2026-11-05) — measured, not sealed

Arm A3 on M0's frozen comparison tier (core `c4f6c303f2ae`, arm `150d3970b3b4`): A2's recipe, data and 17-value force state unchanged,
plus the target's box drawn as a 4 px magenta band on both camera images, training and rollout. Same 573 layouts as A0 and A2, paired.
**One training seed**; the interval and test treat layouts as the units. **The box is an oracle** (simulator state, perfect, amodal):
an upper bound for a perfect detector, not a deployable result. Selection tier (79 trials each): 57 / 78 / 77 / 78 / 74 / 70 at
50,760 / 76,140 / 88,830 / 101,520 / 114,210 / 126,900; 76,140 and 101,520 tied and the tie rule (later checkpoint) chose 101,520,
which is also the matched-phase checkpoint, so the comparison tier ran there only.

| | A2 at 88,830 (primary) | A2 at 101,520 (matched phase) | A0 |
|---|---|---|---|
| control successes | 523/573 = 91.3% | 517/573 = 90.2% | 451/573 = 78.7% |
| **A3 at 101,520** | **571/573 = 99.65%** (99.1 – 100.0) | same | same |
| paired difference, 95% interval | **+8.4 points (6.1 – 10.6)** | +9.4 (7.0 – 11.9) | +20.9 (17.8 – 24.3) |
| discordant (A3 only / control only) | 50 / 2 | 56 / 2 | 121 / 1 |
| exact McNemar p | 6.1 × 10⁻¹³ | 1.2 × 10⁻¹⁴ | 4.6 × 10⁻³⁵ |
| Holm-adjusted p | **2.4 × 10⁻¹² (amended family, decides)** | secondary | 1.9 × 10⁻³⁴ (M0's family, secondary) |

Pre-registered criterion (positive paired effect against A2 and amended-Holm p < 0.05): **met**. Failures A2 (88,830) → A3: never
lifted 33 → 0, timeout while carrying 8 → 1, dropped outside 3 → 0, wrong object 4 → 0, unstable in target 2 → 1. Milk 77/96 →
95/96, held-out pairs 84/96 → 95/96, trained pairs 439/477 → 476/477; every one of A2's 50 failures is a pass for A3 and A3's 2
failures were passes for A2 (exploratory, unadjusted). **Prediction (2026-11-03): "0 to +4 points, probably not significant;
wrong-object at most 0.7"** — wrong in magnitude (+8.4, nearly all of the 8.7 points of headroom); the mechanism half held (the
gain is approach and alignment, not target choice). Not shown: box without force, a detector's or a policy's predicted box,
another encoding, a second seed. Near the ceiling (2 failures) this layout set cannot rank a later arm above A3. Report:
[VLA_INPUTS_M3_20261105.md](VLA_INPUTS_M3_20261105.md).

## VLA inputs M2, force and torque in the robot state (2026-11-03) — measured, not sealed

Arm A2 on M0's frozen comparison tier (core `c4f6c303f2ae`, arm `c04a8145c120`): P2's X-VLA recipe unchanged (126,900
updates, same data, images, instructions, sampler), robot state widened from 9 to 17 values by the 6 wrist wrench and 2 finger
forces (clipped to S0's 0.1/99.9 percentiles, standardised). Same 573 layouts as A0, paired. **One training seed**; the
interval and test treat layouts as the units, so they do not include seed-to-seed variation of training. Checkpoint 88,830 is
the selection winner (the primary test); 101,520 is the matched-phase secondary (A0's checkpoint). Selection tier (79 trials
each): 56 / 61 / 70 / 69 / 69 / 65 at 50,760 / 76,140 / 88,830 / 101,520 / 114,210 / 126,900.

| | A0 (101,520) | A2 at 88,830 (primary) | A2 at 101,520 (matched phase) |
|---|---|---|---|
| overall | 451/573 = 78.7% | **523/573 = 91.3%** (88.8 – 93.5) | **517/573 = 90.2%** (87.8 – 92.5) |
| paired difference, 95% interval | – | +12.6 points (8.9 – 16.4) | +11.5 points (7.9 – 15.4) |
| discordant layouts (A2 only / A0 only) | – | 100 / 28 | 100 / 34 |
| exact McNemar p | – | 1.1 × 10⁻¹⁰ (Holm over A1–A4: at most 4.4 × 10⁻¹⁰) | 9.9 × 10⁻⁹ |
| trained pairs | 384/477 = 80.5% | 439/477 = 92.0% | 435/477 = 91.2% |
| held-out pairs (milk→blue, bread→orange) | 67/96 = 69.8% | 84/96 = 87.5% | 82/96 = 85.4% |
| milk | 51/96 = 53.1% | 77/96 = 80.2% | 74/96 = 77.1% |
| bottle / cereal / lemon / can / bread | 83% / 81% / 78% / 89% / 88% | 96% / 98% / 89% / 93% / 92% | 99% / 99% / 85% / 93% / 88% |

Failures: never lifted 59 → 33 (88,830) / 41 (101,520); timeout while carrying 36 → 8 / 6; wrong bin 7 → 0 / 0; dropped
outside 11 → 3 / 3; wrong object 4 → 4 / 5; unstable in target 5 → 2 / 1. Paired never-lifted layouts, A0 only / A2 only /
both: 50 / 24 / 9 at 88,830 and 47 / 29 / 12 at 101,520 (exploratory, untested), so A2 also fails layouts A0 lifted. Milk
never-lifted 22 → 12 / 14. The Holm figure is a bound: only A2 has been evaluated, and the smallest p-value is multiplied by
the family size 4. **Prediction (2026-10-30): "small or no effect is plausible".** It was wrong by a wide margin. The pilot
(a 10,000-update continuation of checkpoint 101,520 with force, the same 8 values) measured +3.2 points and was dropped by its
rule; the full run is +11.5 to +12.6, so that pilot under-called a real effect (see [BENCHMARK_STATUS.md](BENCHMARK_STATUS.md)).
Not shown: which of the 8 values matters, whether history or another normalisation does better, and anything about a real
sensor (these are exact simulator forces). Replanning is 3 Hz, so this is force at chunk boundaries, not reactive control.

## VLA inputs M0, control arm A0 on the comparison tier (2026-10-31) — measured, not sealed

Report: [VLA_INPUTS_M0_20261031.md](VLA_INPUTS_M0_20261031.md). The P2 X-VLA checkpoint 101,520 (language and two cameras
only) on 573 feasible layouts of a fixed 48-cell plan (576 planned, 3 expert-infeasible dropped), one trial per layout,
robosuite 1.5.2 / MuJoCo 3.4.0, OSMesa. **Same scene as P2 but new layouts and trial counts: context, not a comparison with
P2's 120-trial report tier.** One training seed, one selected checkpoint; intervals resample layouts.

| set | success | 95% interval |
|---|---|---|
| **overall** | **451/573 = 78.7%** | 75.4 – 82.0 |
| trained pairs / held-out pairs (milk→blue, bread→orange) | 384/477 = 80.5% / 67/96 = 69.8% | 76.9 – 84.1 / 60.4 – 79.2 |
| can / bread / bottle / cereal / lemon / **milk** | 88.5% / 88.4% / 83.3% / 81.3% / 77.7% / **53.1%** | milk 42.7 – 63.5 |
| milk→orange (trained) / milk→blue (held out) | 25/48 = 52.1% / 26/48 = 54.2% | – |
| bread→blue (trained) / bread→orange (held out) | 43/47 = 91.5% / 41/48 = 85.4% | – |
| 1 / 2 distractors | 234/287 = 81.5% / 217/286 = 75.9% | 77.0 – 85.7 / 70.6 – 80.8 |

Failures (122): never lifted 59, timeout while carrying 36, dropped outside 11, wrong bin 7, unstable in target 5, wrong
object 4 (all with two distractors); 0 non-finite outputs. Gripper-camera target box left the frame in 26 of 122 failures and
0 of 451 successes. Core `c4f6c303f2ae`, arm `75104fca7bf7`, S0 seal `7e2e06db…f58e6c`.

## Props P3 X-VLA, Food vs Drinks with a fixed prompt (2026-10-27) — measured, not sealed

Dataset: [P3 collection](PROPS_P3_COLLECTION_20261020.md) (544 episodes, seal `6430d34e…d151acf`); report: [PROPS_P3_EVALUATION_20261027.md](PROPS_P3_EVALUATION_20261027.md). One seed per reserved layout,
robosuite 1.5.2 / MuJoCo 3.4.0, OSMesa; 287 of 288 layouts used (`report_062`, a bottle layout, is expert-infeasible and dropped). Trained on can,
milk (drinks) and bread, lemon (food); bottle (drink) and cereal (food) never collected. Report tier, 239 layouts per checkpoint:

| checkpoint | trained objects (80) | held-out objects (159) | all | milk (20) | cereal (80) | bottle (79) |
|---|---|---|---|---|---|---|
| 88,830 | 68 | 10 | 78 | 12 | 10 | 0 |
| **101,520 (winner by the trained-only rule)** | **68 (85.0%)** | **9 (5.7%)** | **77 (32.2%)** | 10 | 9 | 0 |
| 114,210 | 66 | 8 | 74 | 8 | 8 | 0 |
| 126,900 | 66 | 17 | 83 | 8 | 16 | 1 |

Screen (24 layouts): 50,760: 17, 76,140: 16, 88,830: 20, 101,520: 22, 114,210: 22, 126,900: 22. Confirm (24 fresh layouts, 101,520, selected
on nothing): 22/24 = 91.7% (Wilson 74.2-97.7%). Per trained object at 101,520: can 19/20, bread 20/20, lemon 19/20, **milk 10/20**.
Bin choice on stable placements, trained objects: **68/68 correct, 0 wrong** at 101,520 (88,830 also 68/68; 114,210 and 126,900 66/66), criterion
"wrong at most 5%" met (Wilson upper bound of the wrong rate 5.3%). Held-out: bottle 0 stable placements at 101,520, cereal 31 stable with
**22 wrong-bin** (accuracy 29%, Wilson 16-47%); the held-out criterion is `not_interpretable` (bottle below the floor of 30).
Failure causes at 101,520 (162 non-successes): never lifted 120 (bottle 77, cereal 36, milk 6, lemon 1), wrong bin 22 (all cereal),
timeout while carrying 12, dropped outside 9. The winner is chosen on trained layouts only (a rule fixed in the plan, not in the spec); the same
data ranked by all layouts would pick 126,900 (83), so the checkpoint ranking among 88,830-126,900 is not resolved (trained-object counts 68, 68,
66, 66 of 80 are a tie in substance). Caveats: one seed per layout; all four checkpoints are evaluated on the same layouts so their counts are not
independent; failures of milk and of the held-out objects are described from traces (contact, lift, displacement), not yet explained.
**The dataset, checkpoints and every evaluation output behind these figures were deleted on 2026-10-27 (never copied to Windows or published); they cannot be re-checked.**

## Props P2 X-VLA, instruction sorting with 1–2 distractors (2026-10-16) — measured, not sealed

Dataset: [P2 collection](PROPS_P2_COLLECTION_20261013.md) (540 episodes, seal `b1d642b3…f4d898`, not yet published).
Reserved layouts the policy never trained on, robosuite 1.5.2 / MuJoCo 3.4.0, **same scene as P1 below but with
distractors; not comparable with any non-props row**. Intervals resample layouts. Report tier: 60 layouts × 2 seeds =
120 trials; screen/confirm/control 20 trials each.

| checkpoint (tier) | success | notes |
|---|---|---|
| screen 50,760 / 76,140 / 88,830 / **101,520** / 114,210 / 126,900 (/20) | 11 / 10 / 16 / **19** / 16 / **18** | survivors: 101,520, 126,900 |
| **101,520 report (winner)** | **90/120 = 75.0%** [65.0, 84.2] | trained 68/80 = 85.0%, held-out 22/40 = 55.0%; 1 distractor 80%, 2 distractors 70%; wrong-object 7; **wrong-bin 0** |
| 126,900 report | 83/120 = 69.2% | trained 76.3%, held-out 55.0%; wrong-object 2 |
| P1 126,900 on the same 120 trials | **0/120** | 110 never lifted anything |
| 101,520 confirm (touched once) | 16/20 = 80% [60, 95] | wrong-object 0 |
| control, no distractor: 101,520 / P1 126,900 | 17/20 / 14/20 | no cost on the old task visible at n = 20 |

Failure causes by run (verified against the result files; `wrong_bin` occurs once in all P2 runs, in the control) and successes by
condition (successes / trials):

| set | checkpoint | n | success | never lifted | wrong object | wrong bin | unstable | timed out carrying | dropped outside | 1 dist. | 2 dist. | trained | held-out |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| screen | 50,760 | 20 | 11 | 6 | 0 | 0 | 0 | 2 | 1 | 6/10 | 5/10 | 11/20 | – |
| screen | 76,140 | 20 | 10 | 3 | 1 | 0 | 1 | 4 | 1 | 4/10 | 6/10 | 10/20 | – |
| screen | 88,830 | 20 | 16 | 2 | 0 | 0 | 0 | 2 | 0 | 9/10 | 7/10 | 16/20 | – |
| screen | 101,520 | 20 | 19 | 1 | 0 | 0 | 0 | 0 | 0 | 10/10 | 9/10 | 19/20 | – |
| screen | 114,210 | 20 | 16 | 2 | 0 | 0 | 0 | 2 | 0 | 8/10 | 8/10 | 16/20 | – |
| screen | 126,900 | 20 | 18 | 2 | 0 | 0 | 0 | 0 | 0 | 10/10 | 8/10 | 18/20 | – |
| report | 101,520 | 120 | 90 | 12 | 7 | 0 | 1 | 7 | 3 | 48/60 | 42/60 | 68/80 | 22/40 |
| report | 126,900 | 120 | 83 | 24 | 2 | 0 | 0 | 10 | 1 | 46/60 | 37/60 | 61/80 | 22/40 |
| report | P1 126,900 | 120 | 0 | 110 | 5 | 0 | 0 | 3 | 2 | 0/60 | 0/60 | 0/80 | 0/40 |
| confirm | 101,520 | 20 | 16 | 3 | 0 | 0 | 0 | 1 | 0 | 8/10 | 8/10 | 16/20 | – |
| control (0 dist.) | 101,520 | 20 | 17 | 0 | 0 | 1 | 0 | 2 | 0 | – | – | 17/20 | – |
| control (0 dist.) | P1 126,900 | 20 | 14 | 2 | 0 | 0 | 0 | 4 | 0 | – | – | 14/20 | – |

Only the screen survivors (101,520 and 126,900) advanced; the other four checkpoints are screen-only, and confirm ran once, on 101,520.
By target object, 101,520 over all four tiers: can 28/28, bottle 26/28, cereal 24/28, lemon 23/28, bread 27/34, milk 14/34.

Pre-registered criteria for 101,520: overall ≥70% **pass** (75.0%); wrong-object ≤5% **fail** (7/120 = 5.8%, [1.7, 11.7]);
trained-vs-held-out gap ≤10 points **fail** (30 points); beats P1 with non-overlapping intervals **pass** (McNemar
p = 1.6e-27). 101,520 vs 126,900: 15 vs 8 discordant trials, p = 0.21. Held-out cells: `bread→orange` 15/20,
`milk→blue` 7/20 (milk is also weak when trained, so object difficulty and unseen pair are confounded).
Full analysis: [PROPS_P2_EVALUATION_20261016.md](PROPS_P2_EVALUATION_20261016.md).

**Fresh-layout re-test (2026-10-20, [PROPS_P2_RETEST_20261020.md](PROPS_P2_RETEST_20261020.md)), 101,520, same objects and layouts under both bin instructions.** 238 fresh paired layouts of milk and bread (2 of 120 milk layouts dropped as expert-infeasible): pooled unseen-pair penalty **2.5 points, 95% interval [−4.2, +9.2]** (layout-clustered bootstrap), i.e. *small, existence not shown* under the pre-registered reading. Milk 57.6% trained / 56.8% held-out, bread 80.8% / 76.7%. The P2 30-point gap compared different objects; on the same objects it is not reproduced. The P2 criterion 3 result (failed) is unchanged. The cell rates above (`milk→blue` 7/20 etc.) were small-sample noise: milk is 0.57 in both bins on 118 fresh layouts.

**Diagnostics of those failures (2026-10-19, replay only,
[PROPS_P2_DIAGNOSTICS_20261019.md](PROPS_P2_DIAGNOSTICS_20261019.md)).** The pre-registered failure taxonomy was **not
produced**: replay is exact (440/440 trials), but its validation gate failed twice (0.225 with the expert envelope;
0.486 / 0.634 against 0.80 with a cross-checkpoint success envelope, where identical policies would score only 0.605 /
0.696 — the 0.80 was unattainable), and the spec's stop rule forbids a third definition. Envelope-free, descriptive,
not pre-registered: of 101,520's 12 report never-lifted trials, all 12 closed the gripper and 9 held the target
without lifting it (9 of 12 hands rose >2 cm after closing; 126,900: 7 of 24); never-lifted trials are not
concentrated in layouts for 101,520 (p = 0.45) but are for 126,900 (p = 0.0001); wrong-object vs nearest-distractor
distance is not supported at layout level (p = 0.17, 5 layouts); milk is 7 of the 12 never-lifted trials and fails at
the hold, not the approach (closest approach and grasp position match its successes).

## Props P1 X-VLA, instruction sorting with bins that swap sides (2026-10-09) — measured, not sealed

HF: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p1-540); [X-VLA checkpoint 126,900](https://huggingface.co/VivekSai07/xvla-franka-props-p1-126900); [archive details](HUGGING_FACE_ARTIFACTS.md#props-p1-instruction-sorting).

One object, two bins named by colour (`put the <object> in the <colour> bin`); 10 trained
object/bin pairs, 2 held out entirely from training (`milk→blue`, `bread→orange`). X-VLA trained
126,900 updates (5.0 epochs) on the sealed 540-episode dataset. Robosuite 1.5.2 / MuJoCo 3.4.0,
**not physics-comparable with the B3 row below.**

| tier | checkpoint | result |
|---|---|---|
| screen (20 layouts, 1 seed, all 6 checkpoints) | 50,760 / 76,140 / **88,830** / 101,520 / 114,210 / 126,900 | 35% / 15% / **90%** / 70% / 75% / 70% |
| report (40 layouts × 2 seeds = 80 trials, all 6 — see caveat) | 88,830 vs **126,900** | 75.0% [63.8, 85.0] vs **75.0% [62.5, 86.3]** — exact tie |
| confirm (20 untouched layouts, once, winner only) | **126,900** | **20/20 = 100%** [1.0, 1.0] |

- **Headline: 100% (20/20) on the confirm tier, checkpoint 126,900.** The report tier's 75% (60/80)
  on the same checkpoint is the more statistically informative trained-cell estimate going forward
  (confirm's interval is degenerate at this sample size).
- **Zero `wrong_bin` outcomes across all 480 report trials on every checkpoint.** Every failure is a
  motor/timing problem (never lifted, timed out carrying, dropped outside, correct-bin-but-unstable),
  never a colour confusion. Held-out pairs perform at or above trained pairs at every checkpoint
  (report: held-out 77.5% vs trained 72.5% on 126,900) — no held-out collapse anywhere.
- **Protocol deviation (documented, user-directed):** the plan's tie rule (within 2 successes of the
  best screen count) selected only 88,830 for report. Report was run on all 6 checkpoints anyway, a
  deviation from the plan reported here plainly (it reproduces the shape of B3's "report both
  selected and measured" trap below). The confirm-selection rule — highest report success rate,
  ties to the later checkpoint — was fixed and written down *before* the 5 extra report runs
  produced a single trial, so confirm itself still ran exactly once on a pre-committed rule.
  88,830 and 126,900 came out exactly tied (60/80 each); the tie-break chose 126,900.
- **Caveat on the confirm winner:** 126,900's arrangement split (blue-left 85% vs blue-right 65%, a
  20-point gap) is wider than 88,830's (70% vs 80%, a 10-point gap). The spec's interpretation guide
  reads "within a few points" as the colour-reading signature; 20 points is on the edge of clean.
- **A classifier bug** (found by watching screen videos, fixed before any report/confirm number was
  computed): a trial resting correctly in the target bin was mislabelled `dropped_outside` because
  `classify()` checked gripper state before bin placement. Fixed, regression-tested (confirmed to
  fail pre-fix), and all 120 screen trials rescanned — exactly the one case found was affected;
  `task_success` itself was never wrong, only the descriptive cause label.
- **The 900-tick rollout cap was evidence-checked, not changed**, despite some videos showing the
  object carried above the bin before timing out: failed trials' final positions are a mixed bag
  (some near-miss, several genuinely far off-target), not clean evidence that more ticks would
  convert several failures to successes. Recorded as a limitation and a candidate (separately
  labelled) follow-up, not a retroactive change to a fixed global constraint.
Full analysis: [PROPS_P1_EVALUATION_20261009.md](PROPS_P1_EVALUATION_20261009.md). Training:
[PROPS_P1_TRAINING_20261009.md](PROPS_P1_TRAINING_20261009.md).

## B3 X-VLA in the robosuite scene (2026-10-05) — measured, not sealed

HF: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b3-robosuite-560); [X-VLA checkpoint 124,800](https://huggingface.co/VivekSai07/xvla-franka-b3-robosuite-124800); [archive details](HUGGING_FACE_ARTIFACTS.md#b3-robosuite-cubes).

Reserved layouts the policy never trained on, 160 trials per checkpoint (40 layouts × {control,
distractor} × 2 seeds), robosuite 1.5.2 / MuJoCo 3.4.0, **not physics-comparable with any row below**.
Intervals resample layouts.

| checkpoint | overall | trained pairs | held-out pairs | control | distractor | edge / interior |
|---|---|---|---|---|---|---|
| 62,400 (epoch 2) | 110/160 = 68.8% [56.9, 80.0] | 68.8% | 68.8% | 70.0% | 67.5% | 42.5% / 77.5% |
| 93,600 (epoch 3) | 116/160 = 72.5% [61.3, 83.1] | 72.5% | 72.5% | 78.8% | 66.3% | 62.5% / 75.8% |
| **124,800 (epoch 4)** | **141/160 = 88.1% [80.0, 95.0]** | 88.8% | 87.5% | 95.0% | 81.3% | 82.5% / 90.0% |
| 156,000 (epoch 5, final) | 105/160 = 65.6% [53.7, 76.9] | 70.0% | 61.3% | 71.3% | 60.0% | 52.5% / 70.0% |

- Spec reading (fixed in advance): held-out within 10 points of trained and wrong-cube rate under 5%
  for all four, i.e. the policy follows colour words it has not seen combined; the gap intervals are wide
  (about ±20 points) and 156,000 is 8.7 points down.
- The final checkpoint is the worst; 124,800 beats each of the others by 16–23 points (paired, intervals
  exclude 0); the other three are indistinguishable. Training loss fell monotonically throughout. 124,800
  is the maximum of four on the same trials: its 88.1% is optimistic. Cross-check (report addendum): the
  screen, never used for selection, gives 13/20 on its one condition (trained pairs, distractors) against
  31/40 for the same condition in the report; pooled 44/60 = 73%. **Quote 124,800 as about 85% overall and
  about 75% with distractors.**
- Distractors lower success for all four (−2.5 to −13.8 points; zero excluded only at 124,800); edge
  layouts are lower for all four (10 layouts; zero excluded only at 62,400).
- Failures (168): near-miss placements that topple (69) and stalls 12–14 cm above the target (65) dominate.
  Stalls are a side effect (all at 156,000 on side B, also with no distractor); a distractor 8–12 cm from
  the pick raises pick-phase failures (2/160 without, 20/160 with, on the same layouts). Two of three
  pre-registered exploratory predictions were not fully supported; see the report.
- Caveats: about 80 independent layout × condition cells per checkpoint (seed agreement 90–96%); no
  per-layout claims; side and crowding are confounded between layouts; the finer failure modes were fitted
  to the screen and are descriptive. Screen (20 trials) was 13 / 12 / 13 / 13 and did not see the spread.
- The three layouts that fail at least half their trials at every checkpoint (`evaluation_033`, `046`,
  `057`) all put the pick on the +y side near the robot base — the corner where B2's `evaluation_054`
  failed. B3's extra inner-corner demonstrations did not remove it.
Full analysis: [B3_XVLA_EVALUATION_20261005.md](B3_XVLA_EVALUATION_20261005.md).

## Sim2sim check (2026-10-02) — not a sealed result

Uses the [B2 step-50,000 model](https://huggingface.co/VivekSai07/xvla-franka-b2-distractors-50000); no separate sim2sim-trained checkpoint.

| scene (same policy, starts, seeds, loop; MuJoCo 3.4.0) | B2 step 50,000, 20 control trials |
|---|---|
| MuJoCo scene (trained on) | 19/20 |
| robosuite bring-up scene | 3/20 |

Ten report layouts × two seeds; paired 16 MuJoCo-only, 0 robosuite-only, p = 3 × 10⁻⁵. Failures on
robosuite: 11 lifted but never carried or released, 6 never lifted. No contract; counts, not rates;
the cause among the scene differences is not isolated. Protocol and analysis:
[ROBOSUITE_SIM2SIM_20261002.md](ROBOSUITE_SIM2SIM_20261002.md).

## B2 distractors, MuJoCo scene (2026-09-30)

HF: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b2-distractors-200); [X-VLA checkpoint 50,000](https://huggingface.co/VivekSai07/xvla-franka-b2-distractors-50000); [archive details](HUGGING_FACE_ARTIFACTS.md#b2-distractors).

**Headline — B2: distractor cubes had no detectable effect on success; more training helped a lot;
most failures are release precision, not perception.** X-VLA trained 50,000 updates on
`b2_distractor_20260928` (200 episodes: 40 control, 160 with 1–2 distractor cubes). Report
protocol: 160 trials on 40 held-out layouts, each run in both conditions, 2 seeds. Full analysis:
[B2_DISTRACTOR_EVALUATION_20260930.md](B2_DISTRACTOR_EVALUATION_20260930.md).

| checkpoint | overall | layout-cluster 95% CI | control | distractor-present |
|---|---|---|---|---|
| 33,400 | 132/160 = 82.5% | [73.1, 90.6] | 67/80 = 83.8% | 65/80 = 81.2% |
| **50,000** | **147/160 = 91.9%** | [83.8, 98.1] | 74/80 = 92.5% | 73/80 = 91.2% |

- **Distractor contrast (within-layout, control − distractor):** +2.5 pts at 33,400 (CI [−7.5,
  +12.5], p = 0.82) and +1.25 pts at 50,000 (CI [−5.0, +8.8], p = 1.0). Not detectable; the
  interval excludes a drop larger than about 9–12 points. **No distractor was ever touched**
  (max displacement 0.064 mm over 160 trials), so B2 tested *visual* distraction only.
- **50,000 vs 33,400, paired on identical layout/condition/seed:** 20 trials only 50,000 solved,
  5 only 33,400 (McNemar p = 0.004). Screening tied them at 17/20; the chain's first-maximum
  tie-break picked 33,400, the worse one (FAILURES #37). The 91.9% is the larger of two reported
  results, so a fresh holdout is the clean confirmation.
- **Control arm vs B1's 94.4%:** same range (92.5% at 50,000), but different layouts, selection and
  LR phase. A sanity check, not a delta.

**The 41 failures (of 320 trials) are layout-specific and have identifiable causes.** Five layouts
hold all 13 failures at 50,000 (permutation p = 0.0002). The scripted expert solved 23/23 attempts,
including every failing layout, so none is infeasible. First-cause mechanisms: **release precision
21 (51%)** — success falls from 98% to 22% to 0% as the cube is released 1.5 → 2.0–2.5 → > 2.5 cm
off-centre, matching the 2.1 cm tipping limit of a 4.2 cm cube; **acquisition failures 11 (27%)**,
mostly two layouts with a mis-positioned grasp; **hesitation/slowness 7 (17%)**; **wrong cube 2**.
The policy's release offset has a fatter tail than the expert's (8.7% / 2.6% of releases > 2 cm at
33,400 / 50,000 vs 0.5% for the expert).

Open and **unexplained**: failures concentrate in the *familiar* arrangement (11/22 layouts vs
1/18 swapped at 33,400). Exploratory, from roughly thirty uncorrected tests; replicate before
relying on it.

## Prior status (2026-09-26)

HF: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b1-language-200); [X-VLA checkpoint 33,400](https://huggingface.co/VivekSai07/xvla-franka-b1-language); [archive details](HUGGING_FACE_ARTIFACTS.md#b1-language-grounding).

**Headline — B1 shows the trained policy reads the instruction, not the cube's position.** The
2×2 factorial dataset (instruction × colour/region arrangement) was designed to break the exact
shortcut discovered in #27, where colour was perfectly predictable from `sign(y)`. On the report
protocol — 160 trials on 40 **held-out** layouts never used for checkpoint selection, all four
cells (pick colour × arrangement) — the trained policy scored **151/160 = 94.4%**, 95% CI
[89.7, 97.0].

| contrast | rate | 95% CI | Fisher p vs. other level |
|---|---|---|---|
| pick = red (C1+C2) | 77/80 = 96.2% | [89.5, 98.7] | 0.495 |
| pick = green (C3+C4) | 74/80 = 92.5% | [84.6, 96.5] | (ref) |
| arrangement = familiar (C1+C3) | 75/80 = 93.8% | [86.2, 97.3] | 1.000 |
| arrangement = swapped (C2+C4) | 76/80 = 95.0% | [87.8, 98.0] | (ref) |

**Neither contrast is significant, and swapped is not worse than familiar.** That second point is
the load-bearing one: a policy using the old positional shortcut (ignore colour, always reach for
the cube in a fixed region) would succeed on *familiar* layouts by coincidence and fail on
*swapped* ones, since swapping relocates the correct-coloured cube to the region the shortcut
would ignore. Familiar and swapped scored within one trial of each other (p = 1.0). This is the
first B1 evidence that the policy is actually conditioning on the instruction/colour rather than
on a positional prior.

| cell | pick → place | arrangement | success |
|---|---|---|---|
| C1 | red → green | familiar | 38/40 = 95.0% |
| C2 | red → green | swapped | 39/40 = 97.5% |
| C3 | green → red | familiar | 37/40 = 92.5% |
| C4 | green → red | swapped | 37/40 = 92.5% |

Per-layout clustering is mild: of the 40 report layouts, 34 scored 4/4, 3 scored 3/4, 3 scored
2/4; none scored 0/4 or 1/4. No held-out layout is categorically unsolvable, unlike the T2a
placement-mode result where per-layout rates ranged 12.5%–87.5%.

**Checkpoint selection (screening, cell C1 only, 40 trials each, on a *disjoint* 40 layouts):**

| checkpoint | epochs | screen success | vs. winner (Fisher p) |
|---|---|---|---|
| 16,700 (matched exposure) | 1.67 | 22/40 = 55.0% | 1e-6 |
| 25,000 | 2.50 | 34/40 = 85.0% | 0.026 |
| **33,400 (winner)** | **3.35** | **40/40 = 100%** | — |

Monotonic and significant at every step — B1 needed the doubled horizon. Matched exposure
(16,700, the same budget as the 86.1% broad-workspace run) would have been badly undertrained
here: B1 splits the same 160 training episodes across two instructions and four cells, so each
task saw half the exposure that run gave its single task.

`unassisted_success` (zero joint/gripper-limit interventions) is 0/160, matching 0/72 on the
86.1% broad-workspace run — expected, not a regression; every rollout across this repo clips at
the actuator limits at some point during the grasp.

`b1_language_20260925` is **collected and sealed**: 200 episodes, cells C1–C4 balanced 50/50/50/50,
100 red-pick/100 green-pick, seal `b152cba2e035653d7a800d3a5e5112005e85080300e0616483d9fe74837fdf22`.
Trained to 33,400 updates (3.35 epochs); see [FAILURES.md](FAILURES.md) #28–#31 for the fork
issues resolved along the way (five single-task assumptions, the red-on-green cube binding, an
infeasible layout, and two inherited resource guards).

## Prior status (2026-09-24)

HF: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-broad-workspace-200); [X-VLA checkpoint 16,700](https://huggingface.co/VivekSai07/xvla-franka-broad-workspace); [archive details](HUGGING_FACE_ARTIFACTS.md#broad-workspace-matched-exposure).

**Headline — matched exposure took X-VLA from 68.1% to 86.1% on the broad holdout.** The 0.50-epoch
run was undertrained, as suspected. Retraining on the identical sealed data at 1.67 epochs
(16,700 updates) scored **62/72**, a significant gain (Fisher exact p = 0.0165). It still fails the
65/72 gate, by three trials.

| X-VLA on `broad_workspace` | updates | epochs | broad_holdout | 95% CI |
|---|---|---|---|---|
| short run | 5,000 | 0.50 | 49/72 = 68.1% | [56.6, 77.7] |
| **matched-exposure run** | **16,700** | **1.67** | **62/72 = 86.1%** | **[76.3, 92.3]** |

`fixed_parity` stayed at 20/20. The gate has **not** been lowered to match the outcome.

> **What this result does not cover.** `plan.py` draws the cubes from disjoint regions — red always
> at y<0, green always at y>0, verified across 200/200 training episodes and 80/80 reserved layouts,
> separated by a 40 cm gap. "Pick the cube at −y and place it on the cube at +y" therefore solves
> 100% of the data, and every result above is consistent with a policy that never perceives colour
> and never reads the instruction. **These numbers measure spatial capability only; the language
> pathway is untested.** See [FAILURES.md](FAILURES.md) #27 and the B1 design at
> [superpowers/specs/2026-09-24-b1-language-grounding-design.md](superpowers/specs/2026-09-24-b1-language-grounding-design.md).
>
> **Vertical capability is untested for the same reason.** Initial pick and place cube heights each
> take exactly one value across all 200 episodes (spread 0.00e+00) and the stack height spreads
> 1.5e-05 m, because the table is flat and the cubes identical. Approach altitude *is* varied
> (±3 cm hover jitter, 200 distinct values), but the terminal target is not, so an absolute-Z policy
> satisfies every episode. The spatial result is a **horizontal** result. See TODO B1b.

`broad_workspace_data_v1` is **collected and sealed**: 200 episodes, 105,600 frames, 160 train / 40 validation,
seal `0351d3da36294e2124554267bc17738badee26498b1cb82fa7a58d4f4a601a85`. Both policies were retrained on it
and evaluated on the 36 reserved holdout layouts that collection never executed.

**Broad-workspace results** — 36 reserved F7 layouts × 2 policy seeds, plus 20 fixed-parity seeds:

| Metric | SmolVLA | X-VLA | Δ |
|---|---|---|---|
| broad_holdout success rate | 31.9% (23/72) | **68.1% (49/72)** | **+36.2 pp** |
| fixed_parity success rate | (pending) | 100% (20/20) | — |
| offline train arm MAE (rad) | 0.01904 | 0.01655 | −13% |
| offline val arm MAE (rad) | 0.02157 | 0.01748 | −19% |
| layouts failing both seeds | 19 / 36 | 8 / 36 | — |

**Both policies fail the 65/72 holdout gate.** All failures are timeouts, none nonfinite. The gate was set for
the easier local-varied protocol and has deliberately not been lowered to match the outcome.

The 8 layouts X-VLA fails on both seeds were screened with the scripted expert: **all 8 are solvable**. The
holdout is sound, so 68.1% is a real policy limit rather than an artefact of unverified layouts.

**Did the 200-episode collection actually buy generalisation? Yes — decisively.** The same two protocols run
against the *local-varied* checkpoints on the identical 72-trial roster:

| Checkpoint trained on | X-VLA | SmolVLA |
|---|---|---|
| local-varied (48 eps, ±1 cm) | 2.8% (2/72) — 95% CI [0.8, 9.6] | 2.8% (2/72) — [0.8, 9.6] |
| broad-workspace (160 eps, F7) | **68.1%** (49/72) — [56.6, 77.7] | **31.9%** (23/72) — [22.3, 43.4] |
| gain | **+65.3 pp** | **+29.2 pp** |

Confidence intervals do not overlap. Both local-varied models succeeded on exactly one layout —
`evaluation_031`, on both seeds — which is the **closest of all 80** holdout layouts to their training base
(distance 0.0297 vs 0.2209 max). So the 2.8% is not noise: it is the single holdout layout that happens to
fall inside the ±1 cm neighbourhood they were trained in. Outside it, they have no competence at all, despite
scoring 100% on `fixed_parity`.

Two caveats on that claim:
- The comparison confounds **breadth with volume** (48 vs 160 episodes). The defensible statement is that the
  broad-workspace *collection* produced the capability, not that envelope breadth specifically did.
- The SmolVLA cross-eval runs under a data-level binding (`metadata_binding_reproducible: False`): that run
  predates the `local_varied_data` re-seal, so its metadata binding is unreproducible. Training data identity
  is instead proven by recomputed statistics, and checkpoint identity by weight hash.

**Resolved: 68.1% was undertraining, not a ceiling.** X-VLA saw only **0.50 epochs** on the broad
dataset (40,000 chunks over 79,840 starts) versus 1.67 on local-varied — updates were held at 5000
while the data tripled. Across the whole programme, exposure fell as data grew, so data volume and
exposure were perfectly anti-correlated:

| dataset | episodes | X-VLA epochs | SmolVLA epochs |
|---|---|---|---|
| `single_task` | 9 | **8.91** | — |
| `fixed_layout` | 20 | 4.01 | 16.70 |
| `local_varied` | 48 | 1.67 | 6.96 |
| `broad_workspace` | 160 | 0.50 | 2.09 |

Rerunning at matched exposure (16,700 updates = 1.67 epochs) resolved it: **68.1% → 86.1%**.

### The checkpoint curve is non-monotonic — and offline metrics do not track capability

Same policy, same holdout, four checkpoints of the matched-exposure run:

| update | lr | epochs | broad_holdout | grasped | lifted >5 cm | median final xy | train MAE | val MAE |
|---|---|---|---|---|---|---|---|---|
| 4,000 | 9.00e-5 | 0.40 | 18/72 = 25.0% | 72 | 56 | 5.53 cm | 0.03390 | 0.03475 |
| 8,000 | 6.02e-5 | 0.80 | **0/72 = 0.0%** | 72 | **17** | **62.72 cm** | 0.02621 | 0.02637 |
| 12,000 | 2.74e-5 | 1.20 | 51/72 = 70.8% | 72 | 69 | 1.24 cm | 0.01406 | 0.01509 |
| 16,700 | 1.00e-5 | 1.67 | **62/72 = 86.1%** | 72 | 72 | 0.85 cm | 0.01022 | 0.01258 |

Success goes 25% → **0%** → 71% → 86%. At update 8,000 the policy still grasps on every trial but
cannot lift or transport — the cube ends a median 63 cm from target. Meanwhile **offline action MAE
improves monotonically throughout**, falling 23% across the very interval where success collapses to
zero.

**The mid-training collapse is reproducible, not a fluke.** The short run also passed through
**0/72** at update 3,000 (60% of its schedule) before reaching 68.1% at its endpoint. Two
independent runs both collapse to exactly zero near mid-schedule and both recover. Mid-training
checkpoints are therefore not a cheap proxy for the endpoint, in either direction.

Consequence: **arm MAE, validation loss and gripper accuracy are not valid proxies for task success.**
Never select a checkpoint, trigger early stopping, or claim progress from them. Only rollouts count.
This also means the val/train ratio should not be read as an overfitting signal on its own.

### Exposure, not annealing — resolved

The two effects can be separated by comparing checkpoints at matched **schedule phase** rather than
matched step count:

| comparison | lr | epochs | broad_holdout | |
|---|---|---|---|---|
| short @ 4,000 | 2.05e-5 (80% annealed) | 0.40 | 15/72 = 20.8% | |
| long @ 4,000 | 9.00e-5 (24% annealed) | 0.40 | 18/72 = 25.0% | **p = 0.69** |
| short @ 4,000 | 2.05e-5 (80% annealed) | 0.40 | 15/72 = 20.8% | |
| long @ 12,000 | 2.74e-5 (72% annealed) | 1.20 | 51/72 = 70.8% | **p = 2.2e-9** |

At matched **epochs**, a 4.4× difference in learning rate changes nothing (p = 0.69). At matched
**learning rate**, 3× the exposure is worth +50 points (p = 2.2e-9). Exposure is the driver; the
anneal is not. The earlier caveat that the curve could not separate the two is now resolved.

One qualification: capability is not a monotone function of epochs either — 0.80 epochs scores 0%
while 0.40 scores 25%. The mid-schedule collapse sits on top of the exposure trend.

### Anatomy of the 10 remaining failures — a systematic 4.5 cm placement offset

All ten failures at 16,700 are the same failure, and it is not a spatial-understanding failure. A
representative trial grasps at tick 102, lifts **29 cm**, carries the cube **58 cm** across the
workspace, releases — and never forms a stable stack.

| | successes (n=62) | failures (n=10) |
|---|---|---|
| final xy error | mean 0.80 cm | mean 4.51 cm |

The cube is set down *beside* the target, touching it, instead of on top — roughly one cube width.

> **Superseded in part.** The spread of those 10 failures was originally reported as sd 0.20 cm
> ("2 mm across ten trials"). That was a **between-layout** statistic — the 10 failures came from 8
> different layouts, one or two trials each — presented as if it described within-layout sampling
> variability. The 128-trial T2a measurement below gives the correct figure: failures sit at
> +3.893 cm with sd **0.723**. The directional claim that failures land "toward the robot base" was
> also wrong; the offset is tangential, and there is no global radial bias.

The obvious explanation — unreachable far layouts — is **refuted and inverted**: failing layouts
average 0.424 m reach, fully-solved ones 0.472 m. The far layouts are solved. This is not kinematics.

Decomposed about the robot base, the systematic component is **tangential** — a bearing error, not a
reach error. Authoritative values are from T2a (128 trials, 16 layouts × 8 seeds):

| | n | tangential |
|---|---|---|
| successes | 96 | +0.150 cm (sd 0.715) |
| failures | 32 | **+3.893 cm (sd 0.723)** |

+3.9 cm at ~0.4 m radius is a ~5° azimuth error. The two populations are separated by an empty band,
so this is a discrete mode in **outcome** rather than a precision gradient — though see the
intent caveat in the T2a section below.

**Cause: action-sampling multimodality, layout-specific.** `modeling_xvla.py:252` draws a fresh
`torch.randn` per chunk and integrates over `num_denoising_steps = 10`; the action distribution at
placement has two modes and the rollout draws one. T2a showed which mode dominates is a property of
the *layout*: three layouts draw the wrong one 7 times in 8, control layouts never draw it at all.

Coverage density was tested as an alternative and **refuted**: 4-D nearest-neighbour distance to the
training layouts is identical for both groups (0.0348 m), with rank correlation τ = 0.000 between
sparsity and failure. The two sparsest holdout layouts are both 2/2 solved.

**Therefore this gap is not closable by data collection.** Remedies are inference-time; see the
design spec at
[docs/superpowers/specs/2026-09-24-placement-offset-design.md](superpowers/specs/2026-09-24-placement-offset-design.md).

### T2a mode-probability measurement (128 trials, complete)

16 layouts × 8 sampling seeds at checkpoint 16,700 — 8 layouts that had produced ≥1 failure, plus
8 reach-matched controls that had scored 2/2. The two frozen seeds reproduced the original results
bit-exactly, validating the protocol.

| group | result |
|---|---|
| **control** (8 layouts) | **64/64 = 100%** — every layout 8/8 |
| failing (8 layouts) | 32/64 = 50% |

| layout | p(good mode) | what 2 seeds had said |
|---|---|---|
| evaluation_024 | 7/8 | 1/2 |
| evaluation_030 | 7/8 | 1/2 |
| evaluation_019 | 6/8 | 1/2 |
| evaluation_022 | 5/8 | 1/2 |
| evaluation_010 | 4/8 | 1/2 |
| evaluation_008 | **1/8** | 0/2 |
| evaluation_017 | **1/8** | 0/2 |
| evaluation_029 | **1/8** | 1/2 |

Findings:

- **The outcome distribution is bimodal.** Successes cluster at +0.150 cm (sd 0.715, n=96),
  failures at +3.893 cm (sd 0.723, n=32), with an empty band between — and the cluster boundary is
  exactly the success boundary.
- **There is no global bias.** With controls included, successful placements sit at +0.15 cm. The
  +0.579 cm seen in the failing group alone is layout-specific, not a systematic model offset.
- **The bad mode is absent from control layouts entirely** — 0 occurrences in 64 trials.
- **Failure is layout-specific and itself bimodal**: three layouts draw the wrong mode 7 times in 8;
  the rest draw it rarely or never. There is no middle group.
- **Two seeds per layout cannot distinguish 12.5% from 87.5%.** `evaluation_024` and
  `evaluation_029` both looked like 1/2 and are actually 87.5% and 12.5%. Aggregate capability from
  2 seeds was roughly right; **per-layout attribution from 2 seeds was worthless**.
- **No geometric feature separates the three hard layouts.** Inter-cube dx, dy, distance, radius
  difference, bearing difference and target radius all fail (max separation 0.51 pooled sd); control
  `evaluation_031` has a smaller dx than any hard layout and scores 8/8.

Projected true capability at 8 seeds × 36 layouts ≈ **88.9%** (assuming solved layouts behave like
the controls), against 86.1% measured at 2 seeds. The 65/72 gate (90.3%) still fails.

Consequence for the remedies: best-of-N with majority selection drives each layout to its *dominant*
mode, which fixes the four good-dominant layouts and pins the three bad-dominant ones at ~0%. Net
movement on the 72-trial protocol is roughly 62 → 65, i.e. marginal, in exchange for N× inference
cost on every trial. For `evaluation_008`, `_017` and `_029` the model's *dominant belief* about
where the cube goes is wrong — a model error, not sampling noise, and no resampling scheme fixes it.

Caveat: the measured quantity is the cube's final resting position, not the policy's aim point. A
marginal placement tips and slides, so part of the empty band may be physics rather than intent.
Testing bimodality of *intent* requires the predicted action chunks, not rollout outcomes.

One consequence for the gate: at the observed p = 0.861, the *same policy* passes 65/72 by sampling
luck **20%** of the time. With 2 seeds per layout the gate is partly measuring dice.

Longer training fixed 17 of the 23 prior failures and eliminated every gross transport error
(`evaluation_004` and `_005`, previously missing by 0.72–0.88 m, are now 2/2). It broke 4; 6 persist
in both runs.

### The expert demonstrations are clean — the offset is introduced by the policy

Hypothesis tested: the policy is faithfully imitating a teacher that itself places imprecisely.
**Refuted.** Across all 200 sealed expert episodes (`validation.json` → `diagnostics.final_delta_xyz`):

| expert final placement | value |
|---|---|
| mean xy error | 0.679 cm |
| median / sd | 0.635 cm / 0.377 cm |
| max | 1.981 cm |
| episodes > 2 cm | **0** |
| mean signed offset | dx +0.1 mm, dy −0.3 mm |
| dz within [3.8, 4.6] cm | **200 / 200** |

Every demonstration ends in a clean stack with no directional bias. So the 4.5 cm offset is a
policy-side artefact, not a data-quality defect — and **more episodes of the same kind should not be
expected to fix it**. Note the policy's *successes* (0.80 cm) essentially match expert precision
(0.68 cm); the failure is a discrete targeting mode, not degraded precision.

**Earlier local-varied results** (narrow ±1 cm protocol, not comparable to the above — different task difficulty):

| Metric | SmolVLA | X-VLA |
|---|---|---|
| varied_holdout success rate | 88.9% (64/72) | **98.6% (71/72)** |
| fixed_parity success rate | 100% (20/20) | 100% (20/20) |
| offline val arm MAE (rad) | 0.01133 | 0.00996 |

The cross-evaluation that gives 68.1% its reference point is complete and reported above: the
local-varied checkpoints score 2.8% on the identical broad holdout.

---

## Datasets & training runs

Fixed-layout downloads: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-fixed-layout-24), [SmolVLA](https://huggingface.co/VivekSai07/smolvla-franka-stacking-fixed-layout), [X-VLA](https://huggingface.co/VivekSai07/xvla-franka-stacking-fixed-layout).
Local-varied downloads: [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-local-varied-60) and [SmolVLA](https://huggingface.co/VivekSai07/smolvla-franka-stacking-local-varied); no corresponding X-VLA upload was found.
The broad-workspace HF model is the long/matched-exposure run; the short X-VLA and SmolVLA runs have no confirmed model uploads.

| Package | Purpose | Episodes | Status |
|---|---|---|---|
| `experiments/fixed_layout/` | Single-geometry pilot (source reset ep 7) | 24 | sealed |
| `experiments/local_varied_data/` | 60 layouts, ±1° pose jitter | 60 (48 train / 12 val) | sealed |
| `experiments/broad_workspace_data/` | F7 envelope, retries permitted | 200 (160 train / 40 val) | **sealed** |
| `experiments/b1_language_data/` | 2×2 instruction × arrangement | 200 (160 / 40) | sealed |
| `experiments/b2_distractor_data/` | B1 design + 0–2 distractor cubes | 200 (160 / 40) | sealed |
| `experiments/robosuite_scene/` | robosuite bring-up proof (one layout) | 5 | sealed (file fingerprint only) |
| `experiments/b3_robosuite_data/` | robosuite scene; 4 colours, 2 held-out pairs, 0–2 near/far distractors, edge picks | 560 (500 / 60) | **sealed** |
| `experiments/{smolvla,xvla}_local_varied/` | Local-varied finetunes | — | trained + evaluated |
| `experiments/{smolvla,xvla}_broad_workspace/` | Broad-workspace finetunes | — | trained + evaluated |
| `experiments/xvla_broad_workspace_long/` | Matched-exposure X-VLA (16,700 updates) | — | trained + evaluated |
| `experiments/xvla_broad_workspace_long_eval/` | Eval bound to the matched-exposure run | — | complete |
| `experiments/xvla_localvaried_broad_eval/` | Cross-eval: old checkpoint, new holdout | — | complete |
| `experiments/xvla_b1_language{,_eval}/` | B1 finetune + evaluation | — | trained + evaluated |
| `experiments/xvla_b2_distractors{,_eval}/` | B2 finetune + evaluation | — | trained + evaluated |
| `experiments/robosuite_sim2sim/` | B2 policy on the robosuite scene | — | complete |
| `experiments/xvla_b3_robosuite{,_eval}/` | B3 finetune (156,000 updates) + evaluation | — | trained + evaluated |

Training reports: `outputs/train/{smolvla,xvla}_franka_stacking_{localvaried_v1_20260919,broadworkspace_v1_20260921}/result.json`.
Evaluation reports: `.../evaluation/{varied_holdout,broad_holdout,fixed_parity}/result.json`, per-trial `episode.json`, `trace.npz`, `cameras.mp4`.

---

## Full experiment progression

Every trained policy to date, oldest first. Protocols differ in difficulty and are **not**
comparable across rows — each is noted.

| # | Training data | Protocol | SmolVLA | X-VLA |
|---|---|---|---|---|
| 1 | `single_task` (9 episodes, IDs 0–8) | 9 seen + 4 held-out, gate 8/9 and 3/4 | seen **1/9**, held-out **0/4** — failed | seen **4/9** (44.4%), held-out **0/4** — failed |
| 2 | `fixed_layout` (24 episodes, one geometry) | 20 seeds on the source reset | **18/20** (90%) | **20/20** (100%) |
| 3 | `local_varied` (60 eps, ±1 cm) | `varied_holdout` 24 layouts × 3 seeds | **64/72** (88.9%) | **71/72** (98.6%) |
| 3 | `local_varied` | `fixed_parity` 20 seeds | 20/20 (100%) | 20/20 (100%) |
| 4 | `broad_workspace` (200 eps, F7) | `broad_holdout` 36 layouts × 2 seeds | **23/72** (31.9%) | **49/72** (68.1%) |
| 4 | `broad_workspace` | `fixed_parity` 20 seeds | 20/20 (100%) | 20/20 (100%) |
| 5 | `broad_workspace`, **matched exposure** (1.67 ep) | `broad_holdout` 36 layouts × 2 seeds | not run | **62/72** (86.1%) |
| 5 | `broad_workspace`, matched exposure | `fixed_parity` 20 seeds | not run | 20/20 (100%) |
| — | `local_varied` checkpoints | `broad_holdout` (cross-eval) | 2/72 (2.8%) | 2/72 (2.8%) |
| 6 | B1 language (200 eps, 2×2) | 40 report layouts × 2 instructions × 2 | not run | **151/160** (94.4%) |
| 7 | B2 distractors (200 eps) | 40 report layouts × 2 conditions × 2 | not run | **147/160** (91.9%) at 50,000 |
| — | B2 checkpoint, robosuite scene (sim2sim) | 20 B2 control trials, both scenes | not run | MuJoCo 19/20, robosuite **3/20** |
| 8 | B3, robosuite scene (560 eps) | 40 report layouts × 2 conditions × 2 | not run | **141/160** (88.1%, best of four; ~85% after cross-check) |

Reading across: both architectures failed the 9-episode single-task gate outright, reached
ceiling on one fixed geometry at 24 episodes, and generalised within a ±1 cm neighbourhood at 60.
Only the 200-episode F7 dataset produced any wide-workspace competence at all — the cross-eval row
shows the local-varied policies at 2.8% on the same layouts. X-VLA leads SmolVLA at every stage,
and the margin widens as the task gets harder (+1.4 pp fixed → +9.7 pp local-varied → +36.2 pp broad).

Experiment reports: `docs/SINGLE_TASK_20260917.md`, `docs/{XVLA,SMOLVLA}_FIXED_LAYOUT_20260918.md`,
`docs/LOCAL_VARIED_COLLECTION_20260919.md`, `docs/BENCHMARK_STATUS.md`.

---

## Variations tried

- **Datasets**: fixed pilot → local-varied (60 layouts × ±1° jitter) → broad-workspace (F7 envelope × ±1° × ±3 cm) → B1 (two instructions × colour/region arrangement) → B2 (+ distractors) → B3 (robosuite scene, four colours, held-out pairs, closer distractors, edge picks).
- **Scenes**: plain MuJoCo scene (MuJoCo 3.13.0) through B2; robosuite-composed scene (robosuite 1.5.2, MuJoCo 3.4.0) for B3. Not physics-comparable.
- **Policies**: SmolVLA (`chunk_size=50, n_action_steps=10`) vs X-VLA (`chunk_size=30, n_action_steps=10`).
- **Failure handling**: no-retry (fixed_layout) → retry-with-rejection-budget (broad_workspace, 100 rejections allowed per 200 admits).
- **Rollout precision**: SmolVLA uses FP32; X-VLA uses FP32 params + BF16 autocast (matches training loss path exactly).

---

