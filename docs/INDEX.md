# Documentation index

## Live documents

Kept current; read these first.

| file | content |
|---|---|
| [../README.md](../README.md) | entry point and navigation |
| [../TODO.md](../TODO.md) | live plan, known debt (the pre-launch checklist is in `.github/skills/launching-a-run/SKILL.md`) |
| [HUGGING_FACE_ARTIFACTS.md](HUGGING_FACE_ARTIFACTS.md) | published dataset/model links, checkpoint directories, revision pins, and archive gaps |
| [RESULTS.md](RESULTS.md) | every benchmark number, with protocols |
| [FAILURES.md](FAILURES.md) | failures, fixes, meta-lessons |
| [OPERATIONS.md](OPERATIONS.md) | how to run things now |
| [BENCHMARK_STATUS.md](BENCHMARK_STATUS.md) | chronological status log, newest first |
| [../DATASET_DESIGN.md](../DATASET_DESIGN.md) | v1 failure analysis, v2 design rationale |
| [../.ua/](../.ua/) | generated code graph of `main` (navigation only); rules and viewer command in [`using-the-code-graph`](../.github/skills/using-the-code-graph/SKILL.md) |
| [../experiments/live_gui/README.md](../experiments/live_gui/README.md) | live GUI: a browser viewer for the G2 policy in the props scene (not an evaluation); launch, labels, parity gate, adding a policy. Spec: [live GUI design](superpowers/specs/2026-12-15-live-gui-testing-design.md); plan: [live GUI plan](superpowers/plans/2026-12-15-live-gui-testing.md) |

## Naming convention

| kind | pattern | example |
|---|---|---|
| live document | `ALL_CAPS.md` | `RESULTS.md` |
| point-in-time report | `TOPIC_YYYYMMDD.md` | `LOCAL_VARIED_COLLECTION_20260919.md` |
| design spec | `superpowers/specs/YYYY-MM-DD-topic-design.md` | |
| implementation plan | `superpowers/plans/YYYY-MM-DD-topic.md` | |
| handoff to a new session | `superpowers/handoffs/YYYY-MM-DD-topic-handoff.md` | `superpowers/handoffs/2026-10-19-props-p3-handoff.md` |
| superseded material | `archive/<topic>.md` | `archive/docker-compose-pipeline.md` |

Dated reports are immutable records of what was true on that date. Do not edit them to reflect
later findings — add a new one and update the live documents.

## Point-in-time reports by topic

**Planning audits**
[VLA_INPUTS_AUDIT_20261030.md](VLA_INPUTS_AUDIT_20261030.md) — pre-implementation findings, primary research sources and learning roadmap.
[VLA_INPUTS_S0_20261030.md](VLA_INPUTS_S0_20261030.md) — S0 sidecar (wrist wrench, finger forces, boxes) for the sealed P2 episodes: gates, seal, descriptive report, deviations.
[VLA_INPUTS_M0_20261031.md](VLA_INPUTS_M0_20261031.md) — M0 common evaluation protocol and control arm A0 (P2 X-VLA 101,520) on 573 comparison layouts: feasibility, power, the one core change, per-object/cell/cause results, signals, thermal-guard cost.
[VLA_INPUTS_PILOTS_20261102.md](VLA_INPUTS_PILOTS_20261102.md) — overnight pilot night 1 (force, +3.2 points, dropped) and its calibration against full M2: pilots may promote, never drop.
[VLA_INPUTS_M2_20261103.md](VLA_INPUTS_M2_20261103.md) — M2, force/torque in the state (arm A2): gates, training, selection, 91.3% vs A0's 78.7% on the comparison tier.
[VLA_INPUTS_M3_20261105.md](VLA_INPUTS_M3_20261105.md) — M3, the target's box drawn on both cameras over force (arm A3): 99.65% vs A2's 91.3% (+8.4 points, criterion met), the prediction against the result, caveats.
[HANDOFF_G2_20261207.md](HANDOFF_G2_20261207.md) — handoff for starting G2: state after G1, the user's G2 decisions, the step-by-step plan, open questions, stop points. **Superseded by [HISTORY_REWRITE_20261214.md](HISTORY_REWRITE_20261214.md) — the 2026-12-14 history rewrite that removed the GPU-host footprint: scope, what stays inside hash-bound files, verification, consequences (every commit hash changed; `commit-map-20261214.txt` translates old to new).
[GEN_G2_PUBLICATION_20261214.md](GEN_G2_PUBLICATION_20261214.md) — G2 dataset, A4, A2 and A3 on the Hugging Face Hub: contents, hash verification, the private-storage limit and the switch to public, the local clean-up.
[GEN_G2_20261214.md](GEN_G2_20261214.md)** (G2 was run and closed 2026-12-14; its "where things stand" is history).
[HANDOFF_G2_COLLECTION_20261211.md](HANDOFF_G2_COLLECTION_20261211.md) — handoff before G2's data collection (Task 4 review and Task 5 gate pending). **Superseded by [GEN_G2_20261214.md](GEN_G2_20261214.md)**: collection, training and evaluation have since run.
[GEN_G1_20261115.md](GEN_G1_20261115.md) — G1 evaluation: A1 against A2 per axis and level, held and beats-A2 criterion (2 of 5 at the winner), failure classes, M0 nominal, the R4 scorecard, caveats.
[GEN_G1_COLLECTION_20261111.md](GEN_G1_COLLECTION_20261111.md) — G1 randomized dataset: gates (incl. the lemon story), 46 rejections by group, merge, seal, shards deleted with consent, and the training run that followed.
[GEN_G2_20261214.md](GEN_G2_20261214.md) — G2's evaluation (G2 closed, null result): A4 against A1 on G0's benchmark (primary criterion not met, seed rule triggered, extra seed not run by the user's decision), against the prediction and the earlier arms.
[GEN_G2_COLLECTION_20261212.md](GEN_G2_COLLECTION_20261212.md) — G2 collection, merge and seal (1,200 episodes, rejections, what the data contains, AV1 note).
[GEN_G2_GATE_20261211.md](GEN_G2_GATE_20261211.md) — G2's expert pilot gate (three bars failed, accepted with caveats; U1 applied) and the pre-launch findings.
[GEN_G2_DIAGNOSIS_20261207.md](GEN_G2_DIAGNOSIS_20261207.md) — before G2: A1's failures from stored traces (toppled `drop` targets, distractor classes, G1's rejections, held-out pairs) and the expert's lying-target probe. Spec: [G2 design](superpowers/specs/2026-12-07-g2-recovery-data-design.md).
[GEN_G0_20261110.md](GEN_G0_20261110.md) — G0, the generalization benchmark on A2 and A0: five axes paired with nominal, no axis held, spatial 4/142, the prediction against the result, caveats.
[VLA_INPUTS_M3B_20261109.md](VLA_INPUTS_M3B_20261109.md) — M3b, the box from pixels on A3's frozen policy (arms A5-A9, no training): A5 562/573, R = 0.81 of the A2-to-A3 gap, the corrupted-box arms, the detector gate, the prediction against the result, caveats.


**Datasets and collection**
`LOCAL_VARIED_COLLECTION_20260919.md` · `DATASET_UPLOAD_20260916.md` ·
`DATA_COVERAGE_AND_PUBLIC_REFERENCES_20260918.md` · `LOCAL_POSITION_PROBE_20260919.md` ·
`LOCAL_VARIED_DATASET_PUBLICATION_20260921.md` · `B1_AND_BROADWORKSPACE_PUBLICATION_20260926.md` ·
`B3_ROBOSUITE_COLLECTION_20261003.md` · `B3_PUBLICATION_20261005.md`

**Training runs**
`SMOLVLA_PILOT_TRAINING_20260916.md` · `SINGLE_TASK_20260917.md` ·
`SMOLVLA_FIXED_LAYOUT_20260918.md` · `XVLA_FIXED_LAYOUT_20260918.md` · `XVLA_TRIAL_20260917.md` ·
`PROPS_P1_TRAINING_20261009.md`

**Evaluation and validation**
`B3_XVLA_EVALUATION_20261005.md` · `ROBOSUITE_SIM2SIM_20261002.md` · `B2_DISTRACTOR_EVALUATION_20260930.md` (+ `B2_DISTRACTOR_FAILURES_20260930.csv`) ·
`PILOT_EVALUATION_20260916.md` · `FULL_EVALUATION_REVIEW_20260917.md` ·
`VALIDATION_20260915.md` · `OVERFIT_VALIDATION_20260915.md` ·
`PRECISION_OVERFIT_20260915.md` · `FITTING_AUDIT_20260915.md` · `PROPS_P1_EVALUATION_20261009.md`

**Simulator / scene**
`ROBOSUITE_SCENE_BRINGUP_20261002.md` · `PROPS_P0_20261005.md` · `PROPS_P0_RERUN_20261005.md` · `PROPS_P1_COLLECTION_20261007.md` · `PROPS_P2_COLLECTION_20261013.md` · `PROPS_P2_EVALUATION_20261016.md` · `PROPS_P2_DIAGNOSTICS_20261019.md` · `PROPS_P2_RETEST_20261020.md` · `PROPS_P3_COLLECTION_20261020.md` · `PROPS_P3_EVALUATION_20261027.md` · `EGL_RENDERING_CHECK_20261019.md`

**Expert / controller development**
`ADAPTIVE_PLACEMENT_V4_20260917.md` · `BOUNDED_PLACEMENT_V3_20260917.md` ·
`PLACEMENT_REACHABILITY_20260917.md` · `POSE_FIX_AND_EXTERNAL_ADVICE_20260917.md` ·
`JOINT_LIMIT_PREPARATION_20260915.md` · `REPLANNING_DIAGNOSTIC_20260915.md` ·
`TIMING_VALIDATION_20260915.md` · `PAIRED_DIAGNOSTIC_20260917.md` ·
`PAIRED_LEARNING_PREPARATION_20260917.md`

**Publication**
`BASELINE_PUBLICATION_20260918.md` · `LOCAL_VARIED_DATASET_PUBLICATION_20260921.md`

**Background and analysis**
`SMOLVLA_DATASET_SIZE_ANALYSIS.md` · `POLICY_INPUTS_AND_GROUNDING_OPTIONS.md` ·
`INSTRUCTION_AUDIT_20260917.md` · `CPU_REPORT_ARCHIVE_20260918.md` ·
`OVERNIGHT_PILOT_20260915.md` · `PILOT_PREPARATION_20260915.md` ·
`FIXED_LAYOUT_LAUNCH_20260918.md` · `RTC_*.md`

## HF documentation audit

[HF_LINK_AUDIT_20261009.md](HF_LINK_AUDIT_20261009.md) records the reviewed documentation,
exact link additions, verified HF names, and preserved hash-bound/historical documents.
