# G2 — recovery demonstrations for closed-loop recovery (X-VLA, A2's inputs) — design

> **Status note 2026-12-14 (added after the fact; every decision and the prediction below stand as written).** The status line below ("Nothing of G2 is built") was true on 2026-12-07 and is **superseded**:
> G2 was built, run and **closed as a null result on 2026-12-14**. Tasks 1-10 of [the plan](../plans/2026-12-07-g2-recovery-data.md) are done: 1,200 episodes sealed (`eec00305…`), A4 trained (189,290 updates) and evaluated
> against A1: disturbance 105/140 against 104 (+0.7 points [-7.9, +8.6], Holm 1.0), toppled `drop` recoveries 0/12 for both, nominal 128/142 for both, axes 1-4 unchanged; the primary criterion (E4) is **not met** and the
> prediction missed (FAILURES #79). G2-h triggered; the user decided not to run the extra A1 seed (E6) and to claim nothing positive. Report: [GEN_G2_20261214.md](../../GEN_G2_20261214.md).
> Still open: the demo (plan Task 11) and the extrapolation tier.

**Date:** 2026-12-07. **Status: decisions G2-a..i made by the user 2026-12-03/07; the open questions answered 2026-12-07 (U1-U10 below); approved by the user 2026-12-07. Nothing of G2 is built.** Programme: [generalization programme](2026-11-06-generalization-programme-design.md)
(G2's row: "G2 against G1 adds recovery episodes only"). Control and anchor: [the G1 report](../../GEN_G1_20261115.md). Motivation:
[the G2 diagnosis](../../GEN_G2_DIAGNOSIS_20261207.md). Shape: [the G1 spec](2026-11-06-g1-randomized-data-design.md).

## Question

Trained on G1's 3,000 sealed randomized episodes **plus about 1,200 recovery demonstrations** (the expert re-grasps after a drop and
re-approaches after the target moves, some with DART-style noise), at G1's exposure (0.89 epoch), does X-VLA with A2's inputs hold G0's
disturbance axis (axis 5), and does it beat A1 there, without losing axes 1-4 or nominal?

## Motivation (from the diagnosis, 2026-12-07)

A1 (G1's policy, 126,900) fails both disturbance levels: `move` drop 11.6 points [upper 21.7], `drop` 19.7 [28.2]; it recovered 103 of
133 fired disturbances. From the stored traces:

- **`drop`: 12 of 15 failed recoveries are a target that fell over** (milk 5, bottle 3 on their side; cereal 4 flat), and **no toppled trial
  recovered in any arm (0 of 36 across A0, A1, A2)**; upright drops: A1 51/54. The other 3 are upright (lemon 2, cereal 1).
  G1 never showed a lying target or a second grasp.
- **The frozen expert can grasp a lying target** restarted from rest (milk, can, bread 24/24 each; bottle 21/24; cereal on its narrow side
  12/12) **except cereal lying flat (0/12)**, too wide for the gripper. All 4 of A1's toppled cereals lay flat: those G0 trials are
  probably infeasible for any top-down policy.
- **`move`**: 15 failures, 8 touched without lifting and 6 closed without contact after the move; 7 of 15 are milk. 4 of 15 also fail
  at nominal.
- **Distractors** (not held, 9.2 [15.6]): of 18 failures attributable to the distractors, 6 are "lost in carry, not re-grasped" (recovery
  data targets this), 6 went to a distractor (it does not), 4 touched without a stable lift, 2 missed the approach.
- **G1's 46 expert rejections** are 42 lemon grasps in 22 layouts, not hard corners: a rolling lemon will be the recovering expert's
  hardest case.
- **Held-out instructions**: no significant cost of randomization (M0 tier, held-out 78/96 against A2's 84/96, p = 0.31); milk → blue
  is the weak pair (31/48 against 40/48, exploratory). G2 does not change language; this is reported, not targeted.

## Decisions

User decisions G2-a..i are quoted as given; U1-U10 are the user's answers of 2026-12-07; **"my call"** marks what the spec author settled
and the user can overturn at approval.

| id | decision |
|---|---|
| G2-a | **Recovery content: both kinds.** Re-grasp after a drop (release at varied lift heights 3-12 cm and durations; the expert detects the lost grasp and returns to the approach phase) and re-approach after a move (displacement 4-12 cm in varied directions, trigger distance 3-10 cm). Training draws from distributions **around** G0's test parameters (move 8 cm at 6 cm; G0's drop: 5 cm, 10 ticks), never equal to them |
| G2-b | About 20% of the recovery episodes carry DART-style noise injection (small random action perturbations while the expert keeps correcting) |
| G2-c | Mask the forced-open ticks (the gripper action that belongs to the disturbance, not the expert) from the training labels |
| G2-d | Size 1,000-1,500 recovery episodes, sealed as their own dataset; G1's 3,000 sealed episodes stay byte-identical; train on the union |
| G2-e | Gate: the expert's recovery success ≥ 95% on a pilot, per disturbance type (plus the usual per-object / per-stratum bars) |
| G2-f | Exposure matched: about 0.89 epoch of the union, trained from the base checkpoint (not a fine-tune of A1); the LR schedule and checkpoint grid stretched proportionally (hold epochs constant, not updates) |
| G2-g | Control is A1 (126,900) on G0's benchmark, paired by layout; primary axis disturbance, all five reported, Holm over five |
| G2-h | Seed rule, pre-registered: if G2 beats A1 on disturbance by less than about 10 points, or flips an axis across the held line by fewer than about 5 layouts, run one more A1 seed before claiming anything |
| G2-i | Order: diagnose (done), spec and plan, collector and expert, gates, collection, training, evaluation; the extrapolation tier is designed in parallel |
| U1 | **Toppled targets:** natural. Release heights as G2-a; the pilot measures the share of `drop` episodes whose target ends lying; **if under 25%, the height distribution is widened once, before collection, to [3, 15] cm** (still excluding [4.5, 5.5]; my call, 2026-12-07: a first draft said [6, 15], which would have put G0's 5 cm outside the training range), and the `drop` pilot re-run |
| U2 | **Cereal lying flat:** such attempts are **rejected** with reason `infeasible_pose` and their rate reported per object; the 95% gate counts expert-feasible attempts only; G0's flat-cereal `drop` trials are **annotated** as expert-infeasible in G2's report, never rescored |
| U3 | **Size and split: 1,200 recovery episodes = 480 `drop`, 480 `move`, 240 DART-noise only (no disturbance)**; 1,080 training / 120 validation (G1's 90/10) |
| U4 | **Masking:** the dataset records a per-frame boolean `forced_open`; the training package masks **only the gripper dimension's** loss on action targets at those frames; chunk starts are kept |
| U5 | **Force-state constants re-derived** from the union's training rows (G1 + G2), pinned by digest before training; stated next to every figure as part of "the data differs" |
| U6 | **No M0 tier for G2**; nominal cost is read from G0's 142 nominal trials |
| U7 | **Arm name A4** in G0's campaign (`outputs/gen_g0/g0_20261109`) |
| U8 | Publishing G1 to Hugging Face: approved (a separate task, not part of G2's claims) |
| U9 | **DART noise as masked bursts** (2026-12-07, after the builder check): the noise is applied in short bursts; the frames of a burst have their **7 joint dimensions masked** in the loss (the gripper is never perturbed, so its label stays); after each burst the expert **re-anchors its integrated joint target to the measured joints**, so every unmasked label is the expert's correction from the perturbed state and is of the same kind as G1's labels. (Reason: the expert integrates its target from the measured joints, so noise on the applied command alone would leave the labels at "correct target minus the noise") |
| U10 | **After an extra A1 seed (G2-h):** G2 is claimed to beat A1 on an axis only if it beats **each** A1 seed separately (paired exact McNemar, Holm over five per seed); held is reported per seed; no further seeds |

### Collection (package `experiments/gen_g2_data/`, forked from `experiments/gen_g1_data/`, which stays frozen)

| id | decision |
|---|---|
| C1 | **Scenes are G1's**: `gen_scene.Condition(pool="train")` with G1's R2 mapping, cells (milk→blue and bread→orange held out), distractor weights (R1), five height strata, start region 70/30, home jitter ±10°, all as balanced decks per disturbance type. Namespace `gen:g2`, identities disjoint from G1, G0 and every earlier plan (asserted). Test pools never read (a test fails if they are) |
| C2 | **The recovering expert** lives in `gen_g2_data` (`gen_scene/expert.py` is frozen): a subclass of `GenExpert` whose `run` loop is forked; `plan_grasp` and `_target` are inherited unchanged. It adds (a) **lost-grasp detection** in `lift`, `move`, `lower`: not grasped (`GraspController.is_grasped()`) for 5 consecutive ticks (counted from the end of a forced-open window, so also a grasp lost on its own) **and the target more than 3 cm from where it sat relative to the finger midpoint at the start of `lift`** (amended 2026-12-07 before any gate: `is_grasped` alone is false for 5-41 ticks in 32% of the frozen expert's successful lemon episodes while the lemon is still carried; the threshold is measured and pinned) → wait until the target is at rest (speed < 1 cm/s, at most **90** ticks; amended 2026-12-07 before the pilot gate: in a 48-attempt preview 3 of 4 feasible `drop` failures were lemons still rolling when a 30-tick cap ended; the gate bars are unchanged, and the preview is disclosed in the collection report) → return to `approach` with a fresh `plan_grasp` from the pose the target now has (lying included); (b) **target-moved re-plan** in `approach`, `descend`, `close`, **armed only by the `move` driver's teleport** (the expert is privileged and is told; my call after the builder check: a distance threshold could fire on ordinary shifts, such as a rolling lemon, and break the equality gate below); the new plan is made from the target's pose after the teleport; (c) at most 2 recoveries per episode, `MAX_TICKS` 1,200 (G0's disturbance limit). **Equality gate (my call):** with no disturbance and no noise it reproduces `GenExpert.run` byte for byte (actions, qpos and object poses per tick) on G1 plan episodes the frozen expert succeeds on **without the target leaving the hand** (by the same 3 cm measure; a few frozen "successes" are lemons that fell 9-19 cm mid-carry and still landed in the bin, where a correct detector must differ; their count is reported) |
| C3 | **Disturbance drivers** in `gen_g2_data`, semantics as `gen_eval/disturbance.py` (imported read-only for constants), parameters per episode: `drop` fires in `lift` when the target first rises **h ~ U[3, 12] cm** (excluding [4.5, 5.5]) and forces the gripper open for **d ∈ {5, …, 15} \ {10}** ticks; `move` fires before any close when the grasp centre first comes within **t ~ U[3, 10] cm** (excluding [5.5, 6.5]) horizontally, and teleports the target **D ~ U[4, 12] cm** (excluding [7.5, 8.5]) in a uniform direction, placed by G0's rules (`levels.spaced` → free → physical, forked with D as a parameter) inside G0's move region. An attempt whose disturbance does not fire, or whose `drop` does not lose the grasp, is rejected (`not_fired`, `no_loss`) and redrawn. **G0's test values lie inside these ranges: the test is interpolation in the parameters (FAILURES #75); every figure says so** |
| C4 | **DART noise** (240 episodes, no disturbance; U9): bursts of 5-15 ticks separated by gaps of 30-60 noise-phase ticks (counted from the end of the previous burst; amended 2026-12-07 before any gate, to match the plan code) within `approach`, `descend`, `lift`, `move`; during a burst a per-joint offset, constant over the burst and Gaussian with σ per episode ~ U[0.01, 0.03] rad, is added to the **applied** arm command; never on the gripper. Burst frames carry `noise_burst = true`. After a burst the expert's integrated joint target is reset to the measured joints (as at episode start). Burst lengths, spacing and σ are my calls, checked by the gate (C7), not tuned after it |
| C5 | **What is recorded per frame:** both cameras, the 9-value state, the **label** action (the expert's command), the **applied** action (what the physics got: noise, forced-open), `forced_open`, `noise_burst`, the phase and a `recovery_index`; per episode the disturbance parameters, the fire tick, the teleport target, the topple outcome (target tilt > 45° at the re-plan) and the recovery count. S0's signals (`wrist_wrench`, `finger_force`, `target_box`) are computed from an **exact replay of the applied actions and teleports**, as G1 (the replay must equal the recorded trace byte for byte, or the attempt is rejected) |
| C6 | **Infeasible pose (U2):** at a re-plan, if the target's narrowest horizontal face is wider than the gripper's opening (measured from the model before the pilot and pinned; cereal flat is the known case) the attempt is rejected `infeasible_pose` |
| C7 | **Gate before collection (G2-e), unrendered, first attempts:** a pilot of **96 `drop`, 96 `move`, 48 noise**, balanced across objects, strata and cells. Bars: recovery success **≥ 95% per disturbance type** over expert-feasible attempts (at most 4 failures of 96, 2 of 48); **≥ 90% per object** pooled over types (40 per object); **≥ 90% per height quintile** (48 each); infeasible and not-fired counts reported. The `drop` pilot reports the topple share (U1). DART: each burst must move the hand (median over bursts of the maximum hand deviation from the noise-free run of the same draw ≥ 1 cm) and the noise episodes keep ≥ 95% success. Determinism: 8 attempts twice, byte-equal. **Contact sheet** of 24 rendered pilot episodes (8 per type, lying targets included) **approved by the user** before collection. Bars do not move after the pilot runs; a failure is a decision for the user |
| C8 | Collection as G1: 16 shards × 3 cores (`LP_NUM_THREADS=3`), resume and rollback, the rejection budget recorded (per object, per type, per reason), merge verifying every episode and video, seal. G1's dataset is mounted read-only and never written |

### Training (package `experiments/xvla_g2_recovery/`, forked from `experiments/xvla_g1_rand/`, which stays frozen)

| id | decision |
|---|---|
| T1 | **Data binding: two seals** (G1 `845ac940…` and G2's); episodes have **variable length**, so complete chunk starts are Σ (Lᵢ − 29) over the union's training episodes (G1 alone: 2,700 × 423 = 1,142,100) |
| T2 | **Exposure (G2-f):** A1 drew 126,900 × 8 = 1,015,200 starts of 1,142,100, exactly 8/9 of an epoch. G2's total **N = S_union / 9**, rounded up to a multiple of 10 (estimate with 1,080 recovery episodes of 450-640 frames: S ≈ 1.7 M, N ≈ 190,000, about 42-45 h). **Checkpoint grid at G1's fractions** 0.4, 0.6, 0.7, 0.8, 0.9, 1.0 of N (plus update 1); snapshots every 2,600, 2 kept; disk guard 65 GiB. **LR:** warmup 500 × N / 126,900 updates (rounded) to 1e-4, cosine to 1e-5 over the rest (my call: the warmup stretches too, which is what "proportionally" says) |
| T3 | Recipe otherwise A1's: base checkpoint, microbatch 4 × accumulation 2, chunk 30, ten executed actions, seed, A2's 17-value state with **U5's constants** |
| T4 | **Masking (U4, U9):** a target action at a `forced_open` frame contributes nothing to the **gripper** dimension's loss; one at a `noise_burst` frame contributes nothing to the **7 joint** dimensions' loss; every other dimension is unchanged. LeRobot's X-VLA returns one scalar loss, so the runner computes the per-dimension loss itself (or hooks it) on the real path; the equality gate (T5) proves that with no mask it equals G1's loss bit for bit. Tested on the real loss path: perturbing a masked label leaves loss and gradients bit-equal, perturbing an unmasked one does not; the test must fail on the G1 runner |
| T5 | **Gates:** `--check`, `--preflight`, `--resume-proof`, `--equivalence`, and an **equality gate**: pointed at G1's data alone with G1's constants and N = 126,900, the G2 runner reproduces G1's runner byte for byte over 30 updates (metrics, weights, Adam moments). Runs from a detached worktree at the gated commit; supervisor as G1's (`scripts/xvla_g1_night.sh` pattern), polled with `docker ps` and `result.json`, never `docker wait` |

### Evaluation (arm A4 in G0's campaign; G0's core `512806282b1f…` unchanged)

| id | decision |
|---|---|
| E1 | **Arm package** `experiments/vla_inputs_arm_xvla_g2/`, mirroring `vla_inputs_arm_xvla_g1/` (its README is hash-bound by the arm manifest: written once, final); parity test on replayed G2 episodes **including `drop`, `move` and noise episodes**; the inference-boundary test |
| E2 | Drivers forked: `scripts/gen_g2_eval.sh`, `scripts/gen_g2_chain.sh` (from G1's, which name A1 only); comparison package `experiments/gen_g2_compare/` (from `gen_g1_compare`, mutation-checked) |
| E3 | **Selection** on G0's selection tier (144 trials per candidate, all conditions) over the six grid checkpoints by total successes, ties to the later; then the **benchmark tier at the winner and at the final checkpoint N** (the matched phase of A1's 126,900, its final), if different |
| E4 | **Primary test (G2-g):** per axis, G2 against A1 (126,900) on that axis's perturbed trials, paired by layout, exact McNemar, **Holm over the five axes**, α 0.05. **Primary criterion:** G2 **holds disturbance** (G0 D13: the paired drop's 95% interval upper bound ≤ 10 points) **and beats A1 on it** at Holm p < 0.05. All five axes reported with "held" and "beats A1"; nominal against A1 on G0's 142 nominal trials with an interval (a drop of more than 5 points is stated as a cost) |
| E5 | **Secondary, pre-registered:** per level (`move`, `drop`); recovered count of fired; the diagnosis's classifier (`gen_g2_diagnosis/classify.py`) on G2's trials, including toppled `drop` trials recovered and the flat-cereal annotation (U2); distractor classes; held-out pairs on G0 (descriptive) |
| E6 | **Seed rule (G2-h)** applied before any claim, decided per U10. The extra A1 seed is a full retrain at A1's recipe on G1's data with a new seed (about 28-30 GPU h; A1's training state no longer exists), then G0's selection and benchmark tiers (about 9 h); its 61 GB training peak fits only after G2's non-selected checkpoints are deleted, with the user's consent at that time |

### Interactive demo (last step; user, 2026-12-07)

After G2's report, a **demo, not evidence**: the robosuite scene in a live window, a trained policy loaded (A4 by default; A1, A2 selectable),
an instruction typed in the terminal, the policy executing it closed-loop until success or timeout, then the next instruction (scene reset
or kept). Instructions outside the training template (`put the <object> in the <colour> bin`) are accepted and flagged as untrained. Open
at that step (to be settled with the user then): how the window reaches the user's screen (an X11 window on the RTX desktop, or rendered
frames streamed to a browser over a forwarded port, since sessions are remote), which image runs it (the viewer needs a display and GLFW;
OSMesa is offscreen only, so likely a demo-only image never used for results), and whether disturbances can be triggered by key. No
number from the demo is ever reported as a result.

## Prediction (2026-12-07, before any G2 episode; anchored on A1's G0 result and the diagnosis)

G2's paired drop on G0's benchmark tier (A1's in brackets) at the selection winner, whether held, and G2 against A1:

| axis / level | G2 paired drop, points | held? | beats A1 (Holm)? | basis |
|---|---|---|---|---|
| nominal success | 87-94% (90.1%); G2 − A1 −4 to +4 | – | – | no nominal change targeted |
| **disturbance** (15.7 [22.9]) | **3-12** | possible (about even) | **likely** | 30 failed recoveries, about 26 of them in classes the data demonstrates |
| `drop` (19.7 [28.2]) | 5-15 | unlikely | – | flat cereal (≈ 4 trials if G2 topples at A1's rate) is a floor near 5 points; of about 8 feasible lying targets, 3-7 recovered |
| `move` (11.6 [21.7]) | 0-10 | possible | – | re-approach demonstrated directly; milk remains weak |
| recovered of fired (103/133) | 112-126 | | | |
| toppled `drop` trials recovered (A1 0/12) | 3-9 of G2's toppled; flat cereal 0 | | | |
| distractors (9.2 [15.6]) | 3-10 | possible | possibly not | 6 lost-in-carry cases addressable, 6 confusions not |
| lighting (−0.7), background (1.4), spatial (−5.6) | each within ±5 of A1's | yes (background's verdict may depend on the checkpoint, as G1's did) | no (ceiling) | unchanged data for these factors, same exposure per G1 episode |
| held-out milk → blue on G0 nominal | within noise of A1 | | | language not touched |

**Direction of past errors:** M2, M3, G0 (geometry) and G1 undershot the treatment's effect (FAILURES #69, #72, #75); this prediction is
anchored on counted failure mechanisms instead of on how different the condition looks, and its upper ends are plausible, not unlikely.

## Costs (estimated; measured before each step)

Collection: about 1,200 × 1.4 min of admitted work in 16 shards (about 2-2.5 h CPU) after the pilot. **Dataset about 15 GB** (G1's sealed
root is 33 GB for 3,000 episodes of 452 frames; G2's episodes average about 540), and about 30 GB at the merge, while the shards and the
merged copy coexist (G1's shards were deleted after verification with the user's consent). Training about 42-45 h of the shared GPU.
Evaluation: selection about 4 h, benchmark about 4-5 h per checkpoint. **Disk:** 123 GB free on 2026-12-07. Collection peak 30 → 93 GB
free; after the shards are deleted (user's consent) 108; training peak 61 → about 47; evaluation outputs about 5 → **about 42 GB at the
lowest point, 2 GB above the 40 GB stop line.** Without the shard deletion it would fall below. `df -h /` before every step; any reclaim
(e.g. A1's matched-phase checkpoint 101,520, 3.3 GB) is the user's decision.

## What G2 cannot show

- Recovery from disturbances of kinds or sizes outside these ranges; G0's `move` and `drop` values are inside them (interpolation).
- Which part of the recovery data helped (re-grasp, re-approach, DART), or whether more exposure would: one bundle, one budget, one seed
  (unless G2-h triggers).
- Anything about flat cereal (the expert cannot demonstrate it); grounding errors on novel distractor types (not targeted).
- Real-world transfer.

## Not bound

`gen_g2_data`'s `provenance()` will not hash this spec or the plan document (FAILURES #52); a plan digest in code pins the plan itself.

## Plan

[../plans/2026-12-07-g2-recovery-data.md](../plans/2026-12-07-g2-recovery-data.md).
