# G2 diagnosis: why A1 fails where it fails, from stored trials (2026-12-07)

Before G2 (recovery data) is specified, A1's failures on G0's benchmark tier (checkpoint 126,900; A2 at 88,830 and A0 at 101,520 as
references) are explained from the stored traces, with no new policy rollouts. One new expert probe was run (section 4). Scripts:
[experiments/gen_g2_diagnosis/](../experiments/gen_g2_diagnosis/README.md). Skill: diagnosing-policy-failures.

**Headline.** **12 of A1's 15 failed `drop` recoveries are a tall target (milk, bottle, cereal) that fell over when the gripper was forced
open; 0 of 36 toppled trials recovered in any arm**, while A1 recovered 51 of 54 upright drops. The frozen expert, restarted from a
lying pose, grasps milk, can, bread and bottle (93 of 96) and cereal on its narrow side (12/12) but **not cereal lying flat (0/12)**, and
all 4 of A1's toppled cereals lay flat. G2's re-grasp data must therefore contain lying targets, and G0's flat-cereal `drop` trials are
probably infeasible for any top-down policy. On the distractor axis, 6 of the 18 failures attributable to the distractors (the nominal
twin succeeded) are "lost in carry, not re-grasped" (a recovery problem) and 6 are the hand going to a distractor (not one).

## 1. Measures, and their check on successes

From `trace.npz` per tick: applied gripper command (closed at or below 127), finger-on-target contact, every object's position. Derived:
closes, contacts, the target's rise, distractor displacement (> 2 cm), and for disturbance trials the same after the event (after the
10 forced-open ticks for `drop`) plus the target's height 40 ticks after the event against its start.

| measure | on successes | so |
|---|---|---|
| re-close, contact and lift after the disturbance | 103 / 103 recovered trials | a failed recovery missing one of them is a real difference |
| a distractor moved > 2 cm | 4 / 114 distractor-axis successes | discriminates |
| a close without target contact | 3 / 114 | discriminates |
| target centre > 1.5 cm below its start 40 ticks after `drop` ("toppled") | 0 / 51 A1 recoveries | checked on video (trials 762 cereal flat, 438 milk on its side) |

## 2. Disturbance axis

A1's failed recoveries (fired and not a success), first cause after the event:

| level | fired | recovered | re-closed, no contact | contact, no lift | re-lifted, then lost | never re-closed | nominal twin also failed |
|---|---|---|---|---|---|---|---|
| `drop` | 66 | 51 | 13 | 0 | 1 | 1 | 1 / 15 |
| `move` | 67 | 52 | 6 | 8 | 1 | 0 | 4 / 15 |

`drop` by the target's pose after the release:

| arm | upright: recovered / total | toppled: recovered / total |
|---|---|---|
| A1 | 51 / 54 | **0 / 12** |
| A2 | 45 / 54 | 0 / 12 |
| A0 | 40 / 50 | 0 / 12 |

- The 12 toppled A1 trials are milk 5 and bottle 3 lying on their side, **cereal 4 lying flat** (centre 6.4 cm below its start; cereal is
  10 x 3 x 15 cm, flat on its broad face puts the centre 6.0 cm lower, on its narrow side 2.5 cm). The other 3 are upright (lemon 2, cereal 1).
- Toppling depends on the policy's grasp: 23 different layouts toppled across the three arms, only 3 in all three; only tall objects topple.
- After a topple the policy closes in the air or at the old pose and, in trial 438, carries an empty gripper to the bin (video).
- `move`: 7 of 15 failures are milk (A1's weakest object at nominal too, 16/24). The hand position at the close was **not measured** (the
  trace has no end-effector pose; forward kinematics was not run), so "close without contact" is not split into wrong place and wrong time.
- This settles FAILURES #73's open split for A1: on `drop`, the `never_lifted` label is almost entirely failed re-acquisition of a lying target.

## 3. Distractor axis (A1, 27 failures)

9 have a failing nominal twin (not attributable to the distractors). The 18 others, first cause:

| class | n | trials | what recovery data could do |
|---|---|---|---|
| went to a distractor (closed on or moved one, no target contact) | 6 | lemon → `egg_lime`, `ball_lime`; bread → `egg_grey`, bottle, cereal | nothing direct: a perception/grounding error, and the pool-B types are novel by design |
| lost in carry (lifted ≥ 10 cm, then lost; not re-grasped) | 6 | can 3, milk 3; e.g. 526 released short of the bin and toppled, 94 lost beside the bottle | the re-grasp case G2 targets |
| contact without a stable lift | 4 | bottle 3, cereal 1, 400-790 contact ticks | possibly (more grasp attempts in the data) |
| approach miss | 2 | can, milk | possibly (DART noise, re-approach) |

`five` holds 11 of the 27. An interim count given to the user on 2026-12-07 put trial 130 in no class; the written rule puts it in "lost in carry".

## 4. Can the expert grasp a lying target? (probe, robosuite image)

The frozen `GenExpert`, G1 plan layouts, the target rotated 90° about its body x or y axis, dropped 1 cm and settled for 1 s, then the
expert run unrendered (`topple_probe.py`, 12 layouts per object):

| object | upright | lying, rotated about x | lying, rotated about y |
|---|---|---|---|
| milk | 12/12 | 12/12 | 12/12 |
| can | 12/12 | 12/12 | 12/12 |
| bread | 12/12 | 12/12 | 12/12 |
| bottle | 12/12 | 10/12 | 11/12 |
| cereal | 12/12 | **0/12 (flat on its broad face)** | 12/12 (narrow side) |
| lemon | 12/12 | 11/12 | 3/12 |

The lemon's "rotated" poses are not a pose it takes after a drop in G0 (it does not topple there); the row is recorded, not used.
Every failure is a `grasp` failure (the lift check). Re-planning from the current pose already happens at the `approach` and `close`
phases of the frozen expert; what it lacks is detecting a lost grasp and going back.

## 5. G1's 46 expert rejections

46 of 3,046 attempts, in 22 layouts (up to 5 attempts each): 39 grasp failures, 6 distractor-motion rejections, 1 lost in carry.
**42 are lemon** (6.5% of 642 lemon attempts), 4 can; every other object 0. Height stratum (0.3-2.9%), distractor count (0.7-2.4%) and
start region (1.4 / 1.7%) are flat. Not a hard-corner cluster: a round-object grasp weakness, known since P2 (FAILURES #54 and G1's
lemon-only gate). A rolling lemon will be the recovering expert's hardest case.

## 6. Held-out instructions (did randomization cost language grounding?)

On G0 the held-out nominal trials are 20/24 for both arms (too few). On M0's comparison tier (A1 126,900 against A2 88,830, paired):

| group | n | A1 | A2 | discordant (A1 only / A2 only) | exact McNemar p | wrong object A1 / A2 |
|---|---|---|---|---|---|---|
| trained pairs | 477 | 433 | 439 | 29 / 35 | 0.53 | 4 / 3 |
| held-out pairs | 96 | 78 | 84 | 9 / 15 | 0.31 | 4 / 1 |
| milk → blue (held out) | 48 | 31 | 40 | 6 / 15 | 0.078 | 4 / 0 |
| bread → orange (held out) | 48 | 47 | 44 | 3 / 0 | 0.25 | 0 / 1 |

No significant cost. The gap sits on milk → blue, where A1's 4 wrong-object trials lifted the bottle (2) or the cereal (2). Milk is A1's
weakest object overall on M0's tier (64/96 against A2's 77/96), and G1's plan held 300 milk attempts against 600 for can, bottle, cereal
and lemon (two of milk's cells are held out). **Exploratory:** six uncorrected tests; a hypothesis, not a cause.

## What this changes for G2 (taken to the user 2026-12-07, answers in the G2 spec)

1. The `drop` recovery data must contain lying targets; the user chose to let toppling happen naturally at the decided release heights and
   to raise the height distribution once, before collection, if the pilot topples fewer than 25% of `drop` episodes.
2. Cereal lying flat cannot be demonstrated by this expert: such attempts are rejected (rate reported), the 95% gate counts expert-feasible
   poses only, and G0's flat-cereal trials are annotated as expert-infeasible in G2's report, never rescored.
3. Distractor confusion (6 of 18) is outside what recovery data targets; the prediction says so.

## Checks that did not hold up, and limits

- An earlier reading counted "touched without lifting" as 4 + 0 for trial 130; the rule assigns it to "lost in carry" (above).
- No end-effector pose: approach errors are inferred from contact, not measured in the hand frame (the skill's rule; not done here).
- Toppled is a height threshold checked on two videos and the dimensions, not on all 36 trials' videos.
- One checkpoint per arm; layouts are the units; the probe used G1 training layouts, not G0's.
