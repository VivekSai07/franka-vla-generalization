# G2 collection, merge and seal — 2026-12-12

Dated record. Spec C8: [G2 design](superpowers/specs/2026-12-07-g2-recovery-data-design.md). Plan Task 6. Gate before it: [GEN_G2_GATE_20261211.md](GEN_G2_GATE_20261211.md).
Package `experiments/gen_g2_data/` (collected at the content of `4f73d50`, run from the detached worktree `.worktrees/g2-run` at `0ccf747`); merge `merge.py`.

## What was collected

16 shard containers (3 cores each, `LP_NUM_THREADS=3`), launched 2026-12-11 16:13, finished before 2026-12-12 18:13: **1,200 admitted episodes, 658,764 frames**
(mean 549 frames; `drop` 667, `move` 479, noise 452), 480 `drop` + 480 `move` + 240 noise; 1,080 train / 120 validation (per kind 90/10). 1,578 attempts,
378 rejected (24%), 63 slots admitted on a substituted scene. 61.0 h of serial attempt time (the sum of attempt wall times).
Merge: `G2 MERGE VERIFIED episodes=1200 frames=658764 shards=16 videos_verified=2400`, validation, seal. Root `outputs/gen_g2_data/g2_20261211` (16 GB),
**seal fingerprint `eec00305fe8d501b819a65d6ad1d4b9f5389a991d61d7362dd716b1909b14645`**. The 16 shard folders were kept at first; see the update at the end.

## Rejections (rejections.json)

| reason | count | where |
|---|---|---|
| `infeasible_pose` | 173 | all cereal (flat after a `drop`); cereal attempts 429, rejected 189 (44%) |
| `distractors` | 124 | `drop` 43, `move` 75, noise 6 |
| `expert` | 50 | `drop` 40 (lemon 24), `move` 8, noise 2 |
| `not_fired` | 28 | `move` only (every angle refused), cereal 15 |
| `recoveries_exhausted` | 2 | `drop` |
| `no_loss` | 1 | `drop` |

Per kind: `drop` 259 of 739 attempts (35%), `move` 111 of 591 (19%), noise 8 of 248 (3%). Per shard 0-54 rejections against the budget of 120.
**The attempt cap mattered:** slot 62 (cereal drop) was admitted only on scene r = 4, its 13th attempt, which the original cap of 12 would have refused
(FAILURES #78). 1,057 slots were admitted on their first attempt.

## What the data contains (journal, admitted episodes)

- `drop`: 464 episodes with one recovery, 16 with two. **54 of 480 end with a toppled target (11.3%): bottle 28, milk 24, can 2.** The pilot's topple share was
  20.8% of *attempts*; the collected share is lower because flat cereal, the largest toppled class (7 of the pilot's 20), is rejected as infeasible. So the
  re-grasp of a lying target is demonstrated in 54 episodes, none of them cereal lying flat (U2).
- `move`: 479 with one recovery, 1 with two. **102 of 480 (21%) fire at tick 0**: the hand starts already within the trigger distance, so the teleport changes
  the start layout and no motion is interrupted (the pilot showed 24 of 96). 378 `move` episodes interrupt a motion.
- noise: 235 with no recovery, 5 with one; the pilot's noise-deviation bar (10 mm) failed at 9.13 mm, so the perturbations are small, and their joint dimensions are masked in training (U9).
- Heights: [3, 15] cm (U1 applied, gate report), G0's 5 cm excluded; `held_out_pairs_collected` = 0 (milk to blue and bread to orange never).

## Disclosures that every later figure carries

1. The expert was below its own bars at the pilot (drop 93.3%, quintile 3 43/48, noise deviation 9.13 mm); the user accepted it with those caveats.
2. U1's widening raised nothing: the topple share did not reach 25%.
3. The wait-for-rest cap was widened from 30 to 90 ticks on a 48-slot preview (41/43 feasible) before the gate; no bar was changed.
4. Scheduler constants (36 attempts per slot, budget 120 per shard) were sized from a simulation before launch.
5. Decks are exact per kind, not per split (432/48 cannot hold G1's weights exactly).
6. G0's test values lie inside the training parameter ranges: the test is interpolation (FAILURES #75).

## Videos

The sealed dataset's videos are **AV1** (LeRobot's default encoder; yuv420p, 512 x 512, 30 fps). Many players cannot decode AV1, which is why they do not open.
The files were left untouched (training and the seal read them). A viewing copy, both cameras side by side in H.264, 1,200 files, 1.1 GB, named
`<kind>/ep<NNNN>_<kind>_<object>_to_<bin>_<split>.mp4`, is at `outputs/gen_g2_data/g2_20261211_preview/` (not sealed, regenerable from the sealed videos).

## Update, 2026-12-12 evening

At the user's instruction the dataset was published to the Hub as the private repository
[`VivekSai07/franka-panda-gen-g2-recovery-1200`](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g2-recovery-1200) (7,212 files, every file's LFS sha256 or git blob sha1 verified
against the sealed originals; the H.264 previews are in it under `preview_h264/`). The local preview folder, the upload staging and the 16 shard folders (16 GB; verified against the merge) were then deleted;
the sealed root `outputs/gen_g2_data/g2_20261211` (6,012 files) is the one local copy, and the Hub copy is the archive.
