# gen_g2_data — G2's recovery collection (1,200 episodes: 480 `drop`, 480 `move`, 240 DART noise)

Design: [G2 spec](../../docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md) (decisions G2-a..i, U1-U10, collection C1-C8),
[plan](../../docs/superpowers/plans/2026-12-07-g2-recovery-data.md). A fork of `experiments/gen_g1_data/` (sealed, never edited; its
pure scene helpers are imported read-only). The engine is `experiments/gen_scene/` (frozen by G0's core hash, imported read-only). Results
and the expert gate live in `docs/GEN_G2_COLLECTION_<date>.md`, not here: this README is hash-bound (`contract.provenance()`, which the
G2 seal will record) and cannot change after `--collect`.

| module | what | image |
|---|---|---|
| `plan.py` | 1,200 slots (1,080 train / 120 validation: `drop` 432/48, `move` 432/48, `noise` 216/24; P2's 10 trained instruction pairs x 2 sides, milk-blue and bread-orange never collected), their recovery parameters, and 240 expert-gate attempts (96 `drop`, 96 `move`, 48 `noise`), namespace `gen:g2` (gate `gen:g2:gate`), plan digest pinned in `PLAN_SHA256` | either |
| `disturb.py` | the per-episode drivers (C3, C4, U9): `Drop`, `Move`, `Noise`, each stepped once per tick and returning an `Event` (`force_open`, `teleport`, `burst`); `move_target`, G0's move placement with the distance as a parameter. G0's disturbance constants are imported read-only from `gen_eval/disturbance.py` | either |
| `expert.py` | `RecoveringExpert(GenExpert)`: the frozen expert's `run` loop forked with the drivers, lost-grasp detection and re-plans (C2, C5, C6, U2, U9); `infeasible_pose`, `MAX_GRASP_WIDTH_M` | robosuite |
| `contract.py` | images, shard count, output root, disk floor, `provenance()`; the live design documents are deliberately not bound (FAILURES #52) | either |
| `episode.py` | one attempt (`run_attempt`), its exact replay with events (`replay_signals`, `check_applied`), `distractor_contacts` | robosuite |
| `validate.py` | admission of one attempt (`admit`), the rejection report, dataset validation, fingerprint, seal; imports no simulator | either |
| `record.py` | the collector CLI and scheduler (`run_schedule`); executing an attempt needs the robosuite image, the scheduler and `--status` do not | either (`--gate`, `--pilot`, `--collect` exit unless MuJoCo is 3.4.0) |
| `gate.py` | the pilot gate (C7): the five bars over the gate rows (`verdict`), the noise deviation against the sigma = 0 run, determinism digests, the gate record (`report`) | either (`noise-deviation` and `determinism` need the robosuite image) |
| `sheet.py` | the 24-episode contact sheet: the selection rule, key frames, rendering, PNG composition | either (`render` needs the robosuite image) |
| `merge.py` | the 16 shards into one verified LeRobot dataset, the hard-linked per-episode files, validation, rejection report, seal (modes `merge`, `verify`, `validate`, `seal`) | either for `verify` and the tests; `merge`, `validate`, `seal` exit unless MuJoCo is 3.4.0 |

**Scenes (C1).** Each slot is one instruction cell and one scene drawn exactly as G1 draws it, from the **train** pools only, as a
`gen_scene.Condition(pool="train")`: lights, table/floor/wall textures, table height (five equal strata of -7 to +12 cm), bin shift,
target start (P2's region, or G0's outer ring for 30%), 0-5 distractors (props of the six and pool A primitives), and a +-10 degree home
pose. G1's ranges and its pure draw helpers are imported from `gen_g1_data.plan`; the seeded parts (streams, decks, home jitter) are
forked so every value is drawn from G2's seed (`SHA256(gen_g2_v1:20261207:identity)`). Balance is by construction per kind (shuffled
decks): cells 24/24/12 per cell, distractor counts at G1's weights (`drop` and `move` 24/72/120/120/96/48, `noise` 12/36/60/60/48/24),
height strata 96/96/48 each, start regions 70/30. Within a kind the first 90% of the shuffled deck is train and the rest validation, so
the decks are exact per kind, not per split. Identities are `gen:g2:<split>:<kind>:<i>`. `check_disjoint_from_earlier` checks exactly:
identities against G1's whole plan (slots and gate) and G0's whole plan; seeds, target start poses and prop-distractor poses against G1's
whole plan and everything G1 was checked against (P2, the P2 re-test, M0, the pilot plan, G0's whole plan); and, inside this plan, that
layout ids, identities, seeds and target start poses do not repeat. Primitive poses of this plan are not compared.

**Recovery parameters (C3, C4, U1, U9).** Every slot and gate attempt carries `kind` and `params`, drawn by `recovery_params(kind, rng)`
from the slot's own stream. G0's test values lie inside the ranges and are excluded from them, so G0's disturbance axis is
interpolation in these parameters (FAILURES #75):

| kind | `params` |
|---|---|
| `drop` | `h`: release height of the target above its start, m, U[0.03, 0.15] without [0.045, 0.055] (U1 fallback, applied 2026-12-11; the base range was [0.03, 0.12]); `d`: forced-open ticks, uniform on {5, ..., 15} \ {10} |
| `move` | `t`: horizontal grasp-centre-to-target trigger distance, m, U[0.03, 0.10] without [0.055, 0.065]; `D`: teleport distance, m, U[0.04, 0.12] without [0.075, 0.085]; `angle`: teleport direction, rad, U[0, 2 pi) |
| `noise` | `sigma`: per-joint offset standard deviation, rad, U[0.01, 0.03]; `bursts`: list of `[gap, length]` ticks, gap uniform on 30-60, length on 5-15 |

`bursts` reads in order: burst i starts after `gap` ticks spent in the noise phases (`approach`, `descend`, `lift`, `move`) counted from
the end of burst i-1 (burst 0: from the first noise-phase tick), and lasts `length` ticks. There are 35 pairs, more than any episode of
`MAX_TICKS` = 1,200 can use; unused pairs are ignored. The per-joint offsets themselves are drawn by the noise driver at collection.
`HEIGHTS = "fallback"`: U1's widening to `U1_FALLBACK` = [0.03, 0.15] (exclusion kept) was applied once on 2026-12-11, because the `drop` pilot's
topple share was 22/96 = 22.9%, under 25%; it changed and re-pinned the plan digest (`PLAN_SHA256` = `e8ca698f…`, was `b2f0a0ae…` with
`HEIGHTS = "base"`, `DROP_HEIGHT_M` = [0.03, 0.12], kept as the record of the base range). Gate rows written before the re-pin carry the old
heights and are refused by `gate.check_rows`, so the `drop` pilot must be run on this plan.

**Gate (C7).** 240 first attempts: 96 `drop`, 96 `move`, 48 `noise`; per kind equal per object (16/16/8) and per cell within an object,
equal per distractor count, start regions 70/30, height strata within one of equal per kind and 48 each pooled; pooled 40 per object.
Identities `gen:g2:gate:<kind>:<i>`, never collected slots.

Each episode is at most `MAX_TICKS` = 1,200 ticks with at most `MAX_RECOVERIES` = 2 recoveries.

**Recovering expert (C2, C5, C6, U2, U9).** `expert.RecoveringExpert` inherits `plan_grasp`, `_target`, `_measure` and `_lifted` from
`gen_scene.expert.GenExpert` and forks its loop. The driver is stepped at the start of each tick. A teleport is placed by `Move.place`
with G0's rules and the scene's own bin shift (measured from the bins); if refused the attempt stops `not_fired`; otherwise the expert
returns to `approach` with `plan_grasp` of the new pose. A grasp is lost when `GraspController.is_grasped()` is false for 5 consecutive
ticks of `lift`, `move` or `lower` outside a forced-open window, after the target was grasped, **and** the target is more than
`SEPARATION_M` = 3 cm from where it sat relative to the finger midpoint at the start of `lift` (on G1's 2,982 frozen successes a held
target never moves more than 2.0 cm; `is_grasped` alone drops out for 5-41 ticks on a third of the held lemons). The expert then holds
the arm with the gripper open, in `approach`, until the target is under 1 cm/s or 90 ticks have passed, and re-plans: a target whose
narrowest horizontal width exceeds `MAX_GRASP_WIDTH_M` = 0.079 m (the open finger pads' gap, measured from the model; cereal flat on its
broad face) stops the attempt `infeasible_pose`; a target resting in the commanded bin sends the expert to `retract`; otherwise it
re-grasps from the pose it now has, lying included. A lift check that fails while the target is out of the hand waits in `lift` for the
detector; a target never grasped is not retried (the frozen `grasp` failure). Teleports and lost grasps share the budget of 2; a further
loss stops `recoveries_exhausted`. Labels are the expert's own commands; the applied command differs only on forced-open ticks (gripper
`FORCED_OPEN_COMMAND`) and noise-burst ticks (`Noise.apply`, clipped to the joint bounds); at the first tick after a burst the integrated
joint target is re-anchored to the measured joints. With no driver and the target never leaving the hand it is `GenExpert.run` byte
for byte (`tests/test_expert.py`, which runs in the robosuite image with G1's plan and the texture folder mounted).

**Drivers (C3, C4, U9).** The caller steps the episode's driver once per tick, before the expert acts, with the expert's phase, the grasp
centre's xy, the target's xyz, its start height and whether a close command (`close_command`: at or below G0's open threshold) has been
applied. `Drop` fires once, in `lift`, at the first tick the target is `h` above its start, and `forced_open(tick)` is then true for `d`
ticks (the command is G0's `FORCED_OPEN_COMMAND`). `Move` fires once, before any close command, at the first tick the grasp centre is
within `t` of the target horizontally; its event carries where from, `D` and `angle`, and `Move.place` puts the target with
`move_target` at the slot's angle or, while it is refused (outside G0's move region or by every rule), at up to `MOVE_ANGLE_TRIES` = 64
angles redrawn from the slot's stream `move_angle_stream(identity)` (`plan.seed("<identity>:move_angle")`), D kept; it records `to_xy`,
`angle_used` and `angle_redraws`. Only if every angle is refused is the attempt the caller's to reject (`not_fired`); without the redraw
a refusal would drop outer-ring starts from the move data. `Noise` counts only ticks in `approach`, `descend`,
`lift`, `move`; each burst draws one 7-joint offset ~ N(0, sigma) from the caller's stream, `offset(tick)` returns it on the burst's
ticks and `apply(tick, command)` adds it to the arm joints only, never the gripper. A tick outside those phases ends a running burst
early; the burst is recorded in `summary()` with the length it ran.

**Attempt, admission, recorder (Task 4).** `episode.run_attempt(episode, draw, sink, render=True, driver=PLANNED)` runs one attempt with the
slot's driver and hands every tick to `sink`. Each frame carries three columns beyond G1's, each of shape (1,): `forced_open` (bool, the
tick's applied gripper command was forced open), `noise_burst` (bool, a noise offset was added to the applied arm command) and
`recovery_index` (int64, the number of recoveries begun so far). `replay_signals` first checks that the applied commands are the labels
changed only by the recorded events, then re-applies the applied commands (and a teleport at its recorded tick) and compares `qpos` and
every object pose per tick byte for byte; any difference raises `ReplayMismatch` (reason `replay`).

`validate.admit` records ten gates (G1's seven and `fired`, `recovered`, `feasible`) and the rejection reason is the first failing check
in this order: `not_fired` (a `drop`/`move` disturbance did not fire, a `move` refused at every angle, or a `noise` episode with no burst),
`infeasible_pose` (a re-plan found the target in a pose the open fingers cannot span), `no_loss` (a `drop` that fired and never lost the
grasp, or a `move` with no re-plan from the teleport), `recoveries_exhausted` or `expert` (the expert failed), then G1's `distractors`,
`frames`, `replay`, `labels`, `schema`, `signals`. An admitted attempt writes, before its dataset episode, two sidecars in the shard:
`episodes/episode_NNNN.npz` (the physics trace, `applied_action` and `label_action`, the three flag columns, the events and parameters, the
scene and the draw) and `signals/episode_NNNN.npz` (S0's arrays); `validate.check_recorded_files` reads both back; `validate_dataset` calls it on the merged root (`merge.py`, below).

`record.py` runs one mode per container, `python -m experiments.gen_g2_data.record`:

| mode | what |
|---|---|
| `--gate DIR --shard k --shards n [--kind K]` | this worker's share (`attempts[k::n]`) of the gate attempts, filtered to `--kind` when given (`record.gate_shard`), first attempt only, unrendered; one JSONL row each in `DIR/gate_<kind or all>_<kk>.jsonl`; refuses to overwrite |
| `--pilot DIR --shard k --slots S ...` | the named slots into a scratch shard `DIR/shard_<kk>`; a slot that exhausts its attempts is skipped instead of stopping the shard |
| `--collect DIR --shard k [--shards N] [--resume]` | shard k of N (default 16, 75 slots each) into `DIR/shard_<kk>`: `plan.json`, `provenance.json`, `slots.json`, `journal.jsonl`, `dataset/`, `episodes/`, `signals/`, then `substitutions.json` and `done.json`; refuses an existing shard unless `--resume`, which also refuses a changed plan, provenance or slot list |
| `--status DIR` | admissions and rejections per shard, then totals and rejections by kind, object and reason |

A rejected attempt retries the same slot: attempt a uses scene r = a // 3 (r > 0 a substitute scene of the same slot, kind and stratum, with
its own recovery parameters) and expert draw k = a % 3. A slot gets `MAX_SCENES_PER_SLOT` = 12 scenes (r = 0..11, so `MAX_ATTEMPTS_PER_SLOT` = 36
attempts) and stops the shard if all fail (`SlotExhausted`): infeasibility belongs to the scene, so a new draw on the same scene barely helps,
and a simulation of the plan found a cereal `drop` slot (62) whose first 12 attempts, scenes 0-3, were all `infeasible_pose` and which is admitted
on scene 4. This cap is the collector's, not the plan's `MAX_SUBSTITUTIONS` (the plan and its digest are unchanged; `plan.resample_start` accepts any r).
The journal
line is written after the episode is committed, so it never claims an episode the dataset lacks. The rejection budget is **per shard**:
`REJECTION_BUDGET` = 120 rejected attempts over a shard's 75 slots, about twice the worst shard of a simulation of the plan's rejections
(51 for shard 5, before any episode was collected; `infeasible_pose` the largest share); the 121st raises `BudgetExhausted`, also on resume
from a journal that already holds more, and the merge refuses a shard above it. Every 5 admitted episodes the shard also checks the 60 GiB disk floor (`contract.MIN_FREE_BYTES`) and that `provenance()` is
unchanged. `--gate`, `--pilot` and `--collect` exit unless MuJoCo is 3.4.0 (the robosuite image). The scheduler is tested with a fake
executor, the real path in `tests/test_episode.py`, and the argument parsing in `main` by no test.

**Pilot gate and contact sheet (Task 5, C7).** `record --gate` writes one JSONL row per first attempt; `gate.verdict(rows, noise)` reads them.
The bars are constants in `gate.py`, never arguments, and do not move after the pilot runs:

| bar | over | passes when |
|---|---|---|
| `per_kind` | feasible attempts of `drop` (96), `move` (96), `noise` (48) | success at least 95% (at most 4, 4 and 2 failures) |
| `per_object` | feasible attempts pooled over the three types (40 per object) | at least 90% (36 of 40 passes, 35 fails) |
| `per_quintile` | feasible attempts pooled over the three types (48 per height quintile) | at least 90% (44 of 48 passes, 43 fails) |
| `noise_success` | feasible `noise` attempts | at least 95% |
| `noise_median_max_dev_m` | all bursts of all 48 noise episodes | median of the burst's largest hand deviation from the sigma = 0 run of the same draw at least 0.01 m |

Success is the row's `expert_success`; the denominator is the rows with `feasible` true (only `infeasible_pose` rows leave it; `not_fired`
and `no_loss` rows stay in under their `expert_success`). Rates are compared in exact integers (`count * 100 >= bar_pct * denominator`).
Reported beside every bar and never a bar: counts of `not_fired`, `no_loss` and `infeasible_pose` per type and per object, `admitted /
feasible` (the collection yield) per type, the fire-tick summary per type (a `move` whose trigger fires at tick 0 is only a different start
layout), the topple share (`drop` rows with `toppled` over all `drop` rows, and whether it is under 0.25, the U1 trigger, which nothing here
acts on), and for noise the median over first bursts only and the median with one more tick after each burst (`median_next_tick`: a tick's
observation precedes its command, so the last command's effect shows a tick after the burst; the bar's window is the burst's own ticks).

*Noise deviation.* Each noise attempt is run twice with `plan.attempt_draw(attempt, 0)`: as planned, and with `sigma` replaced by 0 (same scene,
seed, home jitter, noise stream and burst timing: a burst draws its 7 offsets even at sigma 0, so the stream advances identically, and the
expert re-anchors after the burst in both). The hand is the finger midpoint (`expert.finger_midpoint`) from forward kinematics of each
tick's recorded `qpos` (no physics re-run with other settings). A burst's deviation is the largest 3-D distance over the ticks
`[start, start + length)` of the noisy run; ticks beyond the shorter run are ignored, a burst with no tick to compare counts as 0.0 and is
counted in `unmeasured`, and a pair whose burst timing or frame count differs is listed per episode (`timing_differs`, `lengths_differ`). Burst
timing can differ after the first burst if the noisy run's phases move (they transition on time, not on state, unless a recovery begins).

*Determinism.* `determinism_attempts` takes 8 gate attempts by a fixed stride: within each type's attempts in plan order (n of them) and for
c picks, pick i is at position `i * n // c + n // (2 * c)`: 3 `drop` (positions 16, 48, 80 of 96), 3 `move` (same) and 2 `noise` (12, 36 of
48), gate indices 16, 48, 80, 112, 144, 176, 204, 228. Each is run unrendered in two separate processes (`gate determinism`); the digest is
the sha256 over labels, applied commands, qpos, ctrl and props_pose of every tick, the frame count, the expert's reason and the events (JSON,
sorted keys, floats as exact hex, arrays as dtype, shape and bytes). An attempt with no frames at all (gate index 112, a `move` whose disturbance
fired at tick 0 and was refused on all 64 angle redraws: expert reason `not_fired`) hashes each empty trace key as its name and an `empty` marker,
so it still digests, and its frame count 0, reason and events still tell it from any other attempt; digests of attempts with frames are unchanged. `gate compare` says `byte-equal` only if all 8 match. Both `compare` and `report`
refuse a file that does not hold exactly these 8 attempts (identity and kind, in this order) and refuse two files with the same sha256 (one run
compared with itself, or a copy).

*Gate record.* `gate report` writes (never overwrites) a JSON with the verdict and every table, the sha256 of each row file, noise file and
determinism file, the `--commit` it was run at (`git rev-parse HEAD` is not available in the container), the digest of `contract.provenance()`,
the plan digest (and `heights`), the bars, the noise entries, the determinism comparison, and `gate_passed` (all five bars, byte-equal, and the
plan digest equal to `PLAN_SHA256`; the bars pass only with all three types, all five quintiles and all six planned objects present). It refuses rows that are not exactly the 240 planned first attempts (index, kind, object, quintile, params).

*Contact sheet.* `sheet select` chooses 24 episodes, 8 per type, by a rule that looks at no outcome beyond two: up to 2 failed rows per type
first (`admitted` false), then for `drop` the rows with `toppled` true until 4 are chosen (lying targets), then a fixed stride over the rest
(the rule is `sheet.RULE`, and is stored in `manifest.json` with the rows' hashes and why each episode was chosen). `sheet render` re-runs each
chosen attempt with rendering (the same draw as the gate attempt, main camera `observation.images.image`, half resolution) and writes a
six-frame strip: start, the disturbance, the re-plan, mid-recovery, the carry and the last frame, with a caption (layout id, type, object,
outcome, toppled flag, recovery count) and whether the re-run reproduced the gate row; `sheet compose` stacks the strips into
`sheet_drop.png`, `sheet_move.png` and `sheet_noise.png`. A frame the episode never had is a blank tile; an episode with no frames at all (the gate's
index 112) is a strip of six blank tiles labelled `(none)`.

Commands (robosuite image and its four read-only mounts as in the test section, plus a writable mount `-v "$PWD/outputs/gen_g2_data/gate_20261211:/out:rw"`;
`python -m experiments.gen_g2_data.<module> ...` is the entry point, at most 8 containers at a time, `OMP_NUM_THREADS=1`):

```
record --gate /out --shard K --shards 8            K = 0..7                       the 240 gate rows (gate_all_0K.jsonl)
gate noise-deviation --out /out/noise --shard K --shards 8                        the 48 noise attempts, each with sigma and with 0
gate determinism --out /out/determinism_a.json                                    process A; then the same into determinism_b.json (a second container)
gate compare /out/determinism_a.json /out/determinism_b.json --out /out/determinism_compare.json
sheet select --rows /out --out /out/sheet
sheet render --out /out/sheet --shard K --shards 8                                K = 0..7
sheet compose --out /out/sheet
gate report --rows /out --noise /out/noise --det-a /out/determinism_a.json --det-b /out/determinism_b.json --commit <git rev-parse HEAD> --out /out/gate_record.json
```

`gate report` and `sheet select` / `compose` run in either image; the others in the robosuite image.

**Merge and seal (Task 6, C8).** `merge.py` turns the 16 shards (75 contiguous slots each, shard order = slot order) into one sealed root. It is
a fork of G1's merge, as its own module with four modes, for episodes of different lengths (nothing assumes a constant length) and with a
`verify` that also proves the per-frame columns. `python -m experiments.gen_g2_data.merge MODE --run NAME`; the merged root
is `contract.OUTPUT / NAME` (`outputs/gen_g2_data/NAME`), the LeRobot repo id `gen_g2_data`:

| mode | what |
|---|---|
| `merge --shards-dir DIR --run NAME [--shards 16] [--no-seal]` | `check_shards`, the disk check, `lerobot.datasets.aggregate.aggregate_datasets` with file size 0 (one data file and one video file per episode, as in the shards), `verify`, the journal and record files, the hard links; then `validate`, the rejection report and the seal. `--no-seal` stops after the verified merge |
| `verify --shards-dir DIR --run NAME` | re-proves an existing merged root against its shards (read only; either image) |
| `validate --run NAME` | `validate.validate_dataset` on an existing merged root against the plan and its journal (read only) |
| `seal --run NAME` | `validate`, then `validation.json`, `rejections.json` and `seal.json`; refuses a root that has a `seal.json` or no `merge.json` |

*Refused before anything is written* (`SystemExit`): an existing output; a shard folder missing; a shard without `done.json`; a shard
whose `plan.json` is not the plan of record or whose `provenance.json` is not the current `contract.provenance()` (so all shards agree with each other
and with the source the merge runs from); a `slots.json` that is not the shard's slot block; a journal with a slot outside the shard, or
whose admitted slots are not exactly the shard's, in order (and, over all shards, not exactly slots 0..1,199 once each); more than
`REJECTION_BUDGET` rejected attempts; a `done.json` whose admitted / rejected counts or slot range differ from the journal; a
`substitutions.json` that differs from the journal's; a shard dataset whose episode lengths are not the journal's frame counts; and too little
disk (free space after the copy must stay above `MIN_FREE_BYTES`, 60 GiB; the merged root is about the size of the shards' datasets).
`merge` refuses an existing `NAME`. A merge that fails after it created the root (a failed aggregate or `verify`) leaves a partial root that no
mode accepts (`merge` refuses it, `verify`, `validate` and `seal` need its `merge.json`, which is written only after `verify` passed): report it,
merge again under a new `--run` name, and do not delete the partial root without the user's consent. `merge --no-seal` followed by `seal` is the
only supported split (a root whose validation failed can be re-validated with `validate`; a change of source makes `seal` refuse, as `provenance()` differs).

*`verify`* checks, per episode and against its shard's episode: the length and the task string; every data column (the state, the action
label, the timestamps and frame indices, `forced_open`, `noise_burst`, `recovery_index`) for equal values, shape and dtype, and the column set
(the three per-frame flags must be present); `episode_index`, `index` and `task_index` as shifted (contiguous from 0, task strings equal through
each side's task table); `dataset_from_index` / `dataset_to_index` spanning exactly the episode's frames; each camera's video file by sha256 and its
from/to timestamps; and the totals in `meta/info.json`, whose feature table must equal every shard's. The per-tick applied commands and
traces live in `episodes/`, not in the dataset: `verify` does not read them, `validate` does.

*Sealed root* `outputs/gen_g2_data/NAME/`:

| path | what |
|---|---|
| `dataset/` | the LeRobot v3 dataset (`meta/`, `data/chunk-*/file-*.parquet`, `videos/<camera>/chunk-*/file-*.mp4`), 1,200 episodes, one data and one video file per episode |
| `episodes/episode_NNNN.npz`, `signals/episode_NNNN.npz` | the shards' files, hard links under the plan-slot name (NNNN = slot = merged episode index) |
| `journal.jsonl` | every shard's journal lines, in slot order (rejected attempts included) |
| `plan.json`, `provenance.json`, `substitutions.json` | the plan of record, `contract.provenance()` at merge time, slot -> substitute scene `r` for slots admitted on a substitute |
| `merge.json` | `verify`'s summary (episodes, frames, shards, videos verified) and the shard folder names |
| `validation.json` | `validate_dataset`'s summary (counts per split, kind, distractor count, stratum, region; substituted slots) |
| `rejections.json` | `validate.rejection_report`: attempts and rejections per kind, object, height stratum, distractor count and start region, each with its reasons |
| `seal.json` | `fingerprint` (sha256 over every file of the root but the seal, JSON files in canonical form), `provenance_sha256`, `plan_sha256`, `substitutions_sha256`, `image`, `episodes` |

The merge runs in the robosuite image and needs the shards and the new root on **one mount** (hard links), so mount the output folder once. From
a clean detached worktree `$WT` at the collection commit (a worktree's `outputs/gen_g2_data` mount point must exist: `mkdir -p $WT/outputs/gen_g2_data`);
the collection's shards are `$MAIN/outputs/gen_g2_data/<RUN>_shards`, so the merged root is named `<RUN>`:

```
docker run --rm --name g2-merge --runtime runc --network none --read-only --user "$(id -u):$(id -g)" \
  --ulimit nofile=65536:65536 --tmpfs /tmp:rw,size=16g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -e NUMBA_CACHE_DIR=/tmp/numba \
  -v "$WT:/vla:ro" -v "$MAIN/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$MAIN/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -v "$MAIN/outputs/vla_inputs_signals:/vla/outputs/vla_inputs_signals:ro" -v "$MAIN/.cache/gen_textures:/vla/.cache/gen_textures:ro" \
  -v "$MAIN/outputs/gen_g2_data:/vla/outputs/gen_g2_data:rw" -w /vla --entrypoint python vla-robosuite:1.5.2-mj3.4.0 \
  -m experiments.gen_g2_data.merge merge --shards-dir /vla/outputs/gen_g2_data/<RUN>_shards --run <RUN>
```

`validate`, `seal` and `verify` take the same flags with the matching arguments of the table above (`verify` also runs in the admission
image). Disk: the shards (about 15 GB) and the merged root coexist (about 30 GB at the peak); deleting the shards afterwards is the user's decision.
`tests/test_merge.py` builds real shards of different lengths through `Committer`, merges them and damages the result one thing at a time; the
1,200-slot `validate_dataset` and the seal of a real collection are not run by any test (`finish` takes the validator as a parameter and is tested with a stand-in).

**Tests.** `tests/`, from the repository mounted read-only at `/vla`; flags as in [docs/OPERATIONS.md](../../docs/OPERATIONS.md). Three
modules build the robosuite scene and run **only in the robosuite image** (`vla-robosuite:1.5.2-mj3.4.0`, MuJoCo 3.4.0): `test_episode`,
`test_expert` and `test_gate_sim` (one real noise attempt with and without sigma, the hand from qpos, a rendered strip). In any other image they skip with a message saying so; in the robosuite image nothing skips, and a missing mount fails.
The others run in both images:

| module | image | read-only mounts it needs (a missing one fails, never skips) |
|---|---|---|
| `test_episode` | robosuite | `outputs/gen_g1_data`, `outputs/props_p2_data`, `outputs/vla_inputs_signals`, `.cache/gen_textures` |
| `test_expert` | robosuite | `outputs/gen_g1_data`, `.cache/gen_textures` |
| `test_gate_sim` | robosuite | `.cache/gen_textures` |
| `test_contract` | either | `outputs/gen_g1_data`, `outputs/props_p2_data` |
| `test_plan` | either | `outputs/props_p2_data` (M0's forbidden set reads it) |
| `test_disturb`, `test_record`, `test_validate`, `test_fork_hygiene`, `test_gate`, `test_sheet`, `test_merge` | either | none |

G0's plan is rebuilt from `gen_eval.plan`, so no `outputs/gen_g0` mount is needed. Admission image (the three robosuite modules skip; 204 tests, `OK (skipped=3)`, 339 s measured):

```
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$PWD/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -w /vla --entrypoint python \
  sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests
```

Robosuite image (all modules, about 16 minutes (979 s measured on a loaded machine, 242 tests, no skips); `NUMBA_CACHE_DIR` as for every robosuite run, the four mounts of the table's `test_episode` row):

```
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -e NUMBA_CACHE_DIR=/tmp/numba -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$PWD/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -v "$PWD/outputs/vla_inputs_signals:/vla/outputs/vla_inputs_signals:ro" -v "$PWD/.cache/gen_textures:/vla/.cache/gen_textures:ro" \
  -w /vla --entrypoint python vla-robosuite:1.5.2-mj3.4.0 \
  -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests
```

The three robosuite-only modules (`test_episode`, `test_expert`, `test_gate_sim`) skip when `mujoco.__version__` differs from `record.MUJOCO_VERSION` (3.4.0), so a robosuite-image run that reports `skipped=3` means the image's MuJoCo no longer matches that pin and must be investigated, not accepted.

From a worktree, whose `outputs/` and `.cache/` are empty, take those sources from the main checkout instead of `$PWD`.
