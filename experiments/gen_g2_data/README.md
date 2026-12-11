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
| `drop` | `h`: release height of the target above its start, m, U[0.03, 0.12] without [0.045, 0.055]; `d`: forced-open ticks, uniform on {5, ..., 15} \ {10} |
| `move` | `t`: horizontal grasp-centre-to-target trigger distance, m, U[0.03, 0.10] without [0.055, 0.065]; `D`: teleport distance, m, U[0.04, 0.12] without [0.075, 0.085]; `angle`: teleport direction, rad, U[0, 2 pi) |
| `noise` | `sigma`: per-joint offset standard deviation, rad, U[0.01, 0.03]; `bursts`: list of `[gap, length]` ticks, gap uniform on 30-60, length on 5-15 |

`bursts` reads in order: burst i starts after `gap` ticks spent in the noise phases (`approach`, `descend`, `lift`, `move`) counted from
the end of burst i-1 (burst 0: from the first noise-phase tick), and lasts `length` ticks. There are 35 pairs, more than any episode of
`MAX_TICKS` = 1,200 can use; unused pairs are ignored. The per-joint offsets themselves are drawn by the noise driver at collection.
`HEIGHTS = "base"`; U1's widening to `U1_FALLBACK` = [0.03, 0.15] (exclusion kept) is used only if `HEIGHTS = "fallback"`, set once
before collection if the `drop` pilot's topple share is under 25%, which changes and re-pins the plan digest.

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
scene and the draw) and `signals/episode_NNNN.npz` (S0's arrays); `validate.check_recorded_files` reads both back; `validate_dataset` calls it, and the merge module (Task 6, not yet written) will use it.

`record.py` runs one mode per container, `python -m experiments.gen_g2_data.record`:

| mode | what |
|---|---|
| `--gate DIR --shard k --shards n [--kind K]` | this worker's share (`attempts[k::n]`) of the gate attempts, filtered to `--kind` when given (`record.gate_shard`), first attempt only, unrendered; one JSONL row each in `DIR/gate_<kind or all>_<kk>.jsonl`; refuses to overwrite |
| `--pilot DIR --shard k --slots S ...` | the named slots into a scratch shard `DIR/shard_<kk>`; a slot that exhausts its attempts is skipped instead of stopping the shard |
| `--collect DIR --shard k [--shards N] [--resume]` | shard k of N (default 16, 75 slots each) into `DIR/shard_<kk>`: `plan.json`, `provenance.json`, `slots.json`, `journal.jsonl`, `dataset/`, `episodes/`, `signals/`, then `substitutions.json` and `done.json`; refuses an existing shard unless `--resume`, which also refuses a changed plan, provenance or slot list |
| `--status DIR` | admissions and rejections per shard, then totals and rejections by kind, object and reason |

A rejected attempt retries the same slot: attempt a uses scene r = a // 3 (r > 0 a substitute scene of the same slot, kind and stratum, with
its own recovery parameters) and expert draw k = a % 3; a slot that fails all 12 attempts stops the shard (`SlotExhausted`). The journal
line is written after the episode is committed, so it never claims an episode the dataset lacks. The rejection budget is **per shard**:
`REJECTION_BUDGET` = 60 rejected attempts over a shard's 75 slots (G1's 0.8 per slot); the 61st raises `BudgetExhausted`, also on resume
from a journal that already holds more. Every 5 admitted episodes the shard also checks the 60 GB disk floor and that `provenance()` is
unchanged. `--gate`, `--pilot` and `--collect` exit unless MuJoCo is 3.4.0 (the robosuite image). No collection has been run yet: the
scheduler is tested with a fake executor, the real path in `tests/test_episode.py`, and the argument parsing in `main` by no test.

**Tests.** `tests/`, from the repository mounted read-only at `/vla`; flags as in [docs/OPERATIONS.md](../../docs/OPERATIONS.md). Two
modules build the robosuite scene and run **only in the robosuite image** (`vla-robosuite:1.5.2-mj3.4.0`, MuJoCo 3.4.0): `test_episode` and
`test_expert`. In any other image they skip with a message saying so; in the robosuite image nothing skips, and a missing mount fails.
The others run in both images:

| module | image | read-only mounts it needs (a missing one fails, never skips) |
|---|---|---|
| `test_episode` | robosuite | `outputs/gen_g1_data`, `outputs/props_p2_data`, `outputs/vla_inputs_signals`, `.cache/gen_textures` |
| `test_expert` | robosuite | `outputs/gen_g1_data`, `.cache/gen_textures` |
| `test_contract` | either | `outputs/gen_g1_data`, `outputs/props_p2_data` |
| `test_plan` | either | `outputs/props_p2_data` (M0's forbidden set reads it) |
| `test_disturb`, `test_record`, `test_validate`, `test_fork_hygiene` | either | none |

G0's plan is rebuilt from `gen_eval.plan`, so no `outputs/gen_g0` mount is needed. Admission image (the two robosuite modules skip):

```
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$PWD/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -w /vla --entrypoint python \
  sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests
```

Robosuite image (all modules, about 10 minutes (575.8 s measured, 138 tests); `NUMBA_CACHE_DIR` as for every robosuite run, the four mounts of the table's `test_episode` row):

```
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -e NUMBA_CACHE_DIR=/tmp/numba -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$PWD/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -v "$PWD/outputs/vla_inputs_signals:/vla/outputs/vla_inputs_signals:ro" -v "$PWD/.cache/gen_textures:/vla/.cache/gen_textures:ro" \
  -w /vla --entrypoint python vla-robosuite:1.5.2-mj3.4.0 \
  -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests
```

The two robosuite-only modules (`test_episode`, `test_expert`) skip when `mujoco.__version__` differs from `record.MUJOCO_VERSION` (3.4.0), so a robosuite-image run that reports `skipped=2` means the image's MuJoCo no longer matches that pin and must be investigated, not accepted.

From a worktree, whose `outputs/` and `.cache/` are empty, take those sources from the main checkout instead of `$PWD`.
