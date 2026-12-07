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

Tests: `tests/`, admission image, from the repository mounted read-only at `/vla`, with two outputs mounted read-only:
`outputs/props_p2_data` (the sealed P2 data: P2's provenance and M0's forbidden values) and `outputs/gen_g1_data` (G1's provenance), without
which the contract and plan tests fail, never skip. G0's plan is rebuilt from `gen_eval.plan`, so no `outputs/gen_g0` mount is needed.
Flags as in [docs/OPERATIONS.md](../../docs/OPERATIONS.md):

```
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
  -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$PWD/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
  -w /vla --entrypoint python \
  sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests
```

From a worktree, whose `outputs/` is empty, take the `outputs/` sources from the main checkout instead of `$PWD`.
