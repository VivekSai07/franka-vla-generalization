# gen_g2_data — G2's recovery collection (1,200 episodes: 480 `drop`, 480 `move`, 240 DART noise)

Design: [G2 spec](../../docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md) (decisions G2-a..i, U1-U10, collection C1-C8),
[plan](../../docs/superpowers/plans/2026-12-07-g2-recovery-data.md). A fork of `experiments/gen_g1_data/` (sealed, never edited; its
pure scene helpers are imported read-only). The engine is `experiments/gen_scene/` (frozen by G0's core hash, imported read-only). Results
and the expert gate live in `docs/GEN_G2_COLLECTION_<date>.md`, not here: this README is hash-bound (`contract.provenance()`, which the
G2 seal will record) and cannot change after `--collect`.

| module | what | image |
|---|---|---|
| `plan.py` | 1,200 slots (1,080 train / 120 validation: `drop` 432/48, `move` 432/48, `noise` 216/24; P2's 10 trained instruction pairs x 2 sides, milk-blue and bread-orange never collected), their recovery parameters, and 240 expert-gate attempts (96 `drop`, 96 `move`, 48 `noise`), namespace `gen:g2` (gate `gen:g2:gate`), plan digest pinned in `PLAN_SHA256` | either |
| `contract.py` | images, shard count, output root, disk floor, `provenance()`; the live design documents are deliberately not bound (FAILURES #52) | either |

**Scenes (C1).** Each slot is one instruction cell and one scene drawn exactly as G1 draws it, from the **train** pools only, as a
`gen_scene.Condition(pool="train")`: lights, table/floor/wall textures, table height (five equal strata of -7 to +12 cm), bin shift,
target start (P2's region, or G0's outer ring for 30%), 0-5 distractors (props of the six and pool A primitives), and a +-10 degree home
pose. G1's ranges and its pure draw helpers are imported from `gen_g1_data.plan`; the seeded parts (streams, decks, home jitter) are
forked so every value is drawn from G2's seed (`SHA256(gen_g2_v1:20261207:identity)`). Balance is by construction per kind (shuffled
decks): cells 24/24/12 per cell, distractor counts at G1's weights (`drop` and `move` 24/72/120/120/96/48, `noise` 12/36/60/60/48/24),
height strata 96/96/48 each, start regions 70/30. Within a kind the first 90% of the shuffled deck is train and the rest validation, so
the decks are exact per kind, not per split. Identities `gen:g2:<split>:<kind>:<i>` are asserted disjoint from G1's plan, G0's plan and
every earlier plan (identity, seed and pose).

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

Tests: `tests/` (admission image, with the sealed P2 data, G1's data and G0's outputs mounted read-only; see
[docs/OPERATIONS.md](../../docs/OPERATIONS.md)).
