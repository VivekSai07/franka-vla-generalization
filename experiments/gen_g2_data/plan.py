"""G2 collection plan: 1,200 recovery slots (480 `drop`, 480 `move`, 240 DART `noise`; 1,080 train / 120 validation) and 240 expert-gate
attempts (96 / 96 / 48). Pure; admission image.

Every slot is one P2 instruction cell and one randomized scene drawn exactly as G1 draws it (C1): G1's pure scene helpers (`_light`,
`_surfaces`, `_kinds`, `_place`) and its ranges are imported read-only from the frozen `gen_g1_data.plan`; the seeded parts (streams, decks,
home jitter, the scene body that consumes the stream) are forked here so every draw comes from G2's version and master seed. Balance is by
construction per kind (shuffled decks of cells, distractor counts, five table-height strata and the start region); within a kind the first
90% of the shuffled deck is train and the rest validation (G1's 90/10). Each slot also carries its kind and the recovery parameters drawn
by `recovery_params` from its own stream (C3, C4, U1).

Spec: docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md (C1, C3, C4, C7, U1, U3, U9).
"""
import hashlib
import math

import numpy as np

from experiments.gen_g1_data import plan as g1
from experiments.gen_scene import pools
from experiments.gen_scene.conditions import Condition
from experiments.props_scene import constants as psc

VERSION = "gen_g2_v1"
NAMESPACE = "gen:g2"
GATE_NAMESPACE = f"{NAMESPACE}:gate"
MASTER = 20261207
SPEC = "docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md"
PLAN_DOC = "docs/superpowers/plans/2026-12-07-g2-recovery-data.md"

KINDS = ("drop", "move", "noise")
PER_KIND = {"drop": 480, "move": 480, "noise": 240}
TRAIN_PER_KIND = {"drop": 432, "move": 432, "noise": 216}
GATE = {"drop": 96, "move": 96, "noise": 48}
TRAIN_COUNT = sum(TRAIN_PER_KIND.values())
ADMIT_COUNT = sum(PER_KIND.values())
VALIDATION_COUNT = ADMIT_COUNT - TRAIN_COUNT
GATE_ATTEMPTS = sum(GATE.values())
MAX_TICKS = 1200               # C2: G0's disturbance limit
MAX_RECOVERIES = 2

OBJECTS = g1.OBJECTS
SLOTS = g1.SLOTS
TRAINED_CELLS = g1.TRAINED_CELLS
HELD_OUT_PAIRS = g1.HELD_OUT_PAIRS
COUNT_WEIGHTS = g1.COUNT_WEIGHTS
TABLE_OFFSET_M = g1.TABLE_OFFSET_M
QUINTILES = g1.QUINTILES
BIN_SHIFT_M = g1.BIN_SHIFT_M
OUTER_SHARE = g1.OUTER_SHARE
HOME_JITTER_DEG_MAX = g1.HOME_JITTER_DEG_MAX

# C3 / U1: `drop` release height and forced-open ticks; G0's test values (5 cm, 10 ticks) are excluded, not avoided by range.
HEIGHTS = "fallback"           # U1 applied 2026-12-11: the drop pilot's topple share was 22/96 = 22.9% < 25%; the plan digest is re-pinned below
DROP_HEIGHT_M = (0.03, 0.12)
U1_FALLBACK = (0.03, 0.15)
DROP_HEIGHT_EXCLUDED_M = (0.045, 0.055)
DROP_TICKS = tuple(d for d in range(5, 16) if d != 10)
# C3: `move` trigger distance and teleport distance (G0's: 6 cm, 8 cm), direction uniform.
MOVE_TRIGGER_M = (0.03, 0.10)
MOVE_TRIGGER_EXCLUDED_M = (0.055, 0.065)
MOVE_DISTANCE_M = (0.04, 0.12)
MOVE_DISTANCE_EXCLUDED_M = (0.075, 0.085)
# C4 / U9: DART bursts. `bursts` is a list of [gap, length]: a burst starts after `gap` noise-phase ticks counted from the end of the
# previous burst (the first from the episode's first noise-phase tick) and lasts `length` ticks. Enough pairs to outlast MAX_TICKS.
NOISE_SIGMA_RAD = (0.01, 0.03)
BURST_TICKS = (5, 15)
BURST_GAP_TICKS = (30, 60)
BURSTS = math.ceil(MAX_TICKS / (BURST_GAP_TICKS[0] + BURST_TICKS[0]))

PLAN_SHA256 = "e8ca698fdf2dfdc40ae88fcbb59d709479ca4dae1aebe79ce53bb302133b99b7"  # re-pinned 2026-12-11 (U1 height fallback); first pinned 2026-12-07 as b2f0a0ae…; test_plan


def digest(value):
    return g1.digest(value)


def seed(identity):
    return int.from_bytes(hashlib.sha256(f"{VERSION}:{MASTER}:{identity}".encode()).digest()[:4], "big")


def _stream(identity, seeds=None):
    value = seed(identity)
    if seeds is not None:
        seeds[identity] = value
    return np.random.RandomState(value)


def _u(rng, low, high):
    return float(low + (high - low) * rng.uniform())


def _outside(rng, interval, excluded):
    """U[interval] with `excluded` (closed) cut out, by redraw."""
    while True:
        value = _u(rng, *interval)
        if not excluded[0] <= value <= excluded[1]:
            return value


def _shuffled(cards, identity, seeds):
    order = _stream(identity, seeds).permutation(len(cards))
    return [cards[i] for i in order]


def _jitter(identity, seeds=None):
    rng = _stream(f"{identity}:home", seeds)
    return [_u(rng, -HOME_JITTER_DEG_MAX, HOME_JITTER_DEG_MAX) for _ in range(7)]


def _whole(total, parts, what):
    if total % parts:
        raise ValueError(f"{total} slots do not split into whole {what}")
    return total // parts


quintile_of = g1.quintile_of
count_deck = g1.count_deck
instruction = g1.instruction


def drop_heights():
    if HEIGHTS == "base":
        return DROP_HEIGHT_M
    if HEIGHTS == "fallback":
        return U1_FALLBACK
    raise ValueError(f"HEIGHTS must be 'base' or 'fallback', not {HEIGHTS!r}")


def recovery_params(kind, rng):
    """The recovery parameters of one episode. drop: {"h": release height above the start, m; "d": forced-open ticks};
    move: {"t": horizontal trigger distance, m; "D": teleport distance, m; "angle": teleport direction, rad in [0, 2 pi)};
    noise: {"sigma": per-joint offset std, rad; "bursts": [[gap, length], ...] in ticks}."""
    if kind == "drop":
        return {"h": _outside(rng, drop_heights(), DROP_HEIGHT_EXCLUDED_M), "d": int(DROP_TICKS[rng.randint(len(DROP_TICKS))])}
    if kind == "move":
        return {"t": _outside(rng, MOVE_TRIGGER_M, MOVE_TRIGGER_EXCLUDED_M), "D": _outside(rng, MOVE_DISTANCE_M, MOVE_DISTANCE_EXCLUDED_M),
                "angle": _u(rng, 0.0, 2 * math.pi)}
    if kind == "noise":
        sigma = _u(rng, *NOISE_SIGMA_RAD)
        bursts = [[int(rng.randint(BURST_GAP_TICKS[0], BURST_GAP_TICKS[1] + 1)), int(rng.randint(BURST_TICKS[0], BURST_TICKS[1] + 1))]
                  for _ in range(BURSTS)]
        return {"sigma": sigma, "bursts": bursts}
    raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")


# --- one randomized scene (G1's draw, G2's stream) ------------------------------------------------------------------------

def draw_scene(identity, stratum, manifest=None):
    """The scene body of one slot, exactly G1's `draw_scene` but seeded from G2's stream `identity`."""
    obj, bin_colour, blue_slot = stratum["cell"]
    rng = _stream(f"{identity}:scene")
    light = g1._light(rng)
    surfaces = g1._surfaces(rng, manifest)
    low, high = TABLE_OFFSET_M
    width = (high - low) / QUINTILES
    offset = float(low + (stratum["quintile"] + rng.uniform()) * width)
    shift = _u(rng, *BIN_SHIFT_M)
    props, primitives = g1._kinds(rng, obj, stratum["distractor_count"])
    start, poses, restarts = g1._place(rng, obj, stratum["region"], shift, props, primitives)
    prop_poses, primitive_poses = poses[:len(props)], poses[len(props):]
    condition = Condition(axis="randomized", level="train", pool="train", **light, **surfaces, table_offset_m=offset,
                          bin_shift_m=shift, primitives=tuple((s, c, *pose) for (s, c), pose in zip(primitives, primitive_poses))).check(manifest)
    return dict(object=obj, bin=bin_colour, blue_slot=blue_slot, cell=list(stratum["cell"]),
                distractor_count=stratum["distractor_count"], prop_distractors=len(props), primitive_count=len(primitives),
                quintile=stratum["quintile"], region=stratum["region"], instruction=instruction(obj, bin_colour), start=list(start),
                distractors=[{"object": n, "pose": list(q)} for n, q in zip(props, prop_poses)], layout_draws=restarts,
                condition=condition.to_dict(), condition_sha256=condition.digest())


def condition_of(episode):
    return Condition.from_dict(episode["condition"])


def _episode(identity, kind, stratum, seeds, manifest):
    expert_seed = seed(f"{identity}:expert")
    seeds[f"{identity}:expert"] = expert_seed
    return dict(**draw_scene(identity, stratum, manifest), home_pose_jitter_deg=_jitter(identity, seeds), seed=expert_seed,
                kind=kind, params=recovery_params(kind, _stream(f"{identity}:params", seeds)))


def _strata(kind, seeds):
    """The cell, distractor count, quintile and start region of every slot of a kind, each from its own shuffled deck."""
    total = PER_KIND[kind]
    cells = _shuffled([c for c in TRAINED_CELLS for _ in range(_whole(total, len(TRAINED_CELLS), "cells"))], f"{kind}:cells", seeds)
    counts = _shuffled([n for n, k in count_deck(total).items() for _ in range(k)], f"{kind}:counts", seeds)
    quintiles = _shuffled([q for q in range(QUINTILES) for _ in range(_whole(total, QUINTILES, "quintiles"))], f"{kind}:quintiles", seeds)
    outer = total * OUTER_SHARE
    if abs(outer - round(outer)) > 1e-9:
        raise ValueError(f"{total} slots do not split into whole start regions")
    regions = _shuffled(["outer"] * round(outer) + ["p2"] * (total - round(outer)), f"{kind}:regions", seeds)
    return [dict(cell=cell, distractor_count=n, quintile=q, region=r) for cell, n, q, r in zip(cells, counts, quintiles, regions)]


def _slots(seeds, manifest):
    strata = {kind: _strata(kind, seeds) for kind in KINDS}
    episodes = []
    for split in ("train", "validation"):
        for kind in KINDS:
            rows = strata[kind][:TRAIN_PER_KIND[kind]] if split == "train" else strata[kind][TRAIN_PER_KIND[kind]:]
            for local, stratum in enumerate(rows):
                identity = f"{NAMESPACE}:{split}:{kind}:{local}"
                episodes.append(dict(episode_index=len(episodes), split=split, layout_id=f"{split}_{kind}_{local:04d}", identity=identity,
                                     **_episode(identity, kind, stratum, seeds, manifest)))
    return episodes


def _gate_quintiles():
    """{kind: [attempts per quintile]}: each kind's attempts split evenly, the remainders dealt in turn so the pooled gate has
    GATE_ATTEMPTS / QUINTILES per stratum (48 each)."""
    out, cursor = {}, 0
    for kind in KINDS:
        base, extra = divmod(GATE[kind], QUINTILES)
        row = [base] * QUINTILES
        for _ in range(extra):
            row[cursor % QUINTILES] += 1
            cursor += 1
        out[kind] = row
    return out


def _gate_strata(kind, per_quintile, seeds):
    """GATE[kind] attempts balanced on what the gate reports: equal per object (and per cell within an object), per distractor count,
    per quintile up to one, 30% outer."""
    total = GATE[kind]
    cells = []
    for obj in OBJECTS:
        own = [c for c in TRAINED_CELLS if c[0] == obj]
        cells += [own[i % len(own)] for i in range(_whole(total, len(OBJECTS), "objects"))]
    cells = _shuffled(cells, f"gate:{kind}:cells", seeds)
    counts = _shuffled([n for n in COUNT_WEIGHTS for _ in range(_whole(total, len(COUNT_WEIGHTS), "counts"))], f"gate:{kind}:counts", seeds)
    quintiles = _shuffled([q for q, k in enumerate(per_quintile) for _ in range(k)], f"gate:{kind}:quintiles", seeds)
    outer = round(total * OUTER_SHARE)
    regions = _shuffled(["outer"] * outer + ["p2"] * (total - outer), f"gate:{kind}:regions", seeds)
    return [dict(cell=cell, distractor_count=n, quintile=q, region=r) for cell, n, q, r in zip(cells, counts, quintiles, regions)]


def _gate(seeds, manifest):
    attempts = []
    for kind, per_quintile in _gate_quintiles().items():
        for local, stratum in enumerate(_gate_strata(kind, per_quintile, seeds)):
            identity = f"{GATE_NAMESPACE}:{kind}:{local}"
            attempts.append(dict(episode_index=len(attempts), split="gate", layout_id=f"gate_{kind}_{local:03d}", identity=identity,
                                 **_episode(identity, kind, stratum, seeds, manifest)))
    return attempts


def build(manifest=None) -> dict:
    seeds = {}
    episodes = _slots(seeds, manifest)
    gate = _gate(seeds, manifest)
    if len(set(seeds.values())) != len(seeds):
        raise ValueError("Seed collision; stop without redraw")
    return dict(
        version=VERSION, namespace=NAMESPACE, gate_namespace=GATE_NAMESPACE, master_seed=MASTER, rng="numpy.random.RandomState",
        rng_seeds=seeds, seed_derivation="SHA256(version:master:identity) first four bytes big endian",
        spec=SPEC, plan=PLAN_DOC, objects=list(OBJECTS), slots=list(SLOTS), trained_cells=[list(c) for c in TRAINED_CELLS],
        held_out_pairs=[list(x) for x in HELD_OUT_PAIRS], kinds=list(KINDS), per_kind=dict(PER_KIND), train_per_kind=dict(TRAIN_PER_KIND),
        gate=dict(GATE), max_ticks=MAX_TICKS, max_recoveries=MAX_RECOVERIES,
        ranges=dict(count_weights={str(n): w for n, w in COUNT_WEIGHTS.items()}, prop_share=g1.PROP_SHARE, diffuse=g1.DIFFUSE_SCALE,
                    specular=g1.SPECULAR_SCALE, ambient=g1.AMBIENT_SCALE, headlight=g1.HEADLIGHT_SCALE, tint=g1.TINT,
                    light_dir_share=g1.LIGHT_DIR_SHARE, elevation_deg=g1.ELEVATION_DEG, shadow_share=g1.SHADOW_SHARE,
                    texture_share=g1.TEXTURE_SHARE, table_offset_m=TABLE_OFFSET_M, quintiles=QUINTILES, bin_shift_m=BIN_SHIFT_M,
                    outer_share=OUTER_SHARE, home_jitter_deg_max=HOME_JITTER_DEG_MAX, region_x_m=g1.REGION_X_M,
                    start_y_m=psc.START_Y_M, distractor_region_x_m=g1.DISTRACTOR_REGION_X_M,
                    distractor_region_y_m=g1.DISTRACTOR_REGION_Y_M, texture_manifest_sha256=pools.manifest_digest(manifest),
                    heights=HEIGHTS, drop_height_m=drop_heights(), drop_height_excluded_m=DROP_HEIGHT_EXCLUDED_M,
                    drop_ticks=list(DROP_TICKS), move_trigger_m=MOVE_TRIGGER_M, move_trigger_excluded_m=MOVE_TRIGGER_EXCLUDED_M,
                    move_distance_m=MOVE_DISTANCE_M, move_distance_excluded_m=MOVE_DISTANCE_EXCLUDED_M,
                    noise_sigma_rad=NOISE_SIGMA_RAD, burst_ticks=BURST_TICKS, burst_gap_ticks=BURST_GAP_TICKS, bursts=BURSTS),
        episodes=episodes, train_ids=list(range(TRAIN_COUNT)), validation_ids=list(range(TRAIN_COUNT, ADMIT_COUNT)),
        gate_attempts=gate, attempts_per_layout=g1.ATTEMPTS_PER_LAYOUT, max_substitutions=g1.MAX_SUBSTITUTIONS, fps=30, state_dim=9,
        action_dim=8,
    )


ATTEMPTS_PER_LAYOUT = g1.ATTEMPTS_PER_LAYOUT
MAX_SUBSTITUTIONS = g1.MAX_SUBSTITUTIONS


def attempt_draw(episode, k):
    """Seed and home jitter for attempt k of a scene (G1's semantics); k=0 is the planned draw. Params, the move-angle and the noise
    streams are the scene's own and do not change with k."""
    if type(k) is not int or k < 0:
        raise ValueError("attempt index must be a non-negative integer")
    if k == 0:
        return {"seed": episode["seed"], "home_pose_jitter_deg": list(episode["home_pose_jitter_deg"])}
    prefix = f"{episode['identity']}:attempt:{k}"
    return {"seed": seed(f"{prefix}:expert"), "home_pose_jitter_deg": _jitter(prefix)}


def resample_start(episode, r):
    """The same slot (kind, cell, distractor count, quintile, region) with a freshly drawn scene and recovery parameters (same
    distributions, seeds derived from the substitute identity `<identity>:r<r>`); r=0 is the planned one."""
    if type(r) is not int or r < 0:
        raise ValueError("resample index must be a non-negative integer")
    if r == 0:
        return episode
    identity = f"{episode['identity']}:r{r}"
    stratum = dict(cell=tuple(episode["cell"]), distractor_count=episode["distractor_count"], quintile=episode["quintile"],
                   region=episode["region"])
    return {**episode, "layout_id": f"{episode['layout_id']}_r{r}", "identity": identity,
            **_episode(identity, episode["kind"], stratum, {}, None)}


def shard_slots(k, shards, total=ADMIT_COUNT):
    """Contiguous slot block of shard k; the blocks partition 0..total-1 in order (the first `total % shards` are one slot longer)."""
    if not 0 <= k < shards <= total:
        raise ValueError(f"shard {k} of {shards} does not partition {total} slots")
    size, extra = divmod(total, shards)
    first = k * size + min(k, extra)
    return list(range(first, first + size + (1 if k < extra else 0)))


def validate_plan(plan):
    if digest(plan) != digest(build()) or digest(plan) != PLAN_SHA256:
        raise ValueError("Noncanonical G2 plan; no count/seed/layout/parameter overrides")


def earlier_values():
    """Every identity, seed and pose of G1's whole plan (slots and gate) and of everything G1 was disjoint from (P2, the P2 re-test,
    M0, the pilot plan, G0's whole plan). Needs the sealed P2 data mounted (M0's `forbidden_values`)."""
    from experiments.gen_eval import plan as g0
    forbidden = g1.earlier_values()
    seeds, poses = set(forbidden["seeds"]), set(forbidden["poses"])
    identities = {layout["identity"] for layout in g0.make_plan()["layouts"].values()}
    earlier = g1.make_plan()
    seeds |= set(earlier["rng_seeds"].values())
    for e in (*earlier["episodes"], *earlier["gate_attempts"]):
        identities.add(e["identity"])
        seeds.add(e["seed"])
        poses.add(tuple(e["start"]))
        poses |= {tuple(d["pose"]) for d in e["distractors"]} | {tuple(x[2:]) for x in e["condition"]["primitives"]}
    return {"identities": identities, "seeds": seeds, "poses": poses}


def check_disjoint_from_earlier(plan, forbidden=None):
    """Raises ValueError if any slot or gate attempt shares an identity, seed or pose with an earlier plan, repeats one inside this
    plan, or sits in the wrong namespace (slots in `gen:g2` outside the gate namespace, gate attempts inside it)."""
    from experiments.gen_eval import plan as g0
    forbidden = forbidden if forbidden is not None else earlier_values()
    layouts = {e["layout_id"]: e for e in (*plan["episodes"], *plan["gate_attempts"])}
    if len(layouts) != len(plan["episodes"]) + len(plan["gate_attempts"]):
        raise ValueError("Layout id collision")
    g0.check_unique(layouts)
    g0.check_disjoint(layouts, forbidden)
    if len({e["identity"] for e in layouts.values()}) != len(layouts):
        raise ValueError("Identity collision")
    if any(e["identity"] in forbidden["identities"] for e in layouts.values()):
        raise ValueError("An identity of an earlier plan")
    if any(not e["identity"].startswith(f"{NAMESPACE}:") or e["identity"].startswith(f"{GATE_NAMESPACE}:") for e in plan["episodes"]):
        raise ValueError("A slot identity outside the gen:g2 namespace or inside its gate namespace")
    if any(not e["identity"].startswith(f"{GATE_NAMESPACE}:") for e in plan["gate_attempts"]):
        raise ValueError("A gate identity outside the gen:g2:gate namespace")
