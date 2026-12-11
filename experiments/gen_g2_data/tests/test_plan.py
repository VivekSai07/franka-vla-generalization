import ast
import copy
import math
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import numpy as np

from experiments.gen_g2_data import plan as p
from experiments.gen_g1_data import plan as g1
from experiments.gen_scene import levels, pools
from experiments.props_scene import constants as psc

PLAN = p.build()
EPISODES = PLAN["episodes"]
GATE = PLAN["gate_attempts"]
PACKAGE = Path(p.__file__).parent
SPLITS = {"drop": (432, 48), "move": (432, 48), "noise": (216, 24)}


def _items(e):
    """(name, pose) of the target, the prop distractors and the primitives of one slot."""
    return ([(e["object"], tuple(e["start"]))] + [(d["object"], tuple(d["pose"])) for d in e["distractors"]]
            + [(f"{s}_{c}", (x, y, yaw)) for s, c, x, y, yaw in p.condition_of(e).primitives])


def _kind(kind, rows=EPISODES):
    return [e for e in rows if e["kind"] == kind]


class CountsTests(unittest.TestCase):
    def test_sizes_indices_and_the_90_10_split_within_each_kind(self):
        self.assertEqual(len(EPISODES), 1200)
        self.assertEqual([e["episode_index"] for e in EPISODES], list(range(1200)))
        self.assertEqual(PLAN["train_ids"], list(range(1080)))
        self.assertEqual(PLAN["validation_ids"], list(range(1080, 1200)))
        self.assertEqual([e["split"] for e in EPISODES], ["train"] * 1080 + ["validation"] * 120)
        self.assertEqual(Counter(e["kind"] for e in EPISODES), {"drop": 480, "move": 480, "noise": 240})
        self.assertEqual(Counter((e["kind"], e["split"]) for e in EPISODES),
                         {(k, s): n for k, (tr, va) in SPLITS.items() for s, n in (("train", tr), ("validation", va))})

    def test_each_kind_has_g1s_cells_balanced_and_never_the_held_out_pairs(self):
        held = {("milk", "blue"), ("bread", "orange")}
        self.assertEqual({tuple(x) for x in p.HELD_OUT_PAIRS}, held)
        for kind, n in (("drop", 24), ("move", 24), ("noise", 12)):
            self.assertEqual(Counter(tuple(e["cell"]) for e in _kind(kind)), {c: n for c in g1.TRAINED_CELLS}, kind)
        self.assertFalse(any((e["object"], e["bin"]) in held for e in EPISODES + GATE))

    def test_distractor_count_quintile_and_region_decks_are_exact_per_kind(self):
        for kind, n in (("drop", 480), ("move", 480), ("noise", 240)):
            rows = _kind(kind)
            self.assertEqual(Counter(e["distractor_count"] for e in rows),
                             {c: round(n * w) for c, w in {0: 0.05, 1: 0.15, 2: 0.25, 3: 0.25, 4: 0.20, 5: 0.10}.items()}, kind)
            self.assertEqual(Counter(e["quintile"] for e in rows), {q: n // 5 for q in range(5)}, kind)
            self.assertEqual(Counter(e["region"] for e in rows), {"outer": round(n * 0.3), "p2": n - round(n * 0.3)}, kind)

    def test_slots_carry_g1s_episode_fields_plus_kind_and_params(self):
        g1_fields = set(g1.make_plan()["episodes"][0])
        for e in EPISODES + GATE:
            self.assertTrue(g1_fields <= set(e), g1_fields - set(e))
            self.assertIn(e["kind"], p.KINDS)
            self.assertEqual(set(e["params"]), {"drop": {"h", "d"}, "move": {"t", "D", "angle"}, "noise": {"sigma", "bursts"}}[e["kind"]])

    def test_counts_quintiles_and_instructions_are_what_the_slot_contains(self):
        for e in EPISODES + GATE:
            c = p.condition_of(e)
            self.assertEqual(e["distractor_count"], len(e["distractors"]) + len(c.primitives))
            self.assertEqual(p.quintile_of(c.table_offset_m), e["quintile"])
            self.assertEqual(e["instruction"], f"put the {e['object']} in the {e['bin']} bin")
            self.assertEqual(c.digest(), e["condition_sha256"])


class SceneTests(unittest.TestCase):
    def test_every_condition_is_train_pool_and_every_value_in_g1s_range(self):
        for e in EPISODES + GATE:
            c = p.condition_of(e)
            self.assertEqual(c.pool, "train")
            c.check()
            for value, (low, high) in ((c.light_diffuse_scale, g1.DIFFUSE_SCALE), (c.light_specular_scale, g1.SPECULAR_SCALE),
                                       (c.ambient_scale, g1.AMBIENT_SCALE), (c.headlight_scale, g1.HEADLIGHT_SCALE),
                                       (c.table_offset_m, g1.TABLE_OFFSET_M), (c.bin_shift_m, g1.BIN_SHIFT_M),
                                       *((t, g1.TINT) for t in c.tint)):
                self.assertTrue(low <= value <= high, (e["layout_id"], value, low, high))
            self.assertTrue(c.start is None and not c.extra_props and c.disturbance == "none" and c.move_to is None)
            self.assertTrue(all(abs(j) <= 10.0 for j in e["home_pose_jitter_deg"]))

    def test_every_slot_is_spaced_and_starts_in_its_region(self):
        for e in EPISODES + GATE:
            self.assertTrue(levels.spaced(_items(e), p.condition_of(e).bin_shift_m), e["layout_id"])
            x, y, _ = e["start"]
            low, high = psc.START_X_M if e["region"] == "p2" else levels.OUTER_START_X_M
            self.assertTrue(low <= x <= high and psc.START_Y_M[0] <= y <= psc.START_Y_M[1], e["layout_id"])

    def test_the_scene_is_g1s_draw_under_g2s_seed(self):
        """Same stratum, same rng stream: G2's draw equals G1's sampler fed the same stream (the scene mapping is G1's exactly)."""
        for e in (EPISODES[17], EPISODES[700], GATE[200]):
            stratum = dict(cell=tuple(e["cell"]), distractor_count=e["distractor_count"], quintile=e["quintile"], region=e["region"])
            with mock.patch.object(g1, "seed", p.seed):
                self.assertEqual(g1.draw_scene(e["identity"], stratum), p.draw_scene(e["identity"], stratum))


class TestPoolTests(unittest.TestCase):
    def test_the_plan_never_reads_a_test_pool(self):
        forbidden = ("test", "B")

        class Tripwire:
            """Stands in for a test pool: any read of its contents raises (iteration, indexing, membership, len, any method)."""
            def __init__(self, key):
                object.__setattr__(self, "key", key)

            def _read(self, *args, **kwargs):
                raise AssertionError(f"test pool {self.key!r} read")

            __iter__ = __getitem__ = __contains__ = __len__ = _read

            def __getattr__(self, name):
                return self._read

        class Guarded(dict):
            """The test pools are stored as tripwires, so a value reached by iteration, .items(), .values() or a dict copy raises the
            moment it is read; indexing or .get() of a test pool's key raises at once. Walking past a test pool without reading it (the
            engine's shape lookup stops at pool A) does not."""
            def __init__(self, source):
                super().__init__({k: Tripwire(k) if k in forbidden else v for k, v in source.items()})

            def __getitem__(self, key):
                if key in forbidden:
                    raise AssertionError(f"test pool {key!r} read")
                return dict.__getitem__(self, key)

            def get(self, key, default=None):
                if key in forbidden:
                    raise AssertionError(f"test pool {key!r} read by get")
                return dict.get(self, key, default)

        real = pools.pools
        a_shape = next(iter(pools.PRIMITIVE_SHAPES["A"]))
        b_shape = next(s for s in pools.PRIMITIVE_SHAPES["B"] if s not in pools.PRIMITIVE_SHAPES["A"])
        guarded = lambda manifest=None: Guarded({s: Guarded(v) for s, v in real(manifest).items()})
        with mock.patch.object(pools, "pools", guarded), \
                mock.patch.object(pools, "PRIMITIVE_SHAPES", Guarded(pools.PRIMITIVE_SHAPES)), \
                mock.patch.object(pools, "PRIMITIVE_COLOURS", Guarded(pools.PRIMITIVE_COLOURS)):
            self.assertEqual(p.digest(p.build()), p.digest(PLAN))
            table = pools.pools()["table"]
            for read in (lambda: table["test"], lambda: table.get("test"),
                         lambda: [list(v) for v in table.values()], lambda: [len(v) for _, v in table.items()],
                         lambda: [table[k] for k in table], lambda: [list(v) for v in dict(table).values()],
                         lambda: [c for t in pools.PRIMITIVE_COLOURS.values() for c in t], lambda: pools.PRIMITIVE_COLOURS.get("B"),
                         lambda: pools.primitive_extent(b_shape)):
                with self.assertRaises(AssertionError):   # the guard does see every kind of read
                    read()
            pools.primitive_extent(a_shape)   # walking past pool B without reading it is no read

    def test_the_package_never_names_a_test_pool(self):
        for path in sorted(PACKAGE.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, ast.Constant) and node.value in ("test", "B"):
                    self.fail(f"{path.name}:{node.lineno} names the test pool or primitive pool B")
                if isinstance(node, ast.Attribute) and node.attr in ("TEST_EVERY", "TEST_REMAINDER"):
                    self.fail(f"{path.name}:{node.lineno} touches the split rule")


def _draws(kind, n=4000, seed=7):
    rng = np.random.RandomState(seed)
    return [p.recovery_params(kind, rng) for _ in range(n)]


class RecoveryParamTests(unittest.TestCase):
    def _check_drop(self, rows, high):
        for q in rows:
            self.assertTrue(0.03 <= q["h"] <= high and not 0.045 <= q["h"] <= 0.055, q)
            self.assertIs(type(q["d"]), int)
            self.assertIn(q["d"], set(range(5, 16)) - {10})

    def test_drop_heights_and_durations(self):
        rows = _draws("drop")
        self._check_drop(rows, 0.15)
        hs = [q["h"] for q in rows]
        self.assertLess(min(hs), 0.035)
        self.assertGreater(max(hs), 0.145)
        self.assertTrue(any(0.04 < h < 0.045 for h in hs) and any(0.055 < h < 0.06 for h in hs))
        self.assertEqual({q["d"] for q in rows}, set(range(5, 16)) - {10})
        planned = [e["params"] for e in _kind("drop", EPISODES + GATE)]
        self._check_drop(planned, 0.15)
        self.assertGreater(max(q["h"] for q in planned), 0.12)   # the planned slots do use the widened range
        self.assertEqual({q["d"] for q in planned}, set(range(5, 16)) - {10})

    def test_move_trigger_distance_and_uniform_direction(self):
        rows = _draws("move") + [e["params"] for e in _kind("move", EPISODES + GATE)]
        for q in rows:
            self.assertTrue(0.03 <= q["t"] <= 0.10 and not 0.055 <= q["t"] <= 0.065, q)
            self.assertTrue(0.04 <= q["D"] <= 0.12 and not 0.075 <= q["D"] <= 0.085, q)
            self.assertTrue(0.0 <= q["angle"] < 2 * math.pi, q)
        for key, low, high in (("t", 0.03, 0.10), ("D", 0.04, 0.12)):
            values = [q[key] for q in rows]
            self.assertLess(min(values), low + 0.005)
            self.assertGreater(max(values), high - 0.005)
        quadrants = Counter(int(q["angle"] // (math.pi / 2)) for q in rows)
        self.assertEqual(set(quadrants), {0, 1, 2, 3})
        self.assertTrue(all(0.22 < n / len(rows) < 0.28 for n in quadrants.values()), quadrants)

    def test_noise_sigma_bursts_and_gaps(self):
        rows = _draws("noise", 1000) + [e["params"] for e in _kind("noise", EPISODES + GATE)]
        for q in rows:
            self.assertTrue(0.01 <= q["sigma"] <= 0.03, q["sigma"])
            for gap, length in q["bursts"]:
                self.assertIs(type(gap), int)
                self.assertIs(type(length), int)
                self.assertTrue(30 <= gap <= 60 and 5 <= length <= 15, (gap, length))
            self.assertGreaterEqual(sum(g + n for g, n in q["bursts"]), p.MAX_TICKS)   # enough bursts for any episode
        self.assertEqual({n for q in rows for _, n in q["bursts"]}, set(range(5, 16)))
        self.assertEqual({g for q in rows for g, _ in q["bursts"]}, set(range(30, 61)))
        sigmas = [q["sigma"] for q in rows]
        self.assertLess(min(sigmas), 0.011)
        self.assertGreater(max(sigmas), 0.029)

    def test_draws_are_deterministic_and_an_unknown_kind_is_refused(self):
        self.assertEqual(_draws("move", 50), _draws("move", 50))
        with self.assertRaises(ValueError):
            p.recovery_params("push", np.random.RandomState(0))

    def test_the_u1_fallback_was_applied_on_2026_12_11_and_the_base_range_stays_documented(self):
        self.assertEqual(p.HEIGHTS, "fallback")
        self.assertEqual(p.U1_FALLBACK, (0.03, 0.15))
        self.assertEqual(p.DROP_HEIGHT_M, (0.03, 0.12))   # the base range, kept as the record of what the pilot ran
        self.assertEqual(PLAN["ranges"]["heights"], "fallback")
        self.assertEqual(PLAN["ranges"]["drop_height_m"], (0.03, 0.15))
        rows = _draws("drop")
        self._check_drop(rows, 0.15)
        self.assertGreater(max(q["h"] for q in rows), 0.14)
        with mock.patch.object(p, "HEIGHTS", "base"):
            rows = _draws("drop")
            self._check_drop(rows, 0.12)
            self.assertLessEqual(max(q["h"] for q in rows), 0.12)
            self.assertNotEqual(p.digest(p.build()), p.PLAN_SHA256)
        with mock.patch.object(p, "HEIGHTS", "wide"), self.assertRaises(ValueError):
            _draws("drop", 1)


class GateAttemptTests(unittest.TestCase):
    def test_the_gate_is_96_drop_96_move_48_noise_balanced_on_what_it_reports(self):
        self.assertEqual(Counter(g["kind"] for g in GATE), {"drop": 96, "move": 96, "noise": 48})
        self.assertEqual([g["episode_index"] for g in GATE], list(range(240)))
        self.assertTrue(all(g["split"] == "gate" for g in GATE))
        self.assertEqual(Counter(g["object"] for g in GATE), {o: 40 for o in p.OBJECTS})
        self.assertEqual(Counter(g["quintile"] for g in GATE), {q: 48 for q in range(5)})
        for kind, n in (("drop", 96), ("move", 96), ("noise", 48)):
            rows = _kind(kind, GATE)
            self.assertEqual(Counter(g["object"] for g in rows), {o: n // 6 for o in p.OBJECTS}, kind)
            self.assertEqual(Counter(g["distractor_count"] for g in rows), {c: n // 6 for c in range(6)}, kind)
            per_quintile = Counter(g["quintile"] for g in rows).values()
            self.assertLessEqual(max(per_quintile) - min(per_quintile), 1, kind)
            self.assertEqual(Counter(g["region"] for g in rows)["outer"], round(n * 0.3))
            for obj in p.OBJECTS:
                cells = Counter(tuple(g["cell"]) for g in rows if g["object"] == obj)
                self.assertEqual(set(cells), {c for c in g1.TRAINED_CELLS if c[0] == obj})
                self.assertEqual(len(set(cells.values())), 1, (kind, obj, cells))

    def test_gate_attempts_are_in_the_gate_namespace_and_not_collected_slots(self):
        self.assertTrue(all(g["identity"].startswith("gen:g2:gate:") for g in GATE))
        self.assertFalse(any(e["identity"].startswith("gen:g2:gate") for e in EPISODES))
        self.assertFalse({g["seed"] for g in GATE} & {e["seed"] for e in EPISODES})
        self.assertFalse({tuple(g["start"]) for g in GATE} & {tuple(e["start"]) for e in EPISODES})


class AttemptTests(unittest.TestCase):
    """Retries (G1's semantics): attempt k of a scene redraws the expert seed and the home jitter only; substitute scene r redraws the
    scene and the recovery parameters inside the slot's stratum and kind (controller ruling: params fixed per slot across attempts)."""

    def test_attempt_zero_is_the_planned_draw_and_later_ones_redraw_seed_and_jitter(self):
        e = EPISODES[17]
        self.assertEqual(p.attempt_draw(e, 0), {"seed": e["seed"], "home_pose_jitter_deg": e["home_pose_jitter_deg"]})
        draws = [p.attempt_draw(e, k) for k in range(3)]
        self.assertEqual(len({d["seed"] for d in draws}), 3)
        self.assertEqual(len({tuple(d["home_pose_jitter_deg"]) for d in draws}), 3)
        self.assertEqual(draws[2], p.attempt_draw(e, 2))
        self.assertTrue(all(abs(v) <= p.HOME_JITTER_DEG_MAX and len(d["home_pose_jitter_deg"]) == 7
                            for d in draws for v in d["home_pose_jitter_deg"]))
        self.assertFalse({d["seed"] for d in draws[1:]} & set(PLAN["rng_seeds"].values()))
        for bad in (-1, 1.0, True):
            with self.assertRaises(ValueError):
                p.attempt_draw(e, bad)

    def test_a_substitute_redraws_scene_and_params_inside_the_stratum_and_kind(self):
        for e in (_kind("drop")[3], _kind("move")[5], _kind("noise")[7], GATE[100]):
            self.assertIs(p.resample_start(e, 0), e)
            s = p.resample_start(e, 2)
            for key in ("episode_index", "split", "kind", "cell", "distractor_count", "quintile", "region", "object", "bin", "instruction"):
                self.assertEqual(s[key], e[key], key)
            self.assertEqual((s["identity"], s["layout_id"]), (f"{e['identity']}:r2", f"{e['layout_id']}_r2"))
            self.assertNotEqual(s["start"], e["start"])
            self.assertNotEqual(s["condition_sha256"], e["condition_sha256"])
            self.assertNotEqual(s["seed"], e["seed"])
            self.assertEqual(set(s["params"]), set(e["params"]))
            self.assertNotEqual(s["params"], e["params"])
            self.assertEqual(p.digest(s), p.digest(p.resample_start(e, 2)))
            self.assertEqual(s["condition"]["pool"], "train")
            self.assertEqual(len(s["distractors"]), s["prop_distractors"])
            self.assertEqual(p.quintile_of(s["condition"]["table_offset_m"]), s["quintile"])
            self.assertNotEqual(p.attempt_draw(s, 1)["seed"], p.attempt_draw(e, 1)["seed"])
        with self.assertRaises(ValueError):
            p.resample_start(EPISODES[0], -1)

    def test_every_scene_a_slot_may_try_is_distinct_valid_and_outside_the_plan(self):
        """The collector tries up to `record.MAX_SCENES_PER_SLOT` = 12 scenes per slot (r = 0..11), beyond the plan's MAX_SUBSTITUTIONS."""
        planned = {e["identity"] for e in PLAN["episodes"]} | {e["layout_id"] for e in PLAN["episodes"]}
        seeds = set(PLAN["rng_seeds"].values())
        for e in (PLAN["episodes"][62], _kind("move")[5], _kind("noise")[7]):
            scenes = [p.resample_start(e, r) for r in range(12)]
            self.assertEqual(len({s["identity"] for s in scenes}), 12)
            self.assertEqual(len({s["condition_sha256"] for s in scenes}), 12)
            self.assertEqual(len({s["seed"] for s in scenes}), 12)
            for r, s in enumerate(scenes[1:], 1):
                self.assertTrue(s["identity"].endswith(f":r{r}") and s["layout_id"].endswith(f"_r{r}"))
                self.assertNotIn(s["identity"], planned)
                self.assertNotIn(s["layout_id"], planned)
                self.assertNotIn(s["seed"], seeds)
                p.condition_of(s).check()
                self.assertEqual(s["condition"]["pool"], "train")

    def test_shards_are_sixteen_contiguous_blocks_of_the_1200_slots(self):
        blocks = [p.shard_slots(k, 16) for k in range(16)]
        self.assertEqual([len(b) for b in blocks], [75] * 16)
        self.assertEqual([s for b in blocks for s in b], list(range(1200)))
        with self.assertRaises(ValueError):
            p.shard_slots(16, 16)


class ReproducibilityTests(unittest.TestCase):
    def test_the_plan_is_byte_deterministic_and_pinned(self):
        self.assertEqual(p.digest(p.build()), p.digest(PLAN))
        self.assertEqual(p.digest(PLAN), p.PLAN_SHA256)
        p.validate_plan(PLAN)

    def test_a_noncanonical_plan_is_refused(self):
        for mutate in (lambda q: q["episodes"][0]["start"].__setitem__(0, q["episodes"][0]["start"][0] + 1e-9),
                       lambda q: q["episodes"][3]["params"].__setitem__("d", 10),
                       lambda q: q["ranges"].__setitem__("drop_height_m", [0.03, 0.12])):
            changed = copy.deepcopy(PLAN)
            mutate(changed)
            with self.assertRaises(ValueError):
                p.validate_plan(changed)

    def test_seeds_are_unique_and_the_namespace_is_g2(self):
        seeds = PLAN["rng_seeds"]
        self.assertEqual(len(set(seeds.values())), len(seeds))
        self.assertTrue(all(e["identity"].startswith("gen:g2:") for e in EPISODES + GATE))
        self.assertEqual(len({e["seed"] for e in EPISODES + GATE}), 1440)
        self.assertEqual((PLAN["namespace"], PLAN["master_seed"]), ("gen:g2", 20261207))
        self.assertEqual(PLAN["ranges"]["texture_manifest_sha256"], pools.manifest_digest())


class DisjointnessTests(unittest.TestCase):
    """Needs the sealed P2 data mounted at outputs/props_p2_data (M0's forbidden set reads it); it fails, never skips, without."""

    @classmethod
    def setUpClass(cls):
        cls.forbidden = p.earlier_values()
        cls.g1_plan = g1.make_plan()

    def test_no_slot_or_gate_attempt_shares_an_identity_seed_or_pose_with_g1_g0_or_an_earlier_plan(self):
        from experiments.gen_eval import plan as g0
        g1_rows = self.g1_plan["episodes"] + self.g1_plan["gate_attempts"]
        self.assertTrue({e["identity"] for e in g1_rows} <= self.forbidden["identities"])
        self.assertTrue({l["identity"] for l in g0.make_plan()["layouts"].values()} <= self.forbidden["identities"])
        self.assertTrue({e["seed"] for e in g1_rows} <= self.forbidden["seeds"])
        self.assertTrue({tuple(e["start"]) for e in g1_rows} <= self.forbidden["poses"])
        p.check_disjoint_from_earlier(PLAN, self.forbidden)

    def test_the_check_notices_a_shared_identity_pose_seed_a_repeat_and_a_namespace_breach(self):
        g1_episode = self.g1_plan["episodes"][0]
        for mutate in (lambda q: q["episodes"][5].__setitem__("seed", g1_episode["seed"]),
                       lambda q: q["episodes"][5].__setitem__("start", list(g1_episode["start"])),
                       lambda q: q["episodes"][5].__setitem__("identity", g1_episode["identity"]),
                       lambda q: q["gate_attempts"][1]["distractors"].append({"object": "can", "pose": list(g1_episode["start"])}),
                       lambda q: q["episodes"][7].__setitem__("start", list(q["episodes"][6]["start"])),
                       lambda q: q["episodes"][9].__setitem__("identity", "gen:g2:gate:drop:999"),
                       lambda q: q["gate_attempts"][2].__setitem__("identity", "gen:g2:train:drop:999")):
            changed = copy.deepcopy(PLAN)
            mutate(changed)
            with self.assertRaises(ValueError):
                p.check_disjoint_from_earlier(changed, self.forbidden)


if __name__ == "__main__":
    unittest.main()
