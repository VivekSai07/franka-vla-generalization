"""The pilot gate (C7) without a simulator: the five bars at and just below every boundary, the denominators, the topple share, the noise
deviation, determinism digests and the gate record. Runs in both images; the real path is `test_gate_sim`."""
import contextlib
import copy
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import disturb
from experiments.gen_g2_data import gate as g
from experiments.gen_g2_data import plan as p

PLAN = p.build()
ATTEMPTS = PLAN["gate_attempts"]
OBJECTS = list(p.OBJECTS)


def row(a, success=True, feasible=True, reason=None, toppled=False, fired=True, admitted=None):
    if reason is None:
        reason = "admitted" if success and feasible else ("infeasible_pose" if not feasible else "expert")
    return {"index": a["episode_index"], "layout_id": a["layout_id"], "identity": a["identity"], "kind": a["kind"], "params": a["params"],
            "object": a["object"], "quintile": a["quintile"], "admitted": (reason == "admitted") if admitted is None else admitted,
            "reason": reason, "expert_reason": "success" if success else "not_in_bin", "expert_success": success, "feasible": feasible,
            "fired": fired, "toppled": toppled, "frames": 600, "recoveries": 1}


def rows(failing=(), infeasible=(), reasons=None, toppled=(), fired_false=()):
    """All 240 attempts successful except: `failing` (indices that fail), `infeasible` (leave the denominator), `reasons` {index: reason}."""
    reasons = reasons or {}
    out = []
    for a in ATTEMPTS:
        i = a["episode_index"]
        if i in infeasible:
            out.append(row(a, success=False, feasible=False, toppled=i in toppled))
        elif i in failing:
            out.append(row(a, success=False, reason=reasons.get(i), toppled=i in toppled, fired=i not in fired_false))
        else:
            out.append(row(a, reason=reasons.get(i), toppled=i in toppled))
    return out


def choose(n, where=lambda a: True, kind_cap=None, object_cap=3, quintile_cap=4, skip=()):
    """`n` attempt indices satisfying `where`, spread so that no other bar is at risk (greedy, deterministic)."""
    kind_cap = kind_cap or {"drop": 4, "move": 4, "noise": 2}
    kinds, objects, quintiles, out = {}, {}, {}, []
    for a in ATTEMPTS:
        if len(out) == n:
            break
        if a["episode_index"] in skip or not where(a):
            continue
        k, o, q = a["kind"], a["object"], a["quintile"]
        if kinds.get(k, 0) >= kind_cap[k] or objects.get(o, 0) >= object_cap or (quintile_cap and quintiles.get(q, 0) >= quintile_cap):
            continue
        kinds[k], objects[o], quintiles[q] = kinds.get(k, 0) + 1, objects.get(o, 0) + 1, quintiles.get(q, 0) + 1
        out.append(a["episode_index"])
    assert len(out) == n, (n, len(out))
    return out


def bar_passes(v):
    return {**{name: all(t["pass"] for t in v[name].values()) for name in ("per_kind", "per_object", "per_quintile")},
            "noise_success": v["noise_success"]["pass"]}


def determinism_file(attempts=None, pid=1, digests=None):
    """A determinism file as `run_determinism` writes it: by default the planned 8 attempts."""
    attempts = attempts or g.determinism_attempts(ATTEMPTS)
    digests = digests or [hashlib.sha256(str(n).encode()).hexdigest() for n in range(len(attempts))]
    return {"attempts": [{"identity": a["identity"], "index": a["episode_index"], "kind": a["kind"], "digest": d}
                         for a, d in zip(attempts, digests)], "pid": pid}


NOISE_OK = [{"identity": "x", "dev": [0.02, 0.02, 0.02], "first_dev": 0.02, "unmeasured": 0, "timing_equal": True, "lengths_equal": True}]


class IntegerArithmetic(unittest.TestCase):
    def test_a_rate_passes_only_at_or_above_the_bar_in_exact_integers(self):
        self.assertTrue(g.meets(92, 96, 95))
        self.assertFalse(g.meets(91, 96, 95))
        self.assertTrue(g.meets(46, 48, 95))
        self.assertFalse(g.meets(45, 48, 95))
        self.assertTrue(g.meets(36, 40, 90))
        self.assertFalse(g.meets(35, 40, 90))
        self.assertTrue(g.meets(44, 48, 90))
        self.assertFalse(g.meets(43, 48, 90))

    def test_an_empty_denominator_passes_nothing(self):
        self.assertFalse(g.meets(0, 0, 90))


class PerKindBar(unittest.TestCase):
    def test_four_failures_of_96_pass_and_five_fail_for_drop_and_move(self):
        for kind in ("drop", "move"):
            ok = choose(4, lambda a: a["kind"] == kind)
            at = g.verdict(rows(failing=ok), NOISE_OK)
            self.assertEqual((at["per_kind"][kind]["success"], at["per_kind"][kind]["feasible"], at["per_kind"][kind]["pass"]), (92, 96, True))
            self.assertTrue(at["passed"], at)
            below = g.verdict(rows(failing=choose(5, lambda a: a["kind"] == kind, kind_cap={"drop": 5, "move": 5, "noise": 0})), NOISE_OK)
            self.assertEqual((below["per_kind"][kind]["success"], below["per_kind"][kind]["pass"]), (91, False))
            self.assertFalse(below["passed"])

    def test_two_failures_of_48_pass_and_three_fail_for_noise_and_the_noise_success_bar_agrees(self):
        two = g.verdict(rows(failing=choose(2, lambda a: a["kind"] == "noise")), NOISE_OK)
        self.assertEqual((two["per_kind"]["noise"]["success"], two["per_kind"]["noise"]["pass"], two["noise_success"]["pass"]), (46, True, True))
        three = g.verdict(rows(failing=choose(3, lambda a: a["kind"] == "noise", kind_cap={"drop": 0, "move": 0, "noise": 3})), NOISE_OK)
        self.assertEqual((three["per_kind"]["noise"]["success"], three["per_kind"]["noise"]["pass"], three["noise_success"]["pass"]),
                         (45, False, False))
        self.assertEqual((two["noise_success"]["success"], two["noise_success"]["feasible"]), (46, 48))

    def test_infeasible_rows_leave_the_denominator_and_never_count_as_failures(self):
        infeasible = choose(5, lambda a: a["kind"] == "drop", kind_cap={"drop": 5, "move": 0, "noise": 0})
        v = g.verdict(rows(infeasible=infeasible), NOISE_OK)
        self.assertEqual((v["per_kind"]["drop"]["success"], v["per_kind"]["drop"]["feasible"], v["per_kind"]["drop"]["pass"]), (91, 91, True))
        self.assertEqual(v["infeasible"], 5)
        self.assertEqual(v["counts"]["infeasible"]["by_kind"], {"drop": 5, "move": 0, "noise": 0})

    def test_the_boundary_moves_with_the_denominator(self):
        drop = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "drop"]
        infeasible = drop[:1]
        four = g.verdict(rows(infeasible=infeasible, failing=choose(4, lambda a: a["kind"] == "drop", skip=infeasible)), NOISE_OK)
        self.assertEqual((four["per_kind"]["drop"]["success"], four["per_kind"]["drop"]["feasible"], four["per_kind"]["drop"]["pass"]), (91, 95, True))
        five = g.verdict(rows(infeasible=infeasible, failing=choose(5, lambda a: a["kind"] == "drop", skip=infeasible,
                                                                     kind_cap={"drop": 5, "move": 0, "noise": 0})), NOISE_OK)
        self.assertEqual((five["per_kind"]["drop"]["success"], five["per_kind"]["drop"]["feasible"], five["per_kind"]["drop"]["pass"]), (90, 95, False))

    def test_not_fired_and_no_loss_rows_stay_in_the_denominator_under_their_own_success(self):
        drop = choose(5, lambda a: a["kind"] == "drop", kind_cap={"drop": 5, "move": 0, "noise": 0})
        failing_not_fired = g.verdict(rows(failing=drop, reasons={i: "not_fired" for i in drop}, fired_false=drop), NOISE_OK)
        self.assertEqual((failing_not_fired["per_kind"]["drop"]["feasible"], failing_not_fired["per_kind"]["drop"]["success"],
                          failing_not_fired["per_kind"]["drop"]["pass"]), (96, 91, False))
        self.assertEqual((failing_not_fired["not_fired"], failing_not_fired["per_kind"]["drop"]["not_fired"]), (5, 5))
        # a not_fired / no_loss row whose expert still succeeded is a success and is only reported
        successes = rows(reasons={i: "not_fired" if n % 2 else "no_loss" for n, i in enumerate(drop)})
        for r in successes:
            if r["reason"] in ("not_fired", "no_loss"):
                r["admitted"], r["expert_success"] = False, True
        v = g.verdict(successes, NOISE_OK)
        self.assertEqual((v["per_kind"]["drop"]["success"], v["per_kind"]["drop"]["feasible"], v["per_kind"]["drop"]["pass"]), (96, 96, True))
        self.assertEqual((v["not_fired"], v["counts"]["no_loss"]["total"], v["counts"]["no_loss"]["by_kind"]["drop"]), (2, 3, 3))
        self.assertEqual(v["yield"]["drop"], {"admitted": 91, "feasible": 96, "rate": 91 / 96})

    def test_a_kind_with_no_feasible_attempt_fails(self):
        v = g.verdict([r for r in rows() if r["kind"] != "move"], NOISE_OK)
        self.assertFalse(v["per_kind"]["move"]["pass"])


class PerObjectAndQuintileBars(unittest.TestCase):
    def test_per_object_boundary_is_36_of_40(self):
        for obj in OBJECTS:
            where = lambda a, o=obj: a["object"] == o
            at = g.verdict(rows(failing=choose(4, where, object_cap=4)), NOISE_OK)
            self.assertEqual((at["per_object"][obj]["success"], at["per_object"][obj]["feasible"], at["per_object"][obj]["pass"]), (36, 40, True))
            self.assertEqual(bar_passes(at), {"per_kind": True, "per_object": True, "per_quintile": True, "noise_success": True})
            below = g.verdict(rows(failing=choose(5, where, object_cap=5, kind_cap={"drop": 2, "move": 2, "noise": 1})), NOISE_OK)
            self.assertEqual((below["per_object"][obj]["success"], below["per_object"][obj]["pass"]), (35, False))
            self.assertEqual(bar_passes(below), {"per_kind": True, "per_object": False, "per_quintile": True, "noise_success": True})
            self.assertFalse(below["passed"])

    def test_per_quintile_boundary_is_44_of_48(self):
        for q in range(p.QUINTILES):
            where = lambda a, q=q: a["quintile"] == q
            at = g.verdict(rows(failing=choose(4, where)), NOISE_OK)
            self.assertEqual((at["per_quintile"][str(q)]["success"], at["per_quintile"][str(q)]["feasible"], at["per_quintile"][str(q)]["pass"]),
                             (44, 48, True))
            self.assertTrue(at["passed"])
            below = g.verdict(rows(failing=choose(5, where, kind_cap={"drop": 2, "move": 2, "noise": 1}, quintile_cap=5)), NOISE_OK)
            self.assertEqual((below["per_quintile"][str(q)]["success"], below["per_quintile"][str(q)]["pass"]), (43, False))
            self.assertEqual(bar_passes(below), {"per_kind": True, "per_object": True, "per_quintile": False, "noise_success": True})

    def test_object_and_quintile_pool_the_three_kinds(self):
        v = g.verdict(rows(), NOISE_OK)
        self.assertEqual({o: t["feasible"] for o, t in v["per_object"].items()}, {o: 40 for o in OBJECTS})
        self.assertEqual({q: t["feasible"] for q, t in v["per_quintile"].items()}, {str(q): 48 for q in range(p.QUINTILES)})

    def test_a_missing_planned_object_fails_the_gate_even_if_every_other_bar_passes(self):
        without = [r for r in rows() if r["object"] != OBJECTS[0]]
        v = g.verdict(without, NOISE_OK)
        self.assertEqual(len(v["per_object"]), len(OBJECTS) - 1)
        self.assertTrue(all(t["pass"] for t in v["per_object"].values()))
        self.assertFalse(v["passed"])
        self.assertTrue(g.verdict(rows(), NOISE_OK)["passed"])

    def test_counts_are_reported_per_object_beside_the_bar(self):
        obj = OBJECTS[0]
        picks = choose(2, lambda a: a["object"] == obj and a["kind"] == "drop")
        v = g.verdict(rows(infeasible=picks[:1], failing=picks[1:], reasons={picks[1]: "no_loss"}), NOISE_OK)
        self.assertEqual((v["per_object"][obj]["infeasible"], v["per_object"][obj]["no_loss"], v["per_object"][obj]["feasible"]), (1, 1, 39))
        self.assertEqual((v["counts"]["infeasible"]["by_object"][obj], v["counts"]["no_loss"]["by_object"][obj]), (1, 1))


class ToppleShare(unittest.TestCase):
    drops = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "drop"]
    others = [a["episode_index"] for a in ATTEMPTS if a["kind"] != "drop"]

    def test_the_share_is_toppled_drop_rows_over_all_drop_rows(self):
        v = g.verdict(rows(toppled=self.drops[:30] + self.others[:10]), NOISE_OK)
        self.assertEqual(v["topple_share"], 30 / 96)
        self.assertEqual((v["topple"]["toppled"], v["topple"]["drop_rows"], v["topple"]["below_u1_threshold"]), (30, 96, False))

    def test_under_a_quarter_triggers_the_u1_flag_and_exactly_a_quarter_does_not(self):
        below = g.verdict(rows(toppled=self.drops[:23]), NOISE_OK)
        self.assertEqual((below["topple_share"], below["topple"]["below_u1_threshold"]), (23 / 96, True))
        at = g.verdict(rows(toppled=self.drops[:24]), NOISE_OK)
        self.assertEqual((at["topple_share"], at["topple"]["below_u1_threshold"]), (0.25, False))

    def test_the_share_is_not_a_bar(self):
        v = g.verdict(rows(), NOISE_OK)
        self.assertEqual(v["topple_share"], 0.0)
        self.assertTrue(v["passed"])


class NoiseBars(unittest.TestCase):
    def entries(self, *devs):
        return [{"identity": f"e{i}", "dev": list(d), "first_dev": d[0], "unmeasured": 0, "timing_equal": True, "lengths_equal": True}
                for i, d in enumerate(devs)]

    def test_median_over_all_bursts_at_a_centimetre_passes_and_just_below_fails(self):
        at = g.verdict(rows(), self.entries([0.01, 0.01, 0.02]))
        self.assertEqual((at["noise_median_max_dev_m"]["pass"], at["noise_median_max_dev_m"]["median"]), (True, 0.01))
        below = g.verdict(rows(), self.entries([0.0099, 0.0099, 0.02]))
        self.assertEqual((below["noise_median_max_dev_m"]["pass"], below["passed"]), (False, False))

    def test_it_is_the_median_not_the_mean_and_covers_every_burst_not_only_the_first(self):
        outlier = g.verdict(rows(), self.entries([0.005, 0.005, 1.0]))
        self.assertFalse(outlier["noise_median_max_dev_m"]["pass"])
        later = g.verdict(rows(), self.entries([0.05, 0.002, 0.003], [0.05, 0.002, 0.003]))
        self.assertFalse(later["noise_median_max_dev_m"]["pass"])
        self.assertEqual(later["noise_median_max_dev_m"]["median_first_bursts"], 0.05)
        self.assertEqual(later["noise_median_max_dev_m"]["bursts"], 6)

    def test_even_counts_average_the_two_middle_bursts(self):
        v = g.verdict(rows(), self.entries([0.004, 0.02], [0.012, 0.03]))
        self.assertAlmostEqual(v["noise_median_max_dev_m"]["median"], (0.012 + 0.02) / 2)
        self.assertTrue(v["noise_median_max_dev_m"]["pass"])

    def test_an_unmeasured_run_never_passes_and_an_unmeasured_burst_counts_as_zero(self):
        self.assertFalse(g.verdict(rows())["noise_median_max_dev_m"]["pass"])
        self.assertFalse(g.verdict(rows())["passed"])
        entries = self.entries([0.02, 0.02])
        entries[0]["unmeasured"] = 1
        stats = g.noise_stats(entries)
        self.assertEqual(stats["unmeasured_bursts"], 1)

    def test_timing_and_length_differences_are_reported_per_episode(self):
        entries = self.entries([0.02], [0.02])
        entries[1]["timing_equal"] = entries[1]["lengths_equal"] = False
        stats = g.noise_stats(entries)
        self.assertEqual((stats["timing_differs"], stats["lengths_differ"]), (["e1"], ["e1"]))
        self.assertTrue(g.verdict(rows(), entries)["passed"])


class VerdictInput(unittest.TestCase):
    def test_an_unknown_kind_or_a_missing_field_is_an_error_not_a_pass(self):
        bad = rows()
        bad[0]["kind"] = "shove"
        with self.assertRaises(ValueError):
            g.verdict(bad, NOISE_OK)
        short = rows()
        del short[3]["expert_success"]
        with self.assertRaises(ValueError):
            g.verdict(short, NOISE_OK)

    def test_the_bars_cannot_be_passed_in(self):
        with self.assertRaises(TypeError):
            g.verdict(rows(), NOISE_OK, per_kind_pct=50)

    def test_the_bars_are_the_pinned_ones(self):
        v = g.verdict(rows(), NOISE_OK)
        self.assertEqual((v["per_kind"]["drop"]["bar_pct"], v["per_object"][OBJECTS[0]]["bar_pct"], v["per_quintile"]["0"]["bar_pct"],
                          v["noise_success"]["bar_pct"], v["noise_median_max_dev_m"]["bar_m"]), (95, 90, 90, 95, 0.01))

    def test_the_fire_tick_summary_is_reported_per_kind_and_never_a_bar(self):
        rs = rows()
        move = [r for r in rs if r["kind"] == "move"]
        for r, t in zip(move, [0, 0, 41, 45, 60]):
            r["fire_tick"] = t
        v = g.verdict(rs, NOISE_OK)
        self.assertEqual(v["fire_ticks"]["move"], {"fired": 5, "at_tick_0": 2, "min": 0, "median": 41, "max": 60})
        self.assertEqual(v["fire_ticks"]["drop"]["fired"], 0)
        self.assertTrue(v["passed"])

    def test_the_yield_is_admitted_over_feasible(self):
        a = ATTEMPTS
        failing = choose(3, lambda x: x["kind"] == "move")
        v = g.verdict(rows(failing=failing), NOISE_OK)
        self.assertEqual(v["yield"]["all"], {"admitted": 237, "feasible": 240, "rate": 237 / 240})
        self.assertEqual(len(a), 240)


class NoiseDeviation(unittest.TestCase):
    def test_the_deviation_is_the_largest_3d_distance_inside_each_burst(self):
        clean = np.zeros((40, 3))
        noisy = clean.copy()
        noisy[6] = (0.0, 0.0, 0.03)       # in burst 0 [5, 9), z only: the distance is 3-D
        noisy[8] = (0.01, 0.0, 0.0)
        noisy[20] = (0.5, 0.0, 0.0)       # outside every burst
        noisy[22] = (0.0, 0.02, 0.0)      # burst 1 [21, 26)
        self.assertEqual(g.burst_deviations(noisy, clean, [[5, 4], [21, 5]]), [0.03, 0.02])

    def test_a_burst_is_the_inclusive_tick_range_from_its_start_for_its_length(self):
        clean = np.zeros((20, 3))
        noisy = clean.copy()
        noisy[4] = (1.0, 0, 0)            # one tick before the burst
        noisy[8] = (0.07, 0, 0)           # the burst's last tick: [5, 8]
        noisy[9] = (0.9, 0, 0)            # one after
        self.assertEqual(g.burst_deviations(noisy, clean, [[5, 4]]), [0.07])

    def test_ticks_beyond_the_shorter_run_are_ignored_and_a_burst_with_none_is_unmeasured(self):
        clean = np.zeros((10, 3))
        noisy = np.zeros((30, 3))
        noisy[8] = (0.02, 0, 0)
        noisy[15] = (9.0, 0, 0)
        self.assertEqual(g.burst_deviations(noisy, clean, [[6, 8], [12, 5]]), [0.02, None])
        self.assertEqual(g.burst_deviations(clean, noisy, [[6, 8]]), [0.02])

    def test_the_entry_turns_unmeasured_bursts_into_zero_and_flags_timing_and_length(self):
        clean = np.zeros((10, 3))
        noisy = np.zeros((12, 3))
        noisy[7] = (0.02, 0, 0)
        entry = g.noise_entry({"identity": "i", "episode_index": 3, "params": {"sigma": 0.02}}, noisy, clean, [[6, 3], [11, 1]], [[6, 3]])
        self.assertEqual((entry["dev"], entry["unmeasured"], entry["timing_equal"], entry["lengths_equal"], entry["first_dev"]),
                         ([0.02, 0.0], 1, False, False, 0.02))

    def test_the_next_tick_sensitivity_is_reported_but_never_feeds_the_bar(self):
        clean = np.zeros((20, 3))
        noisy = clean.copy()
        noisy[9] = (0.03, 0, 0)           # the tick after the burst [5, 9)
        entry = g.noise_entry({"identity": "i", "episode_index": 3, "params": {"sigma": 0.02}}, noisy, clean, [[5, 4]], [[5, 4]])
        self.assertEqual((entry["dev"], entry["dev_next_tick"]), ([0.0], [0.03]))
        v = g.verdict(rows(), [entry])
        self.assertFalse(v["noise_median_max_dev_m"]["pass"])
        self.assertEqual((v["noise_median_max_dev_m"]["median"], v["noise_median_max_dev_m"]["median_next_tick"]), (0.0, 0.03))

    def test_sigma_zero_keeps_burst_timing_and_the_noise_stream_position(self):
        params = {"sigma": 0.02, "bursts": [[3, 4], [5, 6], [4, 2]]}
        phases = ["approach"] * 6 + ["descend"] * 4 + ["close"] * 3 + ["lift"] * 8 + ["move"] * 10
        runs = []
        for sigma in (0.02, 0.0):
            rng = np.random.RandomState(77)
            driver = disturb.Noise({**params, "sigma": sigma}, rng)
            for tick, phase in enumerate(phases):
                driver.step(tick, phase, (0, 0), (0, 0, 0), 0.0, False)
            runs.append((driver.summary()["noise_bursts"], rng.normal(size=3)))
        self.assertEqual(runs[0][0], runs[1][0])
        self.assertTrue(np.array_equal(runs[0][1], runs[1][1]))
        self.assertGreaterEqual(len(runs[0][0]), 3)


class Determinism(unittest.TestCase):
    def test_the_stride_rule_picks_three_drop_three_move_two_noise(self):
        picked = g.determinism_attempts(ATTEMPTS)
        self.assertEqual([a["kind"] for a in picked], ["drop"] * 3 + ["move"] * 3 + ["noise"] * 2)
        self.assertEqual([a["episode_index"] for a in picked], [16, 48, 80, 112, 144, 176, 204, 228])
        self.assertEqual(len({a["identity"] for a in picked}), 8)

    def result(self):
        n = 5
        return {"labels": np.arange(n * 8, dtype=np.float32).reshape(n, 8), "applied": np.ones((n, 8), np.float32), "frames": n,
                "reason": "success", "events": [{"kind": "burst", "tick": 3, "offset": np.array([0.1, 0.2])}, {"kind": "force_open", "tick": 4, "h": 0.07}],
                "trace": [{"qpos": np.full(9, float(t)), "ctrl": np.full(7, 0.5 * t), "props_pose": np.full((2, 7), 1.0 + t)} for t in range(n)]}

    def test_the_digest_is_stable_and_ignores_dict_key_order(self):
        a, b = self.result(), self.result()
        b["events"] = [dict(reversed(list(e.items()))) for e in b["events"]]
        self.assertEqual(g.attempt_digest(a), g.attempt_digest(b))

    def test_one_flipped_byte_anywhere_in_the_hashed_record_changes_the_digest(self):
        base = g.attempt_digest(self.result())
        flip = lambda array, at, value: array.view(np.uint8).ravel().__setitem__(at, value)
        for mutate in (lambda r: flip(r["labels"], 0, 1), lambda r: flip(r["applied"], 5, 9),
                       lambda r: flip(r["trace"][2]["qpos"], 3, 1), lambda r: flip(r["trace"][4]["ctrl"], 0, 7),
                       lambda r: flip(r["trace"][1]["props_pose"], 9, 3),
                       lambda r: r.__setitem__("reason", "grasp"), lambda r: r.__setitem__("frames", 6),
                       lambda r: flip(r["events"][0]["offset"], 0, 1),
                       lambda r: r["events"][1].__setitem__("h", float(np.nextafter(0.07, 1)))):
            r = self.result()
            mutate(r)
            self.assertNotEqual(g.attempt_digest(r), base)

    def test_the_digest_of_a_nonempty_attempt_is_the_one_the_code_gave_before_zero_frames_were_handled(self):
        self.assertEqual(g.attempt_digest(self.result()), "2d431d300c0c65c3f37b1c0f75201a21aa53e8df9e8faffe99d38eae9e4717a8")

    def zero_frames(self, reason="not_fired", events=(), labels_shape=(0,)):
        return {"labels": np.zeros(labels_shape), "applied": np.zeros(labels_shape), "frames": 0, "reason": reason, "events": list(events),
                "trace": []}

    def test_an_attempt_with_no_frames_has_a_digest_that_tells_it_from_every_other_zero_frame_attempt(self):
        base = g.attempt_digest(self.zero_frames())
        self.assertEqual(len(base), 64)
        self.assertEqual(base, g.attempt_digest(self.zero_frames()))
        self.assertEqual(base, g.attempt_digest(self.zero_frames(labels_shape=(0,))))
        self.assertNotEqual(base, g.attempt_digest(self.zero_frames(reason="no_loss")))
        self.assertNotEqual(base, g.attempt_digest(self.zero_frames(events=[{"kind": "teleport", "tick": 0}])))
        self.assertNotEqual(base, g.attempt_digest(self.zero_frames(events=[{"kind": "teleport", "tick": 1}])))
        self.assertNotEqual(base, g.attempt_digest(self.zero_frames(labels_shape=(0, 8))))

    def test_a_zero_frame_digest_differs_from_a_nonempty_attempt_and_from_the_same_record_claiming_a_frame(self):
        self.assertNotEqual(g.attempt_digest(self.zero_frames()), g.attempt_digest(self.result()))
        self.assertNotEqual(g.attempt_digest(self.zero_frames()), g.attempt_digest({**self.zero_frames(), "frames": 1}))

    def run_file(self, digests):
        return {"attempts": [{"identity": f"i{n}", "index": n, "digest": d} for n, d in enumerate(digests)], "pid": 1}

    def test_compare_says_byte_equal_only_when_all_eight_match(self):
        same = [hashlib.sha256(str(n).encode()).hexdigest() for n in range(8)]
        out = g.compare_determinism(self.run_file(same), self.run_file(same))
        self.assertEqual((out["verdict"], out["equal"], out["attempts"]), ("byte-equal", 8, 8))
        other = list(same)
        other[5] = other[5][:-1] + ("0" if other[5][-1] != "0" else "1")
        out = g.compare_determinism(self.run_file(same), self.run_file(other))
        self.assertEqual((out["verdict"], out["equal"], out["differs"]), ("differs", 7, ["i5"]))

    def test_compare_refuses_a_run_that_is_not_the_eight_attempts(self):
        same = [hashlib.sha256(str(n).encode()).hexdigest() for n in range(8)]
        self.assertEqual(g.compare_determinism(self.run_file(same[:7]), self.run_file(same[:7]))["verdict"], "differs")
        shifted = self.run_file(same)
        shifted["attempts"][2]["identity"] = "other"
        self.assertEqual(g.compare_determinism(self.run_file(same), shifted)["verdict"], "differs")


class RowFiles(unittest.TestCase):
    def write(self, tmp, selected, per_file=60):
        selected = list(selected)
        for n in range(0, len(selected), per_file):
            (Path(tmp) / f"gate_all_{n // per_file:02d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in selected[n:n + per_file]))

    def test_rows_load_sorted_with_their_hashes(self):
        with tempfile.TemporaryDirectory() as tmp:
            allrows = rows()
            self.write(tmp, reversed(allrows))
            loaded, hashes = g.load_rows(tmp)
            self.assertEqual([r["index"] for r in loaded], list(range(240)))
            self.assertEqual(sorted(hashes), [f"gate_all_{k:02d}.jsonl" for k in range(4)])
            self.assertEqual(hashes["gate_all_00.jsonl"], hashlib.sha256((Path(tmp) / "gate_all_00.jsonl").read_bytes()).hexdigest())

    def test_the_rows_must_be_exactly_the_planned_first_attempts(self):
        g.check_rows(rows(), ATTEMPTS)
        with self.assertRaisesRegex(ValueError, "missing"):
            g.check_rows(rows()[:-1], ATTEMPTS)
        with self.assertRaisesRegex(ValueError, "twice"):
            g.check_rows(rows() + rows()[:1], ATTEMPTS)
        stale = rows()
        stale[7] = {**stale[7], "params": {**stale[7]["params"], "d": 99}}
        with self.assertRaisesRegex(ValueError, "differs from the plan"):
            g.check_rows(stale, ATTEMPTS)

    def test_a_row_must_carry_the_planned_episode_index(self):
        moved = rows()
        moved[7] = {**moved[7], "index": 99}
        with self.assertRaisesRegex(ValueError, "differs from the plan"):
            g.check_rows(moved, ATTEMPTS)


class Record(unittest.TestCase):
    def files(self, tmp):
        rows_dir, noise_dir = Path(tmp) / "rows", Path(tmp) / "noise"
        rows_dir.mkdir()
        noise_dir.mkdir()
        (rows_dir / "gate_all_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(toppled=range(0, 40))))
        entries = [{"identity": a["identity"], "index": a["episode_index"], "dev": [0.02, 0.03], "first_dev": 0.02, "unmeasured": 0,
                    "timing_equal": True, "lengths_equal": True, "sigma": a["params"]["sigma"]} for a in ATTEMPTS if a["kind"] == "noise"]
        for k in range(4):
            (noise_dir / f"noisedev_{k:02d}.json").write_text(json.dumps({"entries": entries[k::4]}))
        for pid, name in enumerate(("a", "b")):
            (Path(tmp) / f"det_{name}.json").write_text(json.dumps(determinism_file(pid=pid)))
        return rows_dir, noise_dir

    def test_the_gate_record_carries_verdict_hashes_commit_digests_and_determinism(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            out = Path(tmp) / "gate_record.json"
            record = g.build_record(rows_dir, noise_dir, Path(tmp) / "det_a.json", Path(tmp) / "det_b.json", "abc1234",
                                    provenance=lambda: {"a": "1", "b": "2"})
            g.write_record(out, record)
            saved = json.loads(out.read_text())
        self.assertEqual(saved["commit"], "abc1234")
        self.assertEqual(saved["plan_sha256"], p.PLAN_SHA256)
        self.assertEqual(saved["heights"], p.HEIGHTS)
        self.assertEqual(saved["provenance_sha256"], hashlib.sha256(json.dumps({"a": "1", "b": "2"}, sort_keys=True).encode()).hexdigest())
        self.assertEqual(list(saved["row_files_sha256"]), ["gate_all_00.jsonl"])
        self.assertEqual(sorted(saved["noise_files_sha256"]), [f"noisedev_{k:02d}.json" for k in range(4)])
        self.assertEqual(saved["determinism"]["verdict"], "byte-equal")
        self.assertEqual(saved["verdict"]["topple_share"], 40 / 96)
        self.assertEqual(saved["verdict"]["noise_median_max_dev_m"]["bursts"], 96)
        self.assertEqual(saved["bars"], {"per_kind_pct": 95, "per_object_pct": 90, "per_quintile_pct": 90, "noise_success_pct": 95,
                                         "noise_median_max_dev_m": 0.01, "u1_topple_share": 0.25})
        self.assertTrue(saved["gate_passed"])

    def test_a_failed_determinism_fails_the_gate_but_not_the_bars(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            b = json.loads((Path(tmp) / "det_b.json").read_text())
            b["attempts"][0]["digest"] = "0" * 64
            (Path(tmp) / "det_b.json").write_text(json.dumps(b))
            record = g.build_record(rows_dir, noise_dir, Path(tmp) / "det_a.json", Path(tmp) / "det_b.json", "abc", provenance=lambda: {})
        self.assertTrue(record["verdict"]["passed"])
        self.assertEqual((record["determinism"]["verdict"], record["gate_passed"]), ("differs", False))

    def build(self, tmp, rows_dir, noise_dir):
        return g.build_record(rows_dir, noise_dir, Path(tmp) / "det_a.json", Path(tmp) / "det_b.json", "abc", provenance=lambda: {})

    def test_both_determinism_files_must_hold_the_planned_eight_attempts_in_order(self):
        planned = g.determinism_attempts(ATTEMPTS)
        stale_sets = {"another kind order": [*planned[3:6], *planned[:3], *planned[6:]],
                      "one identity swapped": [*planned[:7], next(a for a in ATTEMPTS if a["kind"] == "noise" and a not in planned)],
                      "the same set reversed": planned[::-1]}
        for label, stale in stale_sets.items():
            for stale_files in ("a", "b", "ab"):
                with self.subTest(label, stale=stale_files), tempfile.TemporaryDirectory() as tmp:
                    rows_dir, noise_dir = self.files(tmp)
                    for pid, name in enumerate(("a", "b")):
                        if name in stale_files:
                            (Path(tmp) / f"det_{name}.json").write_text(json.dumps(determinism_file(stale, pid=pid)))
                    with self.assertRaisesRegex(ValueError, "determinism"):
                        self.build(tmp, rows_dir, noise_dir)

    def test_a_determinism_file_with_a_wrong_kind_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            a = json.loads((Path(tmp) / "det_a.json").read_text())
            a["attempts"][0]["kind"] = "move"
            (Path(tmp) / "det_a.json").write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, "determinism"):
                self.build(tmp, rows_dir, noise_dir)

    def test_the_same_file_or_a_copy_proves_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            (Path(tmp) / "det_b.json").write_bytes((Path(tmp) / "det_a.json").read_bytes())
            with self.assertRaisesRegex(ValueError, "identical"):
                self.build(tmp, rows_dir, noise_dir)
            with self.assertRaisesRegex(ValueError, "identical"):
                g.main(["compare", str(Path(tmp) / "det_a.json"), str(Path(tmp) / "det_a.json")])

    def test_the_record_refuses_to_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "r.json"
            g.write_record(path, {"x": 1})
            with self.assertRaises(SystemExit):
                g.write_record(path, {"x": 2})
            self.assertEqual(json.loads(path.read_text()), {"x": 1})

    def test_noise_files_must_cover_the_48_noise_attempts_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            (noise_dir / "noisedev_03.json").unlink()
            with self.assertRaisesRegex(ValueError, "noise"):
                g.build_record(rows_dir, noise_dir, Path(tmp) / "det_a.json", Path(tmp) / "det_b.json", "abc", provenance=lambda: {})

    def test_the_cli_report_prints_every_bar_with_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir, noise_dir = self.files(tmp)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                g.main(["report", "--rows", str(rows_dir), "--noise", str(noise_dir), "--det-a", str(Path(tmp) / "det_a.json"),
                        "--det-b", str(Path(tmp) / "det_b.json"), "--commit", "abc", "--out", str(Path(tmp) / "rec.json")])
            self.assertTrue((Path(tmp) / "rec.json").exists())
        text = out.getvalue()
        for needle in ("per_kind", "per_object", "per_quintile", "noise_success", "noise_median_max_dev_m", "topple_share", "byte-equal"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
