"""A4 against A1 (126,900): the statistics by hand-built counts, the G2-h trigger and U10's rule, the diagnosis tables, every refusal, the file it writes
and what it prints, plus the fork's numbers on G0's stored trials. Admission image, CPU (no mounts needed; the real-data class skips without G0's campaign)."""
import contextlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np

from experiments.gen_g2_compare import compare as c

AXES = c.AXES
G0_ROOT = Path(os.environ.get("G0_ROOT", c.g0.ROOT / "outputs/gen_g0/g0_20261109"))
GRID = [75716, 113574, 132503, 151432, 170361, 189290]


def stage(n, success, nominal=None, levels=("a", "b"), fired=None):
    """Episodes of `n` layouts x (nominal + five axes). `success(axis, i)` -> bool; nominal defaults to all success."""
    nominal = nominal or (lambda i: True)
    fired = fired or (lambda i: True)
    out = []
    for i in range(n):
        obj, colour = "milk" if i % 2 else "bread", ("blue", "orange")[(i // 2) % 2]
        kind = "held_out" if (obj, colour) in c.g0_protocol.HELD_OUT_PAIRS else "trained"      # milk->blue (i % 4 == 1), bread->orange (i % 4 == 2)
        out.append(dict(layout_id=f"L{i}", axis="nominal", level="nominal", object=obj, bin=colour, kind=kind, task_success=nominal(i),
                        disturbance_fired=False, recovered=False, ordinal=1 + i * 6))
        for k, axis in enumerate(AXES):
            level = ("drop", "move")[i % 2] if axis == "disturbance" else levels[i % len(levels)]
            ok = success(axis, i)
            is_fired = fired(i) if axis == "disturbance" else False
            out.append(dict(layout_id=f"L{i}", axis=axis, level=level, object=obj, bin=colour, kind=kind, task_success=ok,
                            disturbance_fired=is_fired, recovered=bool(ok and is_fired), ordinal=2 + i * 6 + k))
    return out


def prepared(core=c.G0_CORE_SHA256, plan="p", feas="f", dropped=(), checkpoints=None):
    checkpoints = checkpoints or {str(k): dict(model_sha256=f"m{k}") for k in GRID}
    return dict(core=dict(sha256=core), plan_sha256=plan, feasibility_sha256=feas, dropped_trials=list(dropped), arm=dict(sha256="arm"),
                checkpoints=checkpoints)


def done(episodes, dropped=(), planned=None):
    return dict(status="complete", episodes=episodes, planned_trials=planned or len(episodes), missing_ordinals=[],
                dropped_trials=list(dropped))


class Analyse(unittest.TestCase):
    def test_holds_and_beats(self):
        new = stage(100, lambda a, i: not (a == "lighting" and i == 0))           # lighting: one failure of 100
        old = stage(100, lambda a, i: not (a == "lighting" and i < 40))           # lighting: 40 failures
        r = c.analyse(new, old)
        pooled = r["axes"]["lighting"]["pooled"]
        self.assertEqual((pooled["new_successes"], pooled["control_successes"]), (99, 60))
        self.assertEqual(pooled["discordant"], dict(new_only=39, control_only=0))
        self.assertTrue(pooled["new_held"])
        self.assertFalse(pooled["control_held"])
        self.assertAlmostEqual(pooled["gain_over_control"]["estimate"], 0.39)
        self.assertAlmostEqual(pooled["new_drop"]["estimate"], 0.01)
        self.assertAlmostEqual(pooled["control_drop"]["estimate"], 0.40)
        self.assertLess(r["axes"]["lighting"]["holm_p"], 0.05)
        self.assertTrue(r["criterion_met"]["lighting"])

    def test_the_primary_criterion_is_the_disturbance_axis(self):
        new = stage(100, lambda a, i: True)
        old = stage(100, lambda a, i: not (a == "disturbance" and i < 30))
        r = c.analyse(new, old)
        self.assertEqual(r["primary"], dict(axis="disturbance", held=True, beats_control=True, criterion_met=True))
        r = c.analyse(old, new)                                                    # swapped arms: the old arm neither holds nor beats
        self.assertEqual(r["primary"], dict(axis="disturbance", held=False, beats_control=False, criterion_met=False))
        self.assertTrue(r["axes"]["disturbance"]["pooled"]["control_held"])

    def test_held_but_not_better_is_not_the_criterion(self):
        r = c.analyse(stage(100, lambda a, i: True), stage(100, lambda a, i: True))
        self.assertTrue(r["axes"]["background"]["pooled"]["new_held"])
        self.assertFalse(r["axes"]["background"]["beats_control"])
        self.assertFalse(any(r["criterion_met"].values()))

    def test_better_but_not_held_is_not_the_criterion(self):
        new = stage(100, lambda a, i: not (a == "spatial" and i < 30))             # spatial drop 30 points
        old = stage(100, lambda a, i: not (a == "spatial" and i < 80))
        r = c.analyse(new, old)
        self.assertFalse(r["axes"]["spatial"]["pooled"]["new_held"])
        self.assertTrue(r["axes"]["spatial"]["beats_control"])
        self.assertFalse(r["criterion_met"]["spatial"])

    def test_a_worse_arm_never_beats_even_at_small_p(self):
        new = stage(100, lambda a, i: not (a == "distractors" and i < 40))
        old = stage(100, lambda a, i: True)
        r = c.analyse(new, old)
        self.assertLess(r["axes"]["distractors"]["pooled"]["mcnemar_exact_p"], 1e-6)
        self.assertFalse(r["axes"]["distractors"]["beats_control"])
        self.assertLess(r["axes"]["distractors"]["pooled"]["gain_over_control"]["estimate"], 0)

    def test_holm_over_the_five_axes_is_applied(self):
        # seven layouts better on one axis only: raw p = 2/128 = 0.0156 < 0.05 but Holm over five is 0.078
        new = stage(100, lambda a, i: True)
        old = stage(100, lambda a, i: not (a == "lighting" and i < 7))
        r = c.analyse(new, old)
        self.assertAlmostEqual(r["axes"]["lighting"]["pooled"]["mcnemar_exact_p"], 2 / 128)
        self.assertAlmostEqual(r["axes"]["lighting"]["holm_p"], 5 * 2 / 128)
        self.assertFalse(r["axes"]["lighting"]["beats_control"])
        self.assertEqual(sorted(r["holm"]), sorted(AXES))

    def test_levels_are_reported_per_level(self):
        new = stage(100, lambda a, i: True)
        old = stage(100, lambda a, i: not (a == "lighting" and i % 2 == 0))
        levels = c.analyse(new, old)["axes"]["lighting"]["levels"]
        self.assertEqual(sorted(levels), ["a", "b"])
        self.assertEqual((levels["a"]["layouts"], levels["a"]["control_successes"]), (50, 0))
        self.assertEqual((levels["b"]["layouts"], levels["b"]["control_successes"]), (50, 50))

    def test_the_disturbance_levels_are_drop_and_move(self):
        new = stage(100, lambda a, i: True)
        old = stage(100, lambda a, i: not (a == "disturbance" and i % 2 == 0 and i < 20))   # drop (even i): 10 control failures
        levels = c.analyse(new, old)["axes"]["disturbance"]["levels"]
        self.assertEqual(sorted(levels), ["drop", "move"])
        self.assertEqual((levels["drop"]["control_successes"], levels["drop"]["new_successes"], levels["drop"]["layouts"]), (40, 50, 50))
        self.assertEqual(levels["move"]["control_successes"], 50)

    def test_nominal_cost_flag(self):
        old = stage(100, lambda a, i: True, nominal=lambda i: i < 90)

        def nominal(successes):
            return c.analyse(stage(100, lambda a, i: True, nominal=lambda i: i < successes), old)["nominal"]

        low, near, edge, just_over = nominal(80), nominal(87), nominal(85), nominal(84)
        self.assertTrue(low["cost"])
        self.assertFalse(near["cost"])
        self.assertFalse(edge["cost"])                                             # exactly 5 points is not "more than 5"
        self.assertTrue(just_over["cost"])
        self.assertEqual((low["new_successes"], low["control_successes"]), (80, 90))
        self.assertAlmostEqual(low["gain_over_control"]["estimate"], -0.10)
        self.assertAlmostEqual(just_over["gain_over_control"]["estimate"], -0.06)
        self.assertEqual({"new_drop", "new_held", "control_drop", "control_held"} & set(low), set())

    def test_a_layout_without_a_nominal_trial_in_both_arms_is_left_out_of_that_pair(self):
        new = stage(10, lambda a, i: True)
        old = [e for e in stage(10, lambda a, i: True) if not (e["layout_id"] == "L3" and e["axis"] == "nominal")]
        with self.assertRaises(ValueError):
            c.analyse(new, old)                                                    # different trial sets are refused outright
        both = [e for e in stage(10, lambda a, i: True) if not (e["layout_id"] == "L3" and e["axis"] == "nominal")]
        self.assertEqual(c.analyse(both, both)["axes"]["lighting"]["pooled"]["layouts"], 9)

    def test_a_dropped_trial_is_never_counted(self):
        new = [e for e in stage(10, lambda a, i: True) if not (e["layout_id"] == "L3" and e["axis"] == "lighting")]
        r = c.analyse(new, list(new))
        self.assertEqual(r["axes"]["lighting"]["pooled"]["layouts"], 9)
        self.assertEqual(r["axes"]["background"]["pooled"]["layouts"], 10)

    def test_duplicates_are_refused(self):
        s = stage(5, lambda a, i: True)
        with self.assertRaises(ValueError):
            c.analyse(s + s[:1], s)

    def test_margin_in_layouts_is_the_distance_of_the_upper_bound_to_the_held_line(self):
        self.assertAlmostEqual(c.margin_layouts(dict(hi=0.05), 100), 5.0)
        self.assertAlmostEqual(c.margin_layouts(dict(hi=0.15), 140), -7.0)
        self.assertIsNone(c.margin_layouts(dict(hi=None), 100))


class RecoveredOfFired(unittest.TestCase):
    def test_counts_pooled_and_per_level_and_not_fired_is_never_recovered(self):
        eps = stage(10, lambda a, i: i < 7, fired=lambda i: i != 2)               # drop = even i, move = odd i
        r = c.recovered_of_fired(eps)
        self.assertEqual(r["pooled"], dict(trials=10, fired=9, recovered=6, not_fired=1))
        self.assertEqual(r["levels"]["drop"], dict(trials=5, fired=4, recovered=3, not_fired=1))     # i = 0 4 6 recovered, 2 not fired, 8 failed
        self.assertEqual(r["levels"]["move"], dict(trials=5, fired=5, recovered=3, not_fired=0))     # i = 1 3 5 recovered, 7 9 failed
        both = c.analyse(eps, eps)["recovered_of_fired"]
        self.assertEqual(both["new"], both["control"])


def axes_with(gain, new_held, control_held, hi, layouts=140, axis="spatial", control_hi=0.02):
    """The structure `seed_rule` reads: disturbance's gain, and one other axis's held verdicts and both arms' drop upper bounds."""
    def entry(held_new, held_control, hi_new, gain_value, hi_control=0.02):
        return dict(pooled=dict(gain_over_control=dict(estimate=gain_value), new_held=held_new, control_held=held_control,
                                new_drop=dict(hi=hi_new), control_drop=dict(hi=hi_control), layouts=layouts))
    out = {a: entry(True, True, 0.02, 0.0) for a in AXES}
    out["disturbance"] = entry(True, True, 0.02, gain)
    out[axis] = entry(new_held, control_held, hi, 0.0, control_hi)
    return out


class SeedRule(unittest.TestCase):
    def test_a_disturbance_gain_of_ten_points_or_more_does_not_trigger(self):
        r = c.seed_rule(axes_with(0.10, True, True, 0.02))
        self.assertFalse(r["triggered"])
        self.assertEqual(r["reasons"], [])
        self.assertFalse(c.seed_rule(axes_with(0.39, True, True, 0.02))["triggered"])

    def test_a_gain_below_ten_points_triggers_including_zero_and_negative(self):
        for gain in (0.0999, 0.05, 0.0, -0.08):
            with self.subTest(gain=gain):
                r = c.seed_rule(axes_with(gain, True, True, 0.02))
                self.assertTrue(r["triggered"])
                self.assertIn("disturbance", r["reasons"][0])

    def test_a_held_flip_within_five_layouts_triggers_either_way_and_a_wider_one_does_not(self):
        # 140 layouts: 4 layouts = 0.04 / 1.4 = 2.857 points
        near_held = c.seed_rule(axes_with(0.2, True, False, 0.10 - 4 / 140))        # A4 holds by 4 layouts, A1 does not
        self.assertTrue(near_held["triggered"])
        self.assertAlmostEqual(near_held["flips"]["spatial"]["margin_layouts"]["new"], 4.0)
        self.assertAlmostEqual(near_held["flips"]["spatial"]["smaller_margin"], 4.0)
        near_not_held = c.seed_rule(axes_with(0.2, False, True, 0.10 + 4 / 140))    # A4 misses by 4 layouts, A1 holds
        self.assertTrue(near_not_held["triggered"])
        self.assertFalse(c.seed_rule(axes_with(0.2, True, False, 0.10 - 6 / 140))["triggered"])
        self.assertFalse(c.seed_rule(axes_with(0.2, False, True, 0.10 + 6 / 140))["triggered"])

    def test_the_flip_is_fragile_when_only_a1s_margin_is_under_five_layouts(self):
        """Ruling: the margin is measured on BOTH arms; the smaller one decides. A4 clear of the line by 8 layouts, A1 within 4 of it."""
        only_a1 = c.seed_rule(axes_with(0.2, True, False, 0.10 - 8 / 140, control_hi=0.10 + 4 / 140))
        self.assertTrue(only_a1["triggered"])
        margins = only_a1["flips"]["spatial"]
        self.assertAlmostEqual(margins["margin_layouts"]["new"], 8.0)
        self.assertAlmostEqual(margins["margin_layouts"]["control"], -4.0)
        self.assertAlmostEqual(margins["smaller_margin"], 4.0)
        self.assertIn("A1 4.0", only_a1["reasons"][0])
        only_a4 = c.seed_rule(axes_with(0.2, False, True, 0.10 + 4 / 140, control_hi=0.10 - 8 / 140))
        self.assertTrue(only_a4["triggered"])
        clear = c.seed_rule(axes_with(0.2, True, False, 0.10 - 8 / 140, control_hi=0.10 + 6 / 140))
        self.assertFalse(clear["triggered"])
        self.assertAlmostEqual(clear["flips"]["spatial"]["smaller_margin"], 6.0)

    def test_the_same_verdict_in_both_arms_is_not_a_flip_however_close(self):
        r = c.seed_rule(axes_with(0.2, True, True, 0.10 - 1 / 140))
        self.assertFalse(r["triggered"])
        self.assertEqual(r["flips"], {})

    def test_the_trigger_reads_the_analysis_end_to_end(self):
        same = c.analyse(stage(100, lambda a, i: True), stage(100, lambda a, i: True))
        self.assertTrue(same["seed_rule"]["triggered"])                              # no gain at all
        big = c.analyse(stage(100, lambda a, i: True), stage(100, lambda a, i: not (a == "disturbance" and i < 30)))
        self.assertAlmostEqual(big["seed_rule"]["disturbance_gain"], 0.30)
        self.assertFalse(big["seed_rule"]["triggered"])

    def test_thresholds_are_the_pre_registered_ones(self):
        self.assertEqual((c.SEED_GAIN, c.SEED_FLIP_LAYOUTS), (0.10, 5))


class U10(unittest.TestCase):
    def analyses(self):
        new = stage(100, lambda a, i: True)
        seed_a = stage(100, lambda a, i: not (a == "disturbance" and i < 30) and not (a == "lighting" and i < 30))
        seed_b = stage(100, lambda a, i: not (a == "disturbance" and i < 30))        # beats seed A on lighting, ties seed B there
        return dict(seed_a=c.analyse(new, seed_a), seed_b=c.analyse(new, seed_b))

    def test_beating_each_seed_separately_is_required(self):
        r = c.u10_rule(self.analyses())
        self.assertEqual(r["disturbance"]["beats_each_seed"], dict(seed_a=True, seed_b=True))
        self.assertTrue(r["disturbance"]["beats_all_seeds"])
        self.assertTrue(r["disturbance"]["criterion_met"])
        self.assertEqual(r["lighting"]["beats_each_seed"], dict(seed_a=True, seed_b=False))
        self.assertFalse(r["lighting"]["beats_all_seeds"])
        self.assertFalse(r["lighting"]["criterion_met"])

    def test_held_is_reported_per_seed_and_the_criterion_needs_a_held_axis(self):
        r = c.u10_rule(self.analyses())
        self.assertEqual(r["disturbance"]["held_per_seed"]["seed_a"], dict(new=True, control=False))
        new = stage(100, lambda a, i: not (a == "spatial" and i < 30))
        seeds = dict(a=c.analyse(new, stage(100, lambda a, i: not (a == "spatial" and i < 80))),
                     b=c.analyse(new, stage(100, lambda a, i: not (a == "spatial" and i < 85))))
        spatial = c.u10_rule(seeds)["spatial"]
        self.assertTrue(spatial["beats_all_seeds"])
        self.assertFalse(spatial["criterion_met"])

    def test_one_seed_is_not_a_u10_decision(self):
        with self.assertRaises(ValueError):
            c.u10_rule(dict(only=c.analyse(stage(10, lambda a, i: True), stage(10, lambda a, i: True))))


class HeldOut(unittest.TestCase):
    """E5, descriptive: the held-out and trained trials of G0, per arm, for nominal and each axis, and the held-out pairs."""

    def block(self):
        new = stage(8, lambda a, i: True, nominal=lambda i: i != 1)                 # i = 1 is milk -> blue (held out): A4 fails its nominal trial
        old = stage(8, lambda a, i: a != "lighting" or i % 4 != 2)                  # i = 2, 6 are bread -> orange (held out): A1 fails lighting
        return c.analyse(new, old)["held_out"], new, old

    def test_counts_per_kind_per_arm_and_scope(self):
        b, _, _ = self.block()
        nominal, lighting = b["by_kind"]["nominal"], b["by_kind"]["lighting"]
        self.assertEqual((nominal["held_out"]["trials"], nominal["held_out"]["new"]["successes"], nominal["held_out"]["control"]["successes"]), (4, 3, 4))
        self.assertEqual((nominal["trained"]["trials"], nominal["trained"]["new"]["successes"], nominal["trained"]["control"]["successes"]), (4, 4, 4))
        self.assertEqual((lighting["held_out"]["new"]["successes"], lighting["held_out"]["control"]["successes"]), (4, 2))
        self.assertEqual((lighting["trained"]["new"]["successes"], lighting["trained"]["control"]["successes"]), (4, 4))
        self.assertAlmostEqual(nominal["held_out"]["new"]["rate"], 0.75)
        self.assertEqual(sorted(b["by_kind"]), sorted(["nominal", *AXES]))

    def test_the_held_out_pairs_are_the_plans_and_milk_to_blue_is_one(self):
        b, _, _ = self.block()
        self.assertEqual(sorted(b["pairs"]), ["bread->orange", "milk->blue"])
        milk = b["pairs"]["milk->blue"]
        self.assertEqual((milk["nominal"]["trials"], milk["nominal"]["new"]["successes"], milk["nominal"]["control"]["successes"]), (2, 1, 2))
        self.assertEqual((milk["perturbed"]["trials"], milk["perturbed"]["new"]["successes"], milk["perturbed"]["control"]["successes"]), (10, 10, 10))
        bread = b["pairs"]["bread->orange"]
        self.assertEqual((bread["perturbed"]["new"]["successes"], bread["perturbed"]["control"]["successes"]), (10, 8))

    def test_it_is_descriptive_no_p_value_and_no_claim(self):
        b, _, _ = self.block()
        self.assertIn("no test and no claim", b["note"])
        text = json.dumps(b)
        for forbidden in ("mcnemar", "p_value", "holm", "beats", "criterion"):
            self.assertNotIn(forbidden, text)

    def test_a_trial_that_differs_in_kind_between_the_arms_is_refused(self):
        new, old = stage(8, lambda a, i: True), stage(8, lambda a, i: True)
        old[0] = dict(old[0], kind="held_out")
        with self.assertRaises(ValueError):
            c.held_out_block(new, old)

    def test_a_dropped_trial_is_not_counted(self):
        new = [e for e in stage(8, lambda a, i: True) if not (e["layout_id"] == "L1" and e["axis"] == "nominal")]
        b = c.analyse(new, list(new))["held_out"]
        self.assertEqual(b["by_kind"]["nominal"]["held_out"]["trials"], 3)
        self.assertEqual(b["pairs"]["milk->blue"]["nominal"]["trials"], 1)
        self.assertEqual(b["by_kind"]["lighting"]["held_out"]["trials"], 4)


class Render(unittest.TestCase):
    def result(self, new, old):
        analysis = c.analyse(new, old)
        diagnosis = {arm: dict(recovery_classes={"drop": {"success": 3}}, drop_toppled=dict(toppled=2, toppled_recovered=1, upright=3, upright_recovered=3),
                               flat_cereal=dict(count=1, recovered=0, ordinals=[7]), distractor_failures=dict(attributable=0, classes={}))
                     for arm in (c.NEW_ARM, c.CONTROL)}
        return dict(checkpoint=189290, role="primary", **analysis, diagnosis=diagnosis)

    def test_it_prints_the_trigger_line_exactly_when_triggered(self):
        triggered = "\n".join(c.render(self.result(stage(100, lambda a, i: True), stage(100, lambda a, i: True))))
        self.assertIn("G2-H TRIGGERED: run one more A1 seed (E6) before any claim", triggered)
        self.assertIn(c.U10_RULE, triggered)
        clear = "\n".join(c.render(self.result(stage(100, lambda a, i: True), stage(100, lambda a, i: not (a == "disturbance" and i < 30)))))
        self.assertNotIn("TRIGGERED", clear)
        self.assertIn("G2-H not triggered", clear)

    def test_it_prints_every_section(self):
        text = "\n".join(c.render(self.result(stage(100, lambda a, i: True), stage(100, lambda a, i: True))))
        for axis in AXES:
            self.assertIn(f"AXIS {axis}:", text)
        for needle in ("COMPARE_A4_VS_A1 189290 primary", "PRIMARY (G2-g) disturbance", "LEVEL disturbance drop", "LEVEL disturbance move", "NOMINAL:",
                       "RECOVERED A4:", "RECOVERED A1:", "DIAGNOSIS A4:", "DIAGNOSIS A1:", "FLAT_CEREAL A4:", "not rescored",
                       "HELD_OUT (descriptive, no test) nominal:", "HELD_OUT_PAIR milk->blue (descriptive)", "HELD_OUT_PAIR bread->orange (descriptive)"):
            self.assertIn(needle, text)
        self.assertEqual(text.count("margins (layouts to the held line, + held) A4"), 5)
        self.assertIn("no cost", text)

    def test_it_prints_both_margins_and_the_held_out_numbers(self):
        new = stage(8, lambda a, i: True, nominal=lambda i: i != 1)
        old = stage(8, lambda a, i: a != "lighting" or i % 4 != 2)
        text = "\n".join(c.render(self.result(new, old)))
        self.assertIn("HELD_OUT (descriptive, no test) nominal: held-out A4 3/4 (75.0%) vs A1 4 (100.0%); trained A4 4/4 (100.0%) vs A1 4 (100.0%)", text)
        self.assertIn("HELD_OUT (descriptive, no test) lighting: held-out A4 4/4 (100.0%) vs A1 2 (50.0%)", text)
        self.assertIn("HELD_OUT_PAIR milk->blue (descriptive): nominal A4 1/2 (50.0%) vs A1 2 (100.0%); five axes together A4 10/10 (100.0%) vs A1 10 (100.0%)", text)
        self.assertIn("HELD_OUT_PAIR bread->orange (descriptive): nominal A4 2/2 (100.0%) vs A1 2 (100.0%); five axes together A4 10/10 (100.0%) vs A1 8 (80.0%)", text)

    def test_the_cost_is_stated(self):
        text = "\n".join(c.render(self.result(stage(100, lambda a, i: True, nominal=lambda i: i < 80), stage(100, lambda a, i: True))))
        self.assertIn("COST: more than 5 points below A1", text)


class CheckPair(unittest.TestCase):
    def args(self, **over):
        s = done(stage(2, lambda a, i: True))
        base = dict(new=prepared(), old=prepared(), new_stage=s, old_stage=s, checkpoint=189290, winner=189290, final=189290)
        base.update(over)
        return base

    def test_roles(self):
        self.assertEqual(c.check_pair(**self.args()), "primary and final")
        self.assertEqual(c.check_pair(**self.args(checkpoint=132503, winner=132503)), "primary")
        self.assertEqual(c.check_pair(**self.args(checkpoint=189290, winner=132503)), "final (matched phase) secondary")

    def test_a_checkpoint_the_selection_did_not_allow_is_refused(self):
        with self.assertRaises(ValueError):
            c.check_pair(**self.args(checkpoint=151432, winner=132503))

    def test_a_different_core_is_refused_for_either_arm(self):
        with self.assertRaises(ValueError):
            c.check_pair(**self.args(new=prepared(core="0" * 64)))
        with self.assertRaises(ValueError):
            c.check_pair(**self.args(old=prepared(core="0" * 64)))

    def test_different_plan_feasibility_or_drops_are_refused(self):
        for over in (dict(plan="x"), dict(feas="x"), dict(dropped=["t"])):
            with self.subTest(over=over), self.assertRaises(ValueError):
                c.check_pair(**self.args(new=prepared(**over)))

    def test_incomplete_or_different_stages_are_refused(self):
        s = stage(2, lambda a, i: True)
        for new_stage in (done(s[:-1], planned=len(s)), done(s, planned=len(s) + 1), done(s, dropped=["t"]),
                          dict(done(s), status="incomplete"), dict(done(s), missing_ordinals=[3])):
            with self.subTest(), self.assertRaises(ValueError):
                c.check_pair(**self.args(new_stage=new_stage, old_stage=done(s)))
        for old_stage in (dict(done(s), status="incomplete"), done(s[:-1], planned=len(s))):
            with self.subTest(), self.assertRaises(ValueError):
                c.check_pair(**self.args(old_stage=old_stage))


def row(**over):
    """A `features` row of one trial (the keys the diagnosis reads)."""
    base = dict(arm="A4", ordinal=1, layout="L0", axis="disturbance", level="drop", object="milk", success=True, fired=True,
                post_n_close=1, post_contact=True, post_max_rise=0.1, target_rise_after=0.0, first_lifted="milk", distractor_moved=[],
                close_with_contact=1, target_max_rise=0.2, n_close=1, contact_ticks=5)
    base.update(over)
    return base


def stub_features(folder, arm):
    """Stands in for `features.features` where the numbers of the diagnosis do not matter: one nominal row named after the folder."""
    return row(arm=arm, axis="nominal", level="nominal", fired=False, layout=Path(folder).name)


class Diagnose(unittest.TestCase):
    def test_recovery_classes_toppled_flat_cereal_and_distractors(self):
        rows = [
            row(ordinal=1, layout="L1"),                                                                                  # upright, recovered
            row(ordinal=2, layout="L2", success=False, post_n_close=0),                                                   # upright, no re-close
            row(ordinal=3, layout="L3", target_rise_after=-0.03, success=False, post_contact=False),                      # toppled, closed without contact
            row(ordinal=4, layout="L4", target_rise_after=-0.03),                                                         # toppled, recovered
            row(ordinal=5, layout="L5", object="cereal", target_rise_after=-0.064, success=False, post_max_rise=0.0),     # flat cereal, contact no lift
            row(ordinal=6, layout="L6", object="cereal", target_rise_after=-0.04),                                        # cereal on its side: toppled, not flat
            row(ordinal=7, layout="L7", object="milk", target_rise_after=-0.07, success=False),                           # milk this low: toppled, not "flat cereal"
            row(ordinal=8, layout="L8", level="move", success=False, post_n_close=0, target_rise_after=-0.2),            # a move trial is not a drop
            row(ordinal=9, layout="L9", fired=False, success=False),                                                      # never fired
            row(ordinal=10, layout="L1", axis="nominal", level="nominal", fired=False),
            row(ordinal=11, layout="L1", axis="distractors", level="three", fired=False, success=False, first_lifted="lemon"),
            row(ordinal=12, layout="L2", axis="nominal", level="nominal", fired=False, success=False),
            row(ordinal=13, layout="L2", axis="distractors", level="three", fired=False, success=False),                  # nominal twin failed: not attributable
        ]
        d = c.diagnose(rows)
        self.assertEqual(d["recovery_classes"], dict(
            drop=dict(contact_no_lift=1, no_reclose=1, not_fired=1, reclose_no_contact=1, relifted_then_lost=1, success=3), move=dict(no_reclose=1)))
        self.assertEqual(d["drop_toppled"], dict(toppled=5, toppled_recovered=2, upright=2, upright_recovered=1,
                                                 rule="target centre below its start by more than 1.5 cm 40 ticks after the release"))
        self.assertEqual((d["flat_cereal"]["count"], d["flat_cereal"]["recovered"], d["flat_cereal"]["ordinals"]), (1, 0, [5]))
        self.assertIn("expert-infeasible", d["flat_cereal"]["annotation"])
        self.assertIn("none is rescored", d["flat_cereal"]["annotation"])
        self.assertEqual(d["distractor_failures"], dict(attributable=1, classes=dict(went_to_distractor=1)))

    def test_the_flat_cereal_rule_is_five_centimetres_for_cereal_only(self):
        edge = [row(ordinal=1, object="cereal", target_rise_after=-0.05), row(ordinal=2, object="cereal", target_rise_after=-0.0501),
                row(ordinal=3, object="can", target_rise_after=-0.1)]
        self.assertEqual(c.diagnose(edge)["flat_cereal"]["ordinals"], [2])

    def test_a_flat_cereal_trial_stays_a_failure_in_every_count(self):
        eps = stage(10, lambda a, i: True)
        before = c.analyse(eps, eps)
        c.diagnose([row(object="cereal", target_rise_after=-0.1, success=False)])
        self.assertEqual(c.analyse(eps, eps), before)


class TrialRows(unittest.TestCase):
    def test_it_reads_each_trials_own_folder_of_the_right_arm_and_checkpoint(self):
        seen = []
        eps = [dict(ordinal=3, layout_id="L3", axis="drop"), dict(ordinal=12, layout_id="L9", axis="nominal")]
        rows = c.trial_rows("/campaign", "A4", 189290, eps, feature_fn=lambda folder, arm: seen.append((folder, arm)) or dict(folder=folder))
        self.assertEqual(seen, [("/campaign/arms/A4/benchmark/step_189290/trial_0003_L3_drop", "A4"),
                                ("/campaign/arms/A4/benchmark/step_189290/trial_0012_L9_nominal", "A4")])
        self.assertEqual(len(rows), 2)


def write_trial(folder, episode, ticks=60, fired=False, fire_tick=None, rise_after=0.0, contact=False):
    """A stored trial the way G0's rollout writes it: `episode.json` and a `trace.npz` with the arrays `features.py` reads."""
    folder.mkdir(parents=True)
    names = ["cereal" if episode["object"] == "cereal" else episode["object"], "lemon"]
    record = dict(episode, bin="blue", kind="trained", instruction="put it in the blue bin", cause="success" if episode["task_success"] else "never_lifted",
                  max_ticks=900, first_lifted=names[0], names=names, condition=dict(table_offset_m=0.0), disturbance_fired=fired,
                  disturbance_tick=fire_tick, grasp_lift=True, placed_bin="blue" if episode["task_success"] else None)
    (folder / "episode.json").write_text(json.dumps(record))
    z = np.zeros((ticks, 2, 3))
    z[:, 0, 2] = 0.1
    if fire_tick is not None:
        z[min(ticks - 1, fire_tick + 40):, 0, 2] = 0.1 + rise_after
    box = np.zeros((ticks, 2, 5))
    np.savez_compressed(folder / "trace.npz", applied_action=np.full((ticks, 8), 255.0, np.float32), finger_contact=np.full(ticks, contact),
                        props_xyz=z, target_box=box)


class CompareWritesItsFile(unittest.TestCase):
    def build(self, root, new_eps, old_eps, grid=tuple(GRID), winner=189290, old_checkpoint=126900):
        files = {"arms/A4/prepared.json": prepared(checkpoints={str(k): dict(model_sha256=f"m{k}") for k in grid}),
                 "arms/A1/prepared.json": prepared(), "arms/A4/selection.json": dict(winner=winner),
                 f"arms/A4/benchmark/step_{winner:06d}/result.json": done(new_eps),
                 f"arms/A1/benchmark/step_{old_checkpoint:06d}/result.json": done(old_eps)}
        for rel, value in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            c.g0.write_json(root / rel, value)

    def verified(self):
        """G0's own verifications (core, manifests, textures, arm closure) are mocked here: they hash the repository and the campaign."""
        stack = contextlib.ExitStack()
        return stack, [stack.enter_context(mock.patch.object(c.g0, name)) for name in ("verify_core", "verify_manifests", "verify_textures", "verify_arm")]

    def write_trials(self, root, arm, step, episodes, rise_layout="L0"):
        for e in episodes:
            fired = e["axis"] == "disturbance"
            write_trial(root / f"arms/{arm}/benchmark/step_{step:06d}/trial_{e['ordinal']:04d}_{e['layout_id']}_{e['axis']}",
                        dict(e, tier="benchmark"), fired=fired, fire_tick=30 if fired else None,
                        rise_after=-0.03 if e["layout_id"] == rise_layout else 0.0)

    def test_writes_once_verifies_both_arms_and_reads_the_stored_trials_of_both(self):
        new_eps, old_eps = stage(20, lambda a, i: True), stage(20, lambda a, i: i > 5)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, new_eps, old_eps)
            self.write_trials(root, "A4", 189290, new_eps)
            self.write_trials(root, "A1", 126900, old_eps)
            out = io.StringIO()
            stack, (core, manifests, textures, arm) = self.verified()
            with stack, redirect_stdout(out):
                result = c.compare(root, 189290, repo=root)
            self.assertEqual((core.call_count, manifests.call_count, textures.call_count, arm.call_count), (2, 2, 2, 2))
            self.assertTrue(all(call.kwargs.get("deep") for call in arm.call_args_list))
            self.assertEqual((result["role"], result["final_checkpoint"], result["selection_winner"]), ("primary and final", 189290, 189290))
            self.assertEqual(result["model_sha256"], "m189290")
            written = c.g0.read_json(root / "arms/A4/compare_A1_step_189290.json")
            self.assertEqual((written["nominal"]["new_successes"], written["nominal"]["control_successes"]), (20, 20))
            self.assertEqual(written["recovered_of_fired"]["new"]["pooled"]["fired"], 20)
            self.assertEqual(written["recovered_of_fired"]["control"]["pooled"], dict(trials=20, fired=20, recovered=14, not_fired=0))
            self.assertEqual(written["diagnosis"]["A4"]["drop_toppled"]["toppled"], 1)      # L0 (a drop layout) was written with a target 3 cm low
            self.assertEqual(written["diagnosis"]["A1"]["drop_toppled"]["toppled"], 1)
            self.assertIn("COMPARE_A4_VS_A1 189290 primary and final", out.getvalue())
            self.assertIn("G2-H", out.getvalue())
            stack, _ = self.verified()
            with stack, self.assertRaises(FileExistsError):
                c.compare(root, 189290, repo=root)

    def test_a_checkpoint_other_than_the_winner_or_the_final_is_refused_and_nothing_is_written(self):
        eps = stage(4, lambda a, i: True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, eps, eps, winner=132503)
            (root / "arms/A4/benchmark/step_151432").mkdir(parents=True)
            c.g0.write_json(root / "arms/A4/benchmark/step_151432/result.json", done(eps))
            stack, _ = self.verified()
            with stack, self.assertRaises(ValueError):
                c.compare(root, 151432, repo=root, feature_fn=stub_features)
            self.assertEqual(list((root / "arms/A4").glob("compare_A1_*")), [])

    def test_the_final_checkpoint_is_the_last_of_the_grid_the_arm_was_prepared_with(self):
        eps = stage(4, lambda a, i: True)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build(root, eps, eps, grid=(10, 20, 30, 40, 50, 60), winner=30)
            (root / "arms/A4/benchmark/step_000060").mkdir(parents=True)
            c.g0.write_json(root / "arms/A4/benchmark/step_000060/result.json", done(eps))
            stack, _ = self.verified()
            with stack, redirect_stdout(io.StringIO()):
                result = c.compare(root, 60, repo=root, feature_fn=stub_features)
            self.assertEqual((result["role"], result["final_checkpoint"], result["selection_winner"]), ("final (matched phase) secondary", 60, 30))
            self.assertTrue((root / "arms/A4/compare_A1_step_000060.json").is_file())


@unittest.skipUnless((G0_ROOT / "arms/A1/benchmark/step_126900/result.json").is_file() and (G0_ROOT / "arms/A2/benchmark/step_088830/result.json").is_file(),
                     "G0's campaign is not mounted")
class FromG0sStoredTrials(unittest.TestCase):
    """The fork against G0's own record: A1 against A2 through this module's `analyse` reproduces G1's stored comparison number for number,
    and the diagnosis wrapper reproduces the diagnosis report's counts for A1."""

    @classmethod
    def setUpClass(cls):
        cls.a1 = c.g0.load_stage(G0_ROOT, "A1", "benchmark", 126900)
        cls.a2 = c.g0.load_stage(G0_ROOT, "A2", "benchmark", 88830)
        cls.stored = c.g0.read_json(G0_ROOT / "arms/A1/compare_A2_step_126900.json")
        cls.analysis = c.analyse(cls.a1["episodes"], cls.a2["episodes"])

    def test_every_axis_number_equals_the_stored_g1_comparison(self):
        for axis in AXES:
            mine, theirs = self.analysis["axes"][axis], self.stored["axes"][axis]
            for key in ("new_successes", "control_successes", "discordant", "mcnemar_exact_p", "gain_over_control", "new_drop", "new_held", "layouts"):
                self.assertEqual(mine["pooled"][key], theirs["pooled"][key], (axis, key))
            for level, cell in theirs["levels"].items():
                for key in ("new_successes", "control_successes", "discordant", "mcnemar_exact_p"):
                    self.assertEqual(mine["levels"][level][key], cell[key], (axis, level, key))
            self.assertEqual((mine["holm_p"], mine["beats_control"], mine["criterion_met"]),
                             (theirs["holm_p"], theirs["beats_control"], theirs["criterion_met"]), axis)
        for key in ("new_successes", "control_successes", "discordant", "mcnemar_exact_p", "gain_over_control", "layouts", "cost"):
            self.assertEqual(self.analysis["nominal"][key], self.stored["nominal"][key], key)

    def test_a1_recovered_103_of_133_fired_and_the_seed_rule_reads_it(self):
        r = self.analysis["recovered_of_fired"]["new"]
        self.assertEqual((r["pooled"]["fired"], r["pooled"]["recovered"]), (133, 103))
        self.assertEqual((r["levels"]["drop"]["recovered"], r["levels"]["move"]["recovered"]), (51, 52))
        self.assertIn("seed_rule", self.analysis)

    def test_the_held_out_block_counts_what_a_plain_count_of_the_stored_trials_gives(self):
        """Counted here from the raw episodes by (kind, object, bin), independently of `held_out_block`: A1 as the new arm, A2 as the control."""
        b = self.analysis["held_out"]
        for scope in ("nominal", *AXES):
            for kind in ("trained", "held_out"):
                a1 = [e for e in self.a1["episodes"] if e["axis"] == scope and e["kind"] == kind]
                a2 = [e for e in self.a2["episodes"] if e["axis"] == scope and e["kind"] == kind]
                cell = b["by_kind"][scope][kind]
                self.assertEqual((cell["trials"], cell["new"]["successes"]), (len(a1), sum(e["task_success"] for e in a1)), (scope, kind))
                self.assertEqual(cell["control"]["successes"], sum(e["task_success"] for e in a2), (scope, kind))
        self.assertEqual(sum(b["by_kind"][s]["held_out"]["trials"] for s in b["by_kind"]), 144)
        milk = [e for e in self.a1["episodes"] if e["axis"] == "nominal" and (e["object"], e["bin"]) == ("milk", "blue")]
        self.assertEqual(b["pairs"]["milk->blue"]["nominal"]["trials"], len(milk))
        self.assertEqual(b["pairs"]["milk->blue"]["nominal"]["new"]["successes"], sum(e["task_success"] for e in milk))
        self.assertEqual({k for k, v in b["pairs"].items()}, {"milk->blue", "bread->orange"})

    def test_the_diagnosis_wrapper_reproduces_the_reports_counts_for_a1(self):
        rows = c.trial_rows(G0_ROOT, "A1", 126900, self.a1["episodes"])
        d = c.diagnose(rows)
        self.assertEqual((d["drop_toppled"]["toppled"], d["drop_toppled"]["toppled_recovered"]), (12, 0))
        self.assertEqual((d["drop_toppled"]["upright"], d["drop_toppled"]["upright_recovered"]), (54, 51))
        self.assertEqual((d["flat_cereal"]["count"], d["flat_cereal"]["recovered"]), (4, 0))


if __name__ == "__main__":
    unittest.main()
