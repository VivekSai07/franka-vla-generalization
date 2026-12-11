"""The contact sheet's selection rule, key ticks, captions and PNG composition; no simulator (Pillow only). The rendering of real episodes
is exercised in `test_gate_sim` (robosuite image)."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments.gen_g2_data import plan as p
from experiments.gen_g2_data import sheet as s
from test_gate import ATTEMPTS, row, rows


def of_kind(rs, kind):
    return [r for r in rs if r["kind"] == kind]


class Selection(unittest.TestCase):
    def test_eight_per_kind_in_plan_order_by_a_fixed_stride_when_nothing_failed(self):
        chosen = s.select(rows())
        self.assertEqual([c["kind"] for c in chosen], ["drop"] * 8 + ["move"] * 8 + ["noise"] * 8)
        drop = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "drop"]
        self.assertEqual([c["index"] for c in of_kind(chosen, "drop")], [drop[12 * i + 6] for i in range(8)])
        noise = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "noise"]
        self.assertEqual([c["index"] for c in of_kind(chosen, "noise")], [noise[6 * i + 3] for i in range(8)])
        self.assertTrue(all(c["why"] == "stride" for c in chosen))

    def test_up_to_two_failed_rows_per_kind_are_included_first(self):
        indices = {k: [a["episode_index"] for a in ATTEMPTS if a["kind"] == k] for k in p.KINDS}
        failing = indices["drop"][5:8] + indices["move"][40:41] + indices["noise"][10:13]
        chosen = s.select(rows(failing=failing))
        why = {k: [(c["index"], c["why"]) for c in of_kind(chosen, k) if c["why"] == "failed"] for k in p.KINDS}
        self.assertEqual(why["drop"], [(i, "failed") for i in indices["drop"][5:7]])
        self.assertEqual(why["move"], [(indices["move"][40], "failed")])
        self.assertEqual(why["noise"], [(i, "failed") for i in indices["noise"][10:12]])
        self.assertTrue(all(len(of_kind(chosen, k)) == 8 for k in p.KINDS))

    def test_an_infeasible_or_not_admitted_row_counts_as_failed(self):
        target = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "move"][70]
        chosen = s.select(rows(infeasible=[target]))
        self.assertIn((target, "failed"), [(c["index"], c["why"]) for c in chosen])

    def test_drop_chooses_lying_targets_first_up_to_four_and_then_fills(self):
        drops = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "drop"]
        chosen = of_kind(s.select(rows(toppled=drops[20:30])), "drop")
        self.assertEqual([c["index"] for c in chosen if c["why"] == "lying"], drops[20:24])
        self.assertEqual(sum(c["why"] == "stride" for c in chosen), 4)
        self.assertEqual(len(chosen), 8)

    def test_a_failed_toppled_row_counts_toward_the_four(self):
        drops = [a["episode_index"] for a in ATTEMPTS if a["kind"] == "drop"]
        chosen = of_kind(s.select(rows(failing=drops[3:4], toppled=drops[3:30])), "drop")
        self.assertEqual([(c["index"], c["why"]) for c in chosen if c["why"] != "stride"],
                         [(drops[3], "failed")] + [(i, "lying") for i in drops[4:7]])

    def test_only_drop_has_a_lying_rule(self):
        others = [a["episode_index"] for a in ATTEMPTS if a["kind"] != "drop"]
        chosen = s.select(rows(toppled=others))
        self.assertTrue(all(c["why"] == "stride" for c in chosen))

    def test_the_choice_does_not_depend_on_row_order_or_on_anything_but_outcome_toppled_and_index(self):
        base = rows(failing=[10, 11, 110], toppled=range(0, 30))
        shuffled = [dict(r, wall_seconds=float(i), frames=i, recoveries=7) for i, r in enumerate(reversed(base))]
        self.assertEqual(s.select(base), s.select(shuffled))

    def test_a_kind_with_fewer_than_eight_rows_yields_them_all(self):
        few = [r for r in rows() if r["kind"] != "noise"] + of_kind(rows(), "noise")[:5]
        self.assertEqual(len(of_kind(s.select(few), "noise")), 5)


class KeyTicks(unittest.TestCase):
    phases = ["approach"] * 50 + ["descend"] * 30 + ["close"] * 30 + ["lift"] * 45 + ["move"] * 75 + ["lower"] * 45 + ["open"] * 30
    phases2 = ["approach"] * 40 + ["descend"] * 30 + ["close"] * 30 + ["lift"] * 45 + ["move"] * 75 + ["lower"] * 45

    def ticks(self, **kw):
        base = dict(kind="drop", n=len(self.phases), events=[], recovery_log=[], phases=self.phases, bursts=[])
        base.update(kw)
        return {k["label"]: (k["tick"], k["source"]) for k in s.key_ticks(**base)}

    def test_a_drop_with_a_recovery_shows_start_fire_replan_mid_recovery_carry_and_final(self):
        phases = self.phases + self.phases2
        t = self.ticks(events=[{"kind": "force_open", "tick": 70}], phases=phases, n=len(phases),
                       recovery_log=[{"trigger": "lost_grasp", "tick": 90, "replan_tick": 100}])
        carry = phases.index("move", 100)
        self.assertEqual(carry, 155)
        self.assertEqual(t["start"], (0, "first"))
        self.assertEqual(t["fire"], (70, "event"))
        self.assertEqual(t["replan"], (100, "recovery_log"))
        self.assertEqual(t["carry"], (carry, "move phase after the last replan"))
        self.assertEqual(t["mid_recovery"][0], (100 + carry) // 2)
        self.assertEqual(t["final"], (len(phases) - 1, "last"))

    def test_a_teleport_replan_uses_its_tick_and_the_last_recovery_for_the_carry(self):
        log = [{"trigger": "teleport", "tick": 20, "replan_tick": 20}, {"trigger": "lost_grasp", "tick": 190, "replan_tick": 235}]
        phases = self.phases + self.phases2
        t = self.ticks(kind="move", events=[{"kind": "teleport", "tick": 20}], recovery_log=log, phases=phases, n=len(phases))
        self.assertEqual(t["fire"][0], 20)
        self.assertEqual(t["replan"][0], 20)
        self.assertEqual(t["carry"][0], phases.index("move", 235))
        self.assertGreater(t["carry"][0], 400)

    def test_noise_has_bursts_instead_of_a_fire_and_a_reanchor_instead_of_a_replan(self):
        t = self.ticks(kind="noise", events=[{"kind": "burst", "tick": 33}, {"kind": "burst", "tick": 90}], bursts=[[33, 7], [90, 5]])
        self.assertEqual(t["fire"], (33, "first burst"))
        self.assertEqual(t["replan"], (40, "first burst end (re-anchor)"))
        self.assertEqual(t["carry"][0], self.phases.index("move"))

    def test_absent_ticks_are_none_not_invented(self):
        t = self.ticks()
        self.assertEqual((t["fire"][0], t["replan"][0], t["mid_recovery"][0]), (None, None, None))
        self.assertEqual((t["start"][0], t["final"][0]), (0, len(self.phases) - 1))

    def test_no_move_phase_after_an_infeasible_replan_leaves_the_carry_absent_and_the_mid_before_the_end(self):
        phases = self.phases[:120]
        t = self.ticks(events=[{"kind": "force_open", "tick": 90}], recovery_log=[{"trigger": "lost_grasp", "tick": 95, "replan_tick": 110, "infeasible": True}],
                       phases=phases, n=len(phases))
        self.assertIsNone(t["carry"][0])
        self.assertEqual(t["mid_recovery"][0], (110 + 119) // 2)

    def test_an_episode_with_no_frames_has_no_tick_at_all(self):
        for kind in ("move", "drop", "noise"):
            keys = s.key_ticks(kind, 0, [{"kind": "teleport", "tick": 0}], [], [], [[0, 5]] if kind == "noise" else [])
            self.assertEqual([k["label"] for k in keys], list(s.LABELS))
            self.assertEqual([k["tick"] for k in keys], [None] * len(s.LABELS))

    def test_every_tick_is_inside_the_episode(self):
        t = self.ticks(events=[{"kind": "force_open", "tick": 10_000}], recovery_log=[{"trigger": "lost_grasp", "tick": 9, "replan_tick": 10_001}])
        self.assertTrue(all(v[0] is None or 0 <= v[0] < len(self.phases) for v in t.values()))


class Caption(unittest.TestCase):
    def test_caption_names_layout_kind_object_outcome_toppled_and_recoveries(self):
        a = ATTEMPTS[3]
        r = row(a, success=False, reason="no_loss", toppled=True)
        r["recoveries"], r["expert_reason"] = 2, "grasp"
        text = s.caption(r)
        for needle in (a["layout_id"], a["kind"], a["object"], "no_loss", "grasp", "toppled=yes", "recoveries=2"):
            self.assertIn(needle, text)
        ok = s.caption(row(a))
        self.assertIn("success", ok)
        self.assertIn("toppled=no", ok)


class Composition(unittest.TestCase):
    def tiles(self, none_at=None):
        return [None if k == none_at else np.full((256, 256, 3), 40 * k + 20, np.uint8) for k in range(6)]

    def test_a_strip_has_six_tiles_a_caption_band_and_a_marked_missing_tile(self):
        keys = [{"label": n, "tick": None if n == "fire" else 10, "source": "x"} for n in s.LABELS]
        image = s.make_strip(self.tiles(none_at=1), keys, "caption text")
        self.assertEqual(image.size, (6 * s.TILE, s.TILE + s.BAND + s.LABEL_BAND))
        arr = np.asarray(image)
        self.assertEqual(tuple(arr[s.BAND + s.LABEL_BAND + 100, s.TILE + 100]), tuple(s.MISSING_RGB))
        self.assertEqual(tuple(arr[s.BAND + s.LABEL_BAND + 100, 100]), (20, 20, 20))
        self.assertGreater(int((arr[:s.BAND] != 255).any(axis=2).sum()), 0)   # text was drawn into the caption band

    def test_compose_stacks_the_strips_of_a_kind_into_one_png(self):
        from PIL import Image
        keys = [{"label": n, "tick": 1, "source": "x"} for n in s.LABELS]
        strips = [s.make_strip(self.tiles(), keys, f"episode {i}") for i in range(8)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sheet_drop.png"
            s.compose(strips, path)
            image = Image.open(path)
            self.assertEqual(image.size, (strips[0].width, sum(x.height for x in strips)))
            image.close()
            with self.assertRaises(SystemExit):
                s.compose(strips, path)


class Manifest(unittest.TestCase):
    def test_the_manifest_records_the_rule_the_rows_and_why_each_was_chosen(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows_dir = Path(tmp) / "rows"
            rows_dir.mkdir()
            (rows_dir / "gate_all_00.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows(toppled=range(0, 12))))
            out = Path(tmp) / "sheet"
            out.mkdir()
            s.main(["select", "--rows", str(rows_dir), "--out", str(out)])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(len(manifest["episodes"]), 24)
            self.assertEqual(sorted(manifest["row_files_sha256"]), ["gate_all_00.jsonl"])
            self.assertIn("lying", manifest["rule"])
            self.assertEqual(sum(e["why"] == "lying" for e in manifest["episodes"]), 4)
            self.assertEqual(manifest["episodes"][0].keys() >= {"index", "identity", "layout_id", "kind", "object", "why"}, True)
            with self.assertRaises(SystemExit):
                s.main(["select", "--rows", str(rows_dir), "--out", str(out)])


if __name__ == "__main__":
    unittest.main()
