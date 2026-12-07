"""Tables of the G2 diagnosis (docs/GEN_G2_DIAGNOSIS_20261207.md) from `features.py`'s output and M0's stored trials. Host Python, stdlib only.

    python3 experiments/gen_g2_diagnosis/classify.py features.json
"""
import collections
import glob
import json
import math
import sys

TOPPLED_M = -0.015   # target centre this far below its start 40 ticks after the disturbance: lying, not upright (checked on video)
M0 = "outputs/vla_inputs_eval/m0_20261030/arms"


def recovery_class(r):
    """First cause of a failed recovery, from events after the disturbance (after the forced-open window for `drop`)."""
    if not r["fired"]:
        return "not_fired"
    if r["success"]:
        return "success"
    if r["post_n_close"] == 0:
        return "no_reclose"
    if not r["post_contact"]:
        return "reclose_no_contact"
    if r["post_max_rise"] < 0.02:
        return "contact_no_lift"
    return "relifted_then_lost"


def distractor_class(r):
    """First cause of a distractor-axis failure whose nominal twin succeeded."""
    if r["first_lifted"] not in (None, r["object"]) or (r["distractor_moved"] and r["close_with_contact"] == 0):
        return "went_to_distractor"
    if r["target_max_rise"] >= 0.10 and r["n_close"] > 1:
        return "lost_in_carry"
    if r["contact_ticks"] > 0:
        return "contact_no_stable_lift"
    return "approach_miss"


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main(path):
    rows = json.load(open(path))
    nominal = {(r["arm"], r["layout"]): r["success"] for r in rows if r["axis"] == "nominal"}
    print("== validation on successes")
    s = [r for r in rows if r["arm"] == "A1" and r["axis"] == "disturbance" and r["success"] and r["fired"]]
    print("disturbance successes with re-close, contact and lift after the event:",
          sum(r["post_n_close"] > 0 and r["post_contact"] and r["post_max_rise"] > 0.02 for r in s), "/", len(s))
    s = [r for r in rows if r["arm"] == "A1" and r["axis"] == "distractors" and r["success"]]
    print("distractor successes with a distractor moved > 2 cm:", sum(bool(r["distractor_moved"]) for r in s), "/", len(s),
          "; with a close without target contact:", sum(r["close_without_contact"] > 0 for r in s))
    print("== disturbance: failed-recovery classes")
    for arm in ("A1", "A2", "A0"):
        for level in ("drop", "move"):
            rs = [r for r in rows if r["arm"] == arm and r["level"] == level]
            print(arm, level, dict(collections.Counter(recovery_class(r) for r in rs)))
    print("== drop: toppled (lying 40 ticks after the release) x success")
    toppled = {}
    for arm in ("A1", "A2", "A0"):
        rs = [r for r in rows if r["arm"] == arm and r["level"] == "drop" and r["fired"]]
        print(arm, dict(collections.Counter((r["target_rise_after"] < TOPPLED_M, r["success"]) for r in rs)))
        toppled[arm] = {(r["layout"], r["object"]) for r in rs if r["target_rise_after"] < TOPPLED_M}
    print("toppled layouts: all three arms", len(toppled["A1"] & toppled["A2"] & toppled["A0"]),
          "union", len(toppled["A1"] | toppled["A2"] | toppled["A0"]),
          dict(collections.Counter(o for _, o in toppled["A1"] | toppled["A2"] | toppled["A0"])))
    f = [r for r in rows if r["arm"] == "A1" and r["level"] == "drop" and r["fired"] and not r["success"]]
    print("A1 failed drops by object and pose:", dict(collections.Counter(
        (r["object"], "flat" if r["object"] == "cereal" and r["target_rise_after"] < -0.05 else
         "lying" if r["target_rise_after"] < TOPPLED_M else "upright") for r in f)))
    for level in ("drop", "move"):
        f = [r for r in rows if r["arm"] == "A1" and r["level"] == level and r["fired"] and not r["success"]]
        print(level, "A1 failures whose nominal twin also failed:", sum(not nominal[("A1", r["layout"])] for r in f), "/", len(f),
              "by object", dict(collections.Counter(r["object"] for r in f)))
    print("== distractors (A1)")
    f = [r for r in rows if r["arm"] == "A1" and r["axis"] == "distractors" and not r["success"]]
    own = [r for r in f if nominal[("A1", r["layout"])]]
    print("failures", len(f), "nominal twin also failed", len(f) - len(own), "attributable", len(own))
    print(dict(collections.Counter(distractor_class(r) for r in own)))
    for r in own:
        print("  ", r["ordinal"], r["level"], r["object"], distractor_class(r), r["first_lifted"], r["distractor_moved"])
    print("== held-out instructions, M0 comparison tier, A1 126,900 vs A2 88,830")
    a1 = {d["ordinal"]: d for d in (json.load(open(p)) for p in glob.glob(f"{M0}/A1/comparison/step_126900/trial_*/episode.json"))}
    a2 = {d["ordinal"]: d for d in (json.load(open(p)) for p in glob.glob(f"{M0}/A2/comparison/step_088830/trial_*/episode.json"))}
    groups = [("trained", lambda d: d["kind"] == "trained"), ("held_out", lambda d: d["kind"] == "held_out")]
    groups += [(f"{o} {k}", (lambda o, k: lambda d: d["object"] == o and d["kind"] == k)(o, k))
               for o in ("milk", "bread") for k in ("trained", "held_out")]
    for name, keep in groups:
        o = [k for k in a1 if keep(a1[k])]
        b = sum(a1[k]["task_success"] and not a2[k]["task_success"] for k in o)
        c = sum(a2[k]["task_success"] and not a1[k]["task_success"] for k in o)
        print(f"{name:16s} n={len(o)} A1={sum(a1[k]['task_success'] for k in o)} A2={sum(a2[k]['task_success'] for k in o)} "
              f"discordant {b}/{c} p={mcnemar(b, c):.3f} wrong_object A1={sum(a1[k]['cause'] == 'wrong_object' for k in o)} "
              f"A2={sum(a2[k]['cause'] == 'wrong_object' for k in o)}")


if __name__ == "__main__":
    main(sys.argv[1])
