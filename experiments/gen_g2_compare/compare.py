"""G2's primary test (spec E4, G2-g): arm A4 (X-VLA trained on G1's randomized data plus G2's recovery episodes) against A1 (126,900) on G0's
benchmark tier.

Outside G0's frozen core: `gen_eval.evaluate.compare` reads one arm's own drops. This module loads both arms' stages through the evaluator's own
loaders (read only), applies G0's own statistics (`gen_eval.stats`), and refuses unless both arms were prepared with the pinned core, the same
plan, feasibility and dropped trials, and every trial of both arms is present.

Per axis 1-5, on the perturbed trials paired by layout: exact McNemar of A4 against A1 (discordant pairs), Holm over the five axes, alpha 0.05.
Criterion per axis: A4 HOLDS the axis (G0 D13: A4's own paired drop, nominal minus perturbed, has a 95% interval upper bound of at most 10
points) AND beats A1 (more successes on the axis's perturbed trials and Holm-adjusted p below 0.05). The primary criterion (G2-g) is the
disturbance axis's. Nominal is reported with intervals; A4 more than 5 points below A1 is flagged as a cost. Levels are descriptive, unadjusted.
The seed rule G2-h is computed and printed before any claim; U10 says what an extra A1 seed would change.

A4's checkpoint is the selection winner or the final checkpoint (the last of the six the arm was prepared with, the matched phase of A1's
126,900); A1's is 126,900, its own final. The benchmark tier never chooses a checkpoint.
"""
import argparse
import json
from pathlib import Path

from experiments.gen_eval import evaluate as g0, protocol as g0_protocol, stats

G0_CORE_SHA256 = "512806282b1fb2d7ebdf516ef02cd07d4e1ec1fd559f6a76a060eb8330121ce5"
NEW_ARM, CONTROL = "A4", "A1"
CONTROL_CHECKPOINT = 126900
AXES = g0_protocol.AXES[1:]
ALPHA, NOMINAL_COST = 0.05, 0.05
SEED_GAIN, SEED_FLIP_LAYOUTS = 0.10, 5   # G2-h: "about 10 points" and "about 5 layouts", read as exactly these numbers
FLAT_CEREAL_M = -0.05                     # the diagnosis's rule: cereal centre this far below its start 40 ticks after the event
SEED_TRIGGERED = "G2-H TRIGGERED: run one more A1 seed (E6) before any claim"
U10_RULE = ("U10: after an extra A1 seed, A4 is claimed to beat A1 on an axis only if it beats each A1 seed separately "
            "(paired exact McNemar, Holm over five per seed); held is reported per seed; no further seeds")
CAVEAT = ("conditional on these checkpoints and the one training seed per arm; layouts are the independent units; the data differs: A4 saw "
          "8/9 of an epoch of G1's and G2's episodes together (the recovery episodes are the treatment, the longer episodes and the re-derived "
          "force constants come with them), A1 8/9 of an epoch of G1's; G0's `move` (8 cm at 6 cm) and `drop` (5 cm, 10 ticks) lie inside G2's "
          "training ranges, so this tests interpolation in the disturbance parameters (FAILURES #75); 'held' is A4's own paired drop against "
          "its own nominal (upper bound at most 10 points)")


def _pairs(new_by, old_by, axis):
    """Layouts with a nominal trial and an `axis` trial in both arms, in sorted order."""
    return sorted(lid for lid, a in new_by if a == axis and (lid, "nominal") in new_by and (lid, "nominal") in old_by
                  and (lid, axis) in old_by)


def _own_drop(by, layouts, axis):
    """An arm's own paired drop (nominal minus perturbed) over `layouts`."""
    return stats.paired_drop([dict(object=by[(lid, "nominal")]["object"], nominal=by[(lid, "nominal")]["task_success"],
                                   perturbed=by[(lid, axis)]["task_success"]) for lid in layouts])


def _cell(new_by, old_by, layouts, axis):
    """One axis (or one level of it) over `layouts`: A4 against A1 on the perturbed trials, and each arm's own drop."""
    new_p = [new_by[(lid, axis)] for lid in layouts]
    old_p = [old_by[(lid, axis)] for lid in layouts]
    b = sum(1 for n, o in zip(new_p, old_p) if n["task_success"] and not o["task_success"])
    c = sum(1 for n, o in zip(new_p, old_p) if o["task_success"] and not n["task_success"])
    # `paired_drop` is mean(nominal - perturbed): with A4 as "nominal" and A1 as "perturbed" it is A4's gain over A1
    gain = stats.paired_drop([dict(object=n["object"], nominal=n["task_success"], perturbed=o["task_success"])
                              for n, o in zip(new_p, old_p)])
    new_drop, old_drop = _own_drop(new_by, layouts, axis), _own_drop(old_by, layouts, axis)
    return dict(layouts=len(layouts), new_successes=sum(n["task_success"] for n in new_p),
                control_successes=sum(o["task_success"] for o in old_p), discordant=dict(new_only=b, control_only=c),
                mcnemar_exact_p=stats.mcnemar(b, c), gain_over_control=gain, new_drop=new_drop, new_held=stats.held(new_drop),
                control_drop=old_drop, control_held=stats.held(old_drop))


def margin_layouts(drop, layouts):
    """The distance of a drop's upper bound to the held line, in layouts: positive = held with that much room, negative = not held."""
    return None if drop["hi"] is None else float((stats.HELD_MAX_DROP - drop["hi"]) * layouts)


def _arm_counts(episodes):
    successes = sum(1 for e in episodes if e["task_success"])
    return dict(successes=successes, rate=successes / len(episodes) if episodes else None)


def held_out_block(new_episodes, old_episodes):
    """DESCRIPTIVE (no p-values, no claim; E5): both arms' successes on G0's `held_out` and `trained` trials (`kind`), for nominal and for each axis,
    and for each held-out pair (the planned `HELD_OUT_PAIRS`: milk -> blue is the one the spec's prediction names) on nominal and on the five
    axes together. Both arms hold the same trials (`analyse` refuses otherwise); the kind of a trial is the plan's and must agree."""
    old_by = {(e["layout_id"], e["axis"]): e for e in old_episodes}
    rows = []
    for e in new_episodes:
        o = old_by[(e["layout_id"], e["axis"])]
        if (e["kind"], e["object"], e["bin"]) != (o["kind"], o["object"], o["bin"]):
            raise ValueError(f"trial {e['layout_id']}:{e['axis']} differs in kind, object or bin between the arms")
        rows.append((e, o))

    def cell(pairs):
        return dict(trials=len(pairs), new=_arm_counts([n for n, _ in pairs]), control=_arm_counts([o for _, o in pairs]))

    by_kind = {scope: {kind: cell([(n, o) for n, o in rows if n["axis"] == scope and n["kind"] == kind]) for kind in ("trained", "held_out")}
               for scope in ("nominal", *AXES)}
    pairs = {}
    for obj, colour in sorted(g0_protocol.HELD_OUT_PAIRS):
        mine = [(n, o) for n, o in rows if (n["object"], n["bin"]) == (obj, colour)]
        pairs[f"{obj}->{colour}"] = dict(nominal=cell([(n, o) for n, o in mine if n["axis"] == "nominal"]),
                                         perturbed=cell([(n, o) for n, o in mine if n["axis"] != "nominal"]))
    return dict(by_kind=by_kind, pairs=pairs, note="descriptive: counts and rates only, no test and no claim; trials are not independent across axes")


def recovered_of_fired(episodes, axis="disturbance"):
    """Fired and recovered counts of the disturbance trials, pooled and per level."""
    rows = [e for e in episodes if e["axis"] == axis]

    def count(subset):
        fired = [e for e in subset if e["disturbance_fired"]]
        return dict(trials=len(subset), fired=len(fired), recovered=sum(1 for e in fired if e["recovered"]), not_fired=len(subset) - len(fired))

    return dict(pooled=count(rows), levels={level: count([e for e in rows if e["level"] == level]) for level in sorted({e["level"] for e in rows})})


def seed_rule(axes):
    """G2-h, pre-registered, computed on the analysed axes: triggered when A4 beats A1 on disturbance by less than 10 points (a gain at or
    below zero is below 10 points), or flips an axis across the held line (A4's held verdict differs from A1's) fragilely: the margin of each arm is
    |0.10 - its own paired-drop upper bound| x the axis's paired layouts, and the flip is fragile when the SMALLER of the two margins is under 5
    layouts (controller ruling, before any A4 trial: an A1 verdict within 5 layouts of the line is as fragile as A4's)."""
    gain = axes["disturbance"]["pooled"]["gain_over_control"]["estimate"]
    reasons, flips = [], {}
    if gain < SEED_GAIN:
        reasons.append(f"A4 beats A1 on disturbance by {gain * 100:+.1f} points (< {SEED_GAIN * 100:.0f})")
    for axis, entry in axes.items():
        pooled = entry["pooled"]
        if pooled["new_held"] is None or pooled["control_held"] is None or pooled["new_held"] == pooled["control_held"]:
            continue
        margins = dict(new=margin_layouts(pooled["new_drop"], pooled["layouts"]), control=margin_layouts(pooled["control_drop"], pooled["layouts"]))
        smaller = min(abs(margins["new"]), abs(margins["control"]))
        flips[axis] = dict(new_held=pooled["new_held"], control_held=pooled["control_held"], margin_layouts=margins, smaller_margin=smaller)
        if smaller < SEED_FLIP_LAYOUTS:
            reasons.append(f"{axis}: held flips (A4 {pooled['new_held']}, A1 {pooled['control_held']}) with margins A4 {abs(margins['new']):.1f}, "
                           f"A1 {abs(margins['control']):.1f} layouts (smaller {smaller:.1f} < {SEED_FLIP_LAYOUTS})")
    return dict(triggered=bool(reasons), reasons=reasons, disturbance_gain=gain, flips=flips,
                thresholds=dict(gain_points=SEED_GAIN * 100, flip_layouts=SEED_FLIP_LAYOUTS), rule_if_triggered=U10_RULE)


def u10_rule(per_seed):
    """After an extra A1 seed: `per_seed` is {seed name: analysis of A4 against that seed}. A4 is claimed to beat A1 on an axis only if it beats
    EACH seed on it (each analysis already carries exact McNemar and Holm over five for its own seed); held is reported per seed; no more seeds.
    The primary criterion needs A4 to hold the axis and to beat every seed."""
    if len(per_seed) < 2:
        raise ValueError("U10 needs the analyses against at least two A1 seeds")
    out = {}
    for axis in AXES:
        beats = {name: bool(a["axes"][axis]["beats_control"]) for name, a in per_seed.items()}
        held = {name: dict(new=a["axes"][axis]["pooled"]["new_held"], control=a["axes"][axis]["pooled"]["control_held"])
                for name, a in per_seed.items()}
        new_held = all(h["new"] for h in held.values())
        out[axis] = dict(beats_each_seed=beats, beats_all_seeds=all(beats.values()), held_per_seed=held,
                         criterion_met=bool(all(beats.values()) and new_held))
    return out


def analyse(new_episodes, old_episodes):
    """The E4 read-out over two complete benchmark stages (lists of episode records)."""
    new_by = {(e["layout_id"], e["axis"]): e for e in new_episodes}
    old_by = {(e["layout_id"], e["axis"]): e for e in old_episodes}
    if len(new_by) != len(new_episodes) or len(old_by) != len(old_episodes):
        raise ValueError("duplicate trials in a stage")
    if set(new_by) != set(old_by):
        raise ValueError("the two arms do not hold the same trials")
    axes, raw = {}, {}
    for axis in AXES:
        layouts = _pairs(new_by, old_by, axis)
        entry = dict(pooled=_cell(new_by, old_by, layouts, axis), levels={})
        for level in sorted({new_by[(lid, axis)]["level"] for lid in layouts}):
            subset = [lid for lid in layouts if new_by[(lid, axis)]["level"] == level]
            entry["levels"][level] = _cell(new_by, old_by, subset, axis)
        axes[axis], raw[axis] = entry, entry["pooled"]["mcnemar_exact_p"]
    holm = stats.holm(raw)
    for axis, entry in axes.items():
        pooled = entry["pooled"]
        entry["holm_p"] = holm[axis]
        entry["beats_control"] = bool(pooled["new_successes"] > pooled["control_successes"] and holm[axis] < ALPHA)
        entry["criterion_met"] = bool(pooled["new_held"] and entry["beats_control"])
        entry["margin_layouts"] = dict(new=margin_layouts(pooled["new_drop"], pooled["layouts"]),
                                       control=margin_layouts(pooled["control_drop"], pooled["layouts"]))
    layouts = sorted(lid for lid, a in new_by if a == "nominal")
    nominal = _cell(new_by, old_by, layouts, "nominal")
    for key in ("new_drop", "new_held", "control_drop", "control_held"):
        nominal.pop(key)
    nominal["cost"] = bool(nominal["gain_over_control"]["estimate"] < -NOMINAL_COST)
    return dict(axes=axes, nominal=nominal, holm=holm, criterion_met={axis: axes[axis]["criterion_met"] for axis in axes},
                primary=dict(axis="disturbance", held=axes["disturbance"]["pooled"]["new_held"], beats_control=axes["disturbance"]["beats_control"],
                             criterion_met=axes["disturbance"]["criterion_met"]),
                recovered_of_fired=dict(new=recovered_of_fired(new_episodes), control=recovered_of_fired(old_episodes)),
                held_out=held_out_block(new_episodes, old_episodes),
                seed_rule=seed_rule(axes))


# --- the diagnosis's classifier on the trials (E5) -------------------------------------------------------------------

def trial_rows(root, arm, checkpoint, episodes, feature_fn=None):
    """`gen_g2_diagnosis.features.features` of every trial of the stage (its stored `episode.json` and `trace.npz`), read only."""
    if feature_fn is None:
        from experiments.gen_g2_diagnosis.features import features as feature_fn
    directory = g0_protocol.stage_dir(root, arm, "benchmark", checkpoint)
    return [feature_fn(str(g0_protocol.trial_folder(directory, e)), arm) for e in episodes]


def diagnose(rows):
    """The diagnosis's tables on one arm's trial rows: failed-recovery classes per level, toppled drops, flat cereal (annotated, never
    rescored), and the first cause of each distractor failure whose nominal twin succeeded."""
    from experiments.gen_g2_diagnosis import classify
    nominal = {r["layout"]: r["success"] for r in rows if r["axis"] == "nominal"}
    levels = sorted({r["level"] for r in rows if r["axis"] == "disturbance"})
    recovery = {level: dict(sorted(_count(classify.recovery_class(r) for r in rows if r["axis"] == "disturbance" and r["level"] == level).items()))
                for level in levels}
    fired_drops = [r for r in rows if r["axis"] == "disturbance" and r["level"] == "drop" and r["fired"]]
    toppled = [r for r in fired_drops if r["target_rise_after"] < classify.TOPPLED_M]
    upright = [r for r in fired_drops if r["target_rise_after"] >= classify.TOPPLED_M]
    flat = [r for r in fired_drops if r["object"] == "cereal" and r["target_rise_after"] < FLAT_CEREAL_M]
    distractors = [r for r in rows if r["axis"] == "distractors" and not r["success"] and nominal.get(r["layout"])]
    return dict(
        recovery_classes=recovery,
        drop_toppled=dict(toppled=len(toppled), toppled_recovered=sum(1 for r in toppled if r["success"]),
                          upright=len(upright), upright_recovered=sum(1 for r in upright if r["success"]),
                          rule=f"target centre below its start by more than {-classify.TOPPLED_M * 100:g} cm 40 ticks after the release"),
        flat_cereal=dict(count=len(flat), recovered=sum(1 for r in flat if r["success"]), ordinals=sorted(r["ordinal"] for r in flat),
                         annotation="expert-infeasible pose (spec U2): the expert cannot grasp a cereal lying flat; annotated only, every success "
                                    "count in this file includes these trials and none is rescored or removed",
                         rule=f"fired `drop` trial of the cereal whose target centre is below its start by more than {-FLAT_CEREAL_M * 100:g} cm "
                              "40 ticks after the release (the diagnosis's rule)"),
        distractor_failures=dict(attributable=len(distractors),
                                 classes=dict(sorted(_count(classify.distractor_class(r) for r in distractors).items()))))


def _count(items):
    out = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out


# --- the stage pair --------------------------------------------------------------------------------------------------

def check_pair(new, old, new_stage, old_stage, checkpoint, winner, final):
    """Raises unless the two arms are comparable and `checkpoint` is one the selection allows. Returns the checkpoint's role."""
    for name, prepared in ((NEW_ARM, new), (CONTROL, old)):
        if prepared["core"]["sha256"] != G0_CORE_SHA256:
            raise ValueError(f"{name} was prepared with a shared core other than the pinned {G0_CORE_SHA256[:12]}")
    for key in ("plan_sha256", "feasibility_sha256", "dropped_trials"):
        if new[key] != old[key]:
            raise ValueError(f"the two arms were prepared with different {key}")
    if checkpoint not in (winner, final):
        raise ValueError(f"checkpoint {checkpoint} is neither the selection winner {winner} nor the final checkpoint {final}; "
                         "the benchmark tier never chooses a checkpoint")
    if new_stage["planned_trials"] != old_stage["planned_trials"] or new_stage["dropped_trials"] != old_stage["dropped_trials"]:
        raise ValueError("the stages do not plan the same trials")
    for name, stage in ((NEW_ARM, new_stage), (CONTROL, old_stage)):
        if stage["status"] != "complete" or len(stage["episodes"]) != stage["planned_trials"] or stage["missing_ordinals"]:
            raise ValueError(f"{name}'s benchmark stage is not complete")
    return "primary and final" if checkpoint == winner == final else "primary" if checkpoint == winner else "final (matched phase) secondary"


def compare(root, checkpoint, repo=g0.ROOT, feature_fn=None):
    """A4 at `checkpoint` against A1 at 126,900 on the benchmark tier; writes `arms/A4/compare_A1_step_<checkpoint>.json`."""
    root = Path(root)
    new, old = g0.load_prepared(root, NEW_ARM), g0.load_prepared(root, CONTROL)
    for prepared in (old, new):
        g0.verify_core(prepared, repo)
        g0.verify_manifests(root, prepared)
        g0.verify_textures(prepared, repo)
        g0.verify_arm(prepared, repo, deep=True)
    winner = g0.read_json(root / "arms" / NEW_ARM / "selection.json")["winner"]
    final = max(int(key) for key in new["checkpoints"])
    new_stage = g0.load_stage(root, NEW_ARM, "benchmark", checkpoint)
    old_stage = g0.load_stage(root, CONTROL, "benchmark", CONTROL_CHECKPOINT)
    role = check_pair(new, old, new_stage, old_stage, checkpoint, winner, final)
    analysis = analyse(new_stage["episodes"], old_stage["episodes"])
    diagnosis = {NEW_ARM: diagnose(trial_rows(root, NEW_ARM, checkpoint, new_stage["episodes"], feature_fn)),
                 CONTROL: diagnose(trial_rows(root, CONTROL, CONTROL_CHECKPOINT, old_stage["episodes"], feature_fn))}
    result = dict(arm=NEW_ARM, control_arm=CONTROL, checkpoint=checkpoint, control_checkpoint=CONTROL_CHECKPOINT, role=role,
                  selection_winner=winner, final_checkpoint=final, core_sha256=new["core"]["sha256"], arm_sha256=new["arm"]["sha256"],
                  control_arm_sha256=old["arm"]["sha256"], model_sha256=new["checkpoints"][str(checkpoint)]["model_sha256"],
                  **analysis, diagnosis=diagnosis, caveat=CAVEAT)
    g0.write_new_json(root / "arms" / NEW_ARM / f"compare_{CONTROL}_step_{checkpoint:06d}.json", result)
    for line in render(result):
        print(line, flush=True)
    return result


# --- what it prints --------------------------------------------------------------------------------------------------

def _drop(drop):
    return f"{drop['estimate'] * 100:+.1f} [{drop['lo'] * 100:+.1f}, {drop['hi'] * 100:+.1f}]"


def _rate(c):
    return "n/a" if c["rate"] is None else f"{c['rate'] * 100:.1f}%"


def render(result):
    """The lines `compare` prints, from the result it writes."""
    lines = [f"COMPARE_{NEW_ARM}_VS_{CONTROL} {result['checkpoint']} {result['role']} criterion {result['criterion_met']} nominal "
             f"{result['nominal']['new_successes']}/{result['nominal']['layouts']} vs {result['nominal']['control_successes']} "
             f"holm {{{', '.join(f'{k}: {round(v, 6)}' for k, v in result['holm'].items())}}}"]
    primary = result["primary"]
    lines.append(f"PRIMARY (G2-g) disturbance: {NEW_ARM} holds {primary['held']}, beats {CONTROL} {primary['beats_control']} "
                 f"-> criterion {'MET' if primary['criterion_met'] else 'NOT met'}")
    for axis, entry in result["axes"].items():
        p = entry["pooled"]
        lines.append(f"AXIS {axis}: {NEW_ARM} {p['new_successes']}/{p['layouts']} vs {CONTROL} {p['control_successes']}; discordant "
                     f"{p['discordant']['new_only']}/{p['discordant']['control_only']}; p {p['mcnemar_exact_p']:.4g}; holm {entry['holm_p']:.4g}; "
                     f"gain {_drop(p['gain_over_control'])}; drop {NEW_ARM} {_drop(p['new_drop'])} held {p['new_held']}, "
                     f"{CONTROL} {_drop(p['control_drop'])} held {p['control_held']}; beats {entry['beats_control']}; "
                     f"margins (layouts to the held line, + held) {NEW_ARM} {entry['margin_layouts']['new']:+.1f}, {CONTROL} {entry['margin_layouts']['control']:+.1f}")
    for level, p in result["axes"]["disturbance"]["levels"].items():
        lines.append(f"LEVEL disturbance {level}: {NEW_ARM} {p['new_successes']}/{p['layouts']} vs {CONTROL} {p['control_successes']}; "
                     f"discordant {p['discordant']['new_only']}/{p['discordant']['control_only']}; p {p['mcnemar_exact_p']:.4g}; "
                     f"drop {NEW_ARM} {_drop(p['new_drop'])} held {p['new_held']}")
    n = result["nominal"]
    lines.append(f"NOMINAL: {NEW_ARM} {n['new_successes']}/{n['layouts']} vs {CONTROL} {n['control_successes']}; gain {_drop(n['gain_over_control'])}; "
                 f"p {n['mcnemar_exact_p']:.4g}; {'COST: more than 5 points below ' + CONTROL if n['cost'] else 'no cost (not more than 5 points below ' + CONTROL + ')'}")
    held_out = result["held_out"]

    def share(c):
        return f"{NEW_ARM} {c['new']['successes']}/{c['trials']} ({_rate(c['new'])}) vs {CONTROL} {c['control']['successes']} ({_rate(c['control'])})"

    for scope, kinds in held_out["by_kind"].items():
        lines.append(f"HELD_OUT (descriptive, no test) {scope}: held-out {share(kinds['held_out'])}; trained {share(kinds['trained'])}")
    for pair, scopes in held_out["pairs"].items():
        lines.append(f"HELD_OUT_PAIR {pair} (descriptive): nominal {share(scopes['nominal'])}; five axes together {share(scopes['perturbed'])}")
    for arm, key in ((NEW_ARM, "new"), (CONTROL, "control")):
        r = result["recovered_of_fired"][key]
        lines.append(f"RECOVERED {arm}: {r['pooled']['recovered']}/{r['pooled']['fired']} fired ({r['pooled']['not_fired']} not fired); "
                     + "; ".join(f"{level} {c['recovered']}/{c['fired']}" for level, c in r["levels"].items()))
    for arm, d in result["diagnosis"].items():
        t, f = d["drop_toppled"], d["flat_cereal"]
        lines.append(f"DIAGNOSIS {arm}: toppled drops recovered {t['toppled_recovered']}/{t['toppled']}, upright {t['upright_recovered']}/{t['upright']}; "
                     f"failed-recovery classes {json.dumps(d['recovery_classes'], sort_keys=True)}; "
                     f"distractor failures {d['distractor_failures']['attributable']} {json.dumps(d['distractor_failures']['classes'], sort_keys=True)}")
        lines.append(f"FLAT_CEREAL {arm}: {f['count']} fired drop trials (recovered {f['recovered']}) annotated expert-infeasible, ordinals {f['ordinals']}; "
                     "not rescored")
    rule = result["seed_rule"]
    if rule["triggered"]:
        lines += [SEED_TRIGGERED, *[f"  reason: {reason}" for reason in rule["reasons"]], U10_RULE]
    else:
        lines.append(f"G2-H not triggered: disturbance gain {rule['disturbance_gain'] * 100:+.1f} points (>= {SEED_GAIN * 100:.0f}) and no held flip "
                     f"with a smaller margin under {SEED_FLIP_LAYOUTS} layouts (flips {json.dumps(rule['flips'], sort_keys=True)})")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    primary = commands.add_parser("g0", help="E4 on G0's benchmark tier")
    primary.add_argument("--root", required=True, help="G0's campaign directory")
    primary.add_argument("--checkpoint", type=int, required=True)
    args = parser.parse_args(argv)
    compare(args.root, args.checkpoint)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
