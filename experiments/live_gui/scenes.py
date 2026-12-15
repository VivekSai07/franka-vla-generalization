"""Scene sources for the live GUI: a recorded G0 benchmark trial, or a seeded training-distribution scene. Robosuite image.

A scene is `dict(source, layout, trial, label, recorded, seed_used)`: `layout` in the form `gen_eval.scenes.restore` takes, `trial`
in the form `gen_eval.rollout.run` takes (condition as a dict). G0 trials are rebuilt from G0's plan with `gen_eval.protocol.trial_of`
and checked field for field against the recorded `episode.json`. Random scenes are drawn with G1's collection sampler
(`gen_g1_data.plan.draw_scene`, train pools), under a `live:random:<seed>` identity that no plan uses: they look like the training
distribution, but no expert has checked that their layout is feasible. Everything imported here is read-only.
"""
import json
from pathlib import Path

import numpy as np

from experiments.gen_eval import protocol
from experiments.gen_eval import scenes as g0_scenes
from experiments.gen_g1_data import plan as g1
from experiments.gen_scene import levels
from experiments.gen_scene.conditions import Condition

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CAMPAIGN = ROOT / "outputs/gen_g0/g0_20261109"
DEFAULT_ARM, DEFAULT_CHECKPOINT = "A4", 189290
RANDOM_LABEL = "training-distribution look · unverified layout"
# The outcome fields `gen_eval.rollout.run` adds to a trial (its `result` dict and `Disturbance.summary()`).
RESULT_KEYS = ("outcome", "task_success", "ticks", "placed_bin", "final_gripper_open", "cause", "first_lifted", "wrong_object",
               "distractor_displacement_m", "names", "wall_seconds", "max_lift_m", "grasp_lift", "recovered",
               "disturbance_fired", "disturbance_tick")


def _stage(campaign, arm, checkpoint):
    return protocol.stage_dir(campaign, arm, "benchmark", checkpoint)


def _episodes(campaign, arm, checkpoint):
    folders = sorted(_stage(campaign, arm, checkpoint).glob("trial_*"))
    return [(f, json.loads((f / "episode.json").read_text())) for f in folders if (f / "episode.json").is_file()]


def g0_index(campaign, arm=DEFAULT_ARM, checkpoint=DEFAULT_CHECKPOINT):
    """One row per recorded benchmark trial of `arm` at `checkpoint`, in ordinal order."""
    return [dict(ordinal=e["ordinal"], layout_id=e["layout_id"], axis=e["axis"], level=e["level"], object=e["object"], bin=e["bin"],
                 instruction=e["instruction"], task_success=bool(e["task_success"]), ticks=e["ticks"], cause=e["cause"],
                 folder=str(folder)) for folder, e in _episodes(campaign, arm, checkpoint)]


def g0_scene(campaign, ordinal, arm=DEFAULT_ARM, checkpoint=DEFAULT_CHECKPOINT):
    """The scene of recorded trial `ordinal`; raises ValueError unless the plan rebuilds exactly the trial that was recorded."""
    campaign = Path(campaign)
    folders = sorted(_stage(campaign, arm, checkpoint).glob(f"trial_{ordinal:04d}_*"))
    if len(folders) != 1:
        raise ValueError(f"{len(folders)} recorded trials with ordinal {ordinal} for {arm} at step {checkpoint}")
    folder = folders[0]
    episode = json.loads((folder / "episode.json").read_text())
    plan = json.loads((campaign / "plan/plan.json").read_text())
    layout = plan["layouts"][episode["layout_id"]]
    trial = protocol.trial_of(layout, episode["axis"], ordinal)
    if trial != {k: v for k, v in episode.items() if k not in RESULT_KEYS}:
        raise ValueError(f"trial {ordinal}: the plan's trial differs from the recorded episode {folder.name}")
    recorded = {k: episode[k] for k in RESULT_KEYS if k in episode}
    recorded.update(video=str(folder / "cameras.mp4"), folder=str(folder))
    verdict = "success" if episode["task_success"] else episode["cause"]
    label = f"G0 benchmark #{ordinal} · {trial['axis']} / {trial['level']} · {arm} recorded {verdict}"
    return dict(source="g0", layout=layout, trial=trial, label=label, recorded=recorded, seed_used=None)


def _stratum(seed):
    rng = np.random.default_rng(seed)
    cell = g1.TRAINED_CELLS[int(rng.integers(len(g1.TRAINED_CELLS)))]
    deck = g1.count_deck(1000)
    counts = list(deck)
    weights = np.array([deck[n] for n in counts], dtype=float)
    count = counts[int(rng.choice(len(counts), p=weights / weights.sum()))]
    quintile = int(rng.integers(g1.QUINTILES))
    region = "outer" if rng.uniform() < g1.OUTER_SHARE else "p2"
    return dict(cell=cell, distractor_count=count, quintile=quintile, region=region)


def _random_candidate(seed):
    identity = f"live:random:{seed}"
    body = g1.draw_scene(identity, _stratum(seed))
    layout = dict(body, layout_id=f"live_random_{seed}", tier="live", seed=g1.seed(f"{identity}:policy"),
                  home_pose_jitter_deg=g1._jitter(identity, {}))
    condition = layout["condition"]
    max_ticks = levels.DISTURBANCE_TICKS if condition["disturbance"] != "none" else levels.NOMINAL_TICKS
    trial = dict(ordinal=0, layout_id=layout["layout_id"], tier="live", seed=layout["seed"], seed_index=0, object=layout["object"],
                 bin=layout["bin"], blue_slot=layout["blue_slot"], cell=list(layout["cell"]), instruction=layout["instruction"],
                 kind="trained", distractor_count=layout["distractor_count"], distractors=layout["distractors"],
                 start=layout["start"], home_pose_jitter_deg=layout["home_pose_jitter_deg"], axis="randomized", level="train",
                 condition=condition, max_ticks=max_ticks)
    return layout, trial


def random_scene(seed, max_tries=20):
    """A training-distribution scene from `seed`; a seed whose scene cannot be drawn or restored moves to seed + 1, up to
    `max_tries` seeds, and `seed_used` names the one that worked."""
    failures = []
    for used in range(seed, seed + max_tries):
        try:
            layout, trial = _random_candidate(used)
            g0_scenes.restore(layout, Condition.from_dict(trial["condition"]))
        except (ValueError, RuntimeError) as error:
            failures.append(f"seed {used}: {error}")
            continue
        label = f"{RANDOM_LABEL} · seed {used}" + (f" (asked {seed})" if used != seed else "")
        return dict(source="random", layout=layout, trial=trial, label=label, recorded=None, seed_used=used)
    raise RuntimeError(f"no restorable random scene in seeds {seed}..{seed + max_tries - 1}: " + "; ".join(failures))
