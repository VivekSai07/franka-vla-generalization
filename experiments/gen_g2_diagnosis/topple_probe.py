"""Probe: can the frozen GenExpert grasp a target lying on its side? Robosuite image, CPU, no rendering, writes nothing in the repo.

For G1 plan layouts, reset the scene exactly as G1 did, then (toppled arm) rotate the target 90 degrees about its body x or y axis,
drop it from just above the table and settle 1 s; run GenExpert.run(render=False). The upright arm is the same layout unmodified.
"""
import json
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

from data_collection.benchmark import capture_state, restore_state, synchronize_observation
from experiments.gen_g1_data import plan as p
from experiments.gen_scene import compose
from experiments.gen_scene.expert import GenExpert
from experiments.props_scene.geometry import bbox

PLAN = "outputs/gen_g1_data/g1_20261110/plan.json"


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2])


def job(args):
    episode, mode = args
    model, resolved = compose.model_for(episode, p.condition_of(episode))
    scene = compose.reset(model, resolved["poses"], episode["home_pose_jitter_deg"])
    state = scene["initial_state"]
    obj = episode["object"]
    tilt = 0.0
    if mode != "upright":
        data = mujoco.MjData(model)
        restore_state(model, data, state)
        body = model.body(f"prop_{obj}")
        adr = int(model.joint(int(body.jntadr[0])).qposadr[0])
        axis = np.array([1.0, 0, 0]) if mode == "toppled_x" else np.array([0, 1.0, 0])
        q = data.qpos[adr + 3:adr + 7].copy()
        r = np.concatenate([[np.cos(np.pi / 4)], np.sin(np.pi / 4) * axis])
        data.qpos[adr + 3:adr + 7] = quat_mul(q, r)
        half = float(np.max(bbox(model, obj)[1]))
        data.qpos[adr + 2] = compose.table_top_z(model) + half + 0.01
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
        for _ in range(round(1.0 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        synchronize_observation(model, data)
        zz = data.xmat[body.id].reshape(3, 3)[2, 2]
        tilt = float(np.degrees(np.arccos(np.clip(zz, -1, 1))))
        state = capture_state(model, data)
    expert = GenExpert(model, resolved["primitive_names"])
    run = {"object": obj, "bin": episode["bin"], "seed": episode["seed"] if "seed" in episode else 0,
           "home_pose_jitter_deg": list(episode["home_pose_jitter_deg"])}
    result = expert.run(state, run, lambda f, t: None, render=False)
    return dict(layout=episode["layout_id"], object=obj, mode=mode, tilt_deg=tilt, success=result["success"],
                reason=result["reason"], phase=int(result["phase_reached"]), frames=int(result["frames"]))


def main(out, per_object):
    plan = json.load(open(PLAN))
    chosen = []
    for obj in ("milk", "bottle", "cereal", "can", "bread", "lemon"):
        eps = [e for e in plan["episodes"] if e["object"] == obj][:per_object]
        chosen += eps
    jobs = [(e, m) for e in chosen for m in ("upright", "toppled_x", "toppled_y")]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as pool:
        rows = []
        for r in pool.imap_unordered(job, jobs):
            rows.append(r)
            print(json.dumps(r), flush=True)
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
