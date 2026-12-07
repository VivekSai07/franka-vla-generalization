"""Per-trial event features from stored G0 benchmark trials (episode.json + trace.npz). Numpy only; read-only."""
import glob
import json
import os
import sys

import numpy as np

OPEN = 127.0          # props_scene GRIPPER_OPEN_CTRL: applied command <= this is "close"
LIFT = 0.02           # P2's lift threshold (2 cm)
ROOT = "outputs/gen_g0/g0_20261109/arms"
ARMS = (("A1", "step_126900"), ("A2", "step_088830"), ("A0", "step_101520"))


def runs(mask):
    """(start, end) index pairs of True runs."""
    m = np.asarray(mask, bool).astype(int)
    d = np.diff(np.concatenate([[0], m, [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def features(folder, arm):
    ep = json.load(open(os.path.join(folder, "episode.json")))
    t = np.load(os.path.join(folder, "trace.npz"))
    T = len(t["applied_action"])
    grip = t["applied_action"][:, 7]
    closed = grip <= OPEN
    contact = t["finger_contact"].astype(bool)
    xyz = t["props_xyz"][:T]
    z0 = xyz[0, :, 2]
    rise = xyz[:, :, 2] - z0
    disp = np.linalg.norm(xyz[:, :, :2] - xyz[0, :, :2], axis=2)
    box = t["target_box"][:T]
    area = (box[:, :, 2] - box[:, :, 0]) * (box[:, :, 3] - box[:, :, 1])
    close_runs = runs(closed)
    f = dict(
        arm=arm, ordinal=ep["ordinal"], layout=ep["layout_id"], axis=ep["axis"], level=ep["level"], object=ep["object"],
        bin=ep["bin"], kind=ep["kind"], instruction=ep["instruction"], success=ep["task_success"], cause=ep["cause"],
        ticks=T, max_ticks=ep["max_ticks"], first_lifted=ep["first_lifted"], names=ep["names"], n_props=len(ep["names"]),
        table_offset=ep["condition"]["table_offset_m"],
        n_close=len(close_runs), first_close=int(close_runs[0][0]) if close_runs else None,
        contact_ticks=int(contact.sum()), first_contact=int(np.argmax(contact)) if contact.any() else None,
        target_max_rise=float(rise[:, 0].max()), n_lift_runs=len(runs(rise[:, 0] > LIFT)),
        target_disp_end=float(disp[-1, 0]), target_max_disp=float(disp[:, 0].max()),
        distractor_max_disp=float(disp[:, 1:].max()) if xyz.shape[1] > 1 else 0.0,
        distractor_max_rise=float(rise[:, 1:].max()) if xyz.shape[1] > 1 else 0.0,
        distractor_moved=[ep["names"][i] for i in range(1, xyz.shape[1]) if disp[:, i].max() > 0.02],
        gripcam_area_first_close=float(area[close_runs[0][0], 1]) if close_runs else None,
        gripcam_visible_frac=float((area[:, 1] > 0).mean()), front_visible_frac=float((area[:, 0] > 0).mean()),
        front_area_mean=float(area[:, 0].mean()),
        final_closed=bool(closed[-1]), final_contact=bool(contact[-1]),
        fired=ep["disturbance_fired"], fire_tick=ep["disturbance_tick"], grasp_lift=ep["grasp_lift"],
        placed_bin=ep["placed_bin"],
        close_with_contact=sum(1 for a, b in close_runs if contact[a:b].any()),
        close_without_contact=sum(1 for a, b in close_runs if not contact[a:b].any()),
    )
    ft = ep["disturbance_tick"]
    if ft is not None:
        start = ft + 10 if ep["level"] == "drop" else ft
        post_closed = closed[start:]
        post_runs = runs(post_closed)
        f.update(
            post_n_close=len(post_runs),
            post_first_close=(int(post_runs[0][0]) if post_runs else None),
            post_close_with_contact=sum(1 for a, b in post_runs if contact[start + a:start + b].any()),
            post_contact=bool(contact[start:].any()),
            post_max_rise=float(rise[start:, 0].max()) if T > start else 0.0,
            post_lift_ticks=int((rise[start:, 0] > LIFT).sum()),
            post_ticks=max(0, T - start),
            target_rise_at_fire=float(rise[ft, 0]),
            target_disp_after=float(disp[min(T - 1, ft + 40), 0]),
            target_rise_after=float(rise[min(T - 1, ft + 40), 0]),
            distractor_rise_post=float(rise[start:, 1:].max()) if xyz.shape[1] > 1 and T > start else 0.0,
        )
    return f


def main(out):
    rows = []
    for arm, step in ARMS:
        for folder in sorted(glob.glob(f"{ROOT}/{arm}/benchmark/{step}/trial_*")):
            rows.append(features(folder, arm))
    json.dump(rows, open(out, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(len(rows), "rows")


if __name__ == "__main__":
    main(sys.argv[1])
