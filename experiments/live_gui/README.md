# live_gui — a browser viewer for the G2 policy in the props scene

A live GUI that runs the trained G2 policy (arm A4, `outputs/train/xvla_g2_recovery_v1/checkpoints/step_189290`) in the MuJoCo
props scene and shows it in a browser. Spec: `docs/superpowers/specs/2026-12-15-live-gui-testing-design.md`; plan:
`docs/superpowers/plans/2026-12-15-live-gui-testing.md`.

**This is a viewer, not an evaluation.** Nothing it shows is a result: it is not hash-bound, has no contract, no seal and no
`provenance()`, and nothing it records may be quoted as a success rate. Its episodes are written under `outputs/live_gui/<session>/`
and nowhere else.

## Scene sources (`scenes.py`)

- **G0 trial**: one recorded benchmark trial of arm A4 at step 189,290 (`outputs/gen_g0/g0_20261109`, 849 trials). The trial is
  rebuilt from G0's plan with `gen_eval.protocol.trial_of` and must equal the recorded `episode.json` minus its outcome fields
  (`RESULT_KEYS`), or loading refuses. The recorded outcome and video are kept for side-by-side viewing.
- **Random scene**: drawn from a seed with G1's collection sampler (`gen_g1_data.plan.draw_scene`, train pools) under the identity
  `live:random:<seed>`. It is labelled "training-distribution look · unverified layout": no expert feasibility pass has checked it.
  A seed whose scene fails to restore moves to the next seed (up to 20), and the seed actually used is shown.

## Launch

To be filled by the launcher task.

## Imported read-only

`experiments/gen_eval` (`protocol`, `scenes`), `experiments/gen_scene` (`levels`, `conditions`, and through them the scene engine),
`experiments/gen_g1_data/plan.py`, `experiments/props_p2_data/plan.py` (through G1's plan). All are hash-bound by their own seals,
cores or manifests: nothing here edits them, and `tests/test_fork_hygiene.py` checks that no module hard-codes a write path outside
`outputs/live_gui` (or the container's `/out`).

## Tests

Robosuite image, CPU, from the worktree root (the command is in the plan's Global Constraints); `.cache/gen_textures` and
`outputs/gen_g0` must exist as mount points and be mounted read-only from the main checkout.
