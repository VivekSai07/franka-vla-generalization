# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

See [AGENTS.md](AGENTS.md), which points at
[.github/copilot-instructions.md](.github/copilot-instructions.md) — the single source of agent
truth for this repository. Read that file before doing anything else here; it covers the
non-negotiable rules (hash-bound files, dataset deletion, verification gates), evidence
standards, experiment-design rules, and the documentation pass required after every finding.

## What this repo is

Comparing SmolVLA and X-VLA fine-tuning on a Franka Panda cube-stacking task, using sealed,
hash-bound datasets collected from a scripted expert — in a plain MuJoCo scene through B2, in a
robosuite-composed scene for B3. Central question: how much and what kind of data does a VLA need to
generalise? The cube programme closed with B3 (2026-10-05); the next project is real-life props in
robosuite (P0, the scene and a scripted expert, passed its gate on 2026-10-05; see
[docs/PROPS_P0_RERUN_20261005.md](docs/PROPS_P0_RERUN_20261005.md); the P1 instruction-sorting dataset,
540 episodes, collected and sealed 2026-10-07, see [docs/PROPS_P1_COLLECTION_20261007.md](docs/PROPS_P1_COLLECTION_20261007.md);
trained and evaluated 2026-10-09 — confirm 100% (20/20), report 75% (60/80) on checkpoint 126,900,
see [docs/PROPS_P1_EVALUATION_20261009.md](docs/PROPS_P1_EVALUATION_20261009.md); the P2 distractor dataset,
540 episodes collected in parallel shards and sealed 2026-10-13, see
[docs/PROPS_P2_COLLECTION_20261013.md](docs/PROPS_P2_COLLECTION_20261013.md); trained and evaluated 2026-10-16 — report
75.0% (90/120) on checkpoint 101,520, two of four pre-registered criteria met, see
[docs/PROPS_P2_EVALUATION_20261016.md](docs/PROPS_P2_EVALUATION_20261016.md); replay diagnostics of its failures
2026-10-19, [docs/PROPS_P2_DIAGNOSTICS_20261019.md](docs/PROPS_P2_DIAGNOSTICS_20261019.md); fresh-layout re-test 2026-10-20,
[docs/PROPS_P2_RETEST_20261020.md](docs/PROPS_P2_RETEST_20261020.md)). The P3 Food-vs-Drinks dataset (fixed prompt, 544 episodes,
bottle and cereal never collected) was collected and sealed 2026-10-20, trained and evaluated (85% on trained objects, 5.7% on held-out, a failed attempt), and its data and checkpoints were deleted 2026-10-27 at the user's instruction, see
[docs/PROPS_P3_COLLECTION_20261020.md](docs/PROPS_P3_COLLECTION_20261020.md). Since 2026-10-30 the **VLA inputs programme**
holds P2's data fixed and changes what the model sees: S0 sealed sidecar of forces and boxes, M0 a frozen paired evaluator
(A0 = P2's checkpoint, 78.7% on 573 layouts), M2 force/torque in the state (A2, 91.3%, +12.6 points, 2026-11-03), M3 the target
box drawn on the images over M2's state (A3, 99.65%, +8.4 points over A2, criterion met, 2026-11-05), M3b the box from pixels on A3's frozen policy (A5 98.1%, R = 0.81 of the A2-to-A3 gap, 2026-11-06), then M4 and pi0.5 (M1) last; see
[docs/superpowers/specs/2026-10-30-vla-inputs-programme-design.md](docs/superpowers/specs/2026-10-30-vla-inputs-programme-design.md)
and [docs/VLA_INPUTS_M2_20261103.md](docs/VLA_INPUTS_M2_20261103.md), [docs/VLA_INPUTS_M3_20261105.md](docs/VLA_INPUTS_M3_20261105.md), [docs/VLA_INPUTS_M3B_20261109.md](docs/VLA_INPUTS_M3B_20261109.md). See [README.md](README.md) for results,
[TODO.md](TODO.md) for what is open, and [HF artifacts](docs/HUGGING_FACE_ARTIFACTS.md)
for the exact published datasets/checkpoints and re-evaluation dependencies.

Since 2026-11-06 the **generalization programme G** (G0 benchmark, G1 randomized data, G2 recovery, G3 categories) builds on A2's inputs. **G0 finished
2026-11-10**: A2 91.5% and A0 79.6% nominal; no axis held (paired-drop upper bound at most 10 points); drops A2 / A0 in points: background 7.0 / 16.9,
lighting 16.9 / 19.7, distractors 36.2 / 31.9, disturbance 38.6 / 31.4, spatial 88.7 / 77.5; see [docs/GEN_G0_20261110.md](docs/GEN_G0_20261110.md). **G1**: 3,000 randomized episodes sealed (seal `845ac940…`), X-VLA trained (126,900 updates, 0.89 epoch against A2's 5.0), evaluated 2026-11-15 (held on lighting, background, spatial; not on distractors or disturbance; spatial 136/142 against A2's 4/142; nominal 90.1% against 91.5%; criterion "held and beats A2" met on 2 of 5 axes at the selection winner), run from `.worktrees/g1-eval` through `scripts/gen_g1_chain.sh`; see [docs/GEN_G1_20261115.md](docs/GEN_G1_20261115.md) and [docs/GEN_G1_COLLECTION_20261111.md](docs/GEN_G1_COLLECTION_20261111.md). `experiments/vla_inputs_arm_xvla_g1/` (arm A1, README hash-bound by its arm manifest) and `experiments/gen_g1_compare/` (outside both cores) are new; do not edit the arm while the chain runs. **G2** (2026-12-07 to 12-14, branch `feat/g2-recovery`): 1,200 recovery episodes sealed (`outputs/gen_g2_data/g2_20261211`, seal `eec00305…`, public on the Hub since 2026-12-14), X-VLA trained on G1 plus G2 (189,290 updates, `experiments/xvla_g2_recovery/`), arm A4 (`experiments/vla_inputs_arm_xvla_g2/`); on G0's benchmark disturbance 105/140 against A1's 104, toppled recovered 0/12, nominal and axes 1-4 unchanged; primary criterion not met, seed rule G2-h triggered, the user decided (2026-12-14) not to run the extra A1 seed and to claim nothing positive for G2; the dataset and the A4 checkpoints are on the Hub (public since 2026-12-14, `VivekSai07/franka-panda-gen-g2-recovery-1200`, `xvla-franka-gen-g2-189290`); see [docs/GEN_G2_20261214.md](docs/GEN_G2_20261214.md). `experiments/gen_g2_data/`, `xvla_g2_recovery/`, `vla_inputs_arm_xvla_g2/` are hash-bound: fork, do not edit.

## Layout

```
experiments/          one self-contained package per experiment
  <dataset>_data/       collection: plan, expert, scenes, validation, seal
  {smolvla,xvla}_<ds>/  training: contract.py (what is bound) + runner.py (what runs)
  *_eval/               evaluation protocols
outputs/              datasets, training runs, evaluations   (gitignored)
datasets/             pilot source episode + manifest        (gitignored, never delete)
src/                  robot model, controllers, IK, planners
data_collection/      shared simulation and benchmark helpers
validation/           replay, gates, rollout diagnostics
docs/                 see docs/INDEX.md — RESULTS.md, FAILURES.md, OPERATIONS.md, BENCHMARK_STATUS.md
```

Each experiment package pins what it consumes (dataset seal, source file hashes, model weight
hashes); a run that cannot reproduce its binding refuses to start.

Everything runs inside one of two digest-pinned Docker images — no conda, no host Python
dependencies. Nothing runs outside the two images below, except pi0.5 (M1), which has two images of its own
(`vla-pi05:admission`, `vla-pi05:robosuite`; digests and build in [docs/OPERATIONS.md](docs/OPERATIONS.md)).

## Pinned image

```
sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc
```

Python 3.10, LeRobot 0.4.4, PyTorch 2.7.1+cu128, MuJoCo 3.13.0. Runs every sealed package, B3
training (`experiments/xvla_b3_robosuite/`) and props P1 training (`experiments/xvla_props_p1/`),
neither of which needs a simulator, and every test that imports no simulator.

Second image, for everything that builds the robosuite scene: `experiments/robosuite_scene/`, the rollout stage of
`experiments/robosuite_sim2sim/`, B3 collection (`experiments/b3_robosuite_data/`), B3 evaluation
rollouts (`experiments/xvla_b3_robosuite_eval/`) and the props scene, expert and gate
(`experiments/props_scene/`, frozen and hashed through the props P1 seal), the props P1 collection
(`experiments/props_p1_data/`, hash-bound by its own seal — fork, do not edit) and its evaluation
(`experiments/xvla_props_p1_eval/`, not hash-bound):

```
sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e
```

The image above plus robosuite 1.5.2 and MuJoCo 3.4.0 (robosuite 1.5.2 cannot reset an environment
on 3.13.0). Results from the two images are not physics-comparable. Local tags, container names,
build notes and the `--ulimit nofile` / large `/tmp` settings long runs need:
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## Commands

Run tests for one experiment package:

```bash
docker run --rm --runtime runc --network none --read-only \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=4g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache \
  -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/vla \
  -v "$PWD:/vla:ro" \
  -v "$PWD/outputs/implementation/broad_workspace_data_20260920:/vla/outputs/implementation/broad_workspace_data_20260920:rw" \
  -v "$PWD/outputs/implementation/local_position_probe_20260919:/vla/outputs/implementation/local_position_probe_20260919:rw" \
  -v "$PWD/outputs/implementation/local_varied_data_20260919:/vla/outputs/implementation/local_varied_data_20260919:rw" \
  -v "$PWD/outputs/implementation/b1_language_data_20260925:/vla/outputs/implementation/b1_language_data_20260925:rw" \
  -w /vla \
  --entrypoint python sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/<pkg>/tests -t experiments/<pkg>/tests
```

`-t` must be the tests directory, not `.` — tests have no `__init__.py` and import siblings
directly; `-t .` fails with `Start directory is not importable`.

### Known pre-existing failures (not regressions)

Five packages fail on `main` and every branch, caused by the deleted pilot manifest
([docs/FAILURES.md](docs/FAILURES.md) #2):

| package | errors |
|---|---|
| `fixed_layout` | 13 |
| `single_task` | 5 |
| `xvla_single_task` | 4 |
| `smolvla_fixed_layout` | 1 |
| `smolvla_local_varied` | 1 |

Before treating any of these as a regression, compare counts against `main` in a worktree.

Training/evaluation launch flags, mounts, the `--check` / `--preflight` / `--train` gate
sequence, and monitoring caveats (Docker `wait` does not reliably notify in this environment —
poll actively): [docs/OPERATIONS.md](docs/OPERATIONS.md). Before launching any long run, work
through the checklist in
[.github/skills/launching-a-run/SKILL.md](.github/skills/launching-a-run/SKILL.md) (the only copy).

## Hash-bound files — do not edit

These files are inside sealed provenance and cannot be corrected without invalidating sealed
results. Do not edit them even to fix a stale statement:

- `experiments/broad_workspace_data/README.md`
- `experiments/xvla_local_varied/README.md`
- `experiments/smolvla_local_varied/README.md`
- `experiments/b3_robosuite_data/` (every `.py` including tests, and its README), and
  `experiments/robosuite_scene/*.py`, the B3 spec and the B3 collection plan: the B3 seal's
  `provenance()` hashes them (sealed 2026-10-03)
- `experiments/props_p1_data/` (every `.py` including tests, and its README), and
  `experiments/props_scene/*.py`, the props spec and the P1 collection plan: the props P1 seal's
  `provenance()` hashes them (sealed 2026-10-07)
- `experiments/props_p2_data/` (every `.py` including tests, and its README), and through it
  `experiments/props_scene/*.py`, `experiments/robosuite_scene/*.py`, the P2 spec
  (`docs/superpowers/specs/2026-10-13-props-p2-distractors-design.md`) and the P2 collection plan:
  the props P2 seal's `provenance()` hashes them (sealed 2026-10-13)
- `experiments/props_p3_data/` (every `.py` including tests, and its README), and through it
  `experiments/props_scene/*.py`, `experiments/robosuite_scene/*.py`, the P3 spec
  (`docs/superpowers/specs/2026-10-19-props-p3-food-drinks-design.md`) and the P3 collection plan
  (`docs/superpowers/plans/2026-10-19-props-p3-collection.md`): the props P3 seal's `provenance()` hashes them (sealed 2026-10-20)
- `experiments/vla_inputs_signals/` (every `.py` including tests, and its README), and through it everything P2's
  provenance hashes: the S0 sidecar seal's `provenance()` binds 157 files (sealed 2026-10-30, seal `7e2e06db…f58e6c`).
  M0's evaluator and M2/M3 call `signals.py` at rollout, so an edit here would also break train/rollout parity
- `experiments/vla_inputs_eval/` (M0's shared core, hash `c4f6c303f2ae`): every arm's `prepare` and `compare` refuse a core
  that differs from A0's, so any edit is a new protocol with a new control. Arm adapters live in `experiments/vla_inputs_arm_*`
- `experiments/xvla_p2_force/` (M2, trained 2026-11-01): its `SOURCE_FILES` bind A2's training run, and M0's arm closure binds
  its `eval_adapter.py`; M3 imports it read-only (fork, do not edit). `experiments/xvla_p2_pilot/` is bound the same way by its
  own `SOURCE_FILES` (pilot night 1, 2026-11-02)
- `experiments/gen_scene/` and `experiments/gen_eval/` (G0, core `512806282b1f…`): both arms' `prepared.json` bind the core and `compare`/`final` refuse a
  differing one, so any edit is a new protocol with new controls; the texture manifest and pool split are pinned too. Evaluate from `.worktrees/g0-eval`.
- `experiments/gen_g1_data/` (its README and modules are in the seal's `provenance()`, seal `845ac940…`) and `experiments/xvla_g1_rand/` (its `SOURCE_FILES` bind the G1 training run), and `experiments/vla_inputs_arm_xvla_g1/` (arm A1: its README and modules are in the arm manifest `63a7f8a5…` of G0's campaign and in M0's): fork, do not edit. `experiments/gen_g1_compare/` and `scripts/gen_g1_eval.sh` / `gen_g1_chain.sh` are outside both cores.
- `experiments/gen_g2_data/` (its README and modules are in the G2 seal's `provenance()`, seal `eec00305…`), `experiments/xvla_g2_recovery/` (its `SOURCE_FILES` bind the A4 training run, 189,290 updates, finished 2026-12-14) and `experiments/vla_inputs_arm_xvla_g2/` (arm A4: README and modules in the arm manifest `e07912f8…` of G0's campaign): fork, do not edit. `experiments/gen_g2_compare/` and `scripts/gen_g2_eval.sh` / `gen_g2_chain.sh` are outside both cores. The G2 spec and plan are named in the plan JSON as strings, not hashed.

Before editing anything under `experiments/`, check whether it is in `SOURCE_FILES` or reachable
from `provenance()`. Package READMEs are always in both, except in `experiments/robosuite_sim2sim/`
and the README of `experiments/robosuite_scene/`, which have no contract and no `provenance()`
(`experiments/robosuite_scene/*.py` are bound through `b3_robosuite_data`'s `provenance()`).

Working on the robosuite path: load the `working-on-the-robosuite-path` skill first.

## Evidence and documentation

- Never claim something passed without running it and reading the output.
- Offline metrics (loss, action MAE) are not capability proxies — a checkpoint that scored 0/72
  on rollouts improved offline metrics monotonically through that run.
- Every finding triggers a documentation pass: grep all live docs for the specific figures and
  claims your finding changes, and update every hit in the same turn. Details in
  [.github/copilot-instructions.md](.github/copilot-instructions.md).

## Commits

Commits are authored solely by the user — no AI or co-author trailers, short/simple messages, no
secrets/datasets/checkpoints/generated videos. (This overrides the default Claude Code
attribution footer for this repository.)
