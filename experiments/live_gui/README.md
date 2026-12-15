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

## Session loop (`session.py`)

`run_episode` is a fork of `gen_eval.rollout.run` (frozen) with the same per-tick order. It adds a frame callback after each render,
a `poll()` at the top of each tick (`"stop"` saves the episode as `interrupted`; pausing blocks inside `poll`), `disturb=False`
(the condition's disturbance off, nothing else changed) and the episode fields `parent`, `instruction_mode`, `judged_against`.
With no hooks it is the evaluator bit for bit: every trace array and every episode field but `wall_seconds`, checked on a nominal
and a `drop` trial by `tests/test_session.py`. `continuation(...)` makes a new episode from the current physical state, judged
against a new object and bin (the object put first in `names`, seed = parent seed + index); continuations never disturb.

## Controller and web app (`controller.py`, `app.py`, `static/index.html`)

`Controller` owns at most one worker thread, started under a lock and only while none is busy: a second Start is an `error` event,
and an instruction given mid-episode is handed to the running worker, which stops the episode (saved as `interrupted`) and runs
the continuation itself (`parent` = the stopped episode's folder). So only one thread ever steps the scene, which also keeps
`policies.raw_instruction` (a module-global rebind) safe. The renderer (OSMesa, 512×512) is opened inside the worker thread. Start
with the trial's own object, bin and template text runs the trial exactly (`disturb: true` in `episode.json`); any other first
instruction, and every continuation, is `session.continuation(...)` with the disturbance off (`disturb: false`). Restart restores
the scene and runs its own trial. Raw text is recorded stripped, as the model sees it. Episodes go to `<out>/<session>/<NNN>/`,
and every instruction used to `<out>/<session>/instructions.jsonl`. The policy (`g2_189290` by default) is loaded on the first
Start or Load, never at import; loading another closes the previous one first. The displayed s/tick excludes paused time.

`app.py` serves the page, `/api/policies`, `/api/g0` (filter by axis, level, object, bin, outcome), `/api/g0/<ordinal>/video`
and `/ws` (commands in as JSON; events out as JSON, frames as a `frame` JSON message followed by the JPEG). Each viewer has its
own sender, which reads the latest frame at most every 33 ms; a closed or failing socket ends only its own connection.
`main()` applies the G0 worker's determinism settings (`determinism()`) before anything loads.

## Launch

`scripts/live_gui.sh`, from the worktree that holds this package (mounted read-only; do not switch it while the container runs):

```bash
WT=$PWD scripts/live_gui.sh start    # detached container `live-gui`, waits (up to 300 s) for /api/policies, prints the URL
WT=$PWD scripts/live_gui.sh status   # docker ps for `live-gui` plus its last 20 log lines
WT=$PWD scripts/live_gui.sh stop     # docker stop live-gui
```

The container runs the robosuite image with `--runtime nvidia --gpus all`, the mounts and environment of `scripts/gen_g2_eval.sh`
(`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP/MKL/LP_NUM_THREADS=7`, pinned to `CPUSET`,
default `0-6`, like one G0 worker), plus `outputs/gen_g0` read-only and `$MAIN/outputs/live_gui` (created if missing) at `/out`.
It publishes the app on `127.0.0.1:${PORT:-8765}` only. From Windows, forward port 8765 in VS Code (Ports panel, "Forward a Port",
8765) and open `http://localhost:8765`.

`start` refuses (exit 2, naming the processes) while `nvidia-smi` lists any GPU compute process, so it never shares the GPU with a
training or evaluation run; `LIVE_GUI_FORCE=1` overrides that. A stopped `live-gui` container is kept for `status` and removed by the
next `start`. `LIVE_GUI_NO_RUN=1` prints the docker command instead of running it. `docker_args` in the script holds the flags
shared by `start` and `parity`.

## Parity gate (`parity.py`)

The GPU acceptance gate: the GUI's loop with the real policy must reproduce A4's recorded G0 benchmark episodes bit for bit, so the
demo shows the evaluated policy. `WT=$PWD scripts/live_gui.sh parity 1,20,6` runs `python -m experiments.live_gui.parity
--ordinals 1,20,6 --out /out/parity` in the foreground (`--rm`, no port, the same flags as `start`, the same GPU refusal). It runs
the trials as the G0 worker did (`gen_eval.evaluate.worker`/`default_runner`): `app.determinism()` first, one
`LivePolicy(REGISTRY["g2_189290"])` loaded once, `gen_eval.scenes.restore`, a 512×512 `mujoco.Renderer`, `session.run_episode`
with no hooks and the disturbance on. Each episode is compared with its recording under
`outputs/gen_g0/g0_20261109/arms/A4/benchmark/step_189290/`: `outcome`, `task_success`, `ticks`, `cause` equal, and every
`trace.npz` key byte-equal (keys, dtypes, shapes, bytes; a mismatch names the first differing key and tick). It writes
`outputs/live_gui/parity/parity.json` (with the process setup: thread env, CPU affinity, torch threads, deterministic algorithms)
and exits 0 only if every ordinal is equal.

Ordinals, by the plan's rule, from `g0_index` and the recorded `episode.json`:
- **1**: the lowest-ordinal recorded success (nominal; 344 ticks);
- **20**: the lowest-ordinal recorded failure (lighting / low_angle, `timeout`, `dropped_outside`, 900 ticks);
- **6**: the lowest-ordinal `disturbance` trial with `disturbance_fired` true (`drop`, fired at tick 167, success at 477 ticks).

**parity: 3/3 bit-equal on 2026-12-15 (ordinals 1, 20, 6)**, run twice (identical verdicts; 51 s, 147 s and 77 s per episode on
the RTX 6000 Ada, threads 7, cpuset 0-6). In the recording, the benchmark ran in 6 workers (`protocol.shard_trials`): ordinals 1 and 6
were the first trials of shards 0 and 5, ordinal 20 the fourth of shard 4 (after 5, 10, 15). Here they ran in the order 1, 20, 6
in one process, so ordinals 20 and 6 followed different trials than when recorded: a previous trial's adapter state did not reach
the trace in these three. The gate covers these three trials only.

## Imported read-only

`experiments/gen_eval` (`protocol`, `scenes`, `rollout`, `disturbance`), `experiments/gen_scene` (`levels`, `conditions`, and through them the scene engine),
`experiments/gen_g1_data/plan.py`, `experiments/props_p2_data/plan.py` (through G1's plan, and for `HELD_OUT_PAIRS`), and in
`session.py` the evaluator's dependencies: `vla_inputs_eval.adapters`, `vla_inputs_signals.signals`, `props_scene.metrics`,
`xvla_props_p2_eval.analysis`, `data_collection.benchmark`, `validation.rollout_diagnostics`. All are hash-bound by their own seals,
cores or manifests: nothing here edits them, and `tests/test_fork_hygiene.py` checks that no module hard-codes a write path outside
`outputs/live_gui` (or the container's `/out`).

## Tests

Robosuite image, CPU, from the worktree root (the command is in the plan's Global Constraints); `.cache/gen_textures` and
`outputs/gen_g0` must exist as mount points and be mounted read-only from the main checkout.
