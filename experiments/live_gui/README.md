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
Each frame also carries `lift_m` (the target's height above where it started) and `other_lift_m` (the highest rise of any other
object), read from `data` on the worker thread after rendering; nothing is written. `episode_end` adds `first_lifted`,
`disturbance_fired`/`disturbance_tick`, and `recorded_match`. That last one is set only when the scene's own G0 trial ran exactly; it
holds the recorded `outcome`, `task_success`, `ticks` and `cause`, and whether the live run equals them.

`app.py` serves the page, `/static/*` (the IBM Plex fonts, OFL 1.1, stored here because the container is offline), `/api/policies`,
`/api/g0` (filter by axis, level, object, bin, outcome), `/api/g0/<ordinal>/video`, `/api/g0/<ordinal>/poster` (the recording's
first frame as a JPEG, for browsers without H.264) and `/ws` (commands in as JSON; events out as JSON, frames as a `frame` JSON message followed by the JPEG). Each viewer has its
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
It publishes the app on `127.0.0.1:${PORT:-8765}` only. From Windows, through the VS Code remote session on the GPU host: open the
**Ports** tab, "Forward a Port", enter 8765, then open http://localhost:8765 in the Windows browser.

`start` refuses (exit 2, naming the processes) while `nvidia-smi` lists any GPU compute process, so it never shares the GPU with a
training or evaluation run; `LIVE_GUI_FORCE=1` overrides that. A stopped `live-gui` container is kept for `status` and removed by the
next `start`. `LIVE_GUI_NO_RUN=1` prints the docker command instead of running it. `docker_args` in the script holds the flags
shared by `start` and `parity`. **Stop it after a demo** (`scripts/live_gui.sh stop`): the loaded policy holds the GPU, and while it
runs no training or evaluation should start.

## Using the page

**Layout** (design: [the redesign spec](../../docs/superpowers/specs/2026-12-16-live-gui-redesign-design.md)):
- **Left, the setup.** The scene (G0 benchmark list with filters and A4's recorded outcome per trial, or a random seed), then the
  instruction (template with object and bin chips limited to the objects in the scene, or free text), then the controls.
- **Centre, the stage.**
  - The two cameras the policy sees, with the instruction set as a caption under them.
  - Six readouts: tick, sim time, wall time per tick, target lift, gripper, success streak.
  - A chart of target lift (solid, in the judged bin's colour) and the highest other object (dashed), with gripper-closed and in-bin
    lanes. A disturbance is marked once it has fired.
- **Right, the record.** The recorded A4 run of a G0 trial (video and facts), the episode thread with continuations indented, a
  Policy I/O card, and the event log.

**The verdict.** When an episode ends, a verdict lands on the camera view: SUCCESS, FAILURE or INTERRUPTED, with the evaluator's
cause worded as exactly what `analysis.classify` checks. On a wrong object it also names the object lifted first. When the scene's
own G0 trial ran exactly, the verdict also says whether the run **matches the recorded run** (outcome, ticks and cause).

**Labels.**
- **"untrained wording"**: the instruction was sent as raw text, unchanged. Every policy here was trained on one template
  (`put the {object} in the {bin} bin`), so whatever it does with other wording says nothing about language understanding. Raw
  episodes still need an object and bin to judge success against ("judge against", from the objects in the scene); the read-out is
  judged against that choice, not against the text.
- **"training-distribution look · unverified layout"**: a random scene. Its textures, lighting and distractors come from G1's
  training pools, so it looks like training data, but the layout is new and was never run by the scripted expert. A failure there may be
  the layout's fault.
- **"held out"**: one of the two object/bin pairs never collected in P2 (milk → blue, bread → orange, `HELD_OUT_PAIRS`). Marked in the
  bin dropdown and the G0 trial list.
- **"Live viewer — not an evaluation"** in the top bar, and the page title: nothing shown here is a measurement. Success counts from the GUI never go into `docs/RESULTS.md` or any report.

**Starting.** Load a G0 trial or a random scene, then **Run episode**, which always starts from the scene's initial state. Running with the trial's own object, bin and template runs the trial
exactly as the benchmark did (its disturbance included, `disturb: true`). Any other first instruction runs from the restored
scene with the disturbance off (`disturb: false`). Restart restores the scene and runs its own trial.

**Continuations** (**Continue**, enabled while running and after any episode). The instruction never changes inside an episode. Sending a new instruction mid-episode stops the running one
(saved with outcome `interrupted`) and starts a new episode from the physical state the robot is in, judged against the new object and
bin, with `parent` set to the stopped episode's folder and the disturbance off. Sending one after an episode has ended does the
same, from where that episode left the scene. Each continuation clears the policy's action queue, so the new text takes effect on the
next tick.

**Where episodes go.** On the host, `$MAIN/outputs/live_gui/<session>/<NNN>/` (`cameras.mp4`, `trace.npz`, `episode.json`), with
`<session>` the time of the first episode (`YYYYMMDD_HHMMSS`) and `NNN` counting from `000`. Every instruction used is appended to
`<session>/instructions.jsonl`. `episode.json` carries `outcome`, `ticks`, `cause`, `parent`, `disturb`, `instruction_mode`
(`template` or `raw`) and `judged_against`.

## Demo clips (`demo/`)

The five README clips are made by `demo/record.sh` against a running GUI:
- `record.js` drives the page with Playwright in the local `playwright-node` image, using headless Chromium and the context's
  `recordVideo` at 1440×900. A chapter caption is injected before each step.
- `post.py` (in the robosuite image, PyAV) keeps setup and every verdict at real speed. It speeds up the motion between Run and
  each verdict to at most 14 s, with a visible "×N speed" badge. Each clip opens on a 1.6 s title card (its own last frame, dimmed,
  under its title), which GitHub's inline player shows as the preview.

Output goes to `$MAIN/outputs/live_gui/demo/final/` and is gitignored: **never commit the videos**. They are embedded in the main
README as GitHub user attachments. Every outcome in them is the live policy's, and repeat recordings gave identical outcomes and tick
counts.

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

## Live browser check (2026-12-15)

Driven from a browser with Playwright (headless Chromium) against the running container, session
`outputs/live_gui/20261215_123303`. Run order: episodes `000`–`002` on the random scene first, then the G0 trial (folder `003`).
- **G0 trial #1**, started from the page, ran to success in 344 ticks (folder `003`), and its `trace.npz` is byte-equal to A4's
  recording (all 12 keys). About 0.08 s per tick in the live GUI.
- **Random scene, seed 1**, template "put the lemon in the orange bin". A mid-episode switch to "put the can in the orange bin" gave
  episode `000` `interrupted` and `001` with `parent` `000` and `disturb` false. Then the raw text "grab the lemon and drop it in the
  orange box" gave episode `002`, `instruction_mode` raw, labelled "untrained wording": a continuation of `001` (which it interrupted), and
  itself interrupted. `instructions.jsonl` has 4 lines.

These are anecdotes from a viewer, not results. Nothing from them goes into `docs/RESULTS.md`.

## Windows browser check (2026-12-16)

The spec's acceptance 4, done: port 8765 forwarded through the VS Code Ports tab, with the page opened in VS Code's browser on the Windows
machine. The websocket connected through the origin check, and the full feature set ran in session `outputs/live_gui/20261215_125208`:
- G0 filters: distractors / five gives 46 trials, each listed with A4's recorded outcome; held-out pairs are marked.
- Trial #310 (lemon → blue): A4 recorded `wrong_object`. The live run was also classified `wrong_object` when it was interrupted at
  431 ticks. The recorded video played next to the live view.
- Pause held the tick for 4 s. A mid-episode instruction gave a continuation. Restart ran the original trial again from the restored
  scene. Stop returned the GUI to idle.
- Random scene seed 42 (can, cereal): template "put the can in the blue bin" succeeded in 339 ticks. Chaining "put the cereal in the
  orange bin" from the end state succeeded in 513 ticks.
- Raw text "grab the red can and drop it into the blue box" on the same scene: the can was lifted and carried but never placed
  (`timeout_carrying`, 900 ticks).

One run each: anecdotes, not results.

## Adding a policy

Add a `PolicySpec` to `REGISTRY` in `policies.py`: a `key`, a `label` for the dropdown, the `checkpoint` path as the container sees
it, the `adapter` (`module:Class`) and a `description`. The adapter brings the state builder: `XVLAG2Adapter(checkpoint,
state_builder=state_g2)`, so a checkpoint trained on another state needs an adapter (or adapter subclass) whose state builder
matches its training. The container mounts `$CK` (default `outputs/train/xvla_g2_recovery_v1/checkpoints`) at `/ckpt`; a checkpoint
elsewhere needs its own read-only mount in `docker_args` of `scripts/live_gui.sh`. The raw path (`LivePolicy.act_raw`) uses the
adapter's `pre`, `post` and `policy`, so it fits X-VLA adapters built like the G2 one.

Only X-VLA checkpoints that run in the robosuite image fit this way. pi0.5 (M1) needs its own images, so it would need the
policy-server split, approach B in the spec. The parity gate (`parity.py`) is written for `g2_189290` and A4's recordings; a new
policy is not shown to match its evaluation until a gate like it passes for that policy.

## Known limits

- A second instruction sent while one is still pending (the running episode has not yet stopped) replaces the first without
  notice.
- `start` checks the GPU before it checks for a running `live-gui`, so when the GUI is already up it reports a busy GPU (the GUI's own
  process) rather than "already running".
- A tab closed while an episode is paused leaves it paused: the next Start reports "an episode is already running". Resume or Stop
  from any tab clears it.
- Websocket commands are accepted only from the page's own origin: a connection whose `Origin` names another host:port than its
  `Host` is refused (code 1008). A client that sends no `Origin` (not a browser) is allowed.
- Random scenes are not checked by the scripted expert (hence "unverified layout").
- Level 2 (translating free text into the template) is a disabled slot on the page; hand-built layouts are v2.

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
