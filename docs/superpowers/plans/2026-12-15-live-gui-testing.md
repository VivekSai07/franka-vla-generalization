# Live GUI Testing Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A browser page that runs G2 (A4, checkpoint 189,290) live on a G0 benchmark trial or a fresh G1-style random scene, with
templated or raw instructions, streaming both cameras.

**Architecture:** One FastAPI process in the robosuite image. A worker thread runs a fork of `gen_eval/rollout.py` (the same
render → act → step loop) with a frame callback and a command queue, and a websocket carries JPEG frames and telemetry out and
commands in. The policy sits behind a small registry, so another X-VLA checkpoint is just a new entry.

**Tech Stack:** Python 3.10, MuJoCo 3.4.0, robosuite 1.5.2, LeRobot X-VLA, FastAPI 0.141 / uvicorn 0.53 / websockets 16 /
httpx 0.28 (all already in the robosuite image), plain HTML and JS with no build step.

**Spec:** [docs/superpowers/specs/2026-12-15-live-gui-testing-design.md](../specs/2026-12-15-live-gui-testing-design.md)

## Global Constraints

- Work in `.worktrees/feat-live-gui` (branch `feat/live-gui`). Never `git checkout`/`switch`/`reset` in the main checkout.
- **Edit nothing hash-bound.** `gen_scene`, `gen_eval`, `vla_inputs_eval`, `vla_inputs_signals`, `xvla_g2_recovery`,
  `vla_inputs_arm_xvla_g2`, `vla_inputs_arm_xvla`, `gen_g1_data`, `props_scene`, `xvla_props_p2_eval`, `xvla_single_task`,
  `data_collection/`, `validation/`, `src/` are imported read-only. New code goes only in `experiments/live_gui/`, `scripts/live_gui.sh`
  and docs.
- Robosuite image only: `sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e`; `MUJOCO_GL=osmesa`.
- The policy is `outputs/train/xvla_g2_recovery_v1/checkpoints/step_189290`, adapter
  `experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter`, state builder `state_g2`.
- Renderer 512×512, cameras `front_cam` and `gripper_cam` (`paired_demonstrations.media.CAMERAS`), control at 1/30 s,
  `step_control(...) == 20`.
- Determinism exactly as the G0 worker: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `torch.use_deterministic_algorithms(True)`,
  `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`LP_NUM_THREADS` = 7.
- Episodes are written under `outputs/live_gui/<session>/<NNN>/` (`cameras.mp4`, `trace.npz`, `episode.json`), plus
  `outputs/live_gui/<session>/instructions.jsonl`.
- The page labels raw text "untrained wording", random scenes "training-distribution look · unverified layout", and says in
  its footer "viewer, not an evaluation".
- Commits: short messages, authored by the user's configured git identity, no co-author trailers. Commit after every task;
  never leave the worktree dirty.

**Test command** (robosuite image, CPU), from the worktree:

```bash
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g \
  -e HOME=/tmp -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/vla \
  -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD:/vla:ro" -v "$MAIN/.cache/gen_textures:/vla/.cache/gen_textures:ro" \
  -v "$MAIN/outputs/gen_g0:/vla/outputs/gen_g0:ro" -w /vla --entrypoint python \
  sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e \
  -m unittest discover -s experiments/live_gui/tests -t experiments/live_gui/tests [-k <name>]
```

(`MAIN=/home/utxowqr/smolvla_franka`. Before the first run, confirm `.cache/gen_textures` and `outputs/gen_g0` exist as empty
mount-point directories in the worktree, as `gen_g2_eval.sh` `mountpoints()` does. They are gitignored.)

## Review Focus

1. **A continuation targeting an object that has been knocked off the table, or is lying in a bin.** Expect the continuation to
   start and be judged normally, without crashing. Task 2 has a test.
2. **Pressing Start or Send twice quickly, or sending commands while no scene is loaded.** Expect one episode, never two
   threads stepping the same `MjData`. A command with no scene gets an error event. Task 4 has a test.
3. **A browser tab closed mid-episode, or two tabs open.** Expect the episode to keep running, with frames broadcast to whoever
   is connected and a dead socket never blocking the sim. Task 4 has a test.
4. **A random seed whose scene fails `restore`.** Expect the next seed by a fixed rule, with the seed used shown. Task 1 has a
   test.
5. **Raw text that is empty or whitespace only, or very long (500+ characters).** Empty is refused with an error event; long
   is passed through unchanged. Task 3 has a test.

---

### Task 1: Package skeleton and scene sources

**Files:**
- Create: `experiments/live_gui/__init__.py`, `experiments/live_gui/README.md`, `experiments/live_gui/scenes.py`
- Test: `experiments/live_gui/tests/test_scenes.py`, `experiments/live_gui/tests/test_fork_hygiene.py`

**Interfaces:**
- Produces: `Scene` = `dict(source: "g0"|"random", layout: dict, trial: dict, label: str, recorded: dict|None, seed_used: int|None)`.
  `layout` is in the form `gen_eval.scenes.restore` accepts, and `trial` in the form `gen_eval.rollout.run` accepts (with
  `condition` as a dict).
- Produces: `g0_index(campaign: Path, arm="A4", checkpoint=189290) -> list[dict]`. One row per recorded benchmark trial:
  `ordinal, layout_id, axis, level, object, bin, instruction, task_success, ticks, cause, folder`.
- Produces: `g0_scene(campaign: Path, ordinal: int, arm="A4", checkpoint=189290) -> Scene`
- Produces: `random_scene(seed: int, max_tries=20) -> Scene`
- Produces: `RESULT_KEYS` (the outcome fields `rollout.run` adds to a trial; stripped from a recorded episode to recover its trial).

- [ ] **Step 1: Write the failing tests** in `test_scenes.py`:
  - `test_g0_scene_rebuilds_the_recorded_trial`: for ordinal 1, `g0_scene(...)["trial"]` equals
    `gen_eval.protocol.trial_of(plan["layouts"][layout_id], axis, ordinal)`, and also equals the recorded `episode.json` minus
    `RESULT_KEYS`. `recorded["task_success"]` is a bool, and `recorded["video"]` ends with `cameras.mp4`.
  - `test_g0_index_lists_every_recorded_trial`: 849 rows for A4 / 189,290, ordinals unique.
  - `test_random_scene_is_reproducible`: `random_scene(7)` twice gives equal `layout` and `trial`. The `condition` has
    `axis="randomized"`, `pool="train"`, and `trial["max_ticks"] == levels.NOMINAL_TICKS`.
  - `test_random_scene_restores`: `gen_eval.scenes.restore(s["layout"], Condition.from_dict(s["trial"]["condition"]))` does not
    raise for seeds 0–4.
  - `test_a_failing_seed_moves_to_the_next`: with `gen_eval.scenes.restore` patched to raise for seed 3 only,
    `random_scene(3)["seed_used"] == 4`, and with every seed raising, `random_scene(3, max_tries=2)` raises `RuntimeError`.
  - Copy `test_fork_hygiene.py`'s `UndefinedNames` class from `gen_eval/tests` (the symtable dead-name check) pointed at
    `experiments/live_gui`, and add `test_nothing_hash_bound_is_imported_for_writing`: no module calls `write_text`/`open(..., "w")`
    on a path outside `outputs/live_gui`. A grep-level check is enough.

- [ ] **Step 2: Run them, expect ImportError.** `... -k test_scenes`

- [ ] **Step 3: Implement `scenes.py`.**
  - `g0_*` read `plan/plan.json` and `arms/<arm>/benchmark/step_<ckpt:06d>/trial_*/episode.json` under `campaign`
    (default `ROOT / "outputs/gen_g0/g0_20261109"`), and rebuild the trial with `gen_eval.protocol.trial_of`. A mismatch with the
    recorded fields raises `ValueError` (an identity check, never skipped).
  - `random_scene`:
    - identity `f"live:random:{seed}"`.
    - The stratum is drawn from `numpy.random.default_rng(seed)`: cell from `props_p2_data.plan.TRAINED_CELLS`, distractor count
      from the keys of `gen_g1_data.plan.count_deck(…)` weighted by its counts, quintile in `range(QUINTILES)`, region `"outer"`
      with probability `OUTER_SHARE`, else `"p2"`.
    - `gen_g1_data.plan.draw_scene(identity, stratum)`, then home jitter from `gen_g1_data.plan._jitter(identity, {})`, then the
      policy seed `gen_g1_data.plan.seed(f"{identity}:policy")`.
    - The trial uses `axis="randomized"`, `level="train"`, `ordinal=0`, `tier="live"`, `seed_index=0`, `kind="trained"`.
    - On a `restore` failure, try `seed + 1` up to `max_tries`.
  - README: what the package is (a viewer, not an evaluator, not hash-bound, claims nothing), how to launch it (filled in by
    Task 5), and what it imports read-only.

- [ ] **Step 4: Run the tests, expect PASS.**
- [ ] **Step 5: Commit** `git add experiments/live_gui && git commit -m "Live GUI: scene sources"`

### Task 2: The live session (rollout fork)

**Files:**
- Create: `experiments/live_gui/session.py`
- Test: `experiments/live_gui/tests/test_session.py`

**Interfaces:**
- Consumes: `Scene` (Task 1). The adapter protocol of `vla_inputs_eval.adapters` (`reset()`, `act(obs)`, `state_builder`).
- Produces: `run_episode(adapter, state_builder, model, data, resolved, renderer, trial, folder, condition, *, on_frame=None,
  poll=None, disturb=True) -> dict`. This is `gen_eval.rollout.run` with:
  - `on_frame(images: list[np.ndarray], info: dict)`, called after each render. `info` holds tick, sim seconds, wall seconds
    per tick, instruction, gripper_open, streak.
  - `poll() -> str|None`, called at the top of each tick. `"stop"` ends the episode with `outcome="interrupted"` and saves it.
    Pausing blocks inside `poll`, so the loop never sees it.
  - `disturb=False` builds the `Disturbance` from `Condition.from_dict({**condition.to_dict(), "disturbance": "none"})`. The
    scene and lighting are unchanged; only the disturbance is off.
  - extra episode fields `parent`, `instruction_mode` (`"template"|"raw"`) and `judged_against` (`[object, bin]`).
- Produces: `continuation(parent_trial: dict, resolved: dict, obj: str, bin_colour: str, instruction: str, mode: str, index: int)
  -> tuple[dict, dict]`, giving the continuation's trial and its `resolved` with `obj` moved first in `names`. It raises
  `ValueError` if `obj` is not in `resolved["names"]`. The trial `seed` is `parent seed + index`.

- [ ] **Step 1: Write the failing tests.** Reuse `ReplayAdapter`, `Constant`, `expert_actions`, `hold` and `trial_for` from
  `experiments/gen_eval/tests/test_rollout.py` and `helpers.py` by putting that directory on `sys.path` inside the test, not by
  copying them.
  - `test_without_interaction_the_fork_is_the_evaluator_bit_for_bit`: the same layout and expert replay as `M0Parity`. Run
    `run_episode` and `gen_eval.rollout.run` into two folders. Every key in `TRACE_KEYS` is byte-equal, and every episode field
    of `rollout.run` is equal except `wall_seconds`. Also run it for a `drop` disturbance trial (`trial_for(layout, "disturbance")`
    on a layout with a drop level).
  - `test_stop_saves_an_interrupted_episode`: `poll` returns `"stop"` at tick 50. The result has `outcome == "interrupted"`,
    `ticks == 50`, and all three files exist.
  - `test_on_frame_gets_both_cameras_each_tick`: `Constant(hold)` with `max_ticks=5` gives 6 calls (5 ticks plus the final
    observe), each with two `(512, 512, 3)` uint8 arrays.
  - `test_continuation_puts_the_new_target_first_and_refuses_an_absent_object`: from a layout with target `milk` and
    distractor `can`, `continuation(..., "can", "orange", ...)` gives `names[0] == "can"` and the instruction set; `"lemon"`
    raises `ValueError`.
  - `test_a_continuation_runs_from_the_current_state_and_never_disturbs` (Review Focus 1):
    - Run 40 ticks of a drop trial with `Constant(hold)` and `disturb=True`.
    - Then run `run_episode` on the same `data` for a continuation targeting the distractor, with `disturb=False`.
    - `disturbance_fired` is False, and `props_xyz[0]` of the continuation equals the parent's last props positions
      reordered.
    - It also runs when the target was teleported 0.5 m off the table (z below the table) and reaches `timeout` without
      raising.
  - Fork hygiene: `session.py` has no `getpid`, and it imports `gen_eval.rollout` helpers (`seed_trial`, `placed_bin_of`,
    `grasp_xy`, `teleport`, `lift_of`, `TRACE_KEYS`, `SIGNAL_KEYS`, `CAMERA_NAMES`) rather than redefining them. Assert that
    those names are not `def`ined in `session.py`.

- [ ] **Step 2: Run them, expect ImportError.**
- [ ] **Step 3: Implement `session.py`.** Copy `gen_eval/rollout.run`'s body, then add only the hooks above. Keep the per-tick
  order exactly. The video encode stays (`cameras.mp4`). Do not add sleeps or pacing here.
- [ ] **Step 4: Confirm the parity test bites.** Temporarily swap two lines in the fork (e.g. compute the state after
  `observe()`) and confirm the parity test fails, then revert. Record that in the commit message body.
- [ ] **Step 5: Run the tests, expect PASS.** (The expert replay makes this the slow test, about 1–2 min on CPU.)
- [ ] **Step 6: Commit** `git commit -m "Live GUI: session loop forked from the G0 rollout"`

### Task 3: Policy registry and raw instructions

**Files:**
- Create: `experiments/live_gui/policies.py`
- Test: `experiments/live_gui/tests/test_policies.py`

**Interfaces:**
- Produces: `REGISTRY: dict[str, PolicySpec]`. `PolicySpec` is a frozen dataclass with `key, label, adapter: str` (the
  `module:Class` identifier), `checkpoint: str` (the path inside the container), `description`. v1 has one entry:
  `"g2_189290"` → `experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter`, checkpoint `/ckpt/step_189290` (a container path:
  the launcher mounts the run's `checkpoints/` at `/ckpt`), label `"G2 (A4) · 189,290"`.
- Produces: `class LivePolicy` with `__init__(spec)` (it loads through `vla_inputs_eval.adapters.load_adapter`),
  `state_builder`, `reset()`, `act(obs)` (template mode: the adapter's own `act`, unchanged) and `act_raw(obs)`, plus `close()`
  (frees GPU memory: `del` the adapter, `torch.cuda.empty_cache()`).
- Produces: `class RawInstructionAdapter` wrapping a `LivePolicy`. Its `act(obs)` calls `act_raw`, and it exposes `reset` and
  `state_builder`, so `run_episode` takes it like any adapter.
- Produces: `validate_raw(text: str) -> str`, which strips and refuses empty text (`ValueError`) and returns it otherwise.
- `act_raw` runs the same steps as `XVLAG2Adapter.act`, with one difference:
  1. `check_observation`.
  2. Build the frame exactly as the adapter does (`IMAGE_KEYS`, permute, /255).
  3. Instead of `protocol.eval_instruction` + `contract.observation`, set `single_task.TASK` to the text inside a
     restore-in-`finally` context local to this module, and still call `xvla_g2_recovery.contract.observation(frame)`. So the
     shape, dtype, finiteness and range checks all still run, and only the text gate is matched to the given text.
  4. `pre`, `select_action` under `inference_mode` and bf16 autocast, `post`, `check_action`.

- [ ] **Step 1: Write the failing tests.** Use no GPU and no checkpoint. Build a `LivePolicy` with `object.__new__`, giving it
  an `XVLAG2Adapter` made by `object.__new__` with stub `pre` (records its input, returns it), `policy` (`select_action`
  returns zeros `(1, 8)`, `reset` counts) and `post` (identity), plus `state_builder=state_g2`.
  - `test_template_path_still_refuses_unapproved_text`: `policy.act(obs with instruction="pick up the lemon")` raises
    `ValueError("Unapproved instruction…")`.
  - `test_raw_path_passes_the_text_and_restores_TASK`: `act_raw` with `"grab the lemon please"` returns an `(8,)` action,
    the stub `pre` saw `task == "grab the lemon please"`, and afterwards `single_task.TASK` equals its value before the call.
    The same holds when the stub `pre` raises.
  - `test_raw_path_keeps_the_physical_checks`: an image with a value of 300 raises.
  - `test_validate_raw` (Review Focus 5): `""` and `"   "` raise; a 600-character string comes back unchanged.
  - `test_registry_entry_points_at_the_evaluated_checkpoint`: `REGISTRY["g2_189290"].adapter` equals the `ADAPTER` string in
    `scripts/gen_g2_eval.sh` (parsed from the file), and the checkpoint ends with `step_189290`.
- [ ] **Step 2: Run them, expect ImportError.**
- [ ] **Step 3: Implement `policies.py`.**
- [ ] **Step 4: Confirm the restore test bites.** Comment out the `finally` restore and confirm it fails; revert.
- [ ] **Step 5: Run the tests, expect PASS.**
- [ ] **Step 6: Commit** `git commit -m "Live GUI: policy registry and raw instruction path"`

### Task 4: Controller, web app and page

**Files:**
- Create: `experiments/live_gui/controller.py`, `experiments/live_gui/app.py`, `experiments/live_gui/static/index.html`
- Test: `experiments/live_gui/tests/test_controller.py`, `experiments/live_gui/tests/test_app.py`

**Interfaces:**
- Consumes: `scenes` (Task 1), `run_episode` and `continuation` (Task 2), `LivePolicy`, `RawInstructionAdapter`,
  `validate_raw` and `REGISTRY` (Task 3).
- Produces: `class Controller(out_root: Path, policy_factory=LivePolicy)`. It owns one worker thread at most, a lock, and the
  current `(model, data, resolved, scene, last_trial)`. Its methods return immediately and report through `events`
  (`queue.Queue` of dicts) and `latest_frame` (JPEG bytes and info):
  - `load_policy(key)` (refused while an episode runs; it calls `close()` on the previous `LivePolicy` before loading, so one
    policy is on the GPU at a time)
  - `load_scene(scene)` (rebuilds `model`/`data` via `gen_eval.scenes.restore`)
  - `start(mode, obj, bin_colour, text=None)`
  - `pause()`, `resume()`, `stop()`
  - `instruct(mode, obj, bin_colour, text=None)`. Mid-episode this means stop, then a continuation from the current `data`
    when the worker exits. After an episode, a continuation from the current `data`.
  - `restart()` restores the scene and starts the original trial.
  - `objects_in_scene() -> list[str]`
- Event types: `{"type": "status"|"episode_end"|"error"|"scene"|"policy", ...}`. `episode_end` carries `outcome, task_success,
  ticks, cause, folder`.
- `start` with the trial's own object, bin, template text and `mode="template"` runs the trial exactly: the trial dict
  unchanged, `disturb=True`, the trial seed. Any other instruction on the first episode goes through `continuation(...,
  index=0)` from the freshly restored state, with `disturb=False`.
- The worker opens `mujoco.Renderer(model, 512, 512)` inside its own thread (the OSMesa context is per thread), JPEG-encodes
  the two cameras side by side with PIL (quality 80), and overwrites `latest_frame`. A frame no one reads is simply replaced.
- Every instruction used is appended to `<session>/instructions.jsonl` (`time, episode, mode, text, object, bin`).
- Produces (`app.py`): `create_app(controller) -> FastAPI`, with:
  - `GET /` serving `static/index.html`
  - `GET /api/policies`
  - `GET /api/g0?axis=&level=&object=&outcome=` (the filtered `g0_index`)
  - `GET /api/g0/{ordinal}/video` (`FileResponse` of the recorded mp4)
  - `WS /ws`. Inbound JSON `{"cmd": "load_policy"|"load_g0"|"load_random"|"start"|"pause"|"resume"|"stop"|"restart"|"instruct",
    ...args}`. Outbound, each new `latest_frame` as a binary message and each event as JSON. A sender task per connection reads
    the latest frame at most every 33 ms, and a failed send closes only that connection.
- Produces (`app.py`): `main()`, which reads `--host 0.0.0.0 --port 8765 --out /out`, sets the determinism environment from
  Global Constraints and `torch.use_deterministic_algorithms(True)`, and runs uvicorn with one worker.

- [ ] **Step 1: Write the failing controller tests,** with a fake policy factory returning `Constant(hold)`-like adapters (no
  GPU), on a small layout from `gen_eval/tests/helpers.make_layout` wrapped as a `Scene`:
  - `test_start_twice_runs_one_episode` (Review Focus 2): `start` then `start` before the first ends. Only one worker thread
    is alive, the second call yields an `error` event, and the folder count is 1 after `stop`.
  - `test_commands_without_a_scene_are_errors`: `start` before `load_scene` gives an `error` event and no thread.
  - `test_instruct_mid_episode_makes_an_interrupted_parent_and_a_continuation`: two episode folders. The first is
    `interrupted`, the second has `parent` equal to the first's folder name and `judged_against` the new pair, and
    `instructions.jsonl` has 2 lines.
  - `test_pause_holds_the_tick`: tick does not advance over 0.5 s of pause, and advances after `resume`.
  - `test_restart_restores_the_initial_state`: after a restart, the first frame's `props_xyz` equals the first episode's first
    row.
- [ ] **Step 2: Write the failing app tests** with `fastapi.testclient.TestClient` and a stub controller:
  - `test_index_and_policies_serve`
  - `test_g0_filter` (axis `distractors` gives only that axis)
  - `test_ws_forwards_commands_and_events`
  - `test_a_dead_socket_does_not_stop_the_controller` (Review Focus 3): close one of two clients mid-stream; the other still
    receives frames, and the stub controller's thread is alive.
- [ ] **Step 3: Run both, expect ImportError.**
- [ ] **Step 4: Implement `controller.py`, `app.py` and `static/index.html`.** The layout follows the spec's sketch.
  - Left column: the policy dropdown; the scene source (G0 filter and list showing the recorded outcome and ticks, or random
    seed plus a "Draw" button showing `seed_used`); the instruction block with mode radios (template with object dropdown fed by
    `objects_in_scene` and bin dropdown, raw text box with "judge against" object/bin dropdowns, translate disabled with the note
    "later"); the buttons.
  - Centre: the live `<img>` updated from websocket blobs.
  - Right column: the read-outs, labels, and the `<video>` of the recorded trial for G0 scenes.
  - Footer: "Live viewer — not an evaluation. Numbers here are anecdotes."
  - Labels as in Global Constraints. Held-out pairs (`milk→blue`, `bread→orange`) are marked "held out" in the template
    dropdowns.
- [ ] **Step 5: Run the tests, expect PASS.**
- [ ] **Step 6: Commit** `git commit -m "Live GUI: controller, web app and page"`

### Task 5: Launcher

**Files:**
- Create: `scripts/live_gui.sh`
- Test: `experiments/live_gui/tests/test_launcher.py`

**Interfaces:**
- Produces: `WT=<worktree> scripts/live_gui.sh [start|stop|status]`.
  - `start` refuses (exit 2, message naming the processes) when `nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader`
    is non-empty, unless `LIVE_GUI_FORCE=1`.
  - Otherwise it runs a detached container named `live-gui`: `--runtime nvidia --gpus all`, bridge network,
    `-p 127.0.0.1:${PORT:-8765}:8765`, `--read-only`, `--tmpfs /tmp:rw,size=16g`, `--ulimit nofile=65536:65536`, the user's
    uid:gid, the environment of Global Constraints, and the mounts of `gen_g2_eval.sh` `docker_run` (worktree `:ro`, bundle,
    base bundle, textures, `props_p2_data`, `vla_inputs_signals`, `vla_inputs_eval`, G1 and G2 data, `$CK:/ckpt:ro`) plus
    `$MAIN/outputs/gen_g0:/vla/outputs/gen_g0:ro` and `$MAIN/outputs/live_gui:/out:rw`. Entrypoint
    `python -m experiments.live_gui.app --out /out`.
  - It polls `curl -fs http://127.0.0.1:$PORT/api/policies` until it answers (timeout 300 s), then prints the URL.
  - `stop` does `docker stop live-gui`; `status` shows `docker ps` filtered on the name, plus the last 20 log lines.
  - `LIVE_GUI_NO_RUN=1` prints the docker command instead of running it, the same way `GEN_NO_RUN` does.
- [ ] **Step 1: Write the failing tests** (run on the host with `python3 -m unittest`, since they use bash, not the image):
  - `test_refuses_when_a_gpu_process_runs`: with a fake `nvidia-smi` on `PATH` printing one process, `start` exits 2.
  - `test_dry_run_has_the_flags`: with `LIVE_GUI_NO_RUN=1` and an empty fake `nvidia-smi`, the printed command contains
    `-p 127.0.0.1:8765:8765`, `--read-only`, `:/ckpt:ro`, `outputs/live_gui:/out:rw`,
    `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `experiments.live_gui.app`, and does not contain `--network none`.
- [ ] **Step 2: Run them, expect FAIL** (no script).
- [ ] **Step 3: Implement `scripts/live_gui.sh`** (`set -euo pipefail`, mount-point creation as in `gen_g2_eval.sh`).
- [ ] **Step 4: Run them, expect PASS.**
- [ ] **Step 5: Commit** `git commit -m "Live GUI: launcher"`

### Task 6: Parity against G2's recorded episodes (GPU acceptance gate)

**Files:**
- Create: `experiments/live_gui/parity.py`
- Test: run by hand (GPU). Its output is recorded in the README.

**Interfaces:**
- Produces: `python -m experiments.live_gui.parity --ordinals a,b,c --out /out/parity`. For each ordinal it builds
  `g0_scene`, loads `LivePolicy(REGISTRY["g2_189290"])` once, runs `run_episode` headless with no hooks, and compares against
  the recorded episode:
  - `outcome`, `task_success`, `ticks`, `cause` are equal.
  - Every `trace.npz` key is byte-equal; on a mismatch, the first differing key and tick.
  - It writes `parity.json` and exits 0 only if all ordinals are equal.

- [ ] **Step 1: Pick the ordinals** from `g0_index`: the lowest-ordinal recorded success (nominal), the lowest-ordinal
  failure, and the lowest-ordinal `disturbance` trial whose `disturbance_fired` is true. Write the three into the README.
- [ ] **Step 2: Implement `parity.py`.** Set up the environment exactly as `app.main`, sharing one helper `determinism()`
  in `app.py`.
- [ ] **Step 3: Run it.** Check that no other GPU job is live (`nvidia-smi`), then use the `live_gui.sh` mounts with
  entrypoint `python -m experiments.live_gui.parity` (add `parity` as a launcher subcommand running in the foreground,
  `--rm`, no port). Poll it actively; never `docker wait`.
- [ ] **Step 4: Read `parity.json`.**
  - **All equal:** record it in the README ("parity: 3/3 bit-equal on <date>").
  - **Any mismatch:** stop. Do not loosen the comparison. Report to the user the first differing key and tick, and what
    differs in the process setup (thread counts, worker order: the recording ran trials in sequence in one worker, so check
    whether a prior trial's adapter state matters). Then wait.
- [ ] **Step 5: Commit** `git commit -m "Live GUI: parity check against recorded G2 episodes"`

### Task 7: Live run in the browser and docs

**Files:**
- Modify: `experiments/live_gui/README.md`, `docs/OPERATIONS.md` (new "Live GUI" section), `docs/INDEX.md` (file map line),
  `TODO.md` (the live GUI bullet: status, how to launch)

- [ ] **Step 1: Launch** with `scripts/live_gui.sh start` and confirm the URL answers (`curl`).
- [ ] **Step 2: Drive it with the browser tools** (`openBrowserPage` on `http://127.0.0.1:8765`). Then:
  1. Load the G0 success trial from Task 6 and Start; confirm frames update and the episode ends `success` with the recorded
     tick count.
  2. Draw a random scene (seed 1) and Start with the template.
  3. Mid-episode, send a different template instruction for another object in the scene; confirm two episode folders, the
     first `interrupted`.
  4. Run raw text `grab the lemon and drop it in the orange box` on a scene with a lemon; confirm the "untrained wording"
     label and that an episode is saved.

  Take a screenshot of each step and keep them in the session folder (not committed).
- [ ] **Step 3: Write the docs.** README: launch, port forwarding from Windows (VS Code "Ports" → 8765), what the labels mean,
  the parity result, how to add a policy (a `REGISTRY` entry). OPERATIONS: the container name `live-gui`, the GPU refusal,
  `stop`. INDEX and TODO as listed.
- [ ] **Step 4: Stop the container** (`scripts/live_gui.sh stop`) unless the user asks to keep it up.
- [ ] **Step 5: Commit** `git commit -m "Live GUI: docs and live check"`
