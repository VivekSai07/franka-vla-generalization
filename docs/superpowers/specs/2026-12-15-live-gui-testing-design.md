# Live GUI testing of trained policies — design

Date: 2026-12-15. Branch `feat/live-gui` (worktree `.worktrees/feat-live-gui`). Status: approved 2026-12-15; implemented on `feat/live-gui` (plan `docs/superpowers/plans/2026-12-15-live-gui-testing.md`). Builder check done 2026-12-15.

## Intent

A browser page from which a person sets up the props scene, types an instruction, and watches a trained policy carry it out live.
It has two purposes, both stated by the user: **to get a feel for how G2 (arm A4) behaves**, and **to demo it to other people**.
G2 comes first (X-VLA, `outputs/train/xvla_g2_recovery_v1`, checkpoint 189,290, the selection winner, 17-value state). Further
checkpoints from the user's Hugging Face are added once the G2 page works.

This is **not an evaluation**. Nothing the GUI produces is quoted as a result or enters `docs/RESULTS.md`. Every number in a
session is anecdotal, and the page says so.

## Goals

- G1. Pick a scene, start the policy, and watch both cameras live in the browser at the speed the simulation runs.
- G2. Choose a scene in one of two ways in v1:
  - **a. A G0 benchmark trial.** Its layout and condition (849 trials in `outputs/gen_g0/g0_20261109/arms/A4/benchmark/step_189290/`)
    can be browsed by axis, level, object, bin and recorded outcome. The page shows A4's recorded result for that trial, and its
    recorded `cameras.mp4` can be played next to the live run.
  - **b. A fresh random draw** from G1's scene generator (`gen_g1_data.plan.draw_scene`), with a seed the user can see and
    reuse.
- G3. Instructions use the training template `put the {object} in the {bin} bin`, picked from dropdowns. Any of the 12
  object/bin pairs is allowed; the two held-out pairs are labelled as held out.
- G4. **Raw-text mode (level 1).** A free-text box sends the text to the policy unchanged. The page labels it plainly as
  "untrained wording".
- G5. The instruction can be changed mid-episode. Start, Pause, Restart (same scene) and Stop controls.
- G6. Live read-outs: tick and sim time, per-tick wall time, the active instruction, gripper state, and the success streak with
  the props metrics' verdict (`in_bin` / `success_streak`, the same rule the evaluator uses).
- G7. Each episode is saved automatically to `outputs/live_gui/<session>/<episode>/`: `cameras.mp4`, `trace.npz` and
  `episode.json`, plus a timestamped log of every instruction used. `outputs/` is gitignored.
- G8. The policy sits behind one small interface, so another X-VLA checkpoint is a new entry in a list rather than new code.
  The same interface is where a policy server (approach B) plugs in later, for policies that need another image (pi0.5).

## Non-goals (v1)

- Hand-built layouts (choose props, click to place them, pick textures and lighting): **v2**.
- Level 2, translating free text into the template with a small language model or rules: **later**. Its slot in the UI exists
  but is disabled.
- Level 3, retraining on paraphrased instructions: a **future experiment**, recorded in `TODO.md`, not part of this tool.
- Real robots, asynchronous inference, temporal ensembling, multi-user access, any statistics.
- Policies from other images (pi0.5) in v1.

## Anti-goals (a failure even if it works)

- **Behaving differently from the evaluated policy.** In template mode on a G0 trial, the live loop must be the evaluator's loop:
  same observation, state builder, adapter path, action bounding, physics stepping and seed. A demo of a "G2" that is subtly not
  the evaluated G2 is worse than no demo.
- **Editing anything hash-bound.** That includes `gen_scene`, `gen_eval`, `vla_inputs_eval`, `vla_inputs_signals`,
  `xvla_g2_recovery`, `vla_inputs_arm_xvla_g2`, `gen_g1_data` and `props_scene`. They are imported read-only. Any change needed is
  a fork inside the new package.
- **Letting a GUI anecdote be read as a measurement**, for example a raw-text "success" quoted as language understanding.

## Constraints (from the codebase)

- **Lockstep, not async.** The simulation does not move while the model thinks, so the evaluator's render → act → step loop is
  already correct. Measured over 300 G1-era episodes: median 0.12 s wall per tick against 1/30 s of sim time, about 4× slower
  than real time (~350 ticks, ~40 s per successful episode). The browser shows frames as they are produced, with no pacing to
  real time. *Builder's call:* an optional "real-time cap" that sleeps when the loop runs ahead.
- **X-VLA chunking.** `chunk_size` 30, `n_action_steps` 10: `select_action` runs the model every 10th tick and pops a queue in
  between. When the instruction changes mid-episode, the queue is cleared (`policy.reset()`) so the new text takes effect on the
  next tick rather than up to 10 ticks later. This is a GUI-only behaviour; the evaluator never changes instructions.
- **Instruction whitelist.** The G2 adapter wraps preprocessing in `xvla_props_p2_eval.protocol.eval_instruction`, which refuses
  any text outside the 12 templated instructions. `xvla_g2_recovery.contract.observation` refuses a `task` other than
  `single_task.TASK`. Template mode uses that path unchanged. Raw mode needs its own `act` in the new package: the same
  preprocessing, state and inference, minus the instruction checks, with the shape, dtype, finiteness and range checks kept.
  Both checks exist to protect evaluation runs; bypassing them in a GUI that claims nothing does not weaken any gate, and the
  design says so here. *Builder's call:* `single_task.TASK` is a module global the contract compares against. The raw path must
  not leave it changed (the same restore-in-`finally` pattern), and it runs only in the GUI process.
- **Image.** The robosuite image (`sha256:54d861aa…ccf27e`, MuJoCo 3.4.0) already has FastAPI 0.x, uvicorn, starlette, websockets
  and PIL. No new image. Rendering uses OSMesa (`MUJOCO_GL=osmesa`), as in evaluation.
- **Network.** Evaluation containers run with `--network none`. The GUI needs a published port: bridge network,
  `-p 127.0.0.1:<port>:<port>`, opened from the Windows machine through VS Code port forwarding. `HF_HUB_OFFLINE=1` stays.
  The container stays `--read-only`, with the worktree mounted read-only and only `outputs/live_gui` writable.
- **Mounts.** The same inputs `scripts/gen_g2_eval.sh` mounts for A4: the P2 bundle and the X-VLA base bundle, textures, P2 data,
  S0 signals, `vla_inputs_eval`, G1 and G2 data (the force constants are derived from them and verified against the seals), and
  the checkpoint directory. G0's campaign directory is mounted read-only for the trial browser.
- **GPU.** One RTX 6000 Ada (48 GB). One policy is loaded at a time, and switching policies unloads the previous one.
  *My call:* `scripts/live_gui.sh` refuses to start while any other GPU process is running (`nvidia-smi` compute apps),
  because an out-of-memory error could kill a multi-hour run. The GUI is stopped once a demo is over.

## Approaches considered

- **A. One process with a browser page — chosen by the user.** A FastAPI app in the robosuite container loads the policy and the
  scene and runs the evaluator's loop in a worker thread. It streams JPEG frames over a websocket and takes commands back over
  the same socket. Fewest moving parts, and matching evaluation is easy because it is the same code in the same process.
- **B. Separate policy server and simulator client.** Only worth it when a policy needs a different image (pi0.5). Deferred.
  G8 keeps that split possible without rewriting the GUI.
- **C. Gradio.** Needs a new image layer, and its 30 fps streaming is awkward. Rejected.

Asynchronous inference with temporal ensembling (the real-robot pattern) was rejected outright: in simulation it buys nothing and
changes the controller away from the one that was evaluated.

Free text: level 1 (raw text to the policy) in v1, level 2 (translation into the template) later, level 3 (retraining on
paraphrases) as a future experiment. Chosen by the user.

## Design

### Package

`experiments/live_gui/`: new, not hash-bound, with no contract and no seal. Its README says it is a viewer, not an evaluator.

- `policies.py`: the policy registry and interface. `Policy` has `load()`, `reset()`, `act(images, state, instruction, raw: bool)`,
  `state_builder`, `name` and `description`. The v1 entry is `g2_189290`. It wraps `XVLAG2Adapter` (template mode goes through the
  adapter's own `act`; raw mode goes through a forked `act` without the instruction checks), with `state_g2` as its state builder.
  Each registry entry names its checkpoint path, adapter class and state builder, which is all a further X-VLA checkpoint needs.
- `scenes.py`: scene sources.
  - `g0_trials()` indexes A4's benchmark `episode.json` files: layout, condition, seed, instruction, outcome and video path.
  - `random_scene(seed)` calls `gen_g1_data.plan.draw_scene` with a stratum derived from the seed (cell, distractor count,
    quintile, region), plus home jitter and a policy seed. *Builder's call:* how the stratum is derived.
    - **Training pools only (user's choice).** A random draw is a new layout with a familiar look; G0 trials cover the
      unseen looks. The page labels random scenes "training-distribution look".
    - *My call:* each draw goes through `restore`. If it raises, the next seed is tried by a fixed rule, and the page shows
      the seed actually used, so a seed is always reproducible.
    - Random scenes are not checked with the scripted expert, so the page shows an "unverified layout" badge: a failure
      there may be the layout's fault.
  - Both return a layout and a condition. These go to `gen_eval.scenes.restore`, which builds through `gen_scene.compose` and
    checks the settled poses.
- `session.py`: one episode in a worker thread. It is a fork of `gen_eval/rollout.py` (frozen) that keeps its per-tick order
  exactly: `synchronize_observation`, disturbance, signals, state, render, `act`, `check_action`, `bound_action`, forced-open,
  `apply_action`, `step_control` (must return 20), `in_bin`, `success_streak`. It adds only:
  - a frame callback after rendering
  - a command queue checked at the top of each tick (pause, stop, instruction change)
  - the instruction log
  - for raw text, `object`/`bin` are still needed by `in_bin` and the classifier. The user picks them from dropdowns ("what
    success means for this run"), and the read-out is labelled as judged against that choice.

  The trial's `max_ticks` applies. After success or timeout the episode ends and is saved.
  - *My call:* the instruction is never changed inside an episode. Changing it (mid-run or after the end) ends the current
    episode (saved, with outcome `interrupted` when mid-run) and starts a **continuation** episode from the current physical
    state, saved as its own episode with its parent recorded.
  - The continuation's target, which comes first in `names` and is judged by `in_bin` and the classifier, is the new
    instruction's object and bin. So each episode's trace stays the evaluator's shape, with one target.
  - Template dropdowns list only the objects present in the scene, and in raw mode the "judge against" object comes from the
    same list.
  - A G0 disturbance fires only in the trial's own first episode, never in a continuation.
  - Clearing the action queue (`policy.reset()`) happens because each continuation is a new episode.
- `app.py`: FastAPI. `GET /` serves one static HTML/JS page. `GET /api/policies`, `/api/trials` (filterable) and
  `/api/random?seed=` return lists and scenes. `WS /ws` carries commands in and frames plus telemetry out. Frames are JPEG, two
  512×512 cameras side by side; a viewer that falls behind gets dropped frames and never blocks the simulation.
  *Builder's call:* JPEG quality.
- `static/index.html`: one page with no build step. On the left, the policy and scene picker, the instruction controls (template
  dropdowns, raw box, a disabled "translate (later)" toggle) and the buttons. In the middle, the live cameras. On the right, the
  read-outs and, for a G0 trial, the recorded outcome and recorded video.
- `scripts/live_gui.sh`: starts the container (flags above, `--gpus all`, `-p 127.0.0.1:8765:8765`, a descriptive container
  name) and prints the URL. It is a long-lived service.

```
 ┌ Policy [G2 · 189,290 ▾] ─────┐ ┌──── front_cam ────┬── gripper_cam ───┐ ┌ tick 212 · 7.1 s sim ─┐
 │ Scene  (•) G0 trial  ( ) rnd │ │                   │                  │ │ 0.12 s/tick           │
 │  axis [distractors ▾] lvl[2▾]│ │      live         │      live        │ │ gripper: closed       │
 │  trial [#0412 lemon→orange ▾]│ │                   │                  │ │ streak 0/…            │
 │  recorded: success, 388 ticks│ └───────────────────┴──────────────────┘ │ instr: put the lemon  │
 │ Instruction                  │                                         │   in the orange bin   │
 │  (•) template [lemon▾][orange▾]                                        │ ─ recorded video ─    │
 │  ( ) raw  [__________________]│                                         │ [▶ cameras.mp4]       │
 │  ( ) translate (later)       │                                         └───────────────────────┘
 │ [Start] [Pause] [Restart] [Stop] [Send instruction]                   │
 └──────────────────────────────┘
```

### Acceptance

1. **Parity gate (the one that matters).** For at least 3 G0 trials (one success, one failure, one with a disturbance), a GUI
   run in template mode with no interaction reproduces the recorded A4 episode: the same outcome and tick count, and `trace.npz`
   arrays equal to the recorded ones. The recorded episodes came from the same image and checkpoint; whether the recording used
   the same CPU/GPU determinism settings is checked first and noted.
   - *My call:* the gate is **bit-equal**. The GUI process copies the evaluator's determinism settings
     (`CUBLAS_WORKSPACE_CONFIG`, deterministic algorithms, thread counts as the evaluator's worker had them).
   - If the run is not bit-equal, the tool is not called working, and the gap and its cause go to the user. The gate is not
     loosened. A test that runs this headlessly (no browser) is part of the package.
2. Raw mode runs end to end on one free-text instruction, and the instruction checks stay in force on the template path. A test
   confirms that the adapter's `act` still refuses unapproved text, and that `single_task.TASK` is unchanged after a raw call.
3. A random draw with seed *s* gives the same scene twice.
4. The page drives a full episode in a browser, with a mid-episode instruction change, from the Windows machine via port
   forwarding.

### Documentation

`experiments/live_gui/README.md`; a line in `docs/OPERATIONS.md` (how to launch it, the port, the container name);
`docs/INDEX.md`; and `TODO.md` gets the level-2 and level-3 items.

## Left to the builder

Calls marked *Builder's call* above; the exact websocket message schema; page styling; how many trials the browser lists per
page; and the container name and port (default 8765).
