# Live GUI redesign and README demo clips — design

Date: 2026-12-16. Branch `feat/live-gui`. Status: decided by the controller at the user's request ("you can decide on what's best.
Impress me"), so no approval round. Builds on [2026-12-15-live-gui-testing-design.md](2026-12-15-live-gui-testing-design.md),
whose rules (viewer, not an evaluation; nothing hash-bound edited; the evaluator's loop unchanged) all still hold.

## Why

After the first live test the user found the page "generic and simple" and asked for a proper frontend design. They pointed to two
design skills: [taste-skill](https://github.com/leonxlnx/taste-skill) and [oil-ui](https://github.com/oil-oil/oil-ui). They then
asked for recordings of success and failure trials to embed in the main README, which should feel research grade.

## What the two references contributed

- **oil-ui** (applies directly: a tool, not a landing page):
  - the first screen *is* the workspace, with one compact top bar and no slogans;
  - one subject and one main action per area;
  - grouping by whitespace and faint surfaces, not boxes;
  - one icon set, a fixed type scale, body text at 13–16 px;
  - avoid the AI-tool cliché (black background, purple glow, pill buttons);
  - realistic data;
  - every state looks different.
- **taste-skill** is written for marketing websites: one section per screen, photographs, hero entrances. Only its discipline
  carries over:
  - one accent;
  - buttons that respond to hover and press;
  - no captions under visuals;
  - a real-browser check before handing over.

## Direction (the controller's call)

**"The instrument and the notebook."**
- **The stage.** The two live cameras are the largest element, on a dark graphite stage like a lab monitor. The instruction is set
  large under them as a caption, because a VLA demo is language in, action out. Under that sits a telemetry strip: six readouts
  (tick, sim time, wall time per tick, target lift, gripper, success streak). Below it, a chart of the target's lift and the other
  objects' lift, plus gripper-closed and in-bin lanes.
- **The notebook.** Light panels on either side hold the setup (scene, instruction, controls) and the record:
  - the recorded A4 run;
  - the episode thread;
  - a "Policy I/O" card listing what G2 sees, feels and reads, and what it outputs;
  - the event log.
- **The memorable moment.** At the end of every episode a verdict lands on the camera view (SUCCESS, FAILURE + cause, or
  INTERRUPTED). On a benchmark trial run exactly, it also says whether the run **matches the recorded A4 run**: same outcome, tick
  count and cause. That is what makes the viewer research grade rather than a toy.
- **Type, colour, icons.**
  - IBM Plex Sans, with Plex Mono for numbers and labels. Stored in `static/fonts/` because the container is offline (OFL 1.1,
    licence file alongside).
  - Carbon icons inlined (Apache 2.0).
  - Cool neutral panels and near-black primary buttons. Colour is reserved for meaning: green and red outcomes, amber warnings,
    the scene's blue and orange only for bins.

## Backend additions (small, not hash-bound, parity untouched)

- `app.py` serves `/static/*` (fonts). It also serves `/api/g0/{n}/poster`, the recording's first frame as a JPEG, because
  Chromium without H.264 shows a black video otherwise.
- `controller.py`:
  - frames carry `lift_m` (target height above its start) and `other_lift_m` (the highest rise of any other object). Both are read
    from `data` on the worker thread after rendering; nothing is written.
  - `episode_end` adds `recorded_match` (for the scene's own trial run exactly), `mode`, `max_ticks`, `disturbance_fired` and
    `disturbance_tick`.
- Tests cover all of this: `Readouts` in `test_controller.py`, plus the font and poster routes in `test_app.py`.

## Behaviour fixed during the redesign

- **Run episode** always starts from the scene's initial state. **Continue from here** sends a new instruction from the current
  physical state, and is enabled while running *and* after an episode. Disabling it after an episode had silently turned a
  chained task into a fresh start.
- Loading a scene clears the previous frame and trace.
- Verdict causes are worded as exactly what `analysis.classify` tests, and a wrong-object verdict names the object lifted first. The
  first wording ("carried it, never placed" for `timeout_carrying`) contradicted the language-probe trace (FAILURES #80).

## README clips

Five clips at 1440×900, recorded headless with Playwright against the running container. Setup and each verdict play at real speed;
the motion between them is sped up, with a visible "×N speed" badge. A chapter caption names each step. Nothing in them is staged:
every outcome is the live policy's.

1. Benchmark #0001, nominal: success, matches the recording.
2. Benchmark #0310, five distractors: failure (wrong object), matches the recording.
3. Benchmark #0006, drop disturbance: recovery and success, matches the recording.
4. Random scene, seed 42: two tasks chained from the end state.
5. Random scene, seed 42: template wording against untrained wording.

**Hosting (user's choice):** GitHub user attachments. Nothing goes into git; the repo rule against committed generated videos
stands. The README carries one attachment link per clip (embedded 2026-12-17). Each clip opens on a 1.6 s title card, so GitHub's
preview shows its title rather than the page loading.
