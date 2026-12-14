# G2 — recovery demonstrations and X-VLA training at matched exposure — Implementation Plan

> **Status 2026-12-14 (dated note; the plan below is unchanged).** Tasks 1-10 are done and their boxes ticked; **G2 is closed as a null result**: A4 105/140 against A1's 104 on disturbance
> (+0.7 points [-7.9, +8.6]), primary criterion not met ([GEN_G2_20261214.md](../../GEN_G2_20261214.md)). Deviations from the text below: Task 8 ran from the detached worktree `.worktrees/g2-train` at `a1cad72`
> (not `g2-run`, which collected the data) and took about 28 h wall (0.519 s/update), not 42-45 h; Task 10 ran from `.worktrees/g2-eval` at `8d303b4`. Task 10's last line (G2-h triggered: stop and plan the extra A1 seed with the user)
> was followed: the user decided on 2026-12-14 **not to run the extra A1 seed** and not to claim anything positive for G2. **Still open: Task 11 (interactive demo, to be designed with the user) and the extrapolation tier** (a separate spec and plan; not started).

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to
> implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. As G1's plan, this fixes files, interfaces, values,
> tests and gates; the code is written at execution time, test first, in the order below.

**Goal:** a sealed 1,200-episode recovery dataset (480 `drop`, 480 `move`, 240 DART-noise) collected by a recovering expert, X-VLA trained on
the union with G1's 3,000 episodes at 8/9 epoch from the base checkpoint, evaluated as arm A4 against A1 on G0's benchmark; then an interactive demo.

**Architecture:** three new packages forked from frozen G1 ones (`gen_g2_data` ← `gen_g1_data`, `xvla_g2_recovery` ← `xvla_g1_rand`,
`vla_inputs_arm_xvla_g2` ← `vla_inputs_arm_xvla_g1`) plus `gen_g2_compare` ← `gen_g1_compare` and two forked driver scripts. Frozen code is
imported read-only, never edited; G0's core `512806282b1f…` stays unchanged.

**Tech stack:** robosuite 1.5.2 / MuJoCo 3.4.0 image (collection, evaluation), admission image (training, simulator-free tests), LeRobot 0.4.4 X-VLA.

**Spec:** [../specs/2026-12-07-g2-recovery-data-design.md](../specs/2026-12-07-g2-recovery-data-design.md) (G2-a..i, U1-U10, C1-C8, T1-T5, E1-E6).
Motivation: [../../GEN_G2_DIAGNOSIS_20261207.md](../../GEN_G2_DIAGNOSIS_20261207.md).

## Global constraints

- Work only in `.worktrees/feat-g2` (branch `feat/g2-recovery`); never `checkout`/`switch`/`reset` a mounted directory; `docker ps` before editing anything a run hashes.
- Frozen, import read-only: `gen_scene/**`, `gen_eval/**`, `gen_g1_data/**`, `xvla_g1_rand/**`, `vla_inputs_arm_xvla_g1/**`, `vla_inputs_signals/**`,
  `vla_inputs_eval/**`, `props_scene/**`, `robosuite_scene/**`, `props_p2_data/**`, `xvla_p2_force/**`, everything in a seal's `provenance()`.
- Forks follow `forking-an-experiment-package`: rename every module path, run the residue grep and the `symtable` undefined-name check, a
  `test_fork_hygiene.py` that fails if a test imports the source package's modules.
- G1's sealed root `outputs/gen_g1_data/g1_20261110` is mounted read-only everywhere; nothing writes under it.
- Tests: `-t experiments/<pkg>/tests`, `PYTHONPATH=/vla`; robosuite-image tests need `-e NUMBA_CACHE_DIR=/tmp/numba`.
- A test added for a bug or a gate is confirmed failing against the unfixed code (`git stash`) before it counts.
- `df -h /` before every collection, training and evaluation step; stop below 40 GB. `nvidia-smi` before any GPU step; wait, never kill.
- Commits by the user's identity, short messages, no trailers; `git merge --no-ff`; never push.
- **Stops (ask the user):** after the pilot gate (contact sheet), before the full collection, before deleting the shards, before `--train`,
  before the evaluation chain, on any failed gate.

## Review focus

1. **A lying target re-planned with a garbage hand yaw:** `plan_grasp` derives yaw from the body's x and y axes; on a lying object one is
   vertical. Expected: grasp succeeds on lying milk, can, bottle (the probe's 24/24, 24/24, 21/24). Test in Task 3 (`test_lying_regrasp`).
2. **A disturbance that never fires** (the hand never comes within `t`, or the target never rises `h`): expected a rejection `not_fired`, never
   an admitted "recovery" episode without a recovery. Test in Task 4 (`test_not_fired_rejected`).
3. **Replay of an episode with a teleport and a forced-open window:** the signals replay must re-apply both at the recorded ticks, or every
   `move` and `drop` episode fails the exactness gate (or worse, passes with wrong signals). Test in Task 4 (`test_replay_with_events`).
4. **Variable episode length in the training starts:** G1's contract assumes 452 frames; a recovery episode of 640 frames must contribute 611
   starts and none crossing into the next episode. Test in Task 7 (`test_starts_variable_length`).
5. **A masked label leaking into the loss through the default path:** LeRobot's X-VLA returns a scalar; if the masked path is skipped for a
   batch with masked frames the mask is silently ignored. Test in Task 7 (`test_mask_reaches_loss` on the real runner function).

---

### Task 1: collection plan (CPU, admission image)

**Files:** create `experiments/gen_g2_data/{__init__.py,plan.py,contract.py,README.md}`, `tests/{test_plan.py,test_contract.py,test_fork_hygiene.py}`.

**Interfaces — produces:** `plan.build() -> dict` (the plan JSON); `plan.PLAN_SHA256`; constants `NAMESPACE = "gen:g2"`, `MASTER = 20261207`,
`KINDS = ("drop", "move", "noise")`, `PER_KIND = {"drop": 480, "move": 480, "noise": 240}`, `TRAIN_PER_KIND = {"drop": 432, "move": 432, "noise": 216}`,
`GATE = {"drop": 96, "move": 96, "noise": 48}`, `MAX_TICKS = 1200`, `MAX_RECOVERIES = 2`; `plan.recovery_params(kind, rng) -> dict`;
`contract.provenance()`, `contract.check_plan(plan)`.

- [x] Tests first (`test_plan.py`): 1,200 slots, kinds 480/480/240, train/validation 1,080/120 within each kind in G1's 90/10; G1's cells
  (`milk→blue`, `bread→orange` never present), distractor-count, height-quintile and region decks exact per kind; every `Condition` has
  `pool == "train"`; identities disjoint from G1's plan, G0's plan and every gate namespace (`gen:g2:gate`); and the parameter draws:
  `drop` h in [0.03, 0.12] with none in [0.045, 0.055], d in {5..15} minus {10}; `move` t in [0.03, 0.10] minus [0.055, 0.065], D in
  [0.04, 0.12] minus [0.075, 0.085], direction uniform; `noise` σ in [0.01, 0.03], burst length 5-15, gap 30-60. A `U1_FALLBACK = (0.03, 0.15)`
  constant exists and is unused unless `HEIGHTS = "fallback"`. Plan digest pinned. Test pools never read (fails if `pools.test_*` is touched).
- [x] Implement `plan.py` by forking G1's sampler (scene draws reused through its functions, imported read-only where they are pure);
  `contract.py` as G1's with `PACKAGES = ("experiments/gen_g2_data", "experiments/gen_g1_data", "experiments/props_p2_data", "experiments/gen_scene")`,
  `OUTPUT = "outputs/gen_g2_data"`, `MIN_FREE_BYTES = 60 GiB`.
- [x] Run the package's tests in the admission image; commit `G2: collection plan`.

### Task 2: disturbance and noise drivers (CPU; pure, no simulator)

**Files:** create `experiments/gen_g2_data/disturb.py`, `tests/test_disturb.py`.

**Interfaces — produces:** `class Drop(params)`, `class Move(params)`, `class Noise(params, rng)`, each with
`step(tick, phase, grasp_xy, target_xyz, start_z, closed_seen) -> Event | None` and `summary() -> dict`; `Event(kind, tick, data)` where
`kind ∈ {"force_open", "teleport", "burst"}`; `Drop.forced_open(tick) -> bool`; `Noise.offset(tick) -> np.ndarray (7,) | None`;
`move_target(start_xy, distance, angle, scene_xy) -> tuple | None` (G0's rules `spaced → free → physical` with the distance as a parameter).

- [x] Tests first: `Drop` fires once, in `lift` only, at the first tick the target is ≥ h above start, and forces open exactly d ticks;
  `Move` fires once, before any close command, at the first tick `|grasp − target|_xy ≤ t`; `Noise` produces bursts of the drawn lengths and
  gaps only in `approach`, `descend`, `lift`, `move`, offsets constant within a burst, zero on the gripper; `move_target` reproduces
  `gen_scene.levels`' placement exactly when distance = 0.08 (the frozen rule as oracle), and respects G0's move region.
- [x] Implement; commit `G2: disturbance drivers`.

### Task 3: the recovering expert (robosuite image)

**Files:** create `experiments/gen_g2_data/expert.py`, `tests/test_expert.py`.

**Interfaces — consumes:** Task 2's drivers. **Produces:** `class RecoveringExpert(GenExpert)` with
`run(initial_state, episode, sink, render=True, driver=None) -> dict` (G1's result dict plus `recoveries`, `events`, `toppled`,
`infeasible`, `labels`, `applied`, `forced_open`, `noise_burst`, `recovery_index`); `MAX_GRASP_WIDTH_M` measured from the model and pinned;
`infeasible_pose(model, data, name) -> bool`.

- [x] Tests first: **equality** — with `driver=None` the actions, qpos, object poses and result equal `GenExpert.run` byte for byte on 12 G1 plan
  episodes the frozen expert succeeds on; **lost grasp** — after a `Drop` the expert returns to `approach` with a fresh plan once the target is
  at rest (≤ 30 ticks) and succeeds on upright and lying milk; **`test_lying_regrasp`** — milk, can and bottle laid on their side succeed (the
  probe's poses); **infeasible** — cereal lying flat returns `infeasible=True` at the re-plan and stops; **teleport** — after a `Move` the
  plan is re-made from the new pose (and never without a teleport, so a rolling lemon does not trigger it); **bursts** — label ≠ applied only on
  burst frames; after a burst the integrated target equals the measured joints; **at most 2 recoveries**; `MAX_TICKS = 1200`.
- [x] Implement by forking `GenExpert.run`'s loop into the subclass (inherit `plan_grasp`, `_target`, `_measure`, `_lifted`); commit `G2: recovering expert`.

### Task 4: episode, record, admission, signals (robosuite image)

**Files:** create `experiments/gen_g2_data/{episode.py,record.py,validate.py}` (forks), tests `test_episode.py`, `test_record.py`, `test_validate.py`.

**Interfaces — produces:** `episode.run_attempt(episode, draw, sink, render=True) -> dict`; `episode.replay_signals(result) -> dict` (re-applies
`applied` actions, the teleport and the forced-open window at their recorded ticks; byte-equal to the trace or raises); per-frame dataset
columns `action` (the label), `observation.state`, both images, plus `forced_open: bool`, `noise_burst: bool`, `recovery_index: int`, and a
per-episode sidecar `episodes/<name>.npz` with `applied_action`, events and parameters; `validate.GATES = G1's + ("fired", "recovered", "feasible")`;
rejection reasons `not_fired`, `no_loss`, `infeasible_pose`, `expert`, plus G1's.

- [x] Tests first: `test_replay_with_events` (a `drop` and a `move` episode replay byte-equal with the events, and fail when an event tick is
  shifted by one); `test_not_fired_rejected`; `test_signals_match_s0` (signals equal S0's computation on the replayed state); a dataset schema
  test that the new columns exist with the right dtypes; the rejection budget counts per kind, per object and per reason.
- [x] Implement; commit `G2: recorder and admission`.

### Task 5: pilot gate, topple check, determinism, contact sheet (robosuite image) — **STOP for the user**

**Files:** create `experiments/gen_g2_data/{gate.py,sheet.py}`, tests.

**Interfaces — produces:** `gate.verdict(rows) -> dict` with bars `per_kind ≥ 0.95` (feasible attempts), `per_object ≥ 0.90` (pooled),
`per_quintile ≥ 0.90`, `noise_success ≥ 0.95`, `noise_median_max_dev_m ≥ 0.01`, plus counts `infeasible`, `not_fired`, `topple_share`.

- [x] Tests first: `verdict` on synthetic rows at and just below each bar (e.g. 91/96 fails per kind, 92/96 passes; infeasible rows leave the
  denominator); topple share computed from `toppled`.
- [x] Run the pilot (96/96/48 first attempts, unrendered, `gen:g2:gate`), determinism (8 attempts twice, byte-equal), and the noise deviation
  (each noise attempt also run with σ = 0, same draw). If `topple_share < 0.25`: set `HEIGHTS = "fallback"` (U1), re-pin the plan digest, re-run
  the `drop` pilot once. Render the 24-episode contact sheet (8 per kind, lying targets included).
- [x] Commit the gate record; report every bar with counts. **Stop: the user approves the contact sheet and the gate before collection.**
  *(Done 2026-12-11: the report [GEN_G2_GATE_20261211.md](../../GEN_G2_GATE_20261211.md) is committed; the gate record folders stay under the gitignored `outputs/gen_g2_data/` of `.worktrees/feat-g2` and are being deleted by the user after training, 2026-12-14. U1 fired once and the pilot was re-run at `487d657`.)*

### Task 6: collection, merge, seal (robosuite image, CPU) — **STOP before deleting shards**

- [x] `df -h /` (≥ 60 GiB free). 16 shard containers (3 cores each, `LP_NUM_THREADS=3`, `--ulimit nofile=65536:65536`, large `/tmp`), resume
  and rollback as G1; poll with `docker ps` and `status`.
- [x] Merge (`merge.py` forked; verify every episode and video against its shard), validate, seal. Report `docs/GEN_G2_COLLECTION_<date>.md`
  (rejections per kind/object/reason, topple share, infeasible rate, recovery counts, the seal). Docs pass. Commit.
- [x] **Stop: the user consents to deleting the shards folder** (the disk budget needs it before training).

### Task 7: training package (admission image)

**Files:** create `experiments/xvla_g2_recovery/{contract.py,runner.py,forces.py,masking.py,README.md}`, tests (forks of `xvla_g1_rand`'s plus
`test_masking.py`, `test_starts.py`, `test_g1_equality.py`).

**Interfaces — produces:** `contract.SEALS = (G1 record, G2 record)`; `contract.complete_starts() -> list[tuple[int, int]]` (union order: G1's
2,700 training episodes then G2's 1,080); `contract.TOTAL_UPDATES = ceil10(len(starts) / 9)`; `CHECKPOINT_UPDATES = (1, *[round(f*N) for f in
(0.4, 0.6, 0.7, 0.8, 0.9, 1.0)])`; `learning_rate(update)` with warmup `round(500*N/126900)`, cosine to 1e-5; `forces.CONSTANTS_SHA256`
(union's training rows, pinned before training); `masking.masked_loss(policy, batch, joint_mask, gripper_mask) -> Tensor`.

- [x] Tests first: **`test_starts_variable_length`** (an episode of L frames gives L − 29 starts, none crossing an episode; G1-only gives
  1,142,100); N, the grid and the warmup derived from the starts, never hard-coded (asserted against `checkpoint_updates(False)[-1]`);
  **`test_mask_reaches_loss`** on the runner's real update function: perturbing a gripper label at a `forced_open` frame, or a joint label at a
  `noise_burst` frame, leaves loss and gradients bit-equal; perturbing an unmasked one changes them; **fails on G1's runner**; with all masks
  true `masked_loss` equals `policy(batch)`'s loss (the runner uses `policy(batch)` unchanged for a batch without a masked target, so the G1
  equality gate is exact; the masked path is used only otherwise; my call, recorded in the README).
- [x] **Equality gate** (`--g1-equality`): pointed at G1's data alone, G1's constants and N = 126,900, the runner equals G1's runner byte for
  byte over 30 updates (metrics, weights, Adam moments).
- [x] Implement; fork hygiene; commit `G2: training package`.

### Task 8: training gates and launch (admission image, GPU) — **STOP before `--train`**

- [x] From a detached worktree `.worktrees/g2-run` at the gated commit: `--check` → `--preflight` → `--resume-proof` → `--equivalence` →
  `--g1-equality`; record each `result.json`. Disk guard 65 GiB. Supervisor from the `scripts/xvla_g1_night.sh` pattern.
- [x] **Stop: the user approves the launch** (about 42-45 h). Then `--train`; poll with `docker ps` and `result.json`, never `docker wait`;
  status entries in `BENCHMARK_STATUS.md` at start and end.

### Task 9: arm A4 (robosuite image)

**Files:** create `experiments/vla_inputs_arm_xvla_g2/{__init__.py,adapter.py,README.md}`, tests `test_closure.py`, `test_adapter.py`,
`test_parity.py`, `test_inference_boundary.py`.

- [x] Tests first: closure (G0's core hash equals A1's record; G1's force module never loaded; the arm's state builder uses G2's constants);
  **parity** on replayed G2 episodes — one `drop` (through the forced-open window), one `move` (through the teleport), one noise and one G1
  episode: the live 17-value state equals the training rows; inference boundary as A1's.
- [x] Write the README once, final (the arm manifest binds it). Commit `G2: arm A4`.

### Task 10: evaluation and report (robosuite image + GPU) — **STOP before the chain**

**Files:** create `scripts/gen_g2_eval.sh`, `scripts/gen_g2_chain.sh` (forks of G1's, arm A4 only), `experiments/gen_g2_compare/` (fork of
`gen_g1_compare`: A4 against A1 at 126,900; Holm over five; held; U2's flat-cereal annotation; the diagnosis classifier on A4's trials; the
G2-h trigger computed and printed).

- [x] Tests first, each mutation-checked (flip a sign, swap arms, drop a trial: the test must fail): the docker command's mounts (G0's campaign
  as `/g0`, never M0's; FAILURES #74); compare's numbers on a synthetic campaign; the G2-h trigger (beats A1 on disturbance by < 10 points,
  or a held flip by < 5 layouts) and, if triggered, U10's rule (beat each seed).
- [x] **Stop: the user approves the chain.** Prepare A4 (six grid checkpoints) → smoke → selection → select → benchmark at the winner and at N
  → compare against A1 126,900. Report `docs/GEN_G2_<date>.md` against the prediction; docs pass (README, RESULTS, BENCHMARK_STATUS, TODO,
  INDEX, CLAUDE.md, OPERATIONS, specs). If G2-h triggers: stop and plan the extra A1 seed with the user (E6).

### Task 11: interactive demo (last step; design with the user first) — **OPEN, not started (2026-12-14)**

- [ ] Settle with the user: display path (X11 window on the RTX desktop, or frames streamed to a browser over a forwarded port), the image (a
  demo-only image with GLFW if a window is used; never used for results), policy choice (A4 default; A1, A2), scene reset per instruction, key-triggered disturbances.
- [ ] Then a short design note and a small package `experiments/policy_demo/` (not bound by anything): load an arm adapter, build a G0 nominal or
  randomized scene with `gen_scene`, read instructions from the terminal, run closed-loop to success or 1,200 ticks, print the outcome; untrained
  instruction templates are flagged. A smoke test that one instruction runs headless. No number from it is reported as a result.

### In parallel: the extrapolation tier (A1 only) — **OPEN, not started (2026-12-14)**

A separate spec and plan (evaluation only, a new evaluator version, never an edit of `gen_eval`): levels beyond G1's ranges and combined
perturbations, A1 against its own nominal, prediction first, expert feasibility first. Not part of G2's claims; written when Tasks 1-6 leave CPU idle.
