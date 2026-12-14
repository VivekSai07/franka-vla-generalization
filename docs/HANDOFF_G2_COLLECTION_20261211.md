# Handoff: G2 before data collection — 2026-12-11

For the next agent session on `<repo>`. It supersedes the "where things stand" part of
[HANDOFF_G2_20261207.md](HANDOFF_G2_20261207.md); keep reading that file for the machine, rules and conventions (sections 1, 6, 7).

## Answer: collection cannot start yet

Two things must happen first, in this order:
1. **Task 4 (recorder and admission) needs review.** Its code is committed as `c36ac93`, marked unreviewed, and its tests pass. The implementer
   session was lost before it wrote a report or recorded RED evidence.
2. **Task 5 (pilot gate) has not run.** It covers the expert pilot, the topple check, determinism, the noise-deviation check and the
   24-episode contact sheet, and the user must approve the contact sheet. The plan and spec require this before any collection (C7;
   handoff section 6).

Everything else collection needs is built and reviewed (Tasks 1-3). Disk is fine: **149 GB free** (2026-12-11). The GPU is not needed
until training.

## Where everything is

- **Branch:** `feat/g2-recovery`, worktree `.worktrees/feat-g2` (not merged, not pushed). Work only there. `main` is at `10c04d1`.
- **Spec (approved by the user 2026-12-07):** [docs/superpowers/specs/2026-12-07-g2-recovery-data-design.md](superpowers/specs/2026-12-07-g2-recovery-data-design.md).
  It is the binding authority and holds decisions G2-a..i and U1-U10, plus the amendments listed below.
- **Plan (approved, run subagent-driven):** [docs/superpowers/plans/2026-12-07-g2-recovery-data.md](superpowers/plans/2026-12-07-g2-recovery-data.md).
  It has 11 tasks and names the user stops.
- **Diagnosis behind the spec:** [GEN_G2_DIAGNOSIS_20261207.md](GEN_G2_DIAGNOSIS_20261207.md). Scripts are in `experiments/gen_g2_diagnosis/`.
- **Execution ledger:** `.worktrees/feat-g2/.superpowers/sdd/2026-12-07-g2-recovery-data/`. It is gitignored and holds `progress.md` (every
  ruling), the task briefs and reports, the review diffs, `context.md` (rules and docker commands for implementers),
  `global-constraints.md` and `reviewer-rubric.md`. **Read `progress.md` first.**
  - The superpowers plugin's helper scripts have CRLF line endings. Run CR-stripped copies:
    `mkdir -p /tmp/sddscripts; for f in <skill>/scripts/*; do tr -d '\r' < $f > /tmp/sddscripts/$(basename $f); done`,
    then `bash /tmp/sddscripts/task-brief <plan> N` and `bash /tmp/sddscripts/review-package <plan> BASE HEAD`.

### Commits on the branch (oldest first)

| commit | what | review |
|---|---|---|
| `1c19420` | diagnosis of A1's failures | – |
| `d360d19` | spec and docs pass | user approved |
| `8402e53` | plan and G1 publication record | user approved |
| `ec9eed3` | Task 1: collection plan (`plan.py`, `contract.py`) | approved |
| `efb6b2e` | G1 published to Hugging Face (private) | – |
| `dd901c5`, `3450109` | Task 2: disturbance and noise drivers (`disturb.py`), test-pool guard | approved |
| `bb5714b`, `04b61ad`, `c06e1f9` | spec amendments (below) | controller rulings |
| `3108ef7`, `4f127b4`, `c58ba93` | Task 3: recovering expert (`expert.py`), move-angle redraw, 90-tick rest wait | approved |
| `c36ac93` | Task 4: `episode.py`, `record.py`, `validate.py`, tests, small expert and plan edits | **not reviewed** |

### Spec amendments, all made before any gate ran

Each replaces a value or wording that was the spec author's own call, not a user decision. Each is recorded in the spec and the ledger.
- **C4:** noise bursts are separated by gaps of 30-60 noise-phase ticks, counted from the end of the previous burst.
- **C2, lost grasp:** `is_grasped()` false for 5 ticks **and** the target more than 3 cm from its in-hand offset at the start of `lift`.
  - Why: on its own, `is_grasped` is false for 5-41 ticks in 32% of the frozen expert's successful lemon episodes.
  - Measured on all 3,000 G1 plan episodes: a held target never moved more than 2.0 cm.
- **C2, equality gate:** byte-equality with the frozen `GenExpert` is required only on frozen successes where the target never leaves the
  hand. This excludes 5 of 2,982 frozen successes, all lemons that fell 9-20 cm mid-carry and still landed in the bin.
- **C2, rest wait:** the wait for the target to come to rest before a re-plan is up to **90 ticks** (was 30).
  - Why: in a 48-slot `drop` preview, 3 of the 4 feasible failures were lemons still rolling when 30 ticks ran out.
  - The preview went from 39/43 to 41/43 feasible. **That preview must be disclosed in the collection report.** It is not the gate, and
    no gate bar was changed.

### Other rulings an implementer needs (details in `progress.md`)

- **Recovery parameters** are fixed per slot across attempts and redrawn only with a substituted scene.
- **Move direction:** when the destination is refused, the direction is redrawn from a per-slot stream (up to 64 tries; the distance D is
  kept). In the preview this cut refusals from 26 of 48 to 1.
- **Move start point:** the move is measured from the target's position at the fire tick, and the scene's real bin shift is passed to the
  placement rules.
- **Expert behaviour:**
  - A target that was never grasped is not retried.
  - The expert stays in `lift` while a lost target is still falling.
  - A teleport counts as a recovery (shared budget of 2).
  - A loss that ends resting in the commanded bin skips to `retract`.
- **Infeasible pose:** the narrowest horizontal hull width is greater than `MAX_GRASP_WIDTH_M = 0.079` (measured from the finger pads). In
  practice this is cereal lying flat.
- **Toppled:** excludes lemon, and the U1 topple share is computed over `drop` episodes.
- **Noise:** never starts a burst while the expert waits for rest.
- **Masking:** forced-open frames mask the gripper dimension; burst frames mask the 7 joint dimensions (U4, U9; done in Task 7).

## Tests (2026-12-11, at `c36ac93`)

- **Robosuite image:** `python -m unittest discover -s experiments/gen_g2_data/tests -t experiments/gen_g2_data/tests` runs **138 tests,
  all pass**, with these read-only mounts:
  - `outputs/gen_g1_data`
  - `outputs/props_p2_data`
  - `outputs/vla_inputs_signals` (needed by `test_episode.SignalsMatchS0Tests`; without it that test errors)
  - `.cache/gen_textures`

  Use the flags in `context.md`, plus `-e NUMBA_CACHE_DIR=/tmp/numba`. The run takes about 7 minutes.
- **Admission image:** the same command errors on `test_episode` and `test_expert`, which import robosuite. Either make those modules skip
  in the admission image, or document that they run only in the robosuite image. Fix this in Task 4's review.
- **Not yet done for Task 4:** RED evidence (each new test failing before its code), the report, and the README test mounts (add
  `outputs/vla_inputs_signals`).

## Next steps, in order

1. **Review Task 4** (subagent-driven, BASE `c58ba93`, HEAD `c36ac93`).
   - First write a short report into `task-4-report.md` from the code (CLI entry points of `record.py`: `--gate/--collect/...`, `--kind`,
     `--shard/--shards`, `--resume`).
   - Then dispatch the reviewer with `reviewer-rubric.md`. Named risks to check:
     - replay of teleports and forced-open windows is byte-exact;
     - `no_loss` and `not_fired` rejections are wired;
     - noise and move streams are seeded per slot identity;
     - the per-frame `forced_open`, `noise_burst` and `recovery_index` columns are present;
     - the rejection budget is counted per kind, per object and per reason;
     - the three small expert edits listed above are in.
   - Run the fix loop if the review asks for one.
2. **Task 5: pilot gate.**
   - Run 96 `drop`, 96 `move` and 48 noise first attempts, unrendered, namespace `gen:g2:gate`.
   - Bars, fixed before the run:
     - 95% recovery success per disturbance type, over feasible attempts;
     - 90% per object, pooled;
     - 90% per height quintile;
     - noise: success 95% or better, and the median over bursts of the maximum hand deviation at least 1 cm.
   - Run determinism twice: 8 attempts, byte-equal.
   - Topple share: if it is under 25% of `drop` episodes, switch `HEIGHTS = "fallback"` ([3, 15] cm), re-pin the plan digest and re-run the
     `drop` pilot once (U1).
   - Render a 24-episode contact sheet (8 per kind, lying targets included).
   - **STOP: the user approves the gate and the sheet.** A failed bar is a decision for the user. Never lower a bar or tune to pass.
3. **Task 6: collection.** Check `df -h /` first. Run 16 shards × 3 cores (`LP_NUM_THREADS=3`, `--ulimit nofile=65536:65536`, large
   `/tmp`), then merge, validate and seal. Write the report `docs/GEN_G2_COLLECTION_<date>.md`, including the preview disclosure.
   **STOP before deleting the shards** (the disk budget needs it, about 30 GB).
4. Tasks 7-10 as in the plan: training package and gates, the **STOP before `--train`** (about 42-45 h), arm A4, then the **STOP before the
   evaluation chain**.
5. **Task 11, the interactive demo:** a robosuite window with the scene and a trained policy, and instructions typed in the terminal. The
   user asked for this as the last step. Design it with the user first (display path, image, policy choice).
6. **In parallel:** the extrapolation-tier spec (A1 only, a new evaluator version), when the CPU is idle.

## Also done this session

- **G1 published to Hugging Face, private, hash-checked:**
  - [dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g1-randomized-3000), commit `96e89e19`, plus a `v3.0` branch;
  - [model](https://huggingface.co/VivekSai07/xvla-franka-gen-g1-126900), commit `d15376d5`.

  Record: [GEN_G1_PUBLICATION_20261207.md](GEN_G1_PUBLICATION_20261207.md). Making them public is a separate decision for the user. The
  staging folder is `outputs/downloads_20261207/gen_g1_hf/` (hardlinks, no disk cost).
- FAILURES #73 was updated and #77 added (a disk budget copied from a plan instead of measured). TODO, BENCHMARK_STATUS, RESULTS, INDEX,
  HUGGING_FACE_ARTIFACTS and the programme spec were updated, on the branch only.

## Shared machine (2026-12-11)

Other users' containers are running: robokit/cvat, and a `g1vla-sim` container of the user's `humanoidVLA-wbc` project. **Never touch**
`~/humanoidVLA*` or `~/dume-vlm-sim-poc`. The GPU was idle. Run `nvidia-smi` and `docker ps` before every step.
