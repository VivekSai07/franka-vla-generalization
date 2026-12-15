# Operations

How to actually run things **now**. The old `docker-compose` workflow is superseded — see
[archive](archive/docker-compose-pipeline.md).

Every experiment lives in `experiments/<name>/` as a self-contained package with a `contract.py`
(what is bound and verified) and a `runner.py` (what executes). Nothing runs outside a container.

---

## Download published artifacts

Use the [HF artifact index](HUGGING_FACE_ARTIFACTS.md) for exact dataset/model links,
checkpoint directories and commit-pinned downloads. P1 includes runtime/source and
bundle reconstruction helpers; B3 and earlier archives retain the documented gaps.
Fetching a snapshot does not create the original outputs/ directory layout or satisfy
a source/dataset binding by itself. Follow the linked model card and verify the bundle.

## Our Docker images on the GPU machine

The machine is shared; about thirty other images on it belong to other people and projects.
**Only these (two run images, two pi0.5 images; the check-only EGL image was removed 2026-10-31) are ours. Never remove, retag or prune anything else** (no `docker image prune`,
no `docker system prune`).

| local tag | image id | what it is | runs |
|---|---|---|---|
| `smolvla:rtc-offline` | `sha256:08de1e09…714abc` | the pinned (admission) image, MuJoCo 3.13.0 | everything sealed: collection, training, evaluation — including B3 **training** (`xvla_b3_robosuite`) and props P1 **training** (`xvla_props_p1`), which need no simulator |
| `vla-robosuite:1.5.2-mj3.4.0` | `sha256:54d861aa…ccf27e` | the image above + robosuite 1.5.2, MuJoCo 3.4.0 | everything that builds the robosuite scene: `robosuite_scene`, `robosuite_sim2sim`, `b3_robosuite_data` collection, `xvla_b3_robosuite_eval` rollouts, `props_scene` (props P0: scene, expert, gate), `props_p1_data` (props P1: sealed instruction-sorting collection), `xvla_props_p1_eval` (props P1 feasibility + rollouts) |
| `vla-robosuite:1.5.2-mj3.4.0-egl` | `sha256:fec83621…ade5` | **Removed from the GPU machine on 2026-10-31 at the user's instruction to reclaim disk (2 MB unique); rebuild from the Dockerfile on `feat/egl-rendering` if needed.** The robosuite image + `libegl1` (GPU rendering). **Check-only: not admitted for any dataset, training or evaluation run** (no phase has adopted EGL); see [EGL_RENDERING_CHECK_20261019.md](EGL_RENDERING_CHECK_20261019.md); built from `experiments/egl_rendering/Dockerfile` on branch `feat/egl-rendering` | the EGL side-by-side check only |
| `vla-pi05:admission` | `sha256:a229f2fb…290eae` | the admission image + transformers@`dcddb970` + tokenizers 0.21.4 (pi0.5 needs LeRobot's patched transformers; X-VLA is not run here); built from `docker/pi05/Dockerfile.admission-pi`, see `docker/pi05/README.md` | pi0.5 training and offline tests (`pi05_props_p2`), M1 |
| `vla-pi05:robosuite` | `sha256:2abb18a5…b21` | the robosuite image + the same two packages; `docker/pi05/Dockerfile.robosuite-pi` | pi0.5 rollouts (M1 Task 6). Determinism check: 12 of 12 trace digests equal the robosuite image's |

Tags are local handles only; commands and contracts use the full digest. Neither image is in a
registry, so losing one means rebuilding it (the second from
`experiments/robosuite_scene/Dockerfile`; the first cannot be rebuilt bit-identically).
`vla-robosuite:1.5.2` (`sha256:3ecd62c5…`, robosuite on MuJoCo 3.13.0, could not reset an
environment) was removed on 2026-10-02. Stopped containers named `xvla-*`, `smolvla-*`, `franka-*`,
`local-varied-*`, `sim2sim-*`, `b3-*` and `b3v2-*` are ours and hold run logs.

Two environment settings every long robosuite-path run here has needed: a large `/tmp` (16–32 GB;
the HuggingFace arrow cache lands there, FAILURES #41) and, for training on datasets with one video
file per episode, `--ulimit nofile=65536:65536` (FAILURES #42).

## The pinned image

```
sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc
```

Always referenced by digest, never by tag. Python 3.10, LeRobot 0.4.4, PyTorch 2.7.1+cu128,
MuJoCo 3.13.0.

## The second image (robosuite only)

```
sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e
```

Local tag `vla-robosuite:1.5.2-mj3.4.0`; the value of record is `IMAGE` in
`experiments/robosuite_scene/contract.py`. Admission image plus robosuite 1.5.2 and
**MuJoCo 3.4.0** (numpy stays 2.2.6). It runs everything that builds the robosuite scene:
`experiments/robosuite_scene/`, `experiments/robosuite_sim2sim/` (rollout stage), the simulating
parts of `experiments/b3_robosuite_data/` (hash-bound) and the rollouts, scene restore and
feasibility pass of `experiments/xvla_b3_robosuite_eval/`. Everything else — all sealed packages,
B3 training (`experiments/xvla_b3_robosuite/`), and every test that imports no simulator — runs in
the pinned image above on MuJoCo 3.13.0.

- Why a second MuJoCo: robosuite 1.5.2 imports on 3.13.0 but cannot reset an environment there
  ([FAILURES.md](FAILURES.md) #39). Results from the two images are not physics-comparable.
- Why `--no-deps`: robosuite depends on `mink`, which requires numpy<2. `pip check` in this image
  lists `mink`, `opencv-python`, `pytest` and `qpsolvers` as missing; that is intended.
- Build with the classic builder, `DOCKER_BUILDKIT=0 docker build -f experiments/robosuite_scene/Dockerfile ...`
  — BuildKit tries to pull the bare `sha256:` base reference from a registry. Never rebuild or
  retag the admission image.
- Scratch size: a collection that reopens a LeRobot dataset builds a Hugging Face arrow cache under
  `HF_HOME` each time (31 MB at 541 episodes). With `HF_HOME=/tmp/hf` on a tmpfs, give `/tmp` at
  least the sum over all reopens (the B3 run needed more than 8 GB; `--tmpfs /tmp:rw,size=24g`
  finished it). FAILURES #41.
- Open files: LeRobot's video decoder cache holds one descriptor per distinct video file for the
  life of the process, and a container's default `ulimit -n` is 1024. A dataset with one mp4 per
  episode per camera needs 2 x episodes descriptors for random sampling (B3: 1,120). Add
  `--ulimit nofile=65536:65536` to any training or random-access run on such a dataset. FAILURES #42.
- Run helper, test order and collector: `experiments/robosuite_scene/README.md`. Its tests are run
  by module name (`-m unittest experiments.robosuite_scene.tests.<module>`), three of them in the
  admission image.
- Props P0 (`experiments/props_scene/`, no contract, not hash-bound): same flags with `--tmpfs /tmp:rw,size=16g` and
  an output folder mounted at `/out` (`outputs/props_p0/`: `gate_20261005*/` per-attempt JSON lines, `probes/`,
  `contact_sheets/`, `osc_gate/`, `HANDOFF.md`). The gate is six detached containers
  (`python -m experiments.props_scene.benchmark --out /out/<dir> --shard K/6`), about 25 minutes, about 34 s an
  attempt with rendering; poll with `docker ps` and `wc -l`. Never run a parallel job over its models with more
  than about 30 workers: each worker is a few GB resident and 44 exhausted 125 GB (FAILURES #50). OSMesa rendering is
  multi-threaded, so a CPU-heavy probe slows a running gate. Its tests are run by module name and the printed test
  count must be read (`Ran 0 tests … OK` is possible).
- Props P1 (`experiments/props_p1_data/`, sealed 2026-10-07, hash-bound — fork, do not edit): same flags plus
  `--ulimit nofile=65536:65536`, output mounted at `/out` (`outputs/props_p1_data/`:
  `props_p1_<date>/` is the sealed collection — `dataset/`, `episodes/*.npz` per-episode traces,
  `journal.jsonl`, `plan.json`, `provenance.json`, `seal.json`, `validation.json`). Collection is one
  container (`python -m experiments.props_p1_data.record --collect --out /out/<dir>`), true wall-clock
  about 1.1 min/admitted episode (not the 40 s/attempt the gate alone takes — per-episode video encode
  and commit adds about 24 s and is not in the per-attempt timing). `--pilot --slots ... `, `--resume`
  and `--status` are the other modes; never reconstruct the LeRobot dataset object between episodes
  mid-run (FAILURES #41) — only `--resume` reopens it, once.
- Props P2 (`experiments/props_p2_data/`, sealed 2026-10-13, hash-bound — fork, do not edit): **12 parallel
  shard containers**, one per `--collect /out/<run>_shards --shard K` (K = 0..11, 45 contiguous slots each, own
  journal and dataset, resumable alone), `-e LP_NUM_THREADS=4` each (proven pixel-neutral), same flags as P1 and a
  16 GB `/tmp`. ~4 GB RAM per worker (scene models capped at 4). Then `--merge /out/<run>_shards --out /out/<run>`
  aggregates, verifies every episode against its shard, validates and seals (about 1 min). 540 episodes took
  54 min (10.8 h of serial work). `--status /out/<run>_shards` while it runs. Expert re-test: `--gate` per shard
  (unrendered), `--determinism --tag` twice, `--gate-summary`. Report:
  [PROPS_P2_COLLECTION_20261013.md](PROPS_P2_COLLECTION_20261013.md).
- Props P3 (closed 2026-10-27, artifacts deleted; the recipes below are historical) (`experiments/props_p3_data/`, sealed 2026-10-20, hash-bound — fork, do not edit): the P2 pattern with **16 shard
  containers** (`--collect /out/<run>_shards --shard K`, K = 0..15, 34 contiguous slots each), each pinned to 3 cores
  (`--cpuset-cpus 3K-3K+2`) with `-e LP_NUM_THREADS=3` (proven pixel-neutral against default threads), 16 GB `/tmp`, same flags.
  **Create `/out/<run>_shards` first** (`--collect` reads its free space before making it; FAILURES #59). ~4 GB per worker.
  544 episodes took 46 min 43 s (12.4 h of serial work: 54.8 s per attempt and 27.0 s per commit under load); merge 60 s.
  Expert re-test: `--gate` per shard, `--determinism --tag` twice (one with the thread cap, one without),
  `--gate-summary`. Report: [PROPS_P3_COLLECTION_20261020.md](PROPS_P3_COLLECTION_20261020.md).
- Props P3 training (`experiments/xvla_props_p3/`, admission image, no simulator; fork of `xvla_props_p2`): the same
  `--check`/`--preflight`/`--resume-proof`/`--equivalence`/`--train [--resume] [--stop-at T]` gates and mounts as P2, with the
  sealed parent `outputs/props_p3_data/props_p3_20261020` and outputs `outputs/train/xvla_props_p3_v1{,_admission,_preflight,
  _resumeproof,_equivalence}`; hash-bound by its own `SOURCE_FILES` from `--check`. Plan:
  [superpowers/plans/2026-10-21-props-p3-training-eval.md](superpowers/plans/2026-10-21-props-p3-training-eval.md).
- Props P3 evaluation (`experiments/xvla_props_p3_eval/`, robosuite image + GPU, not hash-bound): `scripts/xvla_props_p3_eval.sh
  feas|prepare|smoke|all`; run from a worktree it mounts the main checkout's `outputs` and `.cache` (`OUT_ROOT` overrides) and creates
  the (gitignored) bind-mount targets inside the read-only code mount first, or docker refuses to start. Workers
  pinned to 5 cores, peak GPU about 7.3 GiB after a checkpoint switch (as P2). OSMesa only.
- Props P2 evaluation (`experiments/xvla_props_p2_eval/`, robosuite image + GPU, not hash-bound): `evaluate.py prepare`
  once (admission image, mounts `outputs/train`, both parents, `.cache`), then `scripts/xvla_props_p2_eval.sh smoke|all N`
  runs N parallel workers, each pinned to 5 cores (`--cpuset-cpus`, `OMP_NUM_THREADS=5`), ~4 GB GPU at first load and
  ~7.3 GB after a checkpoint switch, so keep N at 8 or below on the 47 GB GPU. A stage is resumable; a dead worker
  leaves missing trial folders and the driver resumes once. 540 rollouts took about 3 h. Feasibility of 120 layouts,
  unrendered, takes under a minute in 12 shards. Report: [PROPS_P2_EVALUATION_20261016.md](PROPS_P2_EVALUATION_20261016.md).
  Archive bundle (hardlinks, 14 GB, re-evaluable and retrainable off the GPU host): `outputs/downloads_20261017/props_p2/`, README inside.
- M2 (VLA inputs, force in the state) archive bundle, staged 2026-11-03 (hardlinks, 23 GB without the `hf_upload/` view,
  re-evaluable and retrainable off the GPU host; **deleted 2026-11-18, see the reclaim note; the files it linked are still under `outputs/train` and `outputs/vla_inputs_*`**): `outputs/downloads_20261103/vla_inputs_m2/`, README inside; three checkpoints (88,830,
  101,520, 126,900), the S0 sidecar, the whole M0 campaign (A0 and A2) and the P2 data sections (identical to props_p2's, optional
  to transfer).
- Props P1 training (`experiments/xvla_props_p1/`, admission image, no simulator): forked from
  `xvla_b3_robosuite` — same `--check`/`--preflight`/`--resume-proof`/`--train [--resume]` gates, each
  output subdirectory (`_admission`, `_preflight`, `_resumeproof`, the main output) **must be its own
  separate bind mount**, not a subdirectory of one shared parent mount — `claim_resume()`'s
  `is_mountpoint()` check looks for the exact path in `/proc/self/mountinfo`, so a nested subdirectory
  of a single shared mount silently fails resume/`--resume-proof` with "Resume needs the original
  bind-mounted output". Disk guard 65 GiB for `--train` (29.7 GB of checkpoints plus a ~31.5 GB
  three-snapshot peak — a plan estimate of 55 GB missed the transient third snapshot). 126,900 updates
  at 0.848-0.87 s/update, about 30 h uncontended.
- Props P1 evaluation (`experiments/xvla_props_p1_eval/`, robosuite image): `feasibility.py` is CPU
  only (no GPU, ~0.6 s/layout, safe to run alongside anything, including a paused training run) and
  must be run once before any `evaluate.py` rollout. `evaluate.py --mode smoke/screen/report/confirm
  --checkpoint N` additionally needs `.cache/xvla_trial` mounted read-only — the saved checkpoint's
  `policy_preprocessor.json` bakes in an absolute tokenizer path from training time
  (`/vla/.cache/xvla_trial/bundle/tokenizer`), and without that mount `make_pre_post_processors`
  fails with an HF repo-id parse error. **Each rollout process is cheap**: ~4.1-4.3 GB GPU memory and
  ~4.8 CPU cores (inference only, no optimizer/gradients) versus training's ~21 GB — screening or
  reporting all 6 checkpoints in parallel (one container per checkpoint, each writing its own
  `<mode>_step_<N>/` output directory, no file collisions) cut screen from an estimated ~3 h
  sequential to under an hour, confirmed by measurement, not assumed.
- **VLA inputs programme** (P2's data fixed; specs in `superpowers/specs/2026-10-30-vla-inputs-*`). S0 sidecar build
  (`experiments/vla_inputs_signals/`, robosuite image, sealed; never rebuild). **Training arms** (`xvla_p2_force`, M3's
  `xvla_p2_force_box`; admission image) use P2's gates plus `--zero-equivalence` against their parent's runner, mount
  `outputs/props_p2_data` and `outputs/vla_inputs_signals` read-only, and run from a **detached worktree** at the gated commit
  (`.worktrees/m2-run` for M2), never from the main checkout. M2 ran without a deadline under a detached supervisor
  (`outputs/train/xvla_p2_force_supervisor.sh`: resumes from the newest verified snapshot, at most 5 times): 28.6 h, disk peak
  about 61 GB, 65 GiB guard. **Evaluation** is M0's frozen evaluator (`experiments/vla_inputs_eval/`, robosuite image + GPU):
  `scripts/vla_inputs_eval.sh` (`CKPTS` = checkpoint directory, `PHASE` = matched-phase checkpoint) driven per arm by
  `scripts/vla_inputs_m2_eval.sh prepare|selection|select|comparison|compare` (M3: `scripts/vla_inputs_m3_eval.sh`), from a
  dedicated detached worktree, `OUT=outputs/vla_inputs_eval/m0_20261030`. Selection tier estimated about 1.5 h (six candidates at once);
  comparison tier **6 workers × 7 cores** (8 triggered thermal pauses, FAILURES #66), about 2.7 h per checkpoint. Arms load only
  from `experiments.vla_inputs_arm_*` modules (FAILURES #67). **Pilots:** `scripts/vla_inputs_pilot_night.sh <night_root>
  <variants>` from a dedicated worktree; refuses a busy GPU; dry night first (`PILOT_SMOKE=1`). Report:
  [VLA_INPUTS_PILOTS_20261102.md](VLA_INPUTS_PILOTS_20261102.md).
- **Generalization programme (G0 benchmark, G1 randomized data; specs in `superpowers/specs/2026-11-06-*`).**
  *G0* (`experiments/gen_scene/` randomization engine, `experiments/gen_eval/` evaluator; robosuite image + GPU; core `512806282b1f…` is frozen once an arm is
  prepared): `scripts/gen_eval.sh plan|feasibility <shards> <cores>|prepare <arm>|smoke|selection|select|benchmark|compare|final|identity_gate` from a dedicated detached
  worktree (`.worktrees/g0-eval`), `WT=<worktree> OUT=outputs/gen_g0/g0_20261109`; 6 workers x 7 cores per checkpoint pool; needs `.cache/gen_textures` (120 CC0 textures,
  `scripts/gen_fetch_textures.sh`), the P2 bundle, `outputs/props_p2_data`, `outputs/vla_inputs_signals` and `outputs/vla_inputs_eval` read-only. Arms A0, A2, A3 only. Report:
  [GEN_G0_20261110.md](GEN_G0_20261110.md). *G1 collection* (`experiments/gen_g1_data/`, sealed, fork do not edit): 16 shard containers pinned to 3 cores each
  (`LP_NUM_THREADS=3`), the P2 pattern; 96-attempt expert gate, then a pre-registered lemon-only gate; 3,000 episodes, 33 GB at `outputs/gen_g1_data/g1_20261110`. Report:
  [GEN_G1_COLLECTION_20261111.md](GEN_G1_COLLECTION_20261111.md). *G1 training* (`experiments/xvla_g1_rand/`, admission image, no simulator): P2's gates, run from the detached worktree
  `.worktrees/g1-run` through `scripts/xvla_g1_night.sh fresh|resume|check|status "<deadline>"`; 126,900 updates took 30.7 h with one resume; `resume/` was deleted 2026-11-19 (no continuation from snapshots); the axis is archived on Windows (the staged bundle `outputs/downloads_20261119/gen_g1/` was deleted 2026-12-03 after the Windows copy was hash-verified there). *G1 evaluation* (arm A1, `experiments/vla_inputs_arm_xvla_g1/`): `scripts/gen_g1_eval.sh` is a fork of `gen_eval.sh` (the original's frozen tests
  refuse any arm but A0/A2/A3), `scripts/gen_g1_chain.sh` runs prepare, smoke, selection (six candidates at once, one 8-core worker each), select, benchmark at the winner and at
  101,520, `experiments/gen_g1_compare`, then M0's comparison tier, detached (`setsid nohup`, a COPY of the script), resumable, polled with `docker ps`; stops when free disk is
  under 40 GB or the GPU is held by another job. **Every container of this arm mounts `outputs/gen_g1_data` read-only** (the arm binds G1's signals). Measured: selection 251 min,
  benchmark 157 and 155 min per checkpoint, M0 comparison 100 min, whole chain 11 h 10 min. Docker `--tmpfs /tmp` is `noexec`: tests that run scripts from a temp directory skip in a
  container and run on the host. Report: [GEN_G1_20261115.md](GEN_G1_20261115.md).
- **pi0.5 (M1, deferred to the end):** images `vla-pi05:*` above; restarting needs `pi05_base` re-downloaded at the pinned
  revision and every gate re-run (see `TODO.md`).

## Standard container flags

CPU work (tests, admission, collection):

```
--runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g
-e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache
-e HF_HUB_OFFLINE=1 -e HF_DATASETS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e OMP_NUM_THREADS=1
-e NVIDIA_VISIBLE_DEVICES=void
```

GPU work (preflight, training, evaluation) — same, but:

```
--runtime nvidia --gpus all -e CUBLAS_WORKSPACE_CONFIG=:4096:8
```
and drop `NVIDIA_VISIBLE_DEVICES=void`.

Omitting `HF_HOME`/`XDG_CACHE_HOME` under `--read-only` causes
`OSError: Read-only file system: '/.cache'`. The `--tmpfs` must be at `/tmp`, not a subpath.

## Required mounts

The repo mounts read-only at `/vla`. These directories are gitignored, so they are absent from a
fresh `git worktree` and must be mounted explicitly when used:

| path | why |
|---|---|
| `outputs` | datasets, training runs, evaluations |
| `datasets` | pilot source episode + manifest |
| `.cache` | X-VLA / SmolVLA base model bundles |

Only the run's own output root is mounted `:rw`. Everything else is `:ro`.

---

## Running tests

Test directories have no `__init__.py` and import siblings directly, so the tests directory must
be the top-level dir with the repo on `PYTHONPATH`:

```
-e PYTHONPATH=/vla ... -m unittest discover \
  -s experiments/<pkg>/tests -t experiments/<pkg>/tests
```

Using `-t .` fails with `Start directory is not importable`.

**Three `outputs/implementation/` directories must be mounted `:rw`** or several packages report
false failures with `OSError: Read-only file system`:

```
-v "$PWD/outputs/implementation/broad_workspace_data_20260920:/vla/outputs/implementation/broad_workspace_data_20260920:rw"
-v "$PWD/outputs/implementation/local_position_probe_20260919:/vla/outputs/implementation/local_position_probe_20260919:rw"
-v "$PWD/outputs/implementation/local_varied_data_20260919:/vla/outputs/implementation/local_varied_data_20260919:rw"
-v "$PWD/outputs/implementation/b1_language_data_20260925:/vla/outputs/implementation/b1_language_data_20260925:rw"
```

Without them, `broad_workspace_data`, `local_varied_data`, `local_position_probe` and `b1_language_data`
each report errors that are pure harness artefacts. Verified: all four go green once mounted.

### Known pre-existing failures (not merge blockers)

Five packages fail on `main` as well as on every feature branch, all downstream of the deleted
pilot manifest ([FAILURES.md](FAILURES.md) #2) and the later removal of preflight outputs:

| package | typical errors | cause |
|---|---|---|
| `fixed_layout` | 13 | `datasets/franka_pilot_20260915/meta/info.json` missing |
| `single_task` | 5 | same |
| `xvla_single_task` | 4 | same, plus deleted `*_preflight/` checkpoints |
| `smolvla_fixed_layout` | 1 | `Fixed provenance/semantic proof changed` |
| `smolvla_local_varied` | 1 | same provenance family |

Before treating any of these as a regression, run the same package in a worktree at `main` and
compare counts — a branch that *reduces* them has not broken anything.

---

## The three training gates

Always in order. Each writes an exclusively-claimed output root; none can overwrite or resume.

| gate | what it proves | cost |
|---|---|---|
| `--check` | full semantic audit of the dataset, fresh train-only statistics, CPU processor checks | ~1h CPU |
| `--preflight` | 2 GPU updates, exact FP32 weight and Adam round-trip | ~5 min GPU |
| `--train` | the real run from the fresh base | hours |

```bash
mkdir -p ${OUT}_admission ${OUT}_preflight ${OUT}
# --check   → mount ${OUT}_admission :rw
# --preflight → mount ${OUT}_preflight :rw
# --train   → mount ${OUT} :rw
```

**Editing any `SOURCE_FILES` member after `--check` invalidates it** and forces a full re-run.
Finish code changes before starting the sequence.

There is no resume for the older packages: `--train` starts from the base bundle and a failed run
restarts from zero. `xvla_b3_robosuite` (v2) is the exception: it snapshots model, Adam and RNG every
2,600 updates and has `--resume-proof` and `--train --resume`. Procedure after a failure:

1. Read `failure.json` (written on any Python exception) and `docker logs <container>`. A hard kill
   (OOM, host reboot) leaves neither; `docker inspect` shows `OOMKilled`, and `result.json` shows
   where it stopped. Keep the dead container; do not `--rm`.
2. Fix the *environment* (flags, memory, disk). Changing a `SOURCE_FILES` member makes it a different
   run and `--resume` will refuse.
3. Relaunch the same `--train` command with `--resume` added, same mounts, same output directory
   (the claim token `run_claim.json` is how it recognises its own). Check at 5 and 15 minutes: the
   log prints `SNAPSHOT` every 2,600 updates and `result.json['resumes']` lists each resume.
4. Everything past the snapshot lands in `quarantine/resume_NN/`; it is evidence, not clutter.

---

## Evaluation

```bash
-m experiments.<pkg>_eval.evaluate --mode=both        # or broad_holdout / fixed_parity
-m experiments.<pkg>_eval.evaluate --checkpoint=3000  # earlier checkpoints, for curves
```

The final checkpoint writes to `evaluation/`; earlier ones to `evaluation_step_NNNNNN/`, so
curve points never collide with a sealed result.

Cost: a 92-trial evaluation is ~150 MB and 1–3h. Timeouts are slower than successes, because a
failure burns the full 1200-tick cap while a success exits early on the stability streak — a slow
evaluation is itself a signal that the policy is failing.

---

## Monitoring

`docker wait` has silently failed to notify in this environment. Poll:

```bash
docker ps -a --filter name=<container> --format '{{.Status}}'
docker logs <container> 2>&1 | grep -E '^TRAIN|^EVAL_|^CHECKPOINT' | tail -2
```

Do not treat "launched" as "will report". A run has failed silently for 47 minutes this way.

---

## Live GUI

A browser viewer for the G2 policy (A4, X-VLA checkpoint 189,290) in the props scene; not an evaluation, nothing it shows is a
result. Package and details: [experiments/live_gui/README.md](../experiments/live_gui/README.md).

```bash
WT=$PWD scripts/live_gui.sh start|status|stop     # from the worktree holding experiments/live_gui
WT=$PWD scripts/live_gui.sh parity 1,20,6         # the GPU parity gate against A4's recorded G0 episodes
```

- `start` runs container `live-gui`, the robosuite image (`sha256:54d861aa…ccf27e`) with the GPU, published on `127.0.0.1:8765` only
  (`PORT` overrides the host port). From Windows: VS Code **Ports** tab → forward 8765 → http://localhost:8765. `parity` publishes
  no port.
- `start` and `parity` refuse (exit 2) while `nvidia-smi` lists any GPU compute process, so the GUI never shares the GPU with a
  training or evaluation run. `LIVE_GUI_FORCE=1` overrides that; use it only when you know what holds the GPU.
- **Stop it after a demo** (`scripts/live_gui.sh stop`): it holds the GPU while it runs.
- Episodes go to `outputs/live_gui/<session>/`.

---

## Storage

| item | cost |
|---|---|
| training run | 27–37 GB (checkpoints ~3.3 GB; final ~9.9 GB with optimizer state); B3 v2 adds up to ~32 GB of resume snapshots (three of ~10.5 GB while one is being written) |
| full evaluation | ~150 MB |
| sealed 200-episode dataset | ~18 GB |

Checkpoints cannot be trimmed after the fact: `verify_checkpoints` requires every checkpoint
listed in a report to exist. Control cost via the checkpoint *schedule* before launching.

`outputs/downloads_*` are hardlinks to files under `outputs/train/` — deleting them frees nothing.

**Reclaimed 2026-10-17 (user-approved, ~158 GB):** props P2 `resume/` snapshots and the heavy parts of `_preflight/` and
`_resumeproof/` (`checkpoints/`, `resume/`; every `result.json` kept; 70.4 GB); six unused VS Code server versions (~3.7 GB);
and, because the user had copied and verified them on Windows, the bundles `downloads_20260920/` (SmolVLA local-varied),
`downloads_20260926/{b1_language,broadworkspace,smolvla_local_varied}` and `downloads_20261001/b2_distractor`, together with
the checkpoints of `xvla_..._b1_language_v1`, `xvla_..._broadworkspace_long_v1`, `smolvla_..._localvaried_v1` and
`xvla_..._b2_distractors_v1` (83.8 GB; B2's `step_050000/training_state.pt` was kept). Those runs now exist only on Windows and
the Hub, so their repo evaluators' `verify_checkpoints` cannot pass here. Sealed datasets, `datasets/` and the preflight
results were not touched. After the user hash-verified the P2 bundle's two weights on Windows (both matched `model_sha256`), the P1 and P2 intermediate
checkpoints and `training_state.pt` were removed too: each of those runs now keeps only its two bundled checkpoints (P1 88,830 and
126,900; P2 101,520 and 126,900), so `verify_checkpoints` and `evaluate.py prepare` cannot pass in the repo for P1 or P2; re-evaluate
from the bundle with `reevaluate/bundle_evaluate.py`. The removed weights existed in no bundle and no other copy. The same day, on the
user's go-ahead, the rest went too: B3's four unbundled intermediate checkpoints (steps 1, 31,200, 62,400, 93,600; 62,400 and
93,600 had been evaluated in the B3 report, so those weights now exist nowhere), the `training_state.pt` of B2 and B3, and the whole
checkpoints directory of the superseded `xvla_..._localvaried_v1` run (21 GB plus 7 GB). B3 keeps steps 124,800 and 156,000 (bundled);
B2 keeps no checkpoint on the GPU host. `outputs/` went from 292 GB to 53 GB over the day.

**Reclaimed 2026-10-21 (user-approved, 13 GB; free 50 to 63 GiB):** the four kept weight files of B3 (steps 124,800 and
156,000) and P1 (88,830 and 126,900), all three hardlinks of each (`outputs/train/...`, `downloads_20261005/b3_robosuite/`,
`downloads_20261009/props_p1/` incl. `hf_upload/`). Both are on the Hub and were verified on Windows; re-evaluate from the
Hub download. Run records, results and the bundles' runtime/evidence files stay. The `xvla_base_bundle` is not touched.
The user's HF cache `~/.cache/huggingface` (68 GB) is Qwen models of another project; the UnifoLM entries in it are empty stubs.

**Reclaimed 2026-10-22 (user-approved, ~87 GB; free 31 to 117 GiB):** the Qwen models in the user's HF cache (68 GB, another project, re-downloadable;
the UnifoLM entries were empty stubs); `outputs/egl_rendering_check`; the pre-P2 dataset roots `b1_language_data`, `b2_distractor_data`,
`b3_robosuite_data`, `broad_workspace_data`, `local_varied_data`, `fixed_layout`, `paired_demonstrations`, `pilot_overnight_20260915`; the bundles
`downloads_20260920` and `downloads_20261005`; `publication/`; and the P3 shard audit copy (the sealed P3 root was not touched). Run records,
`datasets/` and the P1/P2 data were kept. Those sealed datasets now exist only on Windows and the Hub, so their packages' verify steps cannot
pass here. Cause of the shortage: `/var/log/syslog` at 134 GB (33 GB/day), root-owned; the user is not in sudoers.
(The syslog was later truncated by someone else. On 2026-10-30 `/var/log/syslog` does not exist; only `syslog.1`, 32 MB, dated
2026-10-25; 123 GB free. Re-measure before every long run rather than assuming either state.)

**Reclaimed 2026-10-27 (user instruction, ~101 GB; free 84 to 184 GiB):** everything on disk for props P3: `outputs/props_p3_data` (the sealed dataset),
`outputs/train/xvla_props_p3_v1` and its `_admission`, `_preflight`, `_resumeproof`, `_equivalence` directories, `outputs/xvla_props_p3_eval`, the detached run worktree
`.worktrees/p3-train` and the stopped P3 containers. None of it was on Windows or the Hub. Code and docs stay on branch `feat/props-p3`.

**Reclaimed 2026-11-04 (user instruction, ~46 GB; free 165 to 211 GiB):** `~/.cache/uv` (8.7 GB listed, about 1 GB freed: uv hardlinks into environments), M2's scratch gate runs
`outputs/train/xvla_p2_force_v1_preflight` and `outputs/train/xvla_p2_force_v1_resumeproof` (23 GB each; their `result.json` copies stayed in the bundle `outputs/downloads_20261103/vla_inputs_m2/training/gates/` (bundle deleted 2026-11-18),
sha256 `17e9affe…` and `cd4213ae…`, the hashes M2's `result.json` pins; M2's scratch run can no longer be re-verified or resumed), and the SmolVLA-only outputs:
`outputs/train/smolvla_franka_stacking_localvaried_v1_20260919` (with `_admission` and `_logs`), `smolvla_fixed_layout_20260918_admission`,
`smolvla_franka_stacking_broadworkspace_v1_20260921_admission`, `outputs/evaluation/smolvla_pilot_tuning_20260916`, and `outputs/implementation/smolvla_fixed_layout_20260918`,
`smolvla_local_varied_20260919`, `smolvla_local_varied_20260920`, `smolvla_local_varied_eval_20260920`. The step-5,000 SmolVLA models and the fixed-layout and local-varied datasets stay on the Hub.
`outputs/implementation/local_position_probe_20260919` was kept (its SmolVLA control jobs are 7 MB of a probe shared with X-VLA).

**Reclaimed 2026-11-09 (user instruction, ~79 GB; free 178 to 257 GiB, after the user cleared a runaway `/var/log/syslog`, ~100 GB, 11-08):** M3's scratch gate runs
`outputs/train/xvla_p2_force_box_v1_preflight` and `_resumeproof` (23 GB each; their `result.json` copies stayed in `outputs/downloads_20261105/vla_inputs_m3/training/gates/` (bundle deleted 2026-11-18),
sha256 `15690c71…` and `f512d59d…`, the latter pinned by M3's `result.json` as `resume_proof_sha256`; checked identical before deleting) and `~/.cache/huggingface/hub` (33 GB, another project's Qwen models, re-downloadable).

**Reclaimed 2026-11-18 (user instruction, per path; free 112 to 129 GiB, 17 GB):** the pilot campaigns `outputs/vla_inputs_eval/m0_pilot_night1_20261102` (7.2 GB),
`m0_pilot_dry2_20261102` (6.6 GB) and `m0_pilot_dry_20261101` (3.3 GB), and the two bundles `outputs/downloads_20261105/vla_inputs_m3` and `outputs/downloads_20261103/vla_inputs_m2`.
**The bundles freed about nothing** (they are hardlinks, see above: 34 + 10 GB listed by `du`, the free-space gain equals the pilots' 17 GB); what was lost is their own files only: READMEs,
the gate `result.json` copies and the upload staging. No copy of either bundle was found on `/media/data1`; the user confirmed on 2026-11-21 that both the M2 and M3 bundles are on Windows. The checkpoints, P2 data and S0 sidecar they
linked are intact under `outputs/train`, `outputs/props_p2_data` and `outputs/vla_inputs_signals`. The pilot decisions are in the dated docs. Worktrees removed the same day (all clean, all
merged, branches kept): `feat-g1`, `feat-g1-eval`, `feat-generalization`, `feat-vla-inputs`, `feat-vla-inputs-m3`, `m2-eval`, `m2-run`, `m3-eval`, `m3-run`, `pilot-run`; kept: `g0-eval`, `g1-eval`,
`g1-run`, `m1-run`, and the two worktrees of the unmerged branches `feat/vla-inputs-m1` and `feat/vla-inputs-pilots`.

**Reclaimed 2026-12-03 (user instruction, per path; free 71 to 163 GiB, 97.5 GB counted):** G1's scratch gates, the heavy folders `checkpoints/` and `resume/` of `outputs/train/xvla_g1_rand_v1_preflight`
and `_resumeproof` (49 GB; their `result.json` and claim files stay, and are copied into the G1 bundle), `outputs/train/xvla_g1_rand_v1/checkpoints/step_126900/training_state.pt` (7 GB); A3's checkpoints
50,760, 76,140, 88,830, 114,210 and 126,900 (`xvla_p2_force_box_v1` keeps `step_101520`, M3b's policy; all six are in the M3 bundle on Windows); A2's checkpoints 50,760, 76,140, 101,520, 114,210 and 126,900
(`xvla_p2_force_v1` keeps `step_088830`, the control of G0 and G1; the M2 bundle on Windows holds 88,830, 101,520 and 126,900, so **A2's 50,760, 76,140 and 114,210 now exist nowhere**); (the surviving 88,830 and 101,520 were pushed to the Hub and deleted locally on 2026-12-12, below); and the non-generalization
outputs `props_p1_data` (sealed P1 dataset, 3.2 GB, on the Hub and Windows), `xvla_props_p1_eval_browse`, `xvla_props_p2_retest`, `implementation` and `diagnostics` (3 GB). Every target was checked for hardlinks
(none) and the kept weights were re-hashed against their markers first. Consequences: A2's and A3's `verify_checkpoints` and M0's `compare` for A2 and A3 cannot pass on the GPU host any more (their results and
the G0 and G1 comparisons are unaffected: `gen_g1_compare` reads stored stage results and verifies the arm closures, not the weights); P1 training, evaluation and tests cannot run here. Not deleted although offered: the 2.5 GB of
old pre-props run records `outputs/train/xvla_franka_stacking_*` and `xvla_props_p1_v1` (metrics and result files only, the only record of those runs). Not touched: `~/humanoidVLA` (106 GB), `~/dume-vlm-sim-poc` (61 GB) and
`~/.cache/huggingface` (17 GB), the user's other projects.

**Reclaimed 2026-12-03, second step (G1 bundle verified on Windows; free 163 to 227 GiB):** G1's intermediate checkpoints 1, 50,760, 76,140, 88,830 and 114,210 and the staged bundle `outputs/downloads_20261119/gen_g1/` (17.7 GB counted: they were hardlinked in both places). `xvla_g1_rand_v1` keeps 126,900 and 101,520 (re-hashed); the sealed G1 dataset is untouched. The only full G1 archive is now the Windows copy (every weight, the dataset root, both evaluation campaigns, a source snapshot at `10c02b5`); its `verify_bundle.py` passed there with the expected hashes. Note the Windows folder is nested one level (`gen_g1\gen_g1`).

**Reclaimed 2026-12-12 (G2 running; free 77 to 107 GB), at the user's instruction, each target hash-checked against the Hub first (LFS sha256 or git blob sha1 for every file):**
G2's 16 collection shards (`g2_20261211_shards`, 16 GB; the merge had verified every episode and video against them), the H.264 preview folder and the upload staging
(the dataset is on the Hub with the previews under `preview_h264/`), and the weights of **A0** (props P2 steps 101,520 and 126,900, on the Hub as `xvla-franka-props-p2-101520`), **A2**
(step 88,830) and **A3** (step 101,520), the last two pushed first to the new repos `xvla-franka-vla-inputs-m2-force-88830` and `xvla-franka-vla-inputs-m3-box-101520` (private at first, public since 2026-12-14; see
[HUGGING_FACE_ARTIFACTS.md](HUGGING_FACE_ARTIFACTS.md)). Consequence: any re-evaluation of A0, A2 or A3 needs the weights downloaded from the Hub into their old paths first (the result files and
checkpoint records stayed; G0's and G1's comparisons read stored results). Kept on purpose: A1's two checkpoints (the extrapolation tier needs them), G1's and G2's sealed datasets (training), the
base bundle, and the G2 gate directories `xvla_g2_recovery_v1_preflight` and `_resumeproof` (23 GB each, re-audited by `train()`; reduce them after training as for G1; **superseded 2026-12-14, see the next paragraph**). Docker's 214 GB of images and
84 GB of build cache belong to many users of this machine and were not touched; `~/.cache/huggingface` (17 GB) was not touched.

**G2 state after training and evaluation, 2026-12-14.** A4's training run `outputs/train/xvla_g2_recovery_v1` finished (189,290 updates, 0.519 s/update, 28.0 h wall, one run, no resume) and holds 50 GB: `checkpoints/` 30 GB
(`step_000001`, `075716`, `113574`, `132503`, `151432`, `170361`, `189290`; the evaluated and selected one is 189,290), `resume/` 20 GB (snapshots 184,600 and 187,200). Free disk before the clean-up: **68 GB (92%)**.
**Done 2026-12-14** (training will not be resumed; at the user's instruction): the heavy `checkpoints/` and `resume/` folders of the two gate folders (`xvla_g2_recovery_v1_preflight`, `_resumeproof`, 23 GB each) were deleted as for G1, leaving their result, claim and metrics files (144 KB and 164 KB; `xvla_g2_recovery_v1/result.json` binds `resume_proof_sha256` and `scratch_result_sha256`, so those result files must stay), the run's `resume/` (20 GB) and the final optimizer state `checkpoints/step_189290/training_state.pt` (7 GB) were deleted: the run now holds 24 GB (seven checkpoints of 3.3 GB without optimizer state) and **free disk is 140 GB (84%)**. The A4 checkpoints 189,290 (root) and 151,432 are published at `VivekSai07/xvla-franka-gen-g2-189290`, public, every file hash-checked ([record](GEN_G2_PUBLICATION_20261214.md)); see
[HUGGING_FACE_ARTIFACTS.md](HUGGING_FACE_ARTIFACTS.md). The sealed G2 dataset `outputs/gen_g2_data/g2_20261211` (16 GB, seal `eec00305…`) stays: it is the training input and its Hub copy is the archive. The evaluation
(`outputs/gen_g0/g0_20261109/arms/A4`) is a result record: keep it. Not run, therefore no disk to plan: the extra A1 seed (E6; the user decided against it, 2026-12-14).

**Disk.** As of 2026-12-14 (evening): 879 GB total, **140 GB free (84% full)** after the clean-up above (it was 68 GB, 92%, with A4's gate folders and resume snapshots in place). As of 2026-12-03: 879 GB total, **227 GB free (73% full)** (163 GB before the second step) after the reclaim above (it was 71 GB, 92%: the user's other projects `humanoidVLA` and `dume-vlm-sim-poc` hold 167 GB of the home directory). As of 2026-11-18: 879 GB total, 127 GB free (85% full). `/var/log/syslog` had grown to 89 GB (19.6 GB + `syslog.1` 69.5 GB, root-owned) by 2026-11-15, which put free space at 37 GB;
the user cleared it (2.8 MB on 2026-11-18). It has refilled this way before (2026-10-22, 2026-11-08): re-measure `df -h /` and `ls -la /var/log/syslog*` before every long run.
(Older figures, kept for history:) As of 2026-10-17: 879 GB total, **248 GB free (71% full)** after the reclaim below (it was 59 GB, 94%; 203 GB before the
P1/P2 intermediates went).
As of 2026-10-05: 879 GB total, ~96 GB free (89% full). Check `df -h .` before
any new collection or training launch; the checkpoint schedule alone can need 20-30 GB. See
Storage census below for what is safe to reclaim.

## Current outputs/ census (updated 2026-10-05; partly historical)

**This census predates the reclaims above (2026-10-17 to 2026-11-18): many datasets and checkpoints listed below no longer exist on the GPU host (see the reclaim notes), and it does not list the
VLA inputs programme or G0/G1.** Added since: `outputs/gen_g1_data/g1_20261110` (G1, sealed, 33 GB, only copy, seal `845ac940…`) with its pilot, gate, lemon-gate and sheet folders;
`outputs/train/xvla_g1_rand_v1` (30 GB; its 20 GB `resume/` was deleted 2026-11-19), plus `_preflight` and `_resumeproof` at 23 GB each, `_admission`, `_equivalence`, `_m2equivalence`);
`outputs/gen_g0/g0_20261109` (G0 and G1 evaluation campaign, 6.6 GB: A0, A2, A1 arms, plan, feasibility, final); `outputs/vla_inputs_eval/m0_20261030` (M0 campaign, now also arm A1's
comparison tier); `outputs/train/xvla_p2_force_v1` and `xvla_p2_force_box_v1` (20 GB each, A2 and A3; **since 2026-12-12 only metadata, 65 and 120 MB: the weights are on the Hub**).

Sealed, results-worthy datasets (all under `outputs/`, each is the *collection root* — the
HF-Hub-ready LeRobot payload is the `dataset/` subdirectory only, ~1.1 GB; `attempts/`, `rejected/`,
`resets/` are raw per-episode audit evidence, ~15-17 GB, not needed for reuse):

| dataset | root | seal (fingerprint) | episodes | headline result |
|---|---|---|---|---|
| `broad_workspace_data` | `broad_workspace_data/broad_workspace_20260920/` | `0351d3da...a601a85` | 200 | X-VLA 86.1% (62/72), matched exposure |
| `local_varied_data` | `local_varied_data/local_varied_20260919/` | `ae8828ea...25dcf52c` | 60 | 2.8% (2/72) on the broad holdout — superseded, generalises poorly |
| `b1_language_data` | `b1_language_data/b1_language_20260925/` | `b152cba2...4837fdf22` | 200 | X-VLA 94.4% (151/160), no positional shortcut — see RESULTS.md |
| `fixed_layout` | `fixed_layout/fixed_layout_20260918/` | `403b8ec2...8d8fba5` | 24 | Tier 2 baseline, 100% at base pose — superseded, single fixed layout |
| `b3_robosuite_data` (2026-10-03) | `b3_robosuite_data/b3_robosuite_20261003/` | `e14af864...92b8e6c0` | 560 | X-VLA ~85% overall at step 124,800 (88.1% best-of-four on the report); robosuite scene (MuJoCo 3.4.0), 2.9 GB, `episodes/` holds per-episode traces, `bank.npz` the 100 reserved scenes — see [B3_ROBOSUITE_COLLECTION_20261003.md](B3_ROBOSUITE_COLLECTION_20261003.md) |

Trained models worth keeping (`outputs/train/`; checkpoint dirs `step_NNNNNN/N`, only the final one
per run carries `training_state.pt`, the ~7 GB optimizer state, not needed for inference):

| run | winning checkpoint | result |
|---|---|---|
| `xvla_franka_stacking_broadworkspace_long_v1_20260923` | `step_016700` | 86.1% broad holdout |
| `xvla_franka_stacking_b1_language_v1_20260925` | `step_033400` | 94.4% report, checkpoints [1,8000,16700,25000,33400] all kept for the ablation curve |
| `xvla_franka_stacking_b2_distractors_v1_20260928` | `step_050000` | 91.9% report (MuJoCo scene) |
| `xvla_franka_stacking_b3_robosuite_v2` | `step_124800` | robosuite scene, 141/160 best of four (~85%); `step_156000` 105/160 kept for contrast; 46 GB incl. two ~10.5 GB resume snapshots under `resume/` |

B3 superseded runs, kept until you decide otherwise: `…_b3_robosuite_v1_failed_20261003_nofile`
(3.3 GB, died at update ~220), `…_v1_superseded_20261003` (3.3 GB, stopped at ~1,900 for the resumable
v2), and the v1/v2 `_preflight` / `_resumeproof` scratch (~60 GB together). B3 evaluation outputs:
`outputs/xvla_b3_robosuite_eval/` (1.2 GB, all trials with videos).

`outputs/props_p0/` (2026-10-05; props P0, scripted, no dataset and no model): `gate_20261005/` (first gate, 165/300,
before the square-footprint fix), `gate_20261005b/` (164/300, written spec) and `gate_20261005c/` (the amended spec,
283/288, the gate of record) each hold six
`attempts_shard<K>of6.jsonl`, `plan.json`, `recheck.json`, `summary.json`; `probes/` (tuning re-runs, one JSON per
change), `osc_gate/` (OSC comparison), `contact_sheets/`, `scene_check/`, `diag*.py`/`probe.py`/`reach*.py` scratch and
`HANDOFF.md`. A few hundred MB; reproducible from `experiments/props_scene/`, nothing sealed.

`outputs/props_p1_data/props_p1_20261006/` (sealed 2026-10-07, fingerprint `86e3aadb…ac53bcf`): the props P1
instruction-sorting dataset, 540 episodes (480 train, 60 validation), robosuite scene, 3.0 GB
(`dataset/` 2.9 GB, `episodes/*.npz` 62 MB). First and only collection attempt, no superseded runs. Pilot
(`pilot_20261006/`, 16 episodes, never sealed) and `STATUS.md` kept alongside. See
[PROPS_P1_COLLECTION_20261007.md](PROPS_P1_COLLECTION_20261007.md).

Everything else under `outputs/train/` (smolvla_pilot, single_task, fixed_layout, the plain
`broadworkspace_v1`/`localvaried_v1` runs) is superseded Tier 2-4 work — see
[BENCHMARK_STATUS.md](BENCHMARK_STATUS.md) for the chronology. `outputs/downloads_20260920/` and
`outputs/downloads_20260926/` were pre-staged, hardlinked download bundles for the user's Windows
machine (deleted from the GPU host 2026-10-17, see the reclaim note above) — the 2026-09-26 one covers both the minimal tier and the full checkpoint-ablation tier
for B1 and broad-workspace (~50 GB, zero extra disk here); read the `README.md` inside each
before touching originals. `outputs/downloads_20261005/b3_robosuite/` (2026-10-05) stages B3 steps
124,800 and 156,000; it was copied to Windows (byte-identical) and published as two **private** Hugging Face
repos on 2026-10-06 ([dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b3-robosuite-560), [model](https://huggingface.co/VivekSai07/xvla-franka-b3-robosuite-124800);
the publication record is on the Windows side). A Windows audit then found the B3 bundle not portable on its own:
the checkpoints name the tokenizer by its GPU host path and the evaluation code was outside the bundle.
`outputs/downloads_20261009/props_p1/` (2026-10-09) stages props P1 (checkpoints 126,900 and 88,830)
and closes those gaps: it carries the base model and tokenizer (`runtime/`), a source snapshot (`code/`),
`reevaluate/bundle_evaluate.py` and a stdlib-only `reevaluate/verify_bundle.py`. A smoke re-evaluation run
with only the bundle mounted reproduced the original trials bit for bit. Transferred to Windows on
2026-10-09 (user), then published as [P1 dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p1-540) and
[P1 model](https://huggingface.co/VivekSai07/xvla-franka-props-p1-126900) (published private; both
public since 2026-10-09). The B3, B2, B1, broad-workspace and local-varied (SmolVLA) bundles gained
`runtime/`, `code/` and a hash-manifest `reevaluate/verify_bundle.py` in a 2026-10-09 repair, uploaded
straight from the GPU host (no clean-container re-evaluation from those five). Its
`evaluation_browse/` and `outputs/xvla_props_p1_eval_browse/` are hardlinked views of the P1 trials,
split into held-out and trained, with object, bin, side and outcome in the folder names. Browse them
there, but never rename inside `outputs/xvla_props_p1_eval/`: `evaluate.py` finds trials by
`trial_NNN_<layout_id>`. `outputs/downloads_20261001/b2_distractor/` (deleted from the GPU host 2026-10-17) was copied to Windows on
2026-10-01; all six `model.safetensors` matched `model_sha256` and `seal.json` is
`b6cfff3f...0c12340`. The Windows check did not re-derive the dataset fingerprint. Do not delete
the GPU host originals without a separate go-ahead. Full file lists and rationale:
[B1_AND_BROADWORKSPACE_PUBLICATION_20260926.md](B1_AND_BROADWORKSPACE_PUBLICATION_20260926.md).

---

## Code graph (`.ua/`)

A generated map of `main` for navigation. View it with the pinned `npx` command, refresh it by hand,
and commit it, all as described in
[.github/skills/using-the-code-graph/SKILL.md](../.github/skills/using-the-code-graph/SKILL.md)
(the only copy of those rules). It is not part of any run, seal or `provenance()`. Staleness check:
`python3 scripts/code_graph.py status`; token and accuracy benchmark: `python3 scripts/code_graph_bench.py`.

---

## What must never be deleted or edited

- `datasets/` — deleting the pilot manifest permanently broke `local_varied` provenance
- any sealed dataset under `outputs/`, including `outputs/gen_g1_data/g1_20261110` (the only copy) and `outputs/gen_g2_data/g2_20261211` (the Hub copy `VivekSai07/franka-panda-gen-g2-recovery-1200` is the archive)
- `outputs/train/xvla_g1_rand_v1` checkpoints 126,900 and 101,520 (the evaluated ones, the only ones left) and its gate `result.json` files; `outputs/gen_g0/g0_20261109` (the control A2 and A0 results and A1's, and A4's under `arms/A4`)
- `outputs/train/xvla_g2_recovery_v1/checkpoints` (A4: 189,290 is the evaluated one) until the Hub copy `VivekSai07/xvla-franka-gen-g2-189290` is hash-verified against it

- any `*_preflight/result.json` whose run report records `scratch_result_sha256`
- any file in a contract's `SOURCE_FILES`, or reachable from `provenance()`, **while a run is live**

`provenance()` includes package READMEs. See [FAILURES.md](FAILURES.md) #8, #17.
