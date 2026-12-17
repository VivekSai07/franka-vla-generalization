# VLA fine-tuning on a Franka Panda: cube stacking, real-life props, and generalization (MuJoCo and robosuite)

Comparing [SmolVLA](https://huggingface.co/HuggingFaceVLA/smolvla_libero) and X-VLA on a Franka Panda, using sealed, hash-bound datasets collected from a scripted expert:
cube stacking first in a plain MuJoCo scene, then in a robosuite scene, then sorting robosuite's real-life props (milk, bread, can, ...) into colour-designated bins, then testing how far the policy generalizes.
Everything runs inside digest-pinned Docker images, no conda and no host Python dependencies.

Three questions, one per programme:

| programme | question | where it stands (2026-12-14) |
|---|---|---|
| Cubes and props (B, P series) | how much and what kind of data does a VLA need to generalise? | instruction-following robosuite sorting works at about 75% (P1, P2); data diversity matters more than update count |
| VLA inputs (S0, M0-M3b) | with the data fixed, what should the model see? | force/torque in the state **+12.6 points**, the target's box drawn on the images **+8.4 more** |
| Generalization (G0-G3) | does randomizing the training data make the policy robust? | **yes for appearance and geometry (G1), no gain from recovery demonstrations (G2)** |

---

## Watch it run: G2 in the live GUI

Recorded in the [live GUI](experiments/live_gui/README.md), a browser viewer that runs G2 (X-VLA, arm A4, checkpoint 189,290) in the
evaluator's own render, act, step loop. Benchmark trials are G0's, run exactly as evaluated, and the page checks each outcome against
A4's recorded run (a headless parity check found 3 of 3 trials bit-equal). Setup and verdicts play at real speed; the motion between
them is sped up, with a "×N speed" badge on screen. **These are single runs from a viewer: anecdotes that illustrate the reported
numbers, not results.**

**1 · Benchmark success.** G0 #0001, nominal: *put the can in the blue bin*. Success in 344 ticks, the same as A4's recorded run.

<!-- drop 01-benchmark-success.mp4 here -->
https://github.com/user-attachments/assets/0576fe8f-d6c5-4c60-bb52-bde956ed5ba0


**2 · Benchmark failure.** G0 #0310, five distractors: *put the lemon in the blue bin*. The lemon never moves. G2 lifts `egg_lime`
17.5 cm instead (the dashed trace): a lime-green egg-shaped distractor, a lemon look-alike. `wrong_object` after 900 ticks, the same
as A4's recorded run. Distractors are the axis on which A4 drops 2.1 points ([results](docs/RESULTS.md)).

<!-- drop 02-benchmark-failure.mp4 here -->
https://github.com/user-attachments/assets/842b6bcf-1f5e-45f9-95fe-24f3cb681f0a


**3 · Recovery after a drop.** G0 #0006, disturbance `drop`: the gripper is forced open mid-carry at tick 167. G2 regrasps the can
and places it: success in 477 ticks, the same as A4's recorded run.

<!-- drop 03-disturbance-recovery.mp4 here -->
https://github.com/user-attachments/assets/1d1fb230-7b94-4688-939a-3eecd9572b18


**4 · Two tasks, chained.** A random scene from G1's generator (seed 42, training-distribution look): *put the can in the blue bin*
(success, 339 ticks), then *put the cereal in the orange bin* from where the first task ended (success, 513 ticks).

<!-- drop 04-chained-tasks.mp4 here -->
https://github.com/user-attachments/assets/6c26a526-68a6-447c-8e60-663bcca1518e


**5 · Wording matters.** The same scene twice: the trained template *put the can in the blue bin* succeeds in 339 ticks. With the
untrained wording *grab the red can and drop it into the blue box*, G2 lifts the can 19.1 cm. The can then falls back to the table,
and the gripper is still closed at the 900-tick timeout (the evaluator's `timeout_carrying`: target lifted first, not in a bin,
gripper closed). Every policy here was trained on one instruction template; see the language-robustness item in [TODO.md](TODO.md).

<!-- drop 05-language-probe.mp4 here -->
https://github.com/user-attachments/assets/6753b40f-325e-46d0-a3f3-7b9a739a6a99


---


## Results at a glance

Every number with its protocol and caveats: [docs/RESULTS.md](docs/RESULTS.md). The longer write-ups behind each line: [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md). One training seed per arm throughout.

### Generalization programme (G0, G1, G2): G0's benchmark, 142 layouts, every perturbed trial paired with the same layout at nominal

Each cell is the arm's own paired drop against its nominal, in points; an axis is **held** when the drop's upper bound is at most 10 points. Negative means no drop.

| arm (what it was trained on) | nominal | background | lighting | distractors | disturbance | spatial |
|---|---|---|---|---|---|---|
| A0 (props P2, 540 episodes) | 79.6% | 16.9 | 19.7 | 31.9 | 31.4 | 77.5 |
| A2 (P2 + force/torque in the state) | 91.5% | 7.0 | 16.9 | 36.2 | 38.6 | 88.7 |
| **A1 (G1: 3,000 randomized episodes)** | 90.1% | 1.4 | -0.7 | 9.2 | 15.7 | -5.6 |
| **A4 (G2: G1 + 1,200 recovery episodes)** | 90.1% | 0.0 | 1.4 | 2.1 | 15.0 | -0.7 |

- **G1** (randomization) fixed spatial (A2 collapsed to 4/142, A1 136/142), lighting and background at no cost on the nominal task. Most spatial and lighting test levels lie inside the ranges G1 trained on, so this is interpolation, not extrapolation. Report: [GEN_G1_20261115.md](docs/GEN_G1_20261115.md).
- **G2** (recovery demonstrations) did **not** change the disturbance axis (105/140 against A1's 104, +0.7 points [-7.9, +8.6]; toppled targets recovered 0/12 for both) and cost nothing elsewhere. The distractors gain (+7.1 points) does not survive correction
  (Holm 0.154). The pre-registered prediction missed; the extra seed the seed rule asks for was deliberately not run, so **nothing positive is claimed for G2**. Report: [GEN_G2_20261214.md](docs/GEN_G2_20261214.md).
- G0 ([report](docs/GEN_G0_20261110.md)) built the benchmark: no axis held for A2 or A0, geometry hurts far more than appearance.

### VLA inputs programme: same data (props P2, 540 episodes), new information for the model; 573 fresh paired layouts, one trial each

| arm | what changes | success | against |
|---|---|---|---|
| A0 | P2's checkpoint: language, two cameras, 9 joint values | 451/573 = **78.7%** | control |
| A2 (M2) | state 9 to 17 values: wrist force/torque and finger forces | **523/573 = 91.3%** | **+12.6 points** over A0 (p = 1.1e-10) |
| A3 (M3) | A2 plus the target's box drawn on both images | **571/573 = 99.65%** | **+8.4 points** over A2 (Holm 2.4e-12) |
| A5 (M3b) | A3's policy with the box predicted from pixels | 562/573 = 98.1% | recovers 81% of A2 to A3's gap |

Forces are exact simulator values and the box is an oracle: an upper bound, not a deployable gain. Reports: [M0](docs/VLA_INPUTS_M0_20261031.md), [M2](docs/VLA_INPUTS_M2_20261103.md), [M3](docs/VLA_INPUTS_M3_20261105.md), [M3b](docs/VLA_INPUTS_M3B_20261109.md).

### Props programme (robosuite): sort one object into the bin of the named colour

| experiment | data | headline |
|---|---|---|
| P1, instruction sorting, bins swap sides | 540 episodes | confirm **100% (20/20)**, report 75% (60/80), zero wrong-bin outcomes in 480 trials |
| P2, plus 1-2 distractors | 540 episodes | report 75.0% (90/120), 2 of 4 pre-registered criteria met; failures are motor, not selection; milk is the weak object |
| P3, Food vs Drinks, two objects never collected | 544 episodes | 85% on trained objects, 5.7% on the held-out ones: failed, data deleted |

Reports: [P1](docs/PROPS_P1_EVALUATION_20261009.md), [P2](docs/PROPS_P2_EVALUATION_20261016.md), [P3 collection](docs/PROPS_P3_COLLECTION_20261020.md).

### Cube programme (MuJoCo, then robosuite)

| experiment | headline |
|---|---|
| broad workspace (spatial), MuJoCo | X-VLA **86.1%** at matched exposure (68.1% at 0.5 epoch: undertraining, not a ceiling); narrowly trained policies 2.8% |
| B1 language grounding | 94.4% (151/160), no positional shortcut |
| B2 distractors | 91.9% at 50,000 updates; no detectable distractor effect |
| sim2sim: the B2 policy in the robosuite scene | 3/20 against 19/20 on its own scene |
| B3, robosuite (four colours, held-out pairs) | 88.1% at 124,800 (quote about 85%); the final checkpoint is the worst, 65.6% |

### What is open

[TODO.md](TODO.md) is the plan. In short: G3 (categories, with pi0.5), the extrapolation tier (A1 only, levels beyond G1's training ranges), and an interactive policy demo, to be designed with the user. G2's branch `feat/g2-recovery` is not merged into `main` yet.

---

## Published datasets and checkpoints

On the Hugging Face account `VivekSai07`. Exact revisions, access, historical reports and re-evaluation prerequisites: the [HF artifact index](docs/HUGGING_FACE_ARTIFACTS.md).

| Experiment | Dataset | Published checkpoint | Access |
|---|---|---|---|
| Fixed-layout baseline | [24 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-fixed-layout-24) | [SmolVLA step 5,000](https://huggingface.co/VivekSai07/smolvla-franka-stacking-fixed-layout); [X-VLA step 5,000](https://huggingface.co/VivekSai07/xvla-franka-stacking-fixed-layout) | public |
| Local-varied | [60 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-local-varied-60) | [SmolVLA step 5,000](https://huggingface.co/VivekSai07/smolvla-franka-stacking-local-varied) | public |
| Broad-workspace, matched exposure | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-broad-workspace-200) | [X-VLA step 16,700](https://huggingface.co/VivekSai07/xvla-franka-broad-workspace) | public |
| B1 language grounding | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b1-language-200) | [X-VLA step 33,400](https://huggingface.co/VivekSai07/xvla-franka-b1-language) | public |
| B2 distractors | [200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b2-distractors-200) | [X-VLA step 50,000](https://huggingface.co/VivekSai07/xvla-franka-b2-distractors-50000) | public |
| B3 robosuite cubes | [560 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-cube-stacking-b3-robosuite-560) | [X-VLA step 124,800](https://huggingface.co/VivekSai07/xvla-franka-b3-robosuite-124800) | public |
| Props P1 instruction sorting | [540 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p1-540) | [X-VLA step 126,900](https://huggingface.co/VivekSai07/xvla-franka-props-p1-126900) | public |
| Props P2 instruction sorting + distractors (also arm A0) | [540 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-props-p2-540) | [X-VLA step 101,520](https://huggingface.co/VivekSai07/xvla-franka-props-p2-101520) | private |
| VLA inputs: force/torque state (arm A2) | (P2's) | [X-VLA step 88,830](https://huggingface.co/VivekSai07/xvla-franka-vla-inputs-m2-force-88830) | public |
| VLA inputs: force/torque + target box (arm A3) | (P2's) | [X-VLA step 101,520](https://huggingface.co/VivekSai07/xvla-franka-vla-inputs-m3-box-101520) | public |
| **G1 domain-randomized (arm A1)** | [3,000 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g1-randomized-3000) | [X-VLA step 126,900](https://huggingface.co/VivekSai07/xvla-franka-gen-g1-126900) (+ 101,520) | public |
| **G2 recovery (arm A4, trained on G1 + G2)** | [1,200 episodes](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g2-recovery-1200) (AV1 videos plus H.264 previews) | [X-VLA step 189,290](https://huggingface.co/VivekSai07/xvla-franka-gen-g2-189290) (+ 151,432) | public |

The G1 and G2 model repositories also hold the force constants, the training record, every evaluation trial on G0's benchmark, the base bundle and a code snapshot. The two private repositories left are Props P2's dataset and model (the user's choice since 2026-10-17); the G-series and VLA-input repositories were made public on 2026-12-14 because the private quota (about 100 GB) was full.
Not published: the P3 data (deleted), the box detector behind A5, and the X-VLA local-varied and SmolVLA broad-workspace models.

---

## How a result is made

Every experiment in this repo follows the same path. The rule that holds it together: **data, code and model weights are fingerprinted (hashed),
and a run refuses to start if any of them changed.** That is what makes a number reproducible.

```mermaid
flowchart TD
    A["<b>1. Plan</b><br/>write the question and a prediction<br/>before any run<br/>open a new branch and worktree"]
    B["<b>2. Build the collector</b><br/>copy the last sealed package<br/>tests must fail on broken code"]
    C{"<b>Expert gate</b><br/>does the scripted expert<br/>succeed often enough?"}
    D["<b>3. Collect data</b><br/>16 parallel shards<br/>scripted expert demonstrates"]
    E["<b>Merge and seal</b><br/>every episode re-checked<br/>dataset gets a fingerprint"]
    F["<b>4. Train</b><br/>four safety gates first<br/>then one 30 hour run"]
    G["<b>5. Evaluate</b><br/>smoke test, then a selection tier<br/>picks the checkpoint, then the<br/>benchmark tier measures it"]
    H["<b>6. Analyse</b><br/>paired against a control model<br/>on the same layouts<br/>score the prediction"]
    I["<b>7. Update all docs</b><br/>every changed number fixed<br/>everywhere, mistakes logged"]
    J["<b>8. Close the branch</b><br/>merge into main, remove the worktree<br/>sealed data is never deleted"]
    K(["Fingerprint check<br/>a run refuses to start if<br/>code, data or weights changed"])

    A --> B --> C
    C -- "no, fix and retry" --> B
    C -- "yes" --> D --> E --> F --> G --> H --> I --> J
    K -.-> E
    K -.-> F
    K -.-> G

    classDef plan fill:#e8f0fe,stroke:#4a6fa5,color:#111;
    classDef data fill:#fff4e0,stroke:#c98a1b,color:#111;
    classDef model fill:#e6f6ea,stroke:#3d8b4f,color:#111;
    classDef close fill:#f3e8fd,stroke:#8a4fb3,color:#111;
    classDef guard fill:#fde8e8,stroke:#b34a4a,color:#111;
    class A,B plan;
    class C,D,E data;
    class F,G,H model;
    class I,J close;
    class K guard;
```

---

## Where things are

| I want to... | go to |
|---|---|
| see every benchmark number | [docs/RESULTS.md](docs/RESULTS.md) |
| read an experiment's story in detail | [docs/PROJECT_HISTORY.md](docs/PROJECT_HISTORY.md) |
| know what broke and why | [docs/FAILURES.md](docs/FAILURES.md) |
| run training / evaluation | [docs/OPERATIONS.md](docs/OPERATIONS.md) |
| see the plan and what's next | [TODO.md](TODO.md) |
| read the chronological log | [docs/BENCHMARK_STATUS.md](docs/BENCHMARK_STATUS.md) |
| download datasets / model checkpoints | [docs/HUGGING_FACE_ARTIFACTS.md](docs/HUGGING_FACE_ARTIFACTS.md) |
| find a dated report | [docs/INDEX.md](docs/INDEX.md) |
| browse the code as an interactive graph | [.github/skills/using-the-code-graph/SKILL.md](.github/skills/using-the-code-graph/SKILL.md) |
| understand dataset design | [DATASET_DESIGN.md](DATASET_DESIGN.md) |
| work on this as an agent | [AGENTS.md](AGENTS.md), which points to [.github/copilot-instructions.md](.github/copilot-instructions.md) |

---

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
docs/                 see docs/INDEX.md
```

Each experiment package pins what it consumes: dataset seal, source file hashes, model weight hashes. A run that cannot reproduce its binding refuses to start. This is deliberate and has caught real corruption.

---

## Quick start

```bash
# tests for one package
docker run --rm --runtime runc --network none --read-only \
  --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=4g \
  -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache \
  -e HF_HUB_OFFLINE=1 -e PYTHONPATH=/vla -v "$PWD:/vla:ro" -w /vla \
  --entrypoint python sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc \
  -m unittest discover -s experiments/<pkg>/tests -t experiments/<pkg>/tests
```

Full flags, mounts, gate sequence and monitoring: [docs/OPERATIONS.md](docs/OPERATIONS.md).

---

## Prerequisites

Ubuntu 22.04 · NVIDIA GPU >= 24 GB VRAM (tested with a 48 GB card) · Docker >= 24 ·
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

The superseded `docker-compose` pipeline and its setup instructions are archived at [docs/archive/docker-compose-pipeline.md](docs/archive/docker-compose-pipeline.md).
