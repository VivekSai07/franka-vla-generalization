# G2 and VLA-input archives published to Hugging Face — 2026-12-12 to 2026-12-14

Dated record (immutable). Same pattern as [GEN_G1_PUBLICATION_20261207.md](GEN_G1_PUBLICATION_20261207.md). Uploaded from the GPU host with the CLI authenticated as `VivekSai07`; every upload compared file by file with the Hub
(sha256 of every LFS file, git blob sha1 of every small file, file set and sizes) before any local copy was deleted.

## Repositories

| repo | contents | files / size | state |
|---|---|---|---|
| [`datasets/VivekSai07/franka-panda-gen-g2-recovery-1200`](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g2-recovery-1200) | the sealed G2 dataset (`data/`, `meta/`, `videos/` AV1), `signals/`, `dataset_episodes/` (expert traces with the applied actions), `dataset_provenance/` (plan, seal `eec00305…`, validation, rejections, journal), `preview_h264/` (1,200 H.264 side-by-side videos) | 7,212 files, 18 GB, all verified | public |
| [`VivekSai07/xvla-franka-gen-g2-189290`](https://huggingface.co/VivekSai07/xvla-franka-gen-g2-189290) | A4: **root = step 189,290** (selection winner and final), `checkpoints/step_151432/` (0.8 of the run), `force_constants.json` (union constants, digest `84e83b11…`), `training/` (result, metrics, statistics, the five gate results), `evaluation/g0_20261109/` (plan, feasibility, every A4 trial of the smoke, selection and benchmark tiers, the comparison files), `runtime/xvla_base_bundle/`, `code/` (source at `8d303b4`) | 8,145 files, 13 GB, all verified; root `model.safetensors` sha256 `b4f2046b…` = the arm's recorded `model_sha256` | public |
| [`VivekSai07/xvla-franka-vla-inputs-m2-force-88830`](https://huggingface.co/VivekSai07/xvla-franka-vla-inputs-m2-force-88830) | A2 (M2), step 88,830, with the run's records | 10 files, 3.5 GB, verified | public |
| [`VivekSai07/xvla-franka-vla-inputs-m3-box-101520`](https://huggingface.co/VivekSai07/xvla-franka-vla-inputs-m3-box-101520) | A3 (M3), step 101,520, with the run's records | 10 files, 3.5 GB, verified | public |

A4's optimizer state is not published (no exact resume; the user decided training will not be continued). The G1 repositories ([dataset](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g1-randomized-3000),
[model](https://huggingface.co/VivekSai07/xvla-franka-gen-g1-126900)) were published on 2026-12-07 and made public on 2026-12-14.

## What happened on the way

- **Storage limit.** The A4 upload stopped with `Private storage limit reached` after 6 GB: the account's private quota is about 100 GB and 96.9 GB were in use (G1 data 35 GB, G2 data 18 GB, G1 model 15 GB, P2 model 11.6 GB, ...).
  The root weights, the training record and the runtime bundle were still missing. The user chose to publish rather than keep private: on 2026-12-14 the two G-series datasets, the G1 and A4 models and the A2 and A3 archives were made **public**
  (their cards' 'private archive' wording was removed first). Props P2's dataset and model stay private (the user's choice of 2026-10-17); the unrelated `so100_pickNplace_v1` was not touched. The A4 upload then resumed and finished in two commits.
- **Safety scan before going public:** the code snapshots, cards and records were searched for tokens, keys and internal identifiers: only test fixtures matched. The snapshots contain the author's git email in a few spec and plan documents.
- **Anonymous access** to all six repositories was checked after the change.

## Local clean-up that followed (2026-12-14)

Deleted after the verification above: the preview folder and the upload staging (hardlinks), G2's 16 collection shards (16 GB), the gate folders' `checkpoints/` and `resume/` (46 GB; result files kept), the run's `resume/` (20 GB) and
the final optimizer state (7 GB); earlier (2026-12-12) A0's, A2's and A3's weights (on the Hub). Free disk 68 GB to 140 GB. Local checkpoints still on disk: A4's seven (3.3 GB each, see [OPERATIONS.md](OPERATIONS.md)), A1's two, the base bundle.
