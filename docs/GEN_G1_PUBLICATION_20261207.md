# G1 dataset and checkpoints — published to Hugging Face (private) — 2026-12-07

What the user chose to publish (2026-12-07, alongside G2's open questions): the sealed G1 randomized dataset and A1's two kept checkpoints,
126,900 (selection winner, root) and 101,520 (matched phase). Measured result: [GEN_G1_20261115.md](GEN_G1_20261115.md), [RESULTS.md](RESULTS.md).
Published from the GPU host (the CLI is authenticated as `VivekSai07`); the full G1 archive stays the user's verified Windows copy (2026-12-03).

## Repositories (created private; public is a separate decision)

| repo | contents | size |
|---|---|---|
| [`datasets/VivekSai07/franka-panda-gen-g1-randomized-3000`](https://huggingface.co/datasets/VivekSai07/franka-panda-gen-g1-randomized-3000) | LeRobot v3.0 payload (`data/`, `meta/`, `videos/`), `signals/` (wrist wrench and finger forces per frame), `dataset_provenance/` (plan, provenance, seal, validation, rejections, substitutions, merge, journal), `dataset_episodes/` (expert traces), card | 33 GB |
| [`VivekSai07/xvla-franka-gen-g1-126900`](https://huggingface.co/VivekSai07/xvla-franka-gen-g1-126900) | step 126,900 at the root, `checkpoints/step_101520/`, `force_constants.json`, `training/`, `evaluation/` (A1's every trial on G0's campaign with its plan and feasibility, and on M0's tier), `runtime/` (base model, tokenizer, pip freezes), `code/` (source at `10c04d1`), card | 15 GB |

Staged as hardlinks in `outputs/downloads_20261207/gen_g1_hf/{hf_dataset,hf_model}` (zero extra disk; the two cards are the only new files).

## Checks before upload (GPU host)

- Weights against their markers: 126,900 `ec31dbaf3c5f8bc438aaaa92ea8de12bfe16f4bc74733cfddda4558d5eaa939d`, 101,520
  `314a157d7f5a9729c70b23270ce45035ae48766e84c0f7f7d15c4dfdad0a549e`, both equal to `checkpoint_result.json`.
- Dataset, signals and expert traces: 15,004 files, every one the same inode as the sealed original (seal `845ac940…`).
- `force_constants.json` derived in the admission image from the sealed signals by `xvla_g1_rand.forces`; digest equals the pinned
  `CONSTANTS_SHA256 b6e229658c04…`.

## Card content

Numbers copied from the G1 report: per-axis perturbed successes, own drops with intervals, held, the comparison with A2, the M0 nominal tier,
and the caveats (one seed; spatial and lighting levels inside the training ranges; only textures, distractor types and disturbances novel).
Portability caveat: the tokenizer is named by its training-time path `/vla/.cache/xvla_trial/bundle/tokenizer`. No bundle-only
re-evaluation entry point (never built for G1).

## Status

**Published 2026-12-07, private.** Dataset repo commit `96e89e19d4a8f22ceb95f560e9a20325fa648f43` (`main` and `v3.0`); 15,013 files, every staged
file present (the only extra is `.gitattributes`). Model repo commit `d15376d5df5ec9138b230c0c46d69b12dc1dc0e8`; every staged file present except
20 Hugging Face cache-metadata files under `runtime/…/.cache/` that `hf upload` skips by design. The Hub's LFS sha256 of both `model.safetensors`
equals the markers above. Making either repo public is a separate decision for the user.
