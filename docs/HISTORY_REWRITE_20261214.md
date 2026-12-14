# History rewrite: GPU-host footprint removed — 2026-12-14

Dated record (immutable). At the user's instruction the repository history was rewritten to remove every trace of the machine the work ran on, except inside the hash-bound files, which had to stay byte-identical.

## What was removed (in every commit, every branch, every tag, and in commit messages)

- the GPU host's name used as a machine label ("the <host> machine", "off <host>", a Windows folder name that carried it) and the GPU model names: replaced by neutral wording ("the GPU host", "GPU", "Blackwell GPU");
- the login name and home path (`/home/<login>/...`, `<login>@host`): replaced by `<repo>`, `~` or `<user>`; in the scripts the default of `MAIN` is now derived from `WT` or from the script's own location (no `git` call, no fixed path);
- a skill directory whose name carried the host label was renamed `transferring-artifacts-off-gpu-host/`;
- the work-account author/committer identity of two early commits (`fa72b56` and `9b22571` before the rewrite) was mapped to the project's own identity;
- the Dockerfile and archive comments about the GPU model.

Not touched: `nvidia-smi` invocations (operational commands), the university identity of eight early commits, other users' container names in old reports, hardware figures that name no model.

## What stays (on purpose)

Everything under `experiments/` (code, tests, package READMEs: 12 lines in 10 files), the specification and plan documents that a package names (7 files under `docs/superpowers/` still mention the host), `scripts/vla_inputs_m3b_eval.sh` (its test pins the exact text) and `.env*` files.
They are inside the hash-bound surface: sealed datasets, training bindings and arm manifests hash them, so editing them in any commit would invalidate the seals and the repo's own tooling for every earlier experiment.

## How it was verified (before anything was replaced)

- All 557 old commits were mapped (`commit-map-20261214.txt`: old hash, new hash; commits whose only difference was the identity collapsed into their twins). For every commit the blob ids of all protected paths are identical in the old and the new repository; the path sets are identical except the renamed skill directory.
- A search of every commit tree outside the protected set and of every commit message, author and committer finds none of the patterns.
- At the new tip, in the pinned images: the G1 and G2 collection `provenance()` equal the sealed `provenance.json` files; `current_binding()` of the G1 and G2 training packages holds; the arm closures of A1 and A4 verify (core, manifests, textures, deep arm); the nine test files that exercise the scripts give the same results as before (all OK).

## Consequences

- **Every commit hash changed.** Hashes quoted in documents, handoffs and Hub cards (for example the code snapshots on the Hub name commits `10c04d1`, `8d303b4`) refer to the pre-rewrite history; `commit-map-20261214.txt` translates them.
- The Hub model repositories' `code/` snapshots, evaluation records and the Hub cards were not rewritten and still contain the old wording.
- GitHub keeps the old history until the rewritten branches are force-pushed (this machine has no credentials; see the push script that accompanies this record in the user's hands). Pull requests and clones made from the old history will not fast-forward.
- Worktrees: the branch worktrees were reset to their rewritten tips; the detached run worktrees (`g0-eval`, `g1-eval`, `g1-run`, `g2-*`, `m1-run`) were moved to the rewritten equivalent commits. Bound files are identical there, so evaluations from them are unaffected.
- A local backup of the pre-rewrite repository (`--all` bundle) exists outside the project; it contains the removed text and can be deleted once the rewrite is accepted.
