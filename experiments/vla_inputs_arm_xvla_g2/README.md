# X-VLA G2 arm adapter for the G0 evaluator (arm A4 of the G2 evaluation)

`adapter.XVLAG2Adapter(checkpoint, state_builder=state_g2)` evaluates the X-VLA checkpoints trained by `experiments/xvla_g2_recovery/` on
**two sealed datasets**, G1's randomized episodes (`outputs/gen_g1_data/g1_20261110`) and G2's recovery episodes
(`outputs/gen_g2_data/g2_20261211`): the robot state holds 17 values, the 9 joint positions, then the wrist wrench (6) and the finger forces (2),
clipped and standardised. It is loaded as `experiments.vla_inputs_arm_xvla_g2.adapter:XVLAG2Adapter`, arm name **A4** in G0's campaign
(`outputs/gen_g0/g0_20261109`, spec U7), by G0's `experiments/gen_eval/` (core `512806282b1f...`, equal to the core A1's record carries; the core is
not touched, `tests/test_closure.py`). G2 has no M0 tier (spec U6), so this arm is not prepared in M0's campaign.

This is A1's adapter (`experiments/vla_inputs_arm_xvla_g1/`) with one difference: **the constants are the union's.** The clip bounds (0.1 / 99.9
percentiles) and the mean and standard deviation come from the training rows of both datasets (G1 episodes 0-2699, G2 episodes 0-1079; 1,813,196
rows), derived by `experiments/xvla_g2_recovery/forces.py` and pinned by
`CONSTANTS_SHA256 84e83b1140c808cdc2d4483d03269c0000046a52f163a73850d0810ac713fa96`. G1's constants (which A1 uses) and A2's describe other
distributions. The adapter retypes nothing: it calls `forces.constants()` and `forces.standardise`, and importing it never loads G1's training package
(`xvla_g1_rand`) or A2's (`xvla_p2_force`) (`tests/test_closure.py`). A masked label (the forced-open ticks of a `drop`, the burst ticks of a noise
episode) is a training matter only: evaluation sees none of it, and the state at rollout is built as at training from the live signals.

As in A1's package, the code lives here and not in the training package: `xvla_g2_recovery` is frozen, and its `SOURCE_FILES` bind the training run.
`experiments/xvla_g2_recovery/` is imported read-only (`contract.observation` and `forces`).

## What the arm manifest binds

`prepare` of G0's evaluator records this package's non-test modules and this README, every other repository module the import loads that the core does
not bind (`xvla_g2_recovery/contract.py` and `forces.py` among them, not the training `runner.py` or `masking.py`), and:

* `INPUT_DIRS`: the X-VLA base bundle `.cache/xvla_trial/bundle`, G1's sealed signals `outputs/gen_g1_data/g1_20261110/signals` (3,000 files) and G2's
  `outputs/gen_g2_data/g2_20261211/signals` (1,200 files), every file hashed, which `forces` validates and derives the constants from;
* `EXTRA_SOURCE`: both `seal.json` files, which `forces.verify_seal` compares with the pinned records, and G2's `journal.jsonl`, from which `forces`
  reads G2's episode lengths (pinned by `forces.G2_LENGTHS_SHA256`). `tests/test_closure.py` traces every file the constants derivation opens
  and fails if one is in neither list.

Every container that evaluates this arm therefore mounts `outputs/gen_g1_data` and `outputs/gen_g2_data` read-only (`scripts/gen_g2_eval.sh` does).
**This README is bound by the arm manifest**: it is written once and not edited after `prepare`.

## State builder

`state_g2(model, data, target)` is called at the observation instant of the rollout and returns a float64 vector of 17:
`data.qpos[:9]`, then `forces.standardise(concat(wrist_wrench, finger_force), forces.constants())` with S0's `signals.wrist_wrench` and
`signals.finger_force`. It reads `data` without writing it.

## Tests

| file | image | what it proves |
|---|---|---|
| `tests/test_closure.py` | robosuite, CPU | both evaluators accept the arm; the closure and the inputs, and that every file the constants read is declared; neither shared core changes (the G0 hash equals A1's record, M0's equals A0's); G1's and A2's force modules are never loaded; the builder uses the training package's union constants |
| `tests/test_adapter.py` | robosuite, CPU | the interface, the 17-value state handed to the processors, held-out instructions, the state builder uses the union's constants and not G1's (stubs, no simulator) |
| `tests/test_parity.py` | robosuite, CPU | train/rollout parity: G0's own rollout loop, driven by the recorded applied actions of sealed episodes (a G2 `drop` through its forced-open window, a G2 `move` through its teleport after tick 0, a G2 noise episode with bursts, and a G1 episode; a stand-in for G0's `Disturbance` replays the teleport), reproduces the sealed trajectory and feeds the policy the training row byte for byte at every tick; the normalised, padded proprio tensor equals the training one |
| `tests/test_inference_boundary.py` | robosuite, GPU | the policy replans at ticks 0, 10 and 20 of 30; what is observed between inferences does not change the queued actions (skips without a GPU and a checkpoint) |
| `tests/test_fork_hygiene.py` | any | nothing imports or names the source arm, G1's training package or A2's; no function reads an unbound name (`symtable`); this README describes this package |

Loading a real checkpoint needs the GPU and is exercised by the evaluation's smoke stage.
