# gen_g2_diagnosis — read-only analysis of stored G0/G1 trials before G2

Not an experiment package: no contract, no `SOURCE_FILES`, no `provenance()`, nothing hashes it. It reads stored trials and writes only
where it is told. Report: [docs/GEN_G2_DIAGNOSIS_20261207.md](../../docs/GEN_G2_DIAGNOSIS_20261207.md).

| file | image | what |
|---|---|---|
| `features.py` | admission (numpy) | per-trial event features of A0, A1, A2 on G0's benchmark tier (`trace.npz`, `episode.json`) |
| `classify.py` | host (stdlib) | every table of the report from `features.py`'s output and M0's stored trials |
| `topple_probe.py` | robosuite | the frozen `GenExpert` restarted from a target lying on its side, on G1 plan layouts (no rendering) |
| `frames.py`, `frames2.py`, `lifts.py` | admission | video frames around an event, and per-tick rise/contact timelines, for the video checks |

```bash
D=/tmp/g2diag; mkdir -p $D
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp -v "$PWD:/vla:ro" -v "$D:/diag:rw" -w /vla \
  --entrypoint python sha256:08de1e09200539a26f7564bbf095fb846b8104ba07a72564b8232feb58714abc experiments/gen_g2_diagnosis/features.py /diag/features.json
python3 experiments/gen_g2_diagnosis/classify.py $D/features.json
docker run --rm --runtime runc --network none --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=8g -e MUJOCO_GL=osmesa \
  -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e NUMBA_CACHE_DIR=/tmp/numba -e OMP_NUM_THREADS=1 -e NVIDIA_VISIBLE_DEVICES=void \
  -e PYTHONPATH=/vla -v "$PWD:/vla:ro" -v "$D:/diag:rw" -w /vla --entrypoint python vla-robosuite:1.5.2-mj3.4.0 \
  experiments/gen_g2_diagnosis/topple_probe.py /diag/topple_12.json 12 12
```

`frames.py`, `frames2.py` and `lifts.py` read A1's trials and write PNGs to `/diag`.
