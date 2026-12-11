#!/bin/bash
# G2 collection: 16 shard containers, one per --collect shard, each pinned to 3 cores (the props P2/P3 and G1 pattern).
# usage: scripts/gen_g2_collect.sh start|resume|status RUN_NAME   (run from the detached worktree at the collection commit)
# Never `docker stop` a shard mid-commit (a kill between the dataset commit and its journal line leaves a shard that --resume refuses).
# Shards go to the MAIN checkout's outputs/gen_g2_data/<RUN_NAME>_shards (gitignored, durable); the worktree is mounted read-only.
set -euo pipefail
MODE=${1:?mode: start|resume|status}
RUN=${2:?run name, e.g. g2_20261211}
WT=$(cd "$(dirname "$0")/.." && pwd)
MAIN=${MAIN:-$(d="${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; echo "${d%/.worktrees/*}")}
OUTROOT=$MAIN/outputs/gen_g2_data
SHARDS_DIR=$OUTROOT/${RUN}_shards
IMAGE=vla-robosuite:1.5.2-mj3.4.0
SHARDS=16
status() { docker ps --filter "name=g2-shard-" --format '{{.Names}} {{.Status}}'; }
case "$MODE" in
  status) status; exit 0;;
  start|resume) ;;
  *) echo "unknown mode $MODE"; exit 2;;
esac
if [ "$(git -C "$WT" status --porcelain | wc -l)" != 0 ]; then echo "worktree $WT is dirty; run from a clean detached checkout"; exit 1; fi
mkdir -p "$OUTROOT"
FREE_KB=$(df --output=avail -k "$OUTROOT" | tail -1 | tr -d ' ')
echo "worktree $(git -C "$WT" rev-parse HEAD); free $((FREE_KB / 1048576)) GiB"
if [ "$FREE_KB" -lt $((60 * 1048576)) ]; then echo "less than 60 GiB free; refusing"; exit 1; fi
if [ "$MODE" = start ]; then
  [ ! -e "$SHARDS_DIR" ] || { echo "$SHARDS_DIR exists; use resume"; exit 1; }
  mkdir -p "$SHARDS_DIR"   # --collect reads its free space before creating it (FAILURES #59)
fi
mkdir -p "$WT/outputs/props_p2_data" "$WT/outputs/gen_g1_data" "$WT/outputs/vla_inputs_signals" "$WT/.cache/gen_textures"
FLAG=""; [ "$MODE" = resume ] && FLAG="--resume"
for K in $(seq 0 $((SHARDS - 1))); do
  docker rm "g2-shard-$K" > /dev/null 2>&1 || true   # an exited shard container of an earlier start/resume (a running one makes rm fail and docker run below stop the script)
  docker run -d --name "g2-shard-$K" --runtime runc --network none --read-only --user "$(id -u):$(id -g)" \
    --memory 20g --cpuset-cpus "$((3 * K))-$((3 * K + 2))" --ulimit nofile=65536:65536 --tmpfs /tmp:rw,size=16g \
    -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache -e HF_HUB_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e OMP_NUM_THREADS=1 -e LP_NUM_THREADS=3 -e NVIDIA_VISIBLE_DEVICES=void -e PYTHONPATH=/vla -e NUMBA_CACHE_DIR=/tmp/numba \
    -v "$WT:/vla:ro" -v "$MAIN/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$MAIN/outputs/gen_g1_data:/vla/outputs/gen_g1_data:ro" \
    -v "$MAIN/outputs/vla_inputs_signals:/vla/outputs/vla_inputs_signals:ro" -v "$MAIN/.cache/gen_textures:/vla/.cache/gen_textures:ro" \
    -v "$SHARDS_DIR:/out:rw" -w /vla --entrypoint python "$IMAGE" \
    -m experiments.gen_g2_data.record --collect /out --shard "$K" --shards "$SHARDS" $FLAG
done
status
