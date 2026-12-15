#!/usr/bin/env bash
# Live GUI launcher: serves experiments/live_gui (the G2 policy, arm A4 at step 189,290, in the props scene) on
# http://127.0.0.1:$PORT from the robosuite image, with the GPU. A viewer, not an evaluation. Run from the worktree that holds
# experiments/live_gui (mounted read-only; never switch it while the container runs):
#
#   WT=<worktree> scripts/live_gui.sh start     refuses (exit 2) while any GPU compute process runs, unless LIVE_GUI_FORCE=1;
#                                               starts the detached container `live-gui` and waits until the app answers
#   WT=<worktree> scripts/live_gui.sh status    the container and its last 20 log lines
#   WT=<worktree> scripts/live_gui.sh stop      docker stop live-gui
#   WT=<worktree> scripts/live_gui.sh parity <ordinals> [args...]
#                                               the GPU acceptance gate (experiments/live_gui/parity.py): replays the G0
#                                               benchmark ordinals (comma-separated) and compares them with A4's recordings;
#                                               foreground, --rm, no port, same refusal as start; writes /out/parity
#
# Episodes are written to $MAIN/outputs/live_gui (mounted at /out). LIVE_GUI_NO_RUN=1 prints the docker command instead of
# running it (no directory is created, nothing is polled). The mounts and environment are those of scripts/gen_g2_eval.sh.
set -euo pipefail
WT="${WT:-$PWD}"
MAIN="${MAIN:-$(d="${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; echo "${d%/.worktrees/*}")}"
BUNDLE="${BUNDLE:-$MAIN/outputs/downloads_20261017/props_p2}"
TEXTURES="${TEXTURES:-$MAIN/.cache/gen_textures}"
RUN="${RUN:-$MAIN/outputs/train/xvla_g2_recovery_v1}"
CK="${CK:-$RUN/checkpoints}"
G1DATA="${G1DATA:-$MAIN/outputs/gen_g1_data}"
G2DATA="${G2DATA:-$MAIN/outputs/gen_g2_data}"
G0="${G0:-$MAIN/outputs/gen_g0}"
LIVE_OUT="${LIVE_OUT:-$MAIN/outputs/live_gui}"
PORT="${PORT:-8765}"
CPUSET="${CPUSET:-0-6}"
THREADS=7   # the G0 worker's thread count; app.determinism() warns if it differs
NAME=live-gui
START_TIMEOUT="${START_TIMEOUT:-300}"
DOCKER="${DOCKER:-docker}"
read -ra DOCKER_CMD <<< "$DOCKER"
ROB=sha256:54d861aac79c1c8ceed09734a00bbc5d8cbf566c427e47ff23089f9bb0ccf27e

no_run() { [ "${LIVE_GUI_NO_RUN:-0}" = 1 ]; }

mountpoints() {   # the worktree is mounted read-only: every mount target must exist in it first (all gitignored)
  no_run && return 0
  mkdir -p "$WT/.cache/gen_textures" "$WT/.cache/xvla_trial/bundle" "$WT/outputs/props_p2_data" "$WT/outputs/vla_inputs_signals" \
    "$WT/outputs/vla_inputs_eval" "$WT/outputs/gen_g1_data" "$WT/outputs/gen_g2_data" "$WT/outputs/gen_g0" "$LIVE_OUT"
}

docker_args() {   # the container's flags and mounts, shared by every subcommand that runs the app's image; fills ARGS
  ARGS=(--runtime nvidia --gpus all --read-only --user "$(id -u):$(id -g)" --tmpfs /tmp:rw,size=16g --ulimit nofile=65536:65536
    --cpuset-cpus "$CPUSET"
    -e HOME=/tmp -e NUMBA_CACHE_DIR=/tmp/numba -e MUJOCO_GL=osmesa -e HF_HOME=/tmp/hf -e XDG_CACHE_HOME=/tmp/cache
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONPATH=/vla -e BUNDLE=/bundle
    -e CUBLAS_WORKSPACE_CONFIG=:4096:8
    -e "OMP_NUM_THREADS=$THREADS" -e "MKL_NUM_THREADS=$THREADS" -e "LP_NUM_THREADS=$THREADS"
    -v "$WT:/vla:ro" -v "$BUNDLE:/bundle:ro" -v "$BUNDLE/runtime/xvla_base_bundle:/vla/.cache/xvla_trial/bundle:ro"
    -v "$TEXTURES:/vla/.cache/gen_textures:ro"
    -v "$MAIN/outputs/props_p2_data:/vla/outputs/props_p2_data:ro" -v "$MAIN/outputs/vla_inputs_signals:/vla/outputs/vla_inputs_signals:ro"
    -v "$MAIN/outputs/vla_inputs_eval:/vla/outputs/vla_inputs_eval:ro" -v "$G1DATA:/vla/outputs/gen_g1_data:ro"
    -v "$G2DATA:/vla/outputs/gen_g2_data:ro" -v "$G0:/vla/outputs/gen_g0:ro"
    -v "$CK:/ckpt:ro" -v "$LIVE_OUT:/out:rw" -w /vla --entrypoint python)
}

gpu_free() {   # refuses (exit 2) while any GPU compute process runs, unless LIVE_GUI_FORCE=1
  local apps
  apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader)" || {
    echo "cannot query the GPU with nvidia-smi; set LIVE_GUI_FORCE=1 to start anyway" >&2; [ "${LIVE_GUI_FORCE:-0}" = 1 ] || exit 2; return 0; }
  [ -z "$apps" ] && return 0
  if [ "${LIVE_GUI_FORCE:-0}" = 1 ]; then echo "LIVE_GUI_FORCE=1: starting although the GPU is in use by:" >&2; echo "$apps" >&2; return 0; fi
  echo "refusing to start: the GPU is in use by (pid, process):" >&2
  echo "$apps" >&2
  echo "set LIVE_GUI_FORCE=1 to start anyway" >&2
  exit 2
}

running() { [ -n "$("${DOCKER_CMD[@]}" ps -q --filter "name=^$NAME\$")" ]; }
exists() { [ -n "$("${DOCKER_CMD[@]}" ps -aq --filter "name=^$NAME\$")" ]; }

start() {
  gpu_free
  docker_args
  local cmd=(run -d --name "$NAME" -p "127.0.0.1:$PORT:8765" "${ARGS[@]}" "$ROB" -m experiments.live_gui.app --out /out)
  if no_run; then echo docker "${cmd[@]}"; return 0; fi
  if running; then echo "$NAME is already running; scripts/live_gui.sh stop first" >&2; exit 2; fi
  exists && "${DOCKER_CMD[@]}" rm "$NAME" >/dev/null   # a stopped container left by a previous start, kept for its logs until now
  mountpoints
  "${DOCKER_CMD[@]}" "${cmd[@]}" >/dev/null
  local waited=0
  until curl -fs "http://127.0.0.1:$PORT/api/policies" >/dev/null; do
    if ! running; then echo "$NAME exited before answering; its last log lines:" >&2; "${DOCKER_CMD[@]}" logs --tail 20 "$NAME" >&2; exit 1; fi
    if [ "$waited" -ge "$START_TIMEOUT" ]; then echo "$NAME did not answer within ${START_TIMEOUT} s; see scripts/live_gui.sh status" >&2; exit 1; fi
    sleep 2; waited=$((waited + 2))
  done
  echo "live GUI ready: http://127.0.0.1:$PORT"
}

parity() {
  local ordinals="${1:?parity needs the ordinals, comma-separated}"; shift
  gpu_free
  docker_args
  local cmd=(run --rm "${ARGS[@]}" "$ROB" -m experiments.live_gui.parity --ordinals "$ordinals" --out /out/parity "$@")
  if no_run; then echo docker "${cmd[@]}"; return 0; fi
  mountpoints
  "${DOCKER_CMD[@]}" "${cmd[@]}"
}

cmd="${1:?command: start | status | stop | parity}"; shift
case "$cmd" in
  start)  start ;;
  parity) parity "$@" ;;
  stop)   "${DOCKER_CMD[@]}" stop "$NAME" ;;
  status)
    "${DOCKER_CMD[@]}" ps -a --filter "name=^$NAME\$"
    if exists; then "${DOCKER_CMD[@]}" logs --tail 20 "$NAME"; fi ;;
  *) echo "unknown command $cmd" >&2; exit 2 ;;
esac
