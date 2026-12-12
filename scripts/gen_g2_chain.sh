#!/usr/bin/env bash
# G2 evaluation chain, detached, supervised, resumable. Run a COPY from the dedicated evaluation worktree (a script that is edited or
# merged while bash executes it misbehaves), only after the training run is complete and the user has approved the chain:
#
#   cp scripts/gen_g2_chain.sh <scratch>/g2_chain.sh
#   WT=<dedicated worktree at the evaluation commit> OUT=<G0 campaign> setsid nohup <scratch>/g2_chain.sh >/dev/null 2>&1 &
#
# prepare A4 (the six grid checkpoints) -> smoke at the final checkpoint -> selection tier (six candidates at once) -> select -> benchmark tier at
# the winner and at the final checkpoint if different, each followed by G0's own read-out and A4 against A1 (experiments/gen_g2_compare). No M0
# tier (spec U6). Every step is skipped when its result file exists, so re-running the same command resumes. It stops at the first failing step,
# never kills or deletes anything, polls with `docker ps` and result files (never `docker wait`), waits while another job holds the GPU, and stops
# when free disk falls below MIN_FREE_GB (ask the user). Cancel before the next step: touch "$OUT/chain_g2.cancel".
# Progress:  tail -f "$OUT/chain_g2.log"      state: cat "$OUT/chain_g2.state"      done: "$OUT/chain_g2.done"
set -u
MAIN=${MAIN:-$(d="${WT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"; echo "${d%/.worktrees/*}")}
WT=${WT:?set WT to the dedicated evaluation worktree}
OUT=${OUT:-$MAIN/outputs/gen_g0/g0_20261109}
DRIVER="$WT/scripts/gen_g2_eval.sh"
MIN_FREE_GB=${MIN_FREE_GB:-40}
STEP=${CHAIN_POLL_SECONDS:-120}
MAX_GPU_WAIT=${MAX_GPU_WAIT:-21600}
CONTROL_CHECKPOINT=126900   # A1's own final checkpoint, the control of every comparison
LOG="$OUT/chain_g2.log"
export WT OUT MAIN
mkdir -p "$OUT"

log() { echo "$(date '+%F %T') [g2-chain] $*" | tee -a "$LOG"; }
state() { echo "$(date '+%F %T') $*" > "$OUT/chain_g2.state"; }
die() { log "STOP: $*"; state "stopped: $*"; exit "${2:-1}"; }
cancelled() { [ -e "$OUT/chain_g2.cancel" ] && die "cancelled by $OUT/chain_g2.cancel" 0; }
gpu_busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
mine_running() { [ -n "$(docker ps -q --filter name=g2-A4-)" ]; }
free_gb() { df -BG --output=avail "$MAIN" | tail -1 | tr -dc 0-9; }
done_json() { grep -q '"status": "complete"' "$1" 2>/dev/null; }

reap() {   # finished worker containers of an interrupted run keep their names: remove them so a resumed stage can start
  local id name code
  for id in $(docker ps -aq --filter name=g2-A4- --filter status=exited); do
    name=$(docker inspect -f '{{.Name}}' "$id"); code=$(docker inspect -f '{{.State.ExitCode}}' "$id")
    log "removing finished container $name (exit $code)"; docker rm "$id" >/dev/null
  done
}

before_gpu_step() {
  cancelled
  while mine_running; do log "our containers are still running; waiting"; sleep "$STEP"; done
  reap
  local waited=0
  while gpu_busy; do
    [ "$waited" -lt "$MAX_GPU_WAIT" ] || die "GPU held by another job for ${MAX_GPU_WAIT}s; re-run the chain to resume" 3
    log "GPU in use by someone else; waiting"; sleep "$STEP"; waited=$((waited + STEP))
  done
  [ "$(free_gb)" -ge "$MIN_FREE_GB" ] || die "only $(free_gb) GB free (< $MIN_FREE_GB): ask the user" 4
}

step() {   # step <name> <skip-file-or-"" > <command...>: skip when the result file is complete, stop on failure
  local name="$1" skip="$2"; shift 2
  if [ -n "$skip" ] && { [ -s "$skip" ] && { [[ "$skip" != */result.json ]] || done_json "$skip"; }; }; then log "skip $name (done: ${skip#$OUT/})"; return 0; fi
  before_gpu_step
  log "start $name"; state "running $name"
  local t0; t0=$(date +%s)
  "$@" >> "$LOG" 2>&1 || die "$name failed (exit $?); see $LOG; re-run the chain to resume"
  log "done $name in $(( ($(date +%s) - t0) / 60 )) min; free $(free_gb) GB"
}

stage_result() { echo "$OUT/arms/$1/$2/step_$(printf '%06d' "$3")/result.json"; }
compare_result() { echo "$OUT/arms/A4/compare_A1_step_$(printf '%06d' "$1").json"; }
D() { "$DRIVER" "$@"; }

log "chain start: WT=$WT OUT=$OUT; free $(free_gb) GB; $(nvidia-smi --query-gpu=name,memory.used,temperature.gpu --format=csv,noheader 2>/dev/null)"
[ -x "$DRIVER" ] || die "missing driver $DRIVER"
done_json "$(stage_result A1 benchmark "$CONTROL_CHECKPOINT")" || die "A1's benchmark stage at $CONTROL_CHECKPOINT is not complete in $OUT: nothing to compare with"
CANDIDATES=$(D grid) || die "no checkpoint grid: the training run is not complete (see its result.json)"
FINAL=$(D final) || die "no final checkpoint"

step "prepare A4 (six candidates)" "$OUT/arms/A4/prepared.json" D prepare
step "smoke at $FINAL" "$(stage_result A4 smoke "$FINAL")" D stage smoke "$FINAL" 6 7
selection_done() { local c; for c in $CANDIDATES; do done_json "$(stage_result A4 selection "$c")" || return 1; done; }
if selection_done; then log "skip selection tier (all six candidates complete)"; else step "selection tier, six candidates" "" D selection; fi
for c in $CANDIDATES; do
  done_json "$(stage_result A4 selection "$c")" || die "selection stage $c is not complete"
done
step "select" "$OUT/arms/A4/selection.json" D select
WIN=$(D winner) || die "no selection winner"
log "selection winner: $WIN (candidates and counts: $(tr -d '\n ' < "$OUT/arms/A4/selection.json" | head -c 300))"

step "benchmark tier at the winner $WIN" "$(stage_result A4 benchmark "$WIN")" D stage benchmark "$WIN" 6 7
step "compare at the winner $WIN" "$(compare_result "$WIN")" D compare "$WIN"
if [ "$WIN" != "$FINAL" ]; then
  step "benchmark tier at the final checkpoint $FINAL" "$(stage_result A4 benchmark "$FINAL")" D stage benchmark "$FINAL" 6 7
  step "compare at the final checkpoint $FINAL" "$(compare_result "$FINAL")" D compare "$FINAL"
fi

state "complete"; log "chain complete"
date '+%F %T' > "$OUT/chain_g2.done"
