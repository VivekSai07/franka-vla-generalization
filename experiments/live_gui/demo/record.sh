#!/bin/bash
# Records the README demo clips against a running live GUI (scripts/live_gui.sh start), then post-processes them.
#   experiments/live_gui/demo/record.sh [scenario ...]      default: all five
# Raw WebM and final MP4/PNG go to $MAIN/outputs/live_gui/demo/ (gitignored; never commit videos). Playwright runs in the local
# playwright-node image (headless Chromium, host network); post-processing (PyAV, libx264) in the robosuite image.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MAIN="${MAIN:-$(d="$(cd "$HERE/../../.." && pwd)"; echo "${d%/.worktrees/*}")}"
OUT="${OUT:-$MAIN/outputs/live_gui/demo}"
PW_IMAGE="${PW_IMAGE:-playwright-node-azut25r:v1.49}"
ROB="${ROB:-vla-robosuite:1.5.2-mj3.4.0}"
SCENARIOS=("${@:-benchmark-success benchmark-failure disturbance-recovery chained-tasks language-probe}")
read -ra SCENARIOS <<< "${SCENARIOS[*]}"
declare -A NAME=([benchmark-success]=01-benchmark-success [benchmark-failure]=02-benchmark-failure [disturbance-recovery]=03-disturbance-recovery
                 [chained-tasks]=04-chained-tasks [language-probe]=05-language-probe)
declare -A TITLE=([benchmark-success]="Benchmark success" [benchmark-failure]="Benchmark failure" [disturbance-recovery]="Recovery after a drop"
                  [chained-tasks]="Two tasks, chained" [language-probe]="Wording matters")
declare -A SUBTITLE=([benchmark-success]="G0 #0001 · nominal · matches A4's recorded run"
                     [benchmark-failure]="G0 #0310 · five distractors · lifts a lemon look-alike"
                     [disturbance-recovery]="G0 #0006 · gripper forced open mid-carry"
                     [chained-tasks]="random scene, seed 42 · second task from the end state"
                     [language-probe]="same scene · trained template vs untrained wording")
mkdir -p "$OUT/raw" "$OUT/final"
curl -fs http://127.0.0.1:8765/api/policies >/dev/null || { echo "the live GUI is not answering on 127.0.0.1:8765" >&2; exit 2; }
for s in "${SCENARIOS[@]}"; do
  log=$(docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp -e "HTTPS_PROXY=${HTTPS_PROXY:-}" -e "https_proxy=${https_proxy:-}" \
    -e NO_PROXY=localhost,127.0.0.1 -e no_proxy=localhost,127.0.0.1 -e PLAYWRIGHT_BROWSERS_PATH=/ms-playwright -e PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1 \
    -v "$HERE:/demo:ro" -v "$OUT:/out" --entrypoint sh "$PW_IMAGE" \
    -c "cd /tmp && npm init -y >/dev/null && npm i playwright@1.49.1 >/dev/null 2>&1 && cp /demo/record.js . && node record.js $s" 2>&1)
  echo "== $s"; echo "$log" | grep -E "RESULTS|MARKS|VIDEO|FAILED|PAGEERROR" || true
  if echo "$log" | grep -q FAILED; then echo "$s failed; not post-processed" >&2; continue; fi
  marks=$(echo "$log" | sed -n 's/^MARKS //p'); video=$(echo "$log" | sed -n 's|^VIDEO /out/||p')
  docker run --rm --network none --user "$(id -u):$(id -g)" -v "$HERE:/demo:ro" -v "$OUT:/out" --entrypoint python "$ROB" \
    /demo/post.py "/out/$video" "/out/final/${NAME[$s]}.mp4" "$marks" "/out/final/${NAME[$s]}.png" "${TITLE[$s]}" "${SUBTITLE[$s]}"
done
ls -la "$OUT/final"
