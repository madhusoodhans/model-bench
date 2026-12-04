# Shared helpers for run_v1.sh / run_v2.sh (sourced, not run).
cd "$(dirname "$0")"
PY=${PY:-python3}
export HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
CTXS=512,4096,8192,16384,32768,65536,131072
stat() { echo "- $(date '+%F %H:%M') $*" | tee -a "$ST" >> "$LOG"; }
dl() {  # repo revision [include-glob]: download pinned weights into the host HF cache
  docker run --rm --name mb-dl -v "$HF_CACHE":/root/.cache/huggingface python:3.12-slim sh -c \
    "pip -q install -U huggingface_hub hf_transfer && HF_HUB_ENABLE_HF_TRANSFER=1 hf download $1 --revision $2 ${3:+--include '$3'}" >> "$LOG" 2>&1
}
smoke() {  # profile
  stat "== $1 smoke"
  $PY bench.py run --profile models/$1.json --smoke >> "$LOG" 2>&1 \
    && { stat "$1 smoke OK"; return 0; } || { stat "$1 smoke FAILED (see $LOG)"; return 1; }
}
full() {  # profile notes|code
  local extra=""; [ "$2" = code ] && extra="--speed-suite suites/code-v1.json"
  stat "$1 [$2] full run"
  $PY bench.py run --profile models/$1.json --contexts $CTXS $extra >> "$LOG" 2>&1 \
    && stat "$1 [$2] DONE" || stat "$1 [$2] FAILED (see $LOG)"
}
rm_model() {  # HF cache repo dir; frees the disk before the next download
  scripts/hf_cache_rm.sh "$1" >> "$LOG" 2>&1; stat "deleted $1; $(df -h "$HF_CACHE" | awk 'NR==2{print $4}') free"
}
