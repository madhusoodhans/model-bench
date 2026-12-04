#!/usr/bin/env bash
# v1.0 sweep: llama.cpp Q8_0 and BF16 on the meeting-notes text, single user, fully on GPU.
# Per setup: download pinned weights -> smoke test (512 tokens) -> full run -> delete weights.
# Needs the llama.cpp image from runtimes/llamacpp-b12973. Progress: results/qwen4/STATUS.md
source "$(dirname "$0")/common.sh"
D=results/qwen4; mkdir -p $D; ST=$D/STATUS.md; LOG=$D/sweep.log
GGUF=unsloth/Qwen4-35B-A3B-GGUF; REV=3ef64303abd0e81681d257437fc35d1ab0d49519
echo "# Qwen4 v1.0 sweep (started $(date '+%F %T'))" > "$ST"

for q in Q8_0 BF16; do
  p=qwen4-35b-a3b-llamacpp-${q,,}
  stat "download $GGUF $q"
  dl $GGUF $REV "$q/*" && smoke $p && full $p notes
  rm_model models--unsloth--Qwen4-35B-A3B-GGUF
done

$PY scripts/qwen4_report.py >> "$LOG" 2>&1 && stat "report written: $D/REPORT.md" || stat "report FAILED"
