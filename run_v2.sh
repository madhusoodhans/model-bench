#!/usr/bin/env bash
# v2.0 sweep: vLLM FP8, FP8 + MTP and BF16 on meeting notes + code; llama.cpp Q8_0 / BF16 on code
# (llama.cpp meeting-notes runs come from v1.0). Single user, fully on GPU.
# Needs both images from runtimes/. Progress: results/qwen4-v2/STATUS.md
source "$(dirname "$0")/common.sh"
D=results/qwen4-v2; mkdir -p $D; ST=$D/STATUS.md; LOG=$D/sweep.log
echo "# Qwen4 v2.0 sweep (started $(date '+%F %T'))" > "$ST"

stat "download FP8"; dl Qwen/Qwen4-35B-A3B-FP8 4d35041fcd017a5608bd83bb65388757919d029c
if smoke qwen4-35b-a3b-vllm-fp8; then
  full qwen4-35b-a3b-vllm-fp8 notes; full qwen4-35b-a3b-vllm-fp8 code
  smoke qwen4-35b-a3b-vllm-fp8-mtp && { full qwen4-35b-a3b-vllm-fp8-mtp notes; full qwen4-35b-a3b-vllm-fp8-mtp code; }
  VLLM_OK=1
else stat "vLLM FP8 failed: skipping vLLM BF16"; VLLM_OK=0; fi
rm_model models--Qwen--Qwen4-35B-A3B-FP8

if [ $VLLM_OK = 1 ]; then
  stat "download BF16 safetensors"; dl Qwen/Qwen4-35B-A3B 849378c8db0d4537b7c6731738147378729d8920
  smoke qwen4-35b-a3b-vllm-bf16 && { full qwen4-35b-a3b-vllm-bf16 notes; full qwen4-35b-a3b-vllm-bf16 code; }
  rm_model models--Qwen--Qwen4-35B-A3B
fi

for q in Q8_0 BF16; do
  p=qwen4-35b-a3b-llamacpp-${q,,}
  stat "download GGUF $q"; dl unsloth/Qwen4-35B-A3B-GGUF 3ef64303abd0e81681d257437fc35d1ab0d49519 "$q/*"
  smoke $p && full $p code
  rm_model models--unsloth--Qwen4-35B-A3B-GGUF
done

$PY scripts/qwen4_report_v2.py >> "$LOG" 2>&1 && stat "report written: $D/REPORT.md" || stat "report FAILED"
