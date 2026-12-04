#!/bin/bash
# Run inside vllm/vllm-openai-rocm:qwen4 with this dir mounted at /work (no GPU needed).
set -ex
export PYTORCH_ROCM_ARCH=gfx942 MAX_JOBS=${MAX_JOBS:-16} VLLM_TARGET_DEVICE=rocm
export SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0.dev0+qwen4moe.a6e05c4.rocm100
git config --global --add safe.directory '*' || true
cd /work/src
pip wheel . --no-deps --no-build-isolation -w /work/wheels -v
