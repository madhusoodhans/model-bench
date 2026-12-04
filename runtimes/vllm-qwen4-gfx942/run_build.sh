#!/bin/bash
# Builds the gfx942 vLLM wheel into ./wheels (expects the PR #71659 source cloned into ./src:
#   git clone -b qwen4-moe https://github.com/gau-nernst/vllm src && git -C src checkout a6e05c408bde49772c44f5de9280beb4370e8c02)
# then: docker build -t vllm-openai-rocm:qwen4-gfx942-local .
D=$(cd "$(dirname "$0")" && pwd)
docker run --rm --name vllm-qwen4-build --entrypoint bash -v "$D":/work vllm/vllm-openai-rocm:qwen4 /work/build.sh > "$D/build.log" 2>&1
echo EXIT=$? >> "$D/build.log"
