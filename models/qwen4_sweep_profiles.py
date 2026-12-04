"""Generates the Qwen4-35B-A3B server profiles (models/*.json). Single user, everything on GPU.

  vLLM (PR #71659 built for gfx942, see runtimes/vllm-qwen4-gfx942): FP8, FP8 + MTP, BF16
  llama.cpp b12973 (see runtimes/llamacpp-b12973): Q8_0, BF16 (unsloth GGUF)

Request protocol (bench.py): temp 0, seed 42, thinking off via enable_thinking=False,
256 output tokens, ignore_eos. Only the *-mtp profile uses speculative decoding.
require_gpu_resident aborts a run whose VRAM footprint is < 95% of the weights or whose
server process holds more anonymous host RAM than max_host_anon_gb (default 6 GB).
Weights are read from the host HF cache, mounted from ${HF_CACHE} (default ~/.cache/huggingface).
Edit CONFIGS, then run:  python models/qwen4_sweep_profiles.py
"""
import json
from pathlib import Path

HF = "/root/.cache/huggingface/hub"
GPU_DOCKER = ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video",
              "--security-opt", "seccomp=unconfined", "-e", "HIP_VISIBLE_DEVICES=0", "--ipc=host",
              "-v", "${HF_CACHE}:/root/.cache/huggingface:ro"]
STOP = []  # names of other containers to stop during a run (restarted afterwards)
CTX = 133120           # same slot as earlier model-bench runs: 128k prompt + generation headroom
ALIAS = "qwen4-35b-a3b"
# Bytes read per generated token: 8 of 256 experts + all non-expert weights (attention, shared
# expert, norms, output head). Per-layer embedding / token embedding are row lookups (~0).
# From the GGUF tensor table: experts 35.84 GB, non-expert block 3.49 GB, output 0.54 GB at Q8 ->
# BF16 ~ experts 67.4, other 6.6, output 1.0 GB.
ACTIVE_GB = {"bf16": 67.4 * 8 / 256 + 6.6 + 1.0, "fp8": 35.8 * 8 / 256 + 6.6 + 1.0,
             "q8": 35.84 * 8 / 256 + 3.49 + 0.54}

# v2.0: the stock qwen4 image is gfx950-only; this is vLLM PR #71659 (gau-nernst/vllm qwen4-moe @ a6e05c4)
# compiled for gfx942 on top of it (runtimes/vllm-qwen4-gfx942/).
VLLM_IMAGE = "vllm-openai-rocm:qwen4-gfx942-local"
VLLM_RUNTIME = "vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X"
MTP = '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'  # vLLM recipe value
LCPP_IMAGE = "ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local"
LCPP_RUNTIME = "llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X"


def vllm(name, repo, snapshot, weights_gb, prec, mtp=False):
    return {
        "name": name, "model": "Qwen/Qwen4-35B-A3B", "precision": prec,
        "weights": f"{repo} safetensors ({weights_gb} GB)", "weights_gb": weights_gb,
        "runtime": VLLM_RUNTIME, "served_model": ALIAS, "port": 8663, "health_path": "/health",
        "stop_containers": STOP, "require_gpu_resident": True,
        "active_weight_gb_per_token": round(ACTIVE_GB[prec], 1),
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
        # vLLM's Python engine itself holds several GB of host RAM; weights would add 60-114 GB
        "max_host_anon_gb": 16,
        "server": {"container": "mb-server", "image": VLLM_IMAGE, "container_port": 8000,
                   "docker_args": GPU_DOCKER + ["-e", "VLLM_ROCM_USE_AITER=1", "-e", "HF_HUB_OFFLINE=1",
                                                 "-e", "HF_MODULES_CACHE=/tmp/hf_modules"],  # remote code needs a writable dir
                   "args": [f"{HF}/models--{repo.replace('/', '--')}/snapshots/{snapshot}",
                            "--served-model-name", ALIAS, "--max-model-len", str(CTX),
                            "--gpu-memory-utilization", "0.90", "--max-num-seqs", "4", "--seed", "42",
                            "--language-model-only", "--no-enable-prefix-caching", "--cpu-offload-gb", "0",
                            # Qwen4 native chat encoder lives in the checkpoint (recipe flags)
                            "--trust-remote-code", "--reasoning-parser", "qwen4"]
                           + (["--speculative-config", MTP] if mtp else [])},
        "speculative_decoding": "MTP, 3 draft tokens (vLLM recipe setting)" if mtp else None,
    }


def lcpp(name, repo, gguf, weights_gb, prec):
    return {
        "name": name, "model": "Qwen/Qwen4-35B-A3B", "precision": prec,
        "weights": f"{repo} {gguf} ({weights_gb} GB)", "weights_gb": weights_gb,
        "runtime": LCPP_RUNTIME, "served_model": ALIAS, "port": 8663, "health_path": "/health",
        "stop_containers": STOP, "require_gpu_resident": True,
        "active_weight_gb_per_token": round(ACTIVE_GB[prec], 1),
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "cache_prompt": False},
        "server": {"container": "mb-server", "image": LCPP_IMAGE, "container_port": 8080,
                   "docker_args": GPU_DOCKER,
                   "args": ["-m", gguf, "--alias", ALIAS, "-ngl", "999", "-fa", "on", "-c", str(CTX), "-np", "1",
                            "--jinja", "--load-mode", "none", "--lazy-mode", "off", "--metrics",  # b12973: --no-mmap became --load-mode none
                            # llama.cpp keeps embedding tables in host RAM by default; force them on GPU
                            "--override-tensor", r"per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0",
                            "--host", "0.0.0.0", "--port", "8080"]},
    }


# The stock vllm/vllm-openai-rocm:qwen4 image ships kernels for gfx950 (MI350/MI355) only and fails on
# MI300X (gfx942) with hipErrorInvalidImage, which is why v1.0 is llama.cpp only; v2.0 uses the gfx942 build.
GGUF_SNAP = f"{HF}/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3ef64303abd0e81681d257437fc35d1ab0d49519"
CONFIGS = [
    vllm("qwen4-35b-a3b-vllm-fp8", "Qwen/Qwen4-35B-A3B-FP8", "4d35041fcd017a5608bd83bb65388757919d029c", 60.2, "fp8"),
    vllm("qwen4-35b-a3b-vllm-fp8-mtp", "Qwen/Qwen4-35B-A3B-FP8", "4d35041fcd017a5608bd83bb65388757919d029c", 60.2, "fp8", mtp=True),
    vllm("qwen4-35b-a3b-vllm-bf16", "Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920", 113.6, "bf16"),
    lcpp("qwen4-35b-a3b-llamacpp-q8_0", "unsloth/Qwen4-35B-A3B-GGUF",
         f"{GGUF_SNAP}/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf", 60.0, "q8"),
    lcpp("qwen4-35b-a3b-llamacpp-bf16", "unsloth/Qwen4-35B-A3B-GGUF", f"{GGUF_SNAP}/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf", 112.8, "bf16"),
]

for p in CONFIGS:
    out = Path(__file__).parent / f"{p['name']}.json"
    out.write_text(json.dumps(p, indent=1) + "\n")
    print("wrote", out.name)
