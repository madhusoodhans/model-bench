# Qwen4-35B-A3B on 1x MI300X, vLLM vs llama.cpp

Run 2026-12-04 · by madhusoodhans · model-bench commit not recorded (older runs)

Second Qwen4 benchmark on MI300X (published as v2.0): adds vLLM (FP8, FP8 with multi-token prediction, BF16) and a source-code dataset. At 128k tokens on meeting notes, vLLM FP8 reaches the first token in 3.9 s vs 29.4 s for llama.cpp Q8_0, and decodes at 202 vs 91 tokens/s.

## Machine

- **1x AMD Instinct MI300X** (`hardware/mi300x.yaml`): amd gfx942, 192 GB memory, peak bandwidth 5,300 GB/s

## Model

- **Qwen4-35B-A3B** (`models/qwen4-35b-a3b.yaml`): Qwen/Qwen4-35B-A3B, MoE, 35B total, ~3B active per token (8 of 256 experts)

## Setups

| Setup | Runtime | Weights | Precision |
|---|---|---|---|
| vLLM FP8 (`setups/qwen4-35b-a3b/vllm-fp8.yaml`) | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on | Qwen/Qwen4-35B-A3B-FP8 @ `4d35041f` (60.2 GB) | FP8 |
| vLLM FP8 + MTP ¹ (`setups/qwen4-35b-a3b/vllm-fp8-mtp.yaml`) | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on | Qwen/Qwen4-35B-A3B-FP8 @ `4d35041f` (60.2 GB) | FP8 |
| vLLM BF16 (`setups/qwen4-35b-a3b/vllm-bf16.yaml`) | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on | Qwen/Qwen4-35B-A3B @ `849378c8` (113.6 GB) | BF16 |
| llama.cpp Q8_0 (`setups/qwen4-35b-a3b/llamacpp-q8_0.yaml`) | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP | unsloth/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf @ `3ef64303` (60.0 GB) | Q8_0 |
| llama.cpp BF16 (`setups/qwen4-35b-a3b/llamacpp-bf16.yaml`) | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP | unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf @ `3ef64303` (112.8 GB) | BF16 |

¹ Not like-for-like: vLLM FP8 + MTP: MTP, 3 draft tokens (vLLM recipe setting). Its decode speed depends on how predictable the text is.

<details><summary>Exact server commands</summary>

**qwen4-35b-a3b/vllm-fp8 [notes-v1], qwen4-35b-a3b/vllm-fp8 [code-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules vllm-openai-rocm:qwen4-gfx942-local /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c --served-model-name qwen4-35b-a3b --max-model-len 133120 --gpu-memory-utilization 0.90 --max-num-seqs 4 --seed 42 --language-model-only --no-enable-prefix-caching --cpu-offload-gb 0 --trust-remote-code --reasoning-parser qwen4
```

**qwen4-35b-a3b/vllm-fp8-mtp [notes-v1], qwen4-35b-a3b/vllm-fp8-mtp [code-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules vllm-openai-rocm:qwen4-gfx942-local /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c --served-model-name qwen4-35b-a3b --max-model-len 133120 --gpu-memory-utilization 0.90 --max-num-seqs 4 --seed 42 --language-model-only --no-enable-prefix-caching --cpu-offload-gb 0 --trust-remote-code --reasoning-parser qwen4 --speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}
```

**qwen4-35b-a3b/vllm-bf16 [notes-v1], qwen4-35b-a3b/vllm-bf16 [code-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules vllm-openai-rocm:qwen4-gfx942-local /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920 --served-model-name qwen4-35b-a3b --max-model-len 133120 --gpu-memory-utilization 0.90 --max-num-seqs 4 --seed 42 --language-model-only --no-enable-prefix-caching --cpu-offload-gb 0 --trust-remote-code --reasoning-parser qwen4
```

**qwen4-35b-a3b/llamacpp-q8_0 [code-v1], qwen4-35b-a3b/llamacpp-q8_0 [notes-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local -m /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3ef64303abd0e81681d257437fc35d1ab0d49519/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --alias qwen4-35b-a3b -ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --metrics --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0 --host 0.0.0.0 --port 8080
```

**qwen4-35b-a3b/llamacpp-bf16 [code-v1], qwen4-35b-a3b/llamacpp-bf16 [notes-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local -m /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3ef64303abd0e81681d257437fc35d1ab0d49519/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf --alias qwen4-35b-a3b -ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --metrics --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0 --host 0.0.0.0 --port 8080
```

</details>

## Datasets

- **notes-v1**, meeting notes: `suites/notes-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Read the notes above and write a long, detailed summary of their recurring themes."
- **code-v1**, source code (rich v15.0.0): `suites/code-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Review the code above. Identify the module that most needs refactoring and write the refactored version of its most complex function, as Python code."
- Prompt lengths: 512, 4k, 8k, 16k, 32k, 64k, 128k tokens. Temperature 0, seed 42, EOS ignored, prompt caching off. Numbers are medians of the timed requests.

## Findings

- **meeting notes, 128k prompt:** best prefill: **vLLM FP8** (33,738 tok/s); best decode: **vLLM FP8 + MTP** (304.2 tok/s); lowest TTFT: **vLLM FP8** (3.88 s).
- **meeting notes, 128k prompt, like-for-like setups only:** best decode **vLLM FP8** (202.4 tok/s).
- **source code (rich v15.0.0), 128k prompt:** best prefill: **vLLM FP8** (34,235 tok/s); best decode: **vLLM FP8 + MTP** (318.4 tok/s); lowest TTFT: **vLLM FP8** (3.83 s).
- **source code (rich v15.0.0), 128k prompt, like-for-like setups only:** best decode **vLLM FP8** (201.5 tok/s).
- **vLLM FP8 vs llama.cpp Q8_0, prefill, meeting notes:** 1.42x to 7.57x across prompt lengths (7.57x at 128k, 1.42x at 512).
- **vLLM FP8 vs llama.cpp Q8_0, decode, meeting notes:** 1.91x to 2.23x across prompt lengths (2.23x at 128k, 1.91x at 512).
- **vLLM FP8 vs llama.cpp Q8_0, prefill, source code (rich v15.0.0):** 1.49x to 7.78x across prompt lengths (7.78x at 128k, 1.49x at 512).
- **vLLM FP8 vs llama.cpp Q8_0, decode, source code (rich v15.0.0):** 1.91x to 2.22x across prompt lengths (2.22x at 128k, 1.91x at 512).
- **vLLM FP8 + MTP vs vLLM FP8, decode, meeting notes:** 1.41x to 1.63x across prompt lengths (1.50x at 128k, 1.49x at 512).
- **vLLM FP8 + MTP vs vLLM FP8, decode, source code (rich v15.0.0):** 1.50x to 1.79x across prompt lengths (1.58x at 128k, 1.59x at 512).

## Results

### meeting notes, `notes-v1`

| Setup | TTFT s @ 512 | TTFT s @ 32k | TTFT s @ 128k | Decode tok/s @ 512 | Decode tok/s @ 32k | Decode tok/s @ 128k | Prefill tok/s @ 128k |
|---|---|---|---|---|---|---|---|
| vLLM FP8 | 0.13 | 0.91 | 3.88 | 220.6 | 209.6 | 202.4 | 33,738 |
| vLLM FP8 + MTP ¹ | 0.12 | 0.93 | 4.06 | 329.6 | 308.2 | 304.2 | 32,305 |
| vLLM BF16 | 0.12 | 0.97 | 4.10 | 209.9 | 200.1 | 193.5 | 31,942 |
| llama.cpp Q8_0 (reused from `2026-12-04_qwen4-35b-a3b_mi300x_llamacpp`) | 0.18 | 5.66 | 29.40 | 115.3 | 102.3 | 90.6 | 4,459 |
| llama.cpp BF16 (reused from `2026-12-04_qwen4-35b-a3b_mi300x_llamacpp`) | 0.50 | 21.98 | 94.55 | 99.3 | 89.9 | 80.8 | 1,386 |

![notes-v1_prefill.png](charts/notes-v1_prefill.png)
![notes-v1_decode.png](charts/notes-v1_decode.png)
![notes-v1_ttft.png](charts/notes-v1_ttft.png)

### source code (rich v15.0.0), `code-v1`

| Setup | TTFT s @ 512 | TTFT s @ 32k | TTFT s @ 128k | Decode tok/s @ 512 | Decode tok/s @ 32k | Decode tok/s @ 128k | Prefill tok/s @ 128k |
|---|---|---|---|---|---|---|---|
| vLLM FP8 | 0.13 | 0.90 | 3.83 | 219.2 | 208.8 | 201.5 | 34,235 |
| vLLM FP8 + MTP ¹ | 0.12 | 0.92 | 4.00 | 348.3 | 358.4 | 318.4 | 32,761 |
| vLLM BF16 | 0.12 | 0.95 | 4.04 | 209.7 | 200.2 | 193.5 | 32,483 |
| llama.cpp Q8_0 | 0.19 | 5.73 | 29.80 | 114.9 | 102.5 | 90.7 | 4,398 |
| llama.cpp BF16 | 0.53 | 23.62 | 104.32 | 99.0 | 89.9 | 80.7 | 1,256 |

![code-v1_prefill.png](charts/code-v1_prefill.png)
![code-v1_decode.png](charts/code-v1_decode.png)
![code-v1_ttft.png](charts/code-v1_ttft.png)

![decode by dataset](charts/decode_by_suite.png)

Every measured column (GPU memory, KV size, CPU/RAM, GPU busy, bandwidth estimate, power, J/token) for every prompt length is in [matrix.csv](matrix.csv) and [results.yaml](results.yaml); per-request data is in `raw/`.

## Checks

| Setup | Dataset | Fully on GPU | Model memory after load GB | Load time s | Dataset checksum | Run |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b/vllm-fp8 | notes-v1 | PASS | 182.9 | 124 | OK | `20261204-070916` |
| qwen4-35b-a3b/vllm-fp8 | code-v1 | PASS | 182.9 | 124 | OK | `20261204-071249` |
| qwen4-35b-a3b/vllm-fp8-mtp | notes-v1 | PASS | 183.2 | 139 | OK | `20261204-071849` |
| qwen4-35b-a3b/vllm-fp8-mtp | code-v1 | PASS | 183.2 | 139 | OK | `20261204-072226` |
| qwen4-35b-a3b/vllm-bf16 | notes-v1 | PASS | 182.9 | 133 | OK | `20261204-073018` |
| qwen4-35b-a3b/vllm-bf16 | code-v1 | PASS | 182.9 | 130 | OK | `20261204-073408` |
| qwen4-35b-a3b/llamacpp-q8_0 | code-v1 | PASS | 64.2 | 12 | OK | `20261204-073850` |
| qwen4-35b-a3b/llamacpp-q8_0 | notes-v1 | PASS | 64.2 | 9 | OK | `20261204-054636` (reused) |
| qwen4-35b-a3b/llamacpp-bf16 | code-v1 | PASS | 116.2 | 18 | OK | `20261204-074525` |
| qwen4-35b-a3b/llamacpp-bf16 | notes-v1 | PASS | 116.2 | 21 | OK | `20261204-055306` (reused) |

## How to rerun

```
python -m bench run results/2026-12-04_qwen4-35b-a3b_mi300x_vllm/plan.yaml
```

Server images and build recipes are described in the runtime files named under Setups.

## Notes

<!-- notes: written by whoever ran the test; kept when the README is rebuilt -->
- Published as **v2.0** (2026-12-04). The shareable PDF report (10 pages) is in [report/](report/).
- **vLLM needs a rebuilt image:** the stock `vllm/vllm-openai-rocm:qwen4` ships kernels for gfx950 (MI350/MI355) only. This test uses vLLM PR #71659 (`gau-nernst/vllm` branch `qwen4-moe` at `a6e05c4`) compiled for gfx942; the recipe is in `runtimes/vllm/qwen4-gfx942/`. vLLM needs `--trust-remote-code` (Qwen4's chat encoder lives in the checkpoint) and `HF_MODULES_CACHE` pointing at a writable folder when the HF cache is mounted read-only.
- **MTP is not like-for-like:** speculative decoding speeds up decode by an amount that depends on how predictable the text is. Compare it only as a separate data point; its bandwidth estimate is not meaningful.
- **GPU memory for vLLM** is its up-front reservation (90% of GPU memory), not what it needs.
- The llama.cpp meeting-notes rows are the runs from `2026-12-04_qwen4-35b-a3b_mi300x_llamacpp` (same image and flags), not re-run; copies are in `raw/`.
- This folder was converted to the current results-folder format later; the files in `raw/` and every number are unchanged, and paths inside the run logs are the original ones. Machine-specific details (host name, unrelated containers, home-directory paths) were removed from `raw/`.
<!-- end notes -->
