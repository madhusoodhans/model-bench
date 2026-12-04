# Qwen4-35B-A3B on 1x MI300X, llama.cpp Q8_0 vs BF16

Run 2026-12-04 · by madhusoodhans · model-bench commit not recorded (older runs)

First Qwen4 benchmark on MI300X (published as v1.0). llama.cpp Q8_0 beats BF16 on every measure: at 128k tokens the first token arrives after 29 s vs 95 s, decode is 91 vs 81 tokens/s, GPU memory is 64 vs 116 GB.

## Machine

- **1x AMD Instinct MI300X** (`hardware/mi300x.yaml`): amd gfx942, 192 GB memory, peak bandwidth 5,300 GB/s

## Model

- **Qwen4-35B-A3B** (`models/qwen4-35b-a3b.yaml`): Qwen/Qwen4-35B-A3B, MoE, 35B total, ~3B active per token (8 of 256 experts)

## Setups

| Setup | Runtime | Weights | Precision |
|---|---|---|---|
| llama.cpp Q8_0 (`setups/qwen4-35b-a3b/llamacpp-q8_0.yaml`) | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP | unsloth/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf @ `3ef64303` (60.0 GB) | Q8_0 |
| llama.cpp BF16 (`setups/qwen4-35b-a3b/llamacpp-bf16.yaml`) | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP | unsloth/Qwen4-35B-A3B-GGUF/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf @ `3ef64303` (112.8 GB) | BF16 |

<details><summary>Exact server commands</summary>

**qwen4-35b-a3b/llamacpp-q8_0 [notes-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local -m /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3ef64303abd0e81681d257437fc35d1ab0d49519/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf --alias qwen4-35b-a3b -ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --metrics --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0 --host 0.0.0.0 --port 8080
```

**qwen4-35b-a3b/llamacpp-bf16 [notes-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local -m /root/.cache/huggingface/hub/models--unsloth--Qwen4-35B-A3B-GGUF/snapshots/3ef64303abd0e81681d257437fc35d1ab0d49519/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf --alias qwen4-35b-a3b -ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --metrics --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0 --host 0.0.0.0 --port 8080
```

</details>

## Datasets

- **notes-v1**, meeting notes: `suites/notes-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Read the notes above and write a long, detailed summary of their recurring themes."
- Prompt lengths: 512, 4k, 8k, 16k, 32k, 64k, 128k tokens. Temperature 0, seed 42, EOS ignored, prompt caching off. Numbers are medians of the timed requests.

## Findings

- **meeting notes, 128k prompt:** best prefill: **llama.cpp Q8_0** (4,459 tok/s); best decode: **llama.cpp Q8_0** (90.6 tok/s); lowest TTFT: **llama.cpp Q8_0** (29.40 s).
- **llama.cpp Q8_0 vs llama.cpp BF16, prefill, meeting notes:** 2.69x to 4.04x across prompt lengths (3.22x at 128k, 2.69x at 512).
- **llama.cpp Q8_0 vs llama.cpp BF16, decode, meeting notes:** 1.12x to 1.16x across prompt lengths (1.12x at 128k, 1.16x at 512).

## Results

### meeting notes, `notes-v1`

| Setup | TTFT s @ 512 | TTFT s @ 32k | TTFT s @ 128k | Decode tok/s @ 512 | Decode tok/s @ 32k | Decode tok/s @ 128k | Prefill tok/s @ 128k |
|---|---|---|---|---|---|---|---|
| llama.cpp Q8_0 | 0.18 | 5.66 | 29.40 | 115.3 | 102.3 | 90.6 | 4,459 |
| llama.cpp BF16 | 0.50 | 21.98 | 94.55 | 99.3 | 89.9 | 80.8 | 1,386 |

![notes-v1_prefill.png](charts/notes-v1_prefill.png)
![notes-v1_decode.png](charts/notes-v1_decode.png)
![notes-v1_ttft.png](charts/notes-v1_ttft.png)

Every measured column (GPU memory, KV size, CPU/RAM, GPU busy, bandwidth estimate, power, J/token) for every prompt length is in [matrix.csv](matrix.csv) and [results.yaml](results.yaml); per-request data is in `raw/`.

## Checks

| Setup | Dataset | Fully on GPU | Model memory after load GB | Load time s | Dataset checksum | Run |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b/llamacpp-q8_0 | notes-v1 | PASS | 64.2 | 9 | OK | `20261204-054636` |
| qwen4-35b-a3b/llamacpp-bf16 | notes-v1 | PASS | 116.2 | 21 | OK | `20261204-055306` |

## How to rerun

```
python -m bench run results/2026-12-04_qwen4-35b-a3b_mi300x_llamacpp/plan.yaml
```

Server images and build recipes are described in the runtime files named under Setups.

## Notes

<!-- notes: written by whoever ran the test; kept when the README is rebuilt -->
- Published as **v1.0** (2026-12-04). The shareable PDF report is in [report/](report/).
- **No vLLM in this test:** the only vLLM image with Qwen4 support (`vllm/vllm-openai-rocm:qwen4`) ships kernels for gfx950 (MI350/MI355) only; on MI300X (gfx942) it fails with `hipErrorInvalidImage`. The startup log is in [evidence/](evidence/). vLLM was added in the follow-up test `2026-12-04_qwen4-35b-a3b_mi300x_vllm` with a gfx942 build.
- **No FP8:** llama.cpp has no FP8 format; Q8_0 is its 8-bit point.
- `--lazy-mode off` and `--override-tensor` matter: without them llama.cpp leaves Qwen4's 21.8 GB per-layer embedding table on the host and reads it from disk on demand.
- Qwen4 support in llama.cpp was one day old (build 12973) when this ran.
- This folder was converted to the current results-folder format later; the files in `raw/` and every number are unchanged, and paths inside the run logs are the original ones. Machine-specific details (host name, unrelated containers, home-directory paths) were removed from `raw/`.
<!-- end notes -->
