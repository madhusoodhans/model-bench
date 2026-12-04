# Qwen4-35B-A3B on 1x MI300X: runtime x precision

Single-user speed and resource benchmark of Qwen4-35B-A3B on one AMD Instinct MI300X, with every weight resident in GPU memory.

**vLLM not included:** the only vLLM build with Qwen4 support (`vllm/vllm-openai-rocm:qwen4`, vLLM 0.35.0.dev0+g683f0b06) ships its GPU kernels for gfx950 (MI350/MI355) only; on this MI300X (gfx942) FP8 startup fails with `hipErrorInvalidImage` (BF16 uses the same kernels). FP8 is therefore not measured; llama.cpp has no FP8 format, so Q8_0 is the 8-bit point.

## Dataset

- **Source text:** `suites/filler.txt` from model-bench's frozen suite v1: 900,130 characters of synthetic meeting notes ("Note N: In the <team> meeting, <topic> was <action>. ... Attendance was X people and the session lasted Y minutes."), generated once with a fixed seed (20261125) and checksum-verified at the start of every run, so every model sees identical text.
- **Prompt at each context length:** one user message = `[session <random id>]` + the first k characters of the notes + the instruction *"Read the notes above and write a long, detailed summary of their recurring themes."* k is found by binary search with the server's own tokenizer and chat template so the templated prompt is within 4 tokens of the target (512, 4k, 8k, 16k, 32k, 64k, 128k).
- **Cache-proof:** the random session id at the very start of every prompt, plus prompt caching turned off, means no request reuses a previous request's KV cache; every prefill is computed from scratch.
- **Output:** exactly 256 generated tokens per request (end-of-sequence ignored), so decode is always measured over the same length.

## How this was benchmarked

- **Hardware:** 1x AMD Instinct MI300X (192 GB HBM3, 5.3 TB/s peak), 20 host CPU cores. Every other GPU service on the machine was stopped for the whole sweep (VRAM baseline ~4-9 GB).
- **Runtime:** llama.cpp build 12973 (official ubuntu-rocm-10.0 release binaries, HIP backend), one server per config in Docker, `-ngl 999 -fa on -c 133120 -np 1`, single slot, no speculative decoding / MTP.
- **Weights:** unsloth/Qwen4-35B-A3B-GGUF, revision 3ef64303 (pinned), Q8_0 and BF16.
- **Fully on GPU:** `--lazy-mode off --load-mode none --override-tensor per_layer_token_embd.weight=ROCm0,token_embd.weight=ROCm0`. Without these, llama.cpp keeps the 21.8 GB per-layer embedding table on the host and reads its rows from disk on demand. After every load a check aborts the run unless VRAM footprint >= 95% of the weight size and the server's own host RAM < 6 GB; both configs passed.
- **Requests:** OpenAI-compatible `/v1/chat/completions`, streaming, temperature 0, seed 42, thinking off (`enable_thinking: false`).
- **Repetitions:** per context length 1 warmup + 3 timed requests; tables show the median (spread between the 3 timed runs: at most 3% for prefill, 0.3% for decode).
- **Timing (client side, same for any runtime):** prefill tok/s = prompt tokens / time to first token; decode tok/s = (generated tokens - 1) / time from first to last token.
- **Resource sampling** every 0.2 s during each request: GPU VRAM, GPU busy % and memory-activity % (amdgpu sysfs), board power; server container CPU and anonymous RAM (cgroup v2); whole-host CPU (/proc/stat) and RAM (/proc/meminfo). Decode bandwidth is estimated as weight bytes read per token x decode tok/s.

Raw per-request data: `results/<config>/<run>/speed.json`; run environment, server flags and the GPU-residency check: `env.json` next to it.

## Verdict

- **Q8_0 is the better llama.cpp config on MI300X on every axis measured:** prefill 3.2-4.0x faster (4k-128k), decode 1.12-1.16x faster, 52 GB less VRAM, and less energy per token.
- Decode: Q8_0 115 -> 91 tok/s from 512 to 128k; BF16 99 -> 81. Both use only 9-18% of HBM bandwidth (est.), so decode is bound by kernel/launch overhead of the 256-expert MoE path, not memory.
- Prefill: Q8_0 peaks at 6,098 tok/s; BF16 stays ~1,386-1,508 tok/s at every length, i.e. llama.cpp's BF16 MoE expert matmuls on HIP are far less optimized than its Q8_0 ones (the reverse of dense Qwen3.8, where BF16 prefill was fastest).
- 128k prompt: time to first token 29 s (Q8_0) vs 95 s (BF16). KV cache for 128k is only 2.7 GB (10 full-attention layers), so long context costs little memory on this model.
- CPU is not a factor: the server uses ~1-2 cores (llama.cpp's busy-wait thread) at every length.

## Model and runtime stats

| | llama.cpp Q8_0 | llama.cpp BF16 |
|---|---|---|
| Runtime | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X |
| Weights | unsloth/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (60.0 GB) | unsloth/Qwen4-35B-A3B-GGUF Qwen4-35B-A3B-BF16-00001-of-00003.gguf (112.8 GB) |
| Weights on GPU (check) | PASS | PASS |
| VRAM after load (GB, model only) | 64.2 | 116.2 |
| Server host RAM after load (GB) | 1.5 | 1.6 |
| Load / startup time (s) | 9 | 21 |
| Est. weight bytes read per token (GB) | 5.2 | 9.7 |

Model: 35B-parameter MoE, 3B active (8 of 256 experts per token), 40 layers (10 full-attention, 30 linear-attention), hidden 2048, plus a 21.8 GB (Q8) per-layer embedding lookup table. llama.cpp reserves the full 133k-token KV cache at load, so measured VRAM is flat across contexts; the **KV @ ctx** column gives the KV cache that context actually needs (BF16, from the model config: 20 KiB/token).

## Matrix (per config x context)

| Config | Ctx | Prefill tok/s | Decode tok/s | TTFT s | VRAM total GB | VRAM model GB | KV @ ctx GB | Server RAM GB | Host RAM used GB | Server CPU (cores) | Host CPU % | GPU busy % | GPU mem activity % | Decode BW GB/s (% of 5.3 TB/s) | Power avg/max W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| llama.cpp Q8_0 | 512 | 2,779 | 115.3 | 0.18 | 68.6 | 64.3 | 0.01 | 2.3 | 27 | 1.89 | 16.5 | 90 | 8 | 599 (11%) | 399/430 | 3.75 |
| llama.cpp Q8_0 | 4k | 5,531 | 110.0 | 0.74 | 68.6 | 64.3 | 0.08 | 3.5 | 28 | 1.81 | 16.2 | 88 | 8 | 572 (11%) | 434/677 | 5.44 |
| llama.cpp Q8_0 | 8k | 5,973 | 108.5 | 1.37 | 68.6 | 64.3 | 0.17 | 5.2 | 30 | 1.86 | 16.3 | 90 | 8 | 564 (11%) | 474/684 | 7.06 |
| llama.cpp Q8_0 | 16k | 6,098 | 105.0 | 2.69 | 68.6 | 64.3 | 0.34 | 7.6 | 32 | 1.87 | 16.3 | 90 | 8 | 546 (10%) | 518/689 | 10.56 |
| llama.cpp Q8_0 | 32k | 5,794 | 102.3 | 5.66 | 68.6 | 64.3 | 0.67 | 10.3 | 35 | 1.87 | 16.4 | 91 | 9 | 532 (10%) | 576/702 | 18.50 |
| llama.cpp Q8_0 | 64k | 5,318 | 97.9 | 12.32 | 68.6 | 64.3 | 1.34 | 10.4 | 35 | 1.89 | 16.3 | 93 | 9 | 509 (10%) | 627/718 | 36.86 |
| llama.cpp Q8_0 | 128k | 4,459 | 90.6 | 29.40 | 68.6 | 64.3 | 2.68 | 9.6 | 34 | 1.92 | 16.4 | 95 | 8 | 472 (9%) | 669/727 | 84.32 |
| llama.cpp BF16 | 512 | 1,033 | 99.3 | 0.50 | 120.6 | 116.3 | 0.01 | 2.2 | 27 | 1.72 | 15.8 | 86 | 11 | 963 (18%) | 448/485 | 5.62 |
| llama.cpp BF16 | 4k | 1,434 | 95.7 | 2.86 | 120.6 | 116.3 | 0.08 | 3.5 | 28 | 1.45 | 14.4 | 79 | 8 | 928 (18%) | 415/482 | 9.10 |
| llama.cpp BF16 | 8k | 1,482 | 94.3 | 5.53 | 120.6 | 116.4 | 0.17 | 5.2 | 30 | 1.30 | 13.5 | 76 | 7 | 915 (17%) | 405/484 | 13.28 |
| llama.cpp BF16 | 16k | 1,508 | 91.7 | 10.87 | 120.6 | 116.4 | 0.34 | 7.6 | 32 | 1.20 | 12.9 | 73 | 6 | 889 (17%) | 395/483 | 21.37 |
| llama.cpp BF16 | 32k | 1,491 | 89.9 | 21.98 | 120.6 | 116.4 | 0.67 | 10.3 | 35 | 1.13 | 12.5 | 71 | 5 | 872 (16%) | 392/490 | 38.24 |
| llama.cpp BF16 | 64k | 1,466 | 86.4 | 44.71 | 120.6 | 116.4 | 1.34 | 10.4 | 35 | 1.08 | 12.2 | 71 | 5 | 839 (16%) | 400/503 | 74.55 |
| llama.cpp BF16 | 128k | 1,386 | 80.8 | 94.55 | 120.6 | 116.4 | 2.68 | 9.5 | 34 | 1.06 | 12.1 | 73 | 4 | 784 (15%) | 413/525 | 157.91 |

Notes: GPU and power figures are averaged over the whole request (prefill + decode). Decode bandwidth is estimated as weight bytes read per token x decode tok/s. Server RAM = anonymous memory of the server container (page cache excluded); it grows to ~10 GB at long context because llama.cpp keeps a host-RAM prompt cache and linear-attention context checkpoints (`--cache-ram`, default 8 GiB), not weights. Prefill is timed at the client (includes HTTP + first-token latency), so it reads ~5-20% below llama.cpp's own server-side prompt timing at short contexts. J/token = whole-request energy / generated tokens, so at long context it is dominated by prefill. Host RAM used = whole machine (other services included).

![prefill](../results/charts/prefill.png)
![decode](../results/charts/decode.png)
![ttft](../results/charts/ttft.png)

Raw: matrix.csv; per run: `results/qwen4-35b-a3b-llamacpp-q8_0/20261204-054636`, `results/qwen4-35b-a3b-llamacpp-bf16/20261204-055306`
