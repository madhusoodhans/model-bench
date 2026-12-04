# Qwen4-35B-A3B on 1x MI300X: v2.0 runtime x precision x dataset

Single-user speed/resource benchmark. Prefill tok/s = prompt tokens / time to first token; decode tok/s = (generated tokens - 1) / first-to-last-token time; both client-timed so every runtime is measured the same way. Median of timed requests per context. Datasets: **notes** = synthetic meeting notes, **code** = rich v15.0.0 source code.

> **vLLM FP8 + MTP is not like-for-like:** it uses speculative decoding (multi-token prediction), so its decode speed depends on how predictable the text is (draft acceptance). Compare it to the other setups only as a separate data point.

Runs marked *v1.0 run, reused* are the earlier llama.cpp meeting-notes measurements, not re-run in v2.

## Verdict

- **meeting notes, 128k context:** best prefill: **vLLM FP8** (33,738 tok/s); best decode: **vLLM FP8 + MTP** (304.2 tok/s); lowest TTFT: **vLLM FP8** (3.88 s).
  - excluding MTP (not like-for-like), best decode at 128k: **vLLM FP8** (202.4 tok/s).
- **source code (v15.0.0), 128k context:** best prefill: **vLLM FP8** (34,235 tok/s); best decode: **vLLM FP8 + MTP** (318.4 tok/s); lowest TTFT: **vLLM FP8** (3.83 s).
  - excluding MTP (not like-for-like), best decode at 128k: **vLLM FP8** (201.5 tok/s).
- **vLLM FP8 vs llama.cpp Q8_0, prefill, meeting notes:** 1.42x to 7.57x across contexts (7.57x at 128k, 1.42x at 512).
- **vLLM FP8 vs llama.cpp Q8_0, decode, meeting notes:** 1.91x to 2.23x across contexts (2.23x at 128k, 1.91x at 512).
- **MTP decode speedup vs vLLM FP8, meeting notes:** 1.41x to 1.63x across contexts (1.50x at 128k, 1.49x at 512); speculative decoding, not like-for-like.
- **vLLM FP8 vs llama.cpp Q8_0, prefill, source code (v15.0.0):** 1.49x to 7.78x across contexts (7.78x at 128k, 1.49x at 512).
- **vLLM FP8 vs llama.cpp Q8_0, decode, source code (v15.0.0):** 1.91x to 2.22x across contexts (2.22x at 128k, 1.91x at 512).
- **MTP decode speedup vs vLLM FP8, source code (v15.0.0):** 1.50x to 1.79x across contexts (1.58x at 128k, 1.59x at 512); speculative decoding, not like-for-like.
- **vLLM FP8** decode on code vs notes: 0.99x to 1.00x of the notes speed.
- **vLLM FP8 + MTP** decode on code vs notes: 1.03x to 1.16x of the notes speed.
- **vLLM BF16** decode on code vs notes: 1.00x to 1.00x of the notes speed.
- **llama.cpp Q8_0** decode on code vs notes: 1.00x to 1.00x of the notes speed.
- **llama.cpp BF16** decode on code vs notes: 1.00x to 1.00x of the notes speed.

## Per-run stats

| Setup | Dataset | Runtime | Weights GB | Fully on GPU | VRAM after load GB (model) | Load time s | Server RAM after load GB | Run |
|---|---|---|---|---|---|---|---|---|
| vLLM FP8 | notes | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 60.2 | PASS | 182.9 | 124 | 4.8 | `20261204-070916` |
| vLLM FP8 | code | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 60.2 | PASS | 182.9 | 124 | 4.8 | `20261204-071249-code-v1` |
| vLLM FP8 + MTP | notes | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 60.2 | PASS | 183.2 | 139 | 5.1 | `20261204-071849` |
| vLLM FP8 + MTP | code | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 60.2 | PASS | 183.2 | 139 | 5.1 | `20261204-072226-code-v1` |
| vLLM BF16 | notes | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 113.6 | PASS | 182.9 | 133 | 4.8 | `20261204-073018` |
| vLLM BF16 | code | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659 built for gfx942 on vllm/vllm-openai-rocm:qwen4), ROCm, AITER on, 1x MI300X | 113.6 | PASS | 182.9 | 130 | 4.8 | `20261204-073408-code-v1` |
| llama.cpp Q8_0 | notes | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X | 60.0 | PASS | 64.2 | 9 | 1.5 | `20261204-054636` (v1.0 run, reused) |
| llama.cpp Q8_0 | code | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X | 60.0 | PASS | 64.2 | 12 | 1.5 | `20261204-073850-code-v1` |
| llama.cpp BF16 | notes | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X | 112.8 | PASS | 116.2 | 21 | 1.6 | `20261204-055306` (v1.0 run, reused) |
| llama.cpp BF16 | code | llama.cpp build 12973 (59b716523, official ubuntu-rocm-10.0 release on server-rocm b12949 base), HIP, 1x MI300X | 112.8 | PASS | 116.2 | 18 | 1.6 | `20261204-074525-code-v1` |

## Matrix: meeting notes

| Setup | Ctx | Prefill tok/s | Decode tok/s | TTFT s | VRAM total GB | VRAM model GB | KV @ ctx GB | Server RAM GB | Host RAM GB | Server CPU cores | Host CPU % | GPU busy % | GPU mem act. % | Decode BW GB/s (% of 5.3 TB/s) | Power avg/max W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM FP8 | 128k | 33,738 | 202.4 | 3.88 | 191.3 | 187.0 | 2.68 | 4.9 | 65 | 2.03 | 16.9 | 95 | 18 | 1,761 (33%) | 675/753 | 13.75 |
| vLLM FP8 | 64k | 35,158 | 207.0 | 1.86 | 191.3 | 187.0 | 1.34 | 4.9 | 65 | 2.03 | 16.8 | 92 | 18 | 1,801 (34%) | 631/752 | 7.90 |
| vLLM FP8 | 32k | 36,163 | 209.6 | 0.91 | 191.3 | 187.0 | 0.67 | 4.9 | 65 | 2.04 | 16.8 | 89 | 19 | 1,823 (34%) | 582/749 | 5.02 |
| vLLM FP8 | 16k | 36,902 | 211.3 | 0.44 | 191.3 | 187.0 | 0.34 | 4.9 | 65 | 2.00 | 16.5 | 87 | 19 | 1,838 (35%) | 541/740 | 3.82 |
| vLLM FP8 | 8k | 35,978 | 212.1 | 0.23 | 189.1 | 184.8 | 0.17 | 4.9 | 65 | 1.99 | 16.5 | 86 | 19 | 1,845 (35%) | 514/670 | 3.22 |
| vLLM FP8 | 4k | 30,858 | 213.0 | 0.13 | 188.0 | 183.7 | 0.08 | 4.9 | 65 | 2.06 | 17.2 | 87 | 20 | 1,853 (35%) | 506/575 | 2.77 |
| vLLM FP8 | 512 | 3,951 | 220.6 | 0.13 | 187.3 | 183.0 | 0.01 | 4.9 | 65 | 2.03 | 16.9 | 85 | 20 | 1,919 (36%) | 480/539 | 2.67 |
| vLLM FP8 + MTP *(not like-for-like)* | 128k | 32,305 | 304.2 | 4.06 | 190.3 | 186.1 | 2.68 | 5.2 | 67 | 2.01 | 16.7 | 95 | 17 | 2,647 (50%) | 702/753 | 13.76 |
| vLLM FP8 + MTP *(not like-for-like)* | 64k | 33,811 | 305.0 | 1.94 | 190.3 | 186.1 | 1.34 | 5.2 | 67 | 2.03 | 16.7 | 91 | 18 | 2,653 (50%) | 673/752 | 7.38 |
| vLLM FP8 + MTP *(not like-for-like)* | 32k | 35,280 | 308.2 | 0.93 | 190.3 | 186.1 | 0.67 | 5.2 | 67 | 2.04 | 17.0 | 87 | 18 | 2,681 (51%) | 633/750 | 4.47 |
| vLLM FP8 + MTP *(not like-for-like)* | 16k | 36,733 | 298.2 | 0.45 | 190.3 | 186.1 | 0.34 | 5.2 | 66 | 2.01 | 16.7 | 84 | 19 | 2,594 (49%) | 596/740 | 3.27 |
| vLLM FP8 + MTP *(not like-for-like)* | 8k | 35,597 | 346.2 | 0.23 | 188.9 | 184.6 | 0.17 | 5.2 | 66 | 2.05 | 17.2 | 82 | 19 | 3,012 (57%) | 579/684 | 2.27 |
| vLLM FP8 + MTP *(not like-for-like)* | 4k | 31,777 | 329.4 | 0.13 | 188.1 | 183.8 | 0.08 | 5.2 | 66 | 1.99 | 16.6 | 82 | 20 | 2,866 (54%) | 562/627 | 2.20 |
| vLLM FP8 + MTP *(not like-for-like)* | 512 | 4,237 | 329.6 | 0.12 | 187.6 | 183.3 | 0.01 | 5.2 | 66 | 1.98 | 17.1 | 83 | 20 | 2,868 (54%) | 546/630 | 2.14 |
| vLLM BF16 | 128k | 31,942 | 193.5 | 4.10 | 191.3 | 187.1 | 2.68 | 4.8 | 99 | 1.01 | 11.9 | 95 | 18 | 1,877 (35%) | 681/753 | 14.93 |
| vLLM BF16 | 64k | 33,144 | 197.7 | 1.98 | 191.3 | 187.1 | 1.34 | 4.8 | 99 | 1.02 | 11.8 | 93 | 20 | 1,917 (36%) | 645/751 | 8.60 |
| vLLM BF16 | 32k | 33,902 | 200.1 | 0.97 | 191.3 | 187.1 | 0.67 | 4.8 | 99 | 1.01 | 12.0 | 90 | 21 | 1,941 (37%) | 602/749 | 5.66 |
| vLLM BF16 | 16k | 34,544 | 201.6 | 0.47 | 191.3 | 187.1 | 0.34 | 4.8 | 99 | 1.06 | 12.2 | 88 | 21 | 1,956 (37%) | 570/741 | 4.02 |
| vLLM BF16 | 8k | 33,599 | 202.3 | 0.24 | 189.1 | 184.9 | 0.17 | 4.8 | 99 | 1.04 | 12.2 | 87 | 22 | 1,962 (37%) | 544/675 | 3.41 |
| vLLM BF16 | 4k | 29,381 | 202.9 | 0.14 | 188.0 | 183.8 | 0.08 | 4.8 | 99 | 1.11 | 12.3 | 91 | 23 | 1,968 (37%) | 546/611 | 3.00 |
| vLLM BF16 | 512 | 4,157 | 209.9 | 0.12 | 187.3 | 183.0 | 0.01 | 4.8 | 99 | 1.07 | 12.3 | 88 | 23 | 2,036 (38%) | 526/577 | 2.90 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 128k | 4,459 | 90.6 | 29.40 | 68.6 | 64.3 | 2.68 | 9.6 | 34 | 1.92 | 16.4 | 95 | 8 | 472 (9%) | 669/727 | 84.32 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 64k | 5,318 | 97.9 | 12.32 | 68.6 | 64.3 | 1.34 | 10.4 | 35 | 1.89 | 16.3 | 93 | 9 | 509 (10%) | 627/718 | 36.86 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 32k | 5,794 | 102.3 | 5.66 | 68.6 | 64.3 | 0.67 | 10.3 | 35 | 1.87 | 16.4 | 91 | 9 | 532 (10%) | 576/702 | 18.50 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 16k | 6,098 | 105.0 | 2.69 | 68.6 | 64.3 | 0.34 | 7.6 | 32 | 1.87 | 16.3 | 90 | 8 | 546 (10%) | 518/689 | 10.56 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 8k | 5,973 | 108.5 | 1.37 | 68.6 | 64.3 | 0.17 | 5.2 | 30 | 1.86 | 16.3 | 90 | 8 | 564 (11%) | 474/684 | 7.06 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 4k | 5,531 | 110.0 | 0.74 | 68.6 | 64.3 | 0.08 | 3.5 | 28 | 1.81 | 16.2 | 88 | 8 | 572 (11%) | 434/677 | 5.44 |
| llama.cpp Q8_0 *(v1.0 run, reused)* | 512 | 2,779 | 115.3 | 0.18 | 68.6 | 64.3 | 0.01 | 2.3 | 27 | 1.89 | 16.5 | 90 | 8 | 599 (11%) | 399/430 | 3.75 |
| llama.cpp BF16 *(v1.0 run, reused)* | 128k | 1,386 | 80.8 | 94.55 | 120.6 | 116.4 | 2.68 | 9.5 | 34 | 1.06 | 12.1 | 73 | 4 | 784 (15%) | 413/525 | 157.91 |
| llama.cpp BF16 *(v1.0 run, reused)* | 64k | 1,466 | 86.4 | 44.71 | 120.6 | 116.4 | 1.34 | 10.4 | 35 | 1.08 | 12.2 | 71 | 5 | 839 (16%) | 400/503 | 74.55 |
| llama.cpp BF16 *(v1.0 run, reused)* | 32k | 1,491 | 89.9 | 21.98 | 120.6 | 116.4 | 0.67 | 10.3 | 35 | 1.13 | 12.5 | 71 | 5 | 872 (16%) | 392/490 | 38.24 |
| llama.cpp BF16 *(v1.0 run, reused)* | 16k | 1,508 | 91.7 | 10.87 | 120.6 | 116.4 | 0.34 | 7.6 | 32 | 1.20 | 12.9 | 73 | 6 | 889 (17%) | 395/483 | 21.37 |
| llama.cpp BF16 *(v1.0 run, reused)* | 8k | 1,482 | 94.3 | 5.53 | 120.6 | 116.4 | 0.17 | 5.2 | 30 | 1.30 | 13.5 | 76 | 7 | 915 (17%) | 405/484 | 13.28 |
| llama.cpp BF16 *(v1.0 run, reused)* | 4k | 1,434 | 95.7 | 2.86 | 120.6 | 116.3 | 0.08 | 3.5 | 28 | 1.45 | 14.4 | 79 | 8 | 928 (18%) | 415/482 | 9.10 |
| llama.cpp BF16 *(v1.0 run, reused)* | 512 | 1,033 | 99.3 | 0.50 | 120.6 | 116.3 | 0.01 | 2.2 | 27 | 1.72 | 15.8 | 86 | 11 | 963 (18%) | 448/485 | 5.62 |

![notes prefill](../results/charts/notes_prefill.png)
![notes decode](../results/charts/notes_decode.png)
![notes ttft](../results/charts/notes_ttft.png)

## Matrix: source code (v15.0.0)

| Setup | Ctx | Prefill tok/s | Decode tok/s | TTFT s | VRAM total GB | VRAM model GB | KV @ ctx GB | Server RAM GB | Host RAM GB | Server CPU cores | Host CPU % | GPU busy % | GPU mem act. % | Decode BW GB/s (% of 5.3 TB/s) | Power avg/max W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vLLM FP8 | 128k | 34,235 | 201.5 | 3.83 | 191.3 | 187.0 | 2.68 | 4.9 | 65 | 2.02 | 16.7 | 95 | 18 | 1,753 (33%) | 674/753 | 13.73 |
| vLLM FP8 | 64k | 35,494 | 206.3 | 1.85 | 191.3 | 187.0 | 1.34 | 4.9 | 65 | 2.02 | 17.0 | 92 | 19 | 1,795 (34%) | 630/752 | 7.90 |
| vLLM FP8 | 32k | 36,396 | 208.8 | 0.90 | 191.3 | 187.0 | 0.67 | 4.9 | 65 | 2.04 | 17.0 | 89 | 19 | 1,817 (34%) | 582/750 | 5.01 |
| vLLM FP8 | 16k | 36,591 | 210.3 | 0.45 | 191.3 | 187.0 | 0.34 | 4.9 | 65 | 2.01 | 16.7 | 87 | 19 | 1,830 (35%) | 541/738 | 3.82 |
| vLLM FP8 | 8k | 35,266 | 211.2 | 0.23 | 189.1 | 184.8 | 0.17 | 4.9 | 65 | 2.00 | 16.9 | 86 | 19 | 1,838 (35%) | 516/671 | 3.23 |
| vLLM FP8 | 4k | 30,941 | 211.6 | 0.13 | 188.0 | 183.7 | 0.08 | 4.9 | 65 | 2.07 | 17.2 | 88 | 20 | 1,841 (35%) | 507/574 | 2.78 |
| vLLM FP8 | 512 | 3,994 | 219.2 | 0.13 | 187.2 | 183.0 | 0.01 | 4.9 | 65 | 2.03 | 17.4 | 86 | 20 | 1,907 (36%) | 486/539 | 2.69 |
| vLLM FP8 + MTP *(not like-for-like)* | 128k | 32,761 | 318.4 | 4.00 | 190.3 | 186.0 | 2.68 | 5.2 | 67 | 2.02 | 16.8 | 95 | 17 | 2,770 (52%) | 705/752 | 13.25 |
| vLLM FP8 + MTP *(not like-for-like)* | 64k | 34,174 | 334.5 | 1.92 | 190.3 | 186.0 | 1.34 | 5.2 | 67 | 2.00 | 16.8 | 91 | 18 | 2,910 (55%) | 672/752 | 7.38 |
| vLLM FP8 + MTP *(not like-for-like)* | 32k | 35,510 | 358.4 | 0.92 | 190.3 | 186.0 | 0.67 | 5.2 | 67 | 1.96 | 16.4 | 87 | 18 | 3,118 (59%) | 632/749 | 4.46 |
| vLLM FP8 + MTP *(not like-for-like)* | 16k | 36,480 | 316.2 | 0.45 | 190.3 | 186.0 | 0.34 | 5.2 | 66 | 1.98 | 16.6 | 84 | 19 | 2,751 (52%) | 594/738 | 3.26 |
| vLLM FP8 + MTP *(not like-for-like)* | 8k | 34,960 | 356.9 | 0.23 | 188.8 | 184.5 | 0.17 | 5.2 | 67 | 2.03 | 17.3 | 81 | 19 | 3,105 (59%) | 579/681 | 2.27 |
| vLLM FP8 + MTP *(not like-for-like)* | 4k | 30,893 | 378.0 | 0.13 | 188.1 | 183.8 | 0.08 | 5.2 | 67 | 1.88 | 15.5 | 79 | 19 | 3,289 (62%) | 546/631 | 2.14 |
| vLLM FP8 + MTP *(not like-for-like)* | 512 | 4,230 | 348.3 | 0.12 | 187.6 | 183.3 | 0.01 | 5.2 | 67 | 1.99 | 16.5 | 80 | 19 | 3,031 (57%) | 540/629 | 2.18 |
| vLLM BF16 | 128k | 32,483 | 193.5 | 4.04 | 191.3 | 187.1 | 2.68 | 4.8 | 99 | 1.03 | 11.8 | 95 | 19 | 1,877 (35%) | 683/752 | 14.44 |
| vLLM BF16 | 64k | 33,606 | 197.8 | 1.95 | 191.3 | 187.1 | 1.34 | 4.8 | 99 | 1.01 | 11.8 | 93 | 20 | 1,919 (36%) | 643/752 | 8.56 |
| vLLM BF16 | 32k | 34,480 | 200.2 | 0.95 | 191.3 | 187.1 | 0.67 | 4.8 | 99 | 1.00 | 11.6 | 90 | 21 | 1,942 (37%) | 600/749 | 5.64 |
| vLLM BF16 | 16k | 34,629 | 201.7 | 0.47 | 191.3 | 187.1 | 0.34 | 4.8 | 99 | 1.05 | 11.9 | 88 | 21 | 1,957 (37%) | 566/741 | 3.99 |
| vLLM BF16 | 8k | 33,439 | 202.4 | 0.24 | 189.1 | 184.9 | 0.17 | 4.8 | 99 | 1.04 | 12.2 | 87 | 22 | 1,963 (37%) | 544/675 | 3.41 |
| vLLM BF16 | 4k | 29,099 | 202.8 | 0.14 | 188.0 | 183.7 | 0.08 | 4.8 | 99 | 1.11 | 12.0 | 91 | 24 | 1,967 (37%) | 549/615 | 3.01 |
| vLLM BF16 | 512 | 4,277 | 209.7 | 0.12 | 187.3 | 183.0 | 0.01 | 4.8 | 99 | 1.06 | 11.9 | 90 | 24 | 2,034 (38%) | 530/576 | 2.91 |
| llama.cpp Q8_0 | 128k | 4,398 | 90.7 | 29.80 | 68.6 | 64.3 | 2.68 | 9.6 | 34 | 1.92 | 16.4 | 95 | 8 | 472 (9%) | 672/728 | 85.80 |
| llama.cpp Q8_0 | 64k | 5,241 | 98.1 | 12.50 | 68.6 | 64.3 | 1.34 | 10.4 | 35 | 1.89 | 16.3 | 94 | 9 | 510 (10%) | 632/721 | 37.62 |
| llama.cpp Q8_0 | 32k | 5,715 | 102.5 | 5.73 | 68.6 | 64.3 | 0.67 | 10.4 | 35 | 1.85 | 16.2 | 91 | 9 | 533 (10%) | 575/708 | 18.90 |
| llama.cpp Q8_0 | 16k | 5,968 | 105.0 | 2.75 | 68.6 | 64.3 | 0.34 | 7.6 | 32 | 1.89 | 16.2 | 90 | 9 | 546 (10%) | 524/695 | 10.67 |
| llama.cpp Q8_0 | 8k | 5,808 | 108.4 | 1.41 | 68.6 | 64.3 | 0.17 | 5.2 | 30 | 1.87 | 16.2 | 89 | 9 | 564 (11%) | 479/689 | 7.13 |
| llama.cpp Q8_0 | 4k | 5,368 | 110.1 | 0.76 | 68.6 | 64.3 | 0.08 | 3.5 | 29 | 1.81 | 16.1 | 88 | 8 | 573 (11%) | 437/680 | 5.48 |
| llama.cpp Q8_0 | 512 | 2,679 | 114.9 | 0.19 | 68.6 | 64.3 | 0.01 | 2.3 | 28 | 1.75 | 15.9 | 85 | 7 | 598 (11%) | 389/418 | 3.96 |
| llama.cpp BF16 | 128k | 1,256 | 80.7 | 104.32 | 120.6 | 116.4 | 2.68 | 9.5 | 34 | 1.05 | 12.0 | 75 | 4 | 784 (15%) | 407/526 | 171.28 |
| llama.cpp BF16 | 64k | 1,330 | 86.2 | 49.29 | 120.6 | 116.4 | 1.34 | 10.4 | 35 | 1.08 | 12.2 | 74 | 4 | 837 (16%) | 394/502 | 80.75 |
| llama.cpp BF16 | 32k | 1,387 | 89.9 | 23.62 | 120.6 | 116.4 | 0.67 | 10.3 | 35 | 1.13 | 12.4 | 74 | 5 | 872 (16%) | 391/489 | 40.50 |
| llama.cpp BF16 | 16k | 1,382 | 91.5 | 11.85 | 120.6 | 116.4 | 0.34 | 7.6 | 33 | 1.19 | 12.7 | 76 | 6 | 887 (17%) | 392/480 | 22.72 |
| llama.cpp BF16 | 8k | 1,307 | 94.2 | 6.27 | 120.6 | 116.4 | 0.17 | 5.2 | 30 | 1.30 | 13.4 | 78 | 6 | 914 (17%) | 398/483 | 14.02 |
| llama.cpp BF16 | 4k | 1,281 | 95.4 | 3.20 | 120.6 | 116.3 | 0.08 | 3.5 | 29 | 1.41 | 13.9 | 80 | 8 | 925 (17%) | 410/483 | 9.64 |
| llama.cpp BF16 | 512 | 970 | 99.0 | 0.53 | 120.6 | 116.3 | 0.01 | 2.2 | 28 | 1.74 | 15.4 | 87 | 11 | 960 (18%) | 450/486 | 5.63 |

![code prefill](../results/charts/code_prefill.png)
![code decode](../results/charts/code_decode.png)
![code ttft](../results/charts/code_ttft.png)

## Decode: notes vs code

Speculative decoding (MTP) accepts more draft tokens on predictable text, so its decode speed can differ by dataset.

![decode notes vs code](../results/charts/decode_notes_vs_code.png)

Notes: GPU/power figures average the whole request (prefill + decode); J/token = request energy / generated tokens (prefill-dominated at long context). KV @ ctx is computed from the model config (20 KiB/token, BF16), not measured; runtimes reserve their own KV pools. Decode bandwidth = weight bytes read per token x decode tok/s. Raw data: matrix.csv and `speed.json` / `env.json` in each run dir.
