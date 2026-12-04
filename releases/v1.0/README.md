# Qwen4-35B-A3B on AMD MI300X: single-user benchmark, v1.0

Frozen 2026-12-04. Single-user speed and resource benchmark of Qwen4-35B-A3B on one AMD Instinct MI300X, every weight resident in GPU memory, prompt lengths 512 to 128k tokens.

**Result:** llama.cpp Q8_0 beats BF16 on every measure. At 128k tokens, time to first token is 29 s vs 95 s; decode is 91 vs 81 tokens/s; GPU memory is 64 vs 116 GB.

## Contents

| Path | What it is |
| --- | --- |
| `report/Qwen4-35B-A3B_MI300X_single-user_report_v1.0.pdf` | The shareable report: introduction, test data, method, results matrix, graphs, verdict |
| `report/technical-report.md` | Generated technical summary with every measured column |
| `results/matrix.csv` | All numbers: one row per setup and prompt length (medians of 3 runs) |
| `results/charts/` | Prefill, decode and time-to-first-token charts |
| `raw/<setup>/<run>/` | Per-request data (`speed.json`), environment, server flags and GPU-residency check (`env.json`), run log |
| `evidence/vllm-gfx950-only/` | Startup log showing why vLLM could not be tested on MI300X |

## What was tested

| | |
| --- | --- |
| Model | Qwen/Qwen4-35B-A3B (35B MoE, ~3B active per token), thinking off |
| Weights | unsloth/Qwen4-35B-A3B-GGUF, revision `3ef64303abd0e81681d257437fc35d1ab0d49519`: Q8_0 (60.0 GB), BF16 (112.8 GB) |
| Runtime | llama.cpp build 12973 (commit `59b716523`), official ubuntu-rocm-10.0 release binaries on the `server-rocm` b12949 image |
| Hardware | 1x AMD Instinct MI300X (192 GB HBM3), 20-core host; all other GPU services stopped during the runs |
| Server flags | `-ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0` |
| Requests | streaming chat completions, temperature 0, seed 42, 256 output tokens (EOS ignored), prompt caching off |
| Repetitions | 1 warmup + 3 timed per prompt length; median reported |

`--lazy-mode off` and `--override-tensor` matter: without them llama.cpp leaves Qwen4's 21.8 GB per-layer embedding table on the host and reads it from disk on demand.

## How to rerun

1. Build the llama.cpp image: `docker build -t ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local runtimes/llamacpp-b12973` (the Dockerfile expects the extracted `llama-b12973-bin-ubuntu-rocm-10.0-x64` release next to it, and the `server-rocm` b12949 image as its base).
2. Download the weights at the pinned revision.
3. `python bench.py run --profile models/qwen4-35b-a3b-llamacpp-q8_0.json --contexts 512,4096,8192,16384,32768,65536,131072`, then the same for BF16.
4. `python scripts/qwen4_report.py` rebuilds the matrix and charts.

`run_v1.sh` does steps 2 to 4 end to end. `suites/filler.txt` is checksum-verified against `suites/v1.json` at every run start.

## Known limits

- **No vLLM:** the only vLLM build with Qwen4 support (`vllm/vllm-openai-rocm:qwen4`, digest `sha256:f0b1907a…`) ships its compiled kernels for gfx950 (MI350/MI355) only; on MI300X (gfx942) it fails with `hipErrorInvalidImage`. Planned for v2.0.
- **No FP8:** llama.cpp has no FP8 format; Q8_0 is the 8-bit point.
- Single user only; speed only, no quality scoring; Qwen4 support in llama.cpp was one day old.

All paths in "How to rerun" are relative to the repository root. The benchmark code is kept once at the root of the repository, not copied into this folder; a run of these results used the same code minus the later `--speed-suite` option.

`MANIFEST.sha256` lists a checksum for every file in this folder. Machine-specific details (host name, unrelated containers, home-directory paths) were removed from `raw/`.
