# Qwen4-35B-A3B on AMD MI300X: single-user benchmark, v2.0

Frozen 2026-12-04. Single-user speed and resource benchmark of Qwen4-35B-A3B on one AMD Instinct MI300X, every weight resident in GPU memory, prompt lengths 512 to 128k tokens. v2.0 adds vLLM (FP8, FP8 with multi-token prediction, BF16) and a second dataset, source code, next to the llama.cpp setups from v1.0.

**Result:** at 128k tokens on meeting notes, vLLM FP8 has the lowest time to first token, 3.9 s vs 29.4 s for llama.cpp Q8_0. Decode is 202 tokens/s for vLLM FP8, 304 with multi-token prediction (not like-for-like), 194 for vLLM BF16, 91 for llama.cpp Q8_0 and 81 for llama.cpp BF16. Source code gives the same picture (see the report).

## Contents

| Path | What it is |
| --- | --- |
| `report/Qwen4-35B-A3B_MI300X_single-user_report_v2.0.pdf` | The shareable report (10 pages) with introduction, test data, method, results matrix, graphs and verdict |
| `report/technical-report.md` | Generated technical summary with every measured column |
| `results/matrix.csv` | All numbers: one row per dataset, setup and prompt length (medians of 3 runs) |
| `results/charts/` | Prefill, decode and time-to-first-token charts for each dataset, plus decode notes vs code |
| `raw/mi300x/qwen4-35b-a3b/<setup>/<suite>/<run>/` | Per-request data (`speed.json`), environment, server flags and GPU-residency check (`env.json`), run log, run summary |

## What was tested

| | |
| --- | --- |
| Model | Qwen/Qwen4-35B-A3B (35B MoE, ~3B active per token), thinking off |
| Weights, vLLM | Qwen/Qwen4-35B-A3B-FP8 revision `4d35041fcd017a5608bd83bb65388757919d029c` (60.2 GB); Qwen/Qwen4-35B-A3B revision `849378c8db0d4537b7c6731738147378729d8920` for BF16 (113.6 GB) |
| Weights, llama.cpp | unsloth/Qwen4-35B-A3B-GGUF revision `3ef64303abd0e81681d257437fc35d1ab0d49519`: Q8_0 (60.0 GB), BF16 (112.8 GB) |
| Runtimes | vLLM 0.35.0.dev0+qwen4moe.a6e05c4 (PR #71659, built for gfx942 on top of `vllm/vllm-openai-rocm:qwen4`, ROCm, AITER on); llama.cpp build 12973 (commit `59b716523`), official ubuntu-rocm-10.0 release on the `server-rocm` b12949 image (same as v1.0) |
| Hardware | 1x AMD Instinct MI300X (192 GB HBM3), 20-core host; all other GPU services stopped during the runs |
| vLLM flags | `--trust-remote-code --reasoning-parser qwen4 --max-model-len 133120 --gpu-memory-utilization 0.90 --cpu-offload-gb 0 --no-enable-prefix-caching --language-model-only`, env `HF_MODULES_CACHE=/tmp/hf_modules` (read-only HF cache). The MTP row adds `--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}'` |
| llama.cpp flags | `-ngl 999 -fa on -c 133120 -np 1 --jinja --load-mode none --lazy-mode off --override-tensor per_layer_token_embd\.weight=ROCm0,token_embd\.weight=ROCm0` |
| Requests | streaming chat completions, temperature 0, seed 42, 256 output tokens (EOS ignored), prompt caching off |
| Repetitions | 1 warmup + 3 timed per prompt length; median reported |

Setups: vLLM FP8; vLLM FP8 + MTP (speculative decoding, 3 draft tokens, the recipe's setting); vLLM BF16; llama.cpp Q8_0; llama.cpp BF16.

Datasets:

- **notes:** synthetic meeting notes from the v1 suite (`suites/notes-v1/filler.txt`, 900,130 characters). The llama.cpp meeting-notes numbers are reused from the v1.0 runs (marked `reused_from_v1` in `matrix.csv`); they were not re-run in v2.0.
- **code:** Textualize/rich v15.0.0 (commit `6ac483cbea39cab124dfd3483bba70ffafb71050`, MIT), 76 files, 795,305 characters (`suites/code-v1/code-filler.txt`, sha256 `218642ee158c7ec5c7455ad61a1c9bc01cf041e216c6c626ec6e5c6e25889b55`). Instruction: "Review the code above. Identify the module that most needs refactoring and write the refactored version of its most complex function, as Python code."

Every run was checked for full GPU residency; all passed.

`--lazy-mode off` and `--override-tensor` matter for llama.cpp: without them it leaves Qwen4's 21.8 GB per-layer embedding table on the host and reads it from disk on demand.

## How to rerun

1. Build the vLLM image: run `runtimes/vllm/qwen4-gfx942/build.sh` inside `vllm/vllm-openai-rocm:qwen4` (about 3.5 min; it compiles the PR #71659 vLLM branch `gau-nernst/vllm` `qwen4-moe` at `a6e05c408bde49772c44f5de9280beb4370e8c02` for gfx942, which the stock image lacks). `run_build.sh` wraps that, and `Dockerfile` installs the resulting wheel over the stock image. The `src/` clone is not included.
2. Build the llama.cpp image: `docker build -t ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local runtimes/llamacpp/b12973-rocm` (the Dockerfile expects the extracted `llama-b12973-bin-ubuntu-rocm-10.0-x64` release in `llama-b12973/` next to it, and the `server-rocm` b12949 image as its base).
3. `python -m bench sweep studies/qwen4-35b-a3b-mi300x/v2.0/study.yaml --hardware mi300x` drives the whole sweep: downloads the pinned weights, runs a smoke test and then the notes and code suites for each setup, deletes each model after use, and writes the report to `results/reports/`. The llama.cpp meeting-notes rows are taken from `v1.0/raw/`.
4. To rebuild this folder's numbers from its raw data without a GPU: `python -m bench report studies/qwen4-35b-a3b-mi300x/v2.0/study.yaml --root studies/qwen4-35b-a3b-mi300x/v2.0/raw`. (The rebuilt `matrix.csv` names the column `reused_from` instead of `reused_from_v1` and charts `notes-v1_*.png` instead of `notes_*.png`.)

The text files in `suites/notes-v1/` and `suites/code-v1/` are checksum-verified against their `suite.json` at every run start.

## Known limits

- **vLLM needs a rebuilt image:** the stock `vllm/vllm-openai-rocm:qwen4` ships its kernels for gfx950 (MI350/MI355) only; on MI300X (gfx942) it fails with `hipErrorInvalidImage`. v2.0 uses the PR #71659 build described above.
- **MTP is not like-for-like:** speculative decoding speeds up decode by an amount that depends on how predictable the text is (draft acceptance). Compare it only as a separate data point.
- **VRAM column for vLLM** shows its up-front reservation (90% of GPU memory), not what it needs.
- **MTP bandwidth estimate is not meaningful:** weights are read once per verification step, not once per accepted token.
- **No FP8 for llama.cpp:** it has no FP8 format; Q8_0 is its 8-bit point.
- Single user only; speed and resource use only, no quality scoring.

All commands in "How to rerun" run from the repository root. The benchmark code lives there, not in this folder. In the repository's 2026-12 restructure, the raw run folders were moved to the `raw/<hardware>/<model>/<setup>/<suite>/<run>/` layout and the code was reorganised; file contents and every number are unchanged (`python -m bench report` rebuilds this `matrix.csv` exactly from `raw/`). Paths written inside the run logs are the original ones.

`MANIFEST.sha256` lists a checksum for every file in this folder. Machine-specific details (host name, unrelated containers, home-directory paths) were removed from `raw/`.
