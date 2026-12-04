# model-bench

A single-user speed benchmark for LLM servers that speak the OpenAI chat API (vLLM, llama.cpp and others), run in Docker on AMD GPUs. It starts the server, sends prompts from 512 to 128k tokens, and records prefill and decode speed, time to first token, GPU memory, power and CPU/RAM use. It also checks that every weight is in GPU memory before it measures anything.

The published results so far are for **Qwen4-35B-A3B on one AMD Instinct MI300X**:

| Release | Setups | Datasets |
| --- | --- | --- |
| [v1.0](releases/v1.0/) | llama.cpp Q8_0, llama.cpp BF16 | meeting notes |
| [v2.0](releases/v2.0/) | vLLM FP8, vLLM FP8 + MTP, vLLM BF16, llama.cpp Q8_0, llama.cpp BF16 | meeting notes, source code |

v2.0 includes the v1.0 setups, so start there.

## Results (v2.0)

Meeting notes dataset, one user, medians of 3 timed runs, 256 output tokens:

| Setup | Time to first token, 512 / 32k / 128k | Decode tokens/s, 512 / 128k | Prefill tokens/s @ 128k |
| --- | --- | --- | --- |
| vLLM FP8 | 0.13 s / 0.91 s / **3.9 s** | 221 / **202** | 33,738 |
| vLLM FP8 + MTP ¹ | 0.12 s / 0.93 s / 4.1 s | 330 / 304 | 32,305 |
| vLLM BF16 | 0.12 s / 0.97 s / 4.1 s | 210 / 194 | 31,942 |
| llama.cpp Q8_0 | 0.18 s / 5.7 s / 29.4 s | 115 / 91 | 4,459 |
| llama.cpp BF16 | 0.50 s / 22.0 s / 94.5 s | 99 / 81 | 1,386 |

¹ Speculative decoding with multi-token prediction (3 draft tokens). Its speed depends on how predictable the text is, so it is not a like-for-like comparison with the other rows.

- **vLLM is the faster runtime on MI300X.** At 128k tokens it reaches the first token about 7.5x sooner than llama.cpp Q8_0 and decodes about 2x faster.
- **On vLLM, FP8 is only slightly faster than BF16** (202 vs 194 tokens/s at 128k) and needs about half the weight memory (60 vs 114 GB).
- **On llama.cpp, Q8_0 beats BF16 everywhere:** prefill is 3 to 4x faster, decode about 1.15x.
- **The code dataset gives the same speeds**, except MTP, which gains 3 to 16% on code.

![Decode speed by prompt length, meeting notes](releases/v2.0/results/charts/notes_decode.png)

Each release folder holds the shareable PDF report, `results/matrix.csv` with every measured column, the charts, and the raw per-request data for every run.

## Repository layout

| Path | What it is |
| --- | --- |
| `bench.py` | The benchmark: starts the server container, checks GPU residency, runs the prompt-length sweep, writes `results/<profile>/<run>/` |
| `models/` | Server profiles (one JSON per setup) and `qwen4_sweep_profiles.py`, which generates them |
| `suites/` | Frozen prompt texts: `v1.json` + `filler.txt` (meeting notes), `code-v1.json` + `code-filler.txt` (source code) |
| `run_v1.sh`, `run_v2.sh` | End-to-end sweeps that reproduce v1.0 and v2.0: download pinned weights, smoke test, full run, delete weights, build the report |
| `scripts/` | Report generators (`qwen4_report.py` for v1.0, `qwen4_report_v2.py` for v2.0), the code-text builder, a Hugging Face cache cleaner |
| `runtimes/` | Image recipes: llama.cpp build 12973 and vLLM built for gfx942 (MI300X) |
| `releases/` | The published results |
| `results/` | Output of your own runs (not tracked by git) |

## Requirements

- Linux with an AMD Instinct GPU, ROCm and Docker. GPU metrics are read from `/sys/class/drm`, so other vendors will run but report no VRAM or power.
- Python 3.10+ with `pip install -r requirements.txt`.
- Disk for one model at a time (up to ~115 GB for BF16). The sweep scripts delete each model after its runs.
- Weights go to the host Hugging Face cache, `$HF_CACHE` (default `~/.cache/huggingface`), which is mounted read-only into the server container.

## Quick start

1. Build the runtime image you need:
   - **llama.cpp:** put the extracted `llama-b12973-bin-ubuntu-rocm-10.0-x64` release in `runtimes/llamacpp-b12973/llama-b12973/`, then `docker build -t ghcr.io/ggml-org/llama.cpp:server-rocm-b12973-local runtimes/llamacpp-b12973`.
   - **vLLM:** the stock `vllm/vllm-openai-rocm:qwen4` image only has kernels for gfx950 (MI350/MI355). Clone vLLM PR #71659 into `runtimes/vllm-qwen4-gfx942/src` and run `runtimes/vllm-qwen4-gfx942/run_build.sh` (about 3.5 min), then `docker build -t vllm-openai-rocm:qwen4-gfx942-local runtimes/vllm-qwen4-gfx942`. The comments in `run_build.sh` give the exact clone command.
2. Download the weights (the sweep scripts do this for you at pinned revisions).
3. Run a smoke test, then the full sweep:

```bash
python bench.py run --profile models/qwen4-35b-a3b-vllm-fp8.json --smoke
python bench.py run --profile models/qwen4-35b-a3b-vllm-fp8.json --contexts 512,4096,8192,16384,32768,65536,131072
python bench.py run --profile models/qwen4-35b-a3b-vllm-fp8.json --contexts 512,4096,8192,16384,32768,65536,131072 \
    --speed-suite suites/code-v1.json
python scripts/qwen4_report_v2.py   # -> results/qwen4-v2/{REPORT.md,matrix.csv,charts/}
```

Or run a whole release end to end with `./run_v2.sh` (or `./run_v1.sh`). Progress goes to `results/qwen4-v2/STATUS.md`.

## How a run works

1. **Frozen inputs.** The prompt texts are checksum-verified at start, so every setup reads exactly the same text. Never regenerate the files in `suites/`.
2. **Server start.** Containers listed in the profile's `stop_containers` are stopped, the server container starts, and `bench.py` waits for `/health`.
3. **GPU-residency check.** VRAM used by the server must be at least 95% of the weight size, and the server process must hold little host RAM (`max_host_anon_gb`, default 6 GB). A profile with `require_gpu_resident` aborts if the check fails. This catches runtimes that quietly leave tensors in host memory. llama.cpp does this with Qwen4's 21.8 GB per-layer embedding table unless it gets `--lazy-mode off` and `--override-tensor ...=ROCm0`.
4. **Sweep.** For each prompt length, the filler text is cut so the templated prompt is the largest that fits the target (exact token counts come from the server's `/tokenize`). A random session tag at the top defeats prefix caching, which is also turned off on the server. There is 1 warmup and 3 timed streaming requests: temperature 0, seed 42, thinking off, 256 output tokens with EOS ignored.
5. **Sampling.** While each request runs, `bench.py` samples VRAM, board power, GPU busy %, GPU memory activity, and server and host CPU and RAM every 0.2 s.
6. **Output.** `env.json` (server flags, versions, residency check), `speed.json` (every request), `summary.json` (medians), `run.log`. Paused containers are restarted one at a time.

Prefill and decode speed are measured at the client. Prefill is prompt tokens divided by time to first token. Decode is (output tokens - 1) divided by the time after the first token.

## Adding a model or setup

Add an entry to `CONFIGS` in `models/qwen4_sweep_profiles.py`, or write a profile JSON by hand on the same pattern. Then run `python models/qwen4_sweep_profiles.py` and benchmark the new profile. A profile holds:

- `server.image`, `server.args`, `server.docker_args`: how to start the container. `${HF_CACHE}` is expanded.
- `port`, `served_model`, `health_path`.
- `extra_body`: per-model request extras, such as `chat_template_kwargs.enable_thinking=false`.
- `weights_gb`, `require_gpu_resident`, `max_host_anon_gb`: the GPU-residency check.
- `active_weight_gb_per_token`: optional, used to estimate decode memory bandwidth.

## Known limits

- Single user only: no concurrency sweep and no quality scoring in these releases.
- vLLM's VRAM figure is its up-front reservation (90% of GPU memory), not what the model needs.
- The bandwidth estimate does not apply to MTP rows, because weights are read once per verification step, not once per token.
- llama.cpp has no FP8 format, so Q8_0 is its 8-bit setup.
- The llama.cpp meeting-notes numbers in v2.0 are reused from the v1.0 runs, which used the same image and flags.

## Credits

- `suites/v1.json` contains prompts from pratikgx/inkling-2-mini-m5-pro-mac-mini-bench (CC BY 4.0, Pratik Gandhi). The request protocol (temperature 0, seed 42, 256 output tokens, 1 warmup + 3 timed runs) also follows that benchmark. The speed runs use the suite's speed settings and `suites/filler.txt`, which was written for this project.
- `suites/code-filler.txt` is the `rich/` package of [Textualize/rich](https://github.com/Textualize/rich) v15.0.0 (MIT), built by `scripts/build_code_v1.py`. The license text is included at the end of the file.

## License

MIT, see [LICENSE](LICENSE). Third-party material keeps its own license: `suites/v1.json` prompts are CC BY 4.0 and `suites/code-filler.txt` is MIT (rich), as noted under Credits.
