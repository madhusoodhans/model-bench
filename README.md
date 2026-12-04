# model-bench

A single-user speed benchmark for LLM servers that speak the OpenAI chat API, such as vLLM, llama.cpp and MLX. It starts the server, sends prompts from 512 to 128k tokens, and records prefill and decode speed, time to first token, GPU memory, power and CPU/RAM use. On GPUs with their own memory, it first checks that every weight is in GPU memory.

It is built to compare many models across many machines: AMD and NVIDIA GPUs, Apple silicon Macs and others. Each machine, server build, model and dataset is described once in a small YAML file, and every result records exactly which ones it used.

## Published results

| Study | Hardware | Model | Latest |
| --- | --- | --- | --- |
| [qwen4-35b-a3b-mi300x](studies/qwen4-35b-a3b-mi300x/) | 1x AMD Instinct MI300X | Qwen4-35B-A3B | [v2.0](studies/qwen4-35b-a3b-mi300x/v2.0/): vLLM FP8 / FP8 + MTP / BF16 vs llama.cpp Q8_0 / BF16 |

[`index.csv`](index.csv) has every published number in one table: one row per study, hardware, model, setup, dataset and prompt length.

Highlights from Qwen4-35B-A3B on MI300X (meeting notes, one user, medians of 3 runs):

| Setup | Time to first token, 512 / 32k / 128k | Decode tokens/s, 512 / 128k | Prefill tokens/s @ 128k |
| --- | --- | --- | --- |
| vLLM FP8 | 0.13 s / 0.91 s / **3.9 s** | 221 / **202** | 33,738 |
| vLLM FP8 + MTP ¹ | 0.12 s / 0.93 s / 4.1 s | 330 / 304 | 32,305 |
| vLLM BF16 | 0.12 s / 0.97 s / 4.1 s | 210 / 194 | 31,942 |
| llama.cpp Q8_0 | 0.18 s / 5.7 s / 29.4 s | 115 / 91 | 4,459 |
| llama.cpp BF16 | 0.50 s / 22.0 s / 94.5 s | 99 / 81 | 1,386 |

¹ Speculative decoding with multi-token prediction (3 draft tokens). Its speed depends on how predictable the text is, so it is not a like-for-like comparison with the other rows.

![Decode speed by prompt length, meeting notes](studies/qwen4-35b-a3b-mi300x/v2.0/results/charts/notes_decode.png)

## How it is organised

A benchmark run combines four parts, each described in its own YAML file:

| Folder | One file per | Holds |
| --- | --- | --- |
| `hardware/` | machine type | vendor (picks the metrics backend), GPU arch, memory, peak bandwidth, Docker GPU flags |
| `runtimes/<engine>/` | server build | Docker image or native command, version, default flags, port; which vendor/arch it runs on |
| `models/` | model | pinned weight sets (repo, revision, size), model-specific flags per engine, request extras such as thinking off |
| `suites/<name>/` | dataset | frozen prompt text plus its checksum, prompt lengths, output length, repetitions |

A **setup** (`setups/<model>/<name>.yaml`) picks a model, one of its weight sets and a runtime, plus any extra flags. A **study** (`studies/<name>/v<version>/study.yaml`) lists the setups, datasets and hardware to compare. Once released, a study version is frozen with its raw data.

```
bench/            the harness (python -m bench ...)
  metrics/        GPU metrics per vendor: amd, nvidia, apple, none
hardware/         mi300x.yaml; templates/ for NVIDIA H100 and Apple M4 Max
runtimes/         vllm/qwen4-gfx942.yaml, llamacpp/b12973-rocm.yaml (+ build recipes);
                  templates/ for vLLM CUDA, llama.cpp CUDA and Metal, MLX, external servers
models/           qwen4-35b-a3b.yaml
setups/           qwen4-35b-a3b/{vllm-fp8, vllm-fp8-mtp, vllm-bf16, llamacpp-q8_0, llamacpp-bf16}.yaml
suites/           notes-v1/ (meeting notes), code-v1/ (rich source code)
studies/          <study>/v<version>/: study.yaml, report/, results/, raw/, MANIFEST.sha256
results/          your own runs, not tracked by git:
                  results/<hardware>/<model>/<setup>/<suite>/<run-id>/
index.csv         every published number, rebuilt by `python -m bench index`
local.yaml        this machine's settings, not tracked (copy local.example.yaml)
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp local.example.yaml local.yaml   # set hardware, HF cache, port
```

Weights are downloaded into the Hugging Face cache set in `local.yaml` (default `~/.cache/huggingface`). Downloads use the `hf` CLI if it is installed, otherwise a throwaway container.

| Machine | Server launch | What you need |
| --- | --- | --- |
| AMD (ROCm) | Docker | Docker; GPU metrics come from the amdgpu sysfs files |
| NVIDIA | Docker | Docker with the NVIDIA Container Toolkit; `pip install nvidia-ml-py` for faster metrics (otherwise `nvidia-smi`) |
| Apple silicon | native process | the server installed natively (for example `brew install llama.cpp` or `pip install mlx-lm`). GPU power and busy % need passwordless `sudo powermetrics`; without it they stay empty |
| Anything else | external | a server you start yourself; only speed is measured |

Servers that require an API key (oMLX, LM Studio ...): set `MB_API_KEY` in the environment and every request sends `Authorization: Bearer $MB_API_KEY`. A setup can set `served_model` when the server exposes the model under its own name instead of the model's `alias`.

## Running

```bash
python -m bench show  --setup qwen4-35b-a3b/vllm-fp8           # resolved server command; starts nothing
python -m bench weights get --setup qwen4-35b-a3b/vllm-fp8
python -m bench run   --setup qwen4-35b-a3b/vllm-fp8 --smoke   # one 512-token request: checks the setup
python -m bench run   --setup qwen4-35b-a3b/vllm-fp8 --suite code-v1
python -m bench sweep studies/qwen4-35b-a3b-mi300x/v2.0/study.yaml   # this machine's share of a study, then the report
python -m bench report studies/qwen4-35b-a3b-mi300x/v2.0/study.yaml  # -> results/reports/<study>/v<version>/
python -m bench release studies/<study>/v<version>/study.yaml        # freeze runs + report into the study folder
python -m bench index                                               # rebuild index.csv
```

`--hardware` defaults to the value in `local.yaml`. Runs that combine a runtime and hardware that don't fit together, such as a ROCm image on an NVIDIA machine, are refused before anything starts.

## Adding things

- **A new machine:** copy a file from `hardware/templates/` to `hardware/<name>.yaml` and set memory, peak bandwidth and Docker GPU flags. A new GPU vendor also needs a `bench/metrics/<vendor>.py` with the same five functions as `amd.py`.
- **A new server build:** add `runtimes/<engine>/<build>.yaml`, starting from `runtimes/templates/`. Pin the image tag or version, because the file is the record of what was run. Put the build recipe, if any, in a folder of the same name.
- **A new model:** add `models/<model>.yaml` with pinned weight sets: repo, revision, size, the GGUF file for llama.cpp, and the active GB per token if you want the bandwidth estimate. Then add one `setups/<model>/<name>.yaml` per configuration to test.
- **A new comparison:** add `studies/<name>/v1.0/study.yaml` listing setups, suites and hardware. A study can span machines: give each run its own `hardware`, run `bench sweep` on each machine, collect the `results/` folders in one checkout, then `bench report` and `bench release`. Write the release README by hand, using the existing ones as a model.
- **A new dataset:** add `suites/<name>/` with `suite.json` and its text file, and never edit it after the first published run. A changed dataset gets a new name, such as `notes-v2`.

## How a run works

1. **Frozen inputs.** The suite text is checksum-verified, so every setup on every machine reads exactly the same text.
2. **Server start.** Containers listed in `local.yaml`'s `stop_containers` are stopped. The server starts in Docker, as a native process, or not at all (external), and the harness waits for its health endpoint.
3. **GPU-residency check.** On GPUs with their own memory, the memory the server uses must be at least 95% of the weight size, and the server must hold little host RAM (`max_host_anon_gb`). This catches runtimes that quietly leave tensors in host memory. llama.cpp does this with Qwen4's 21.8 GB per-layer embedding table unless it gets `--lazy-mode off` and `--override-tensor ...`. The check is skipped on unified-memory machines and external servers, and the run records that it was skipped.
4. **Sweep.** For each prompt length, the text is cut so the templated prompt is the largest that fits. Token counts come from the server's `/tokenize`, or from a local tokenizer for servers without one. A random tag at the top defeats prefix caching. Each length gets 1 warmup and 3 timed streaming requests: temperature 0, seed 42, thinking off, 256 output tokens with EOS ignored.
5. **Sampling.** Every 0.2 s during each request, the harness records GPU memory, power, busy % and memory activity, plus server and host CPU and RAM.
6. **Output.** Each run writes `env.json` (the resolved spec, hardware, server command, image ID, harness commit and residency check), `speed.json` (every request), `summary.json` (medians) and `run.log`.

Prefill speed is prompt tokens divided by time to first token. Decode speed is (output tokens - 1) divided by the time after the first token. Both are measured at the client, so every runtime is timed the same way.

## Known limits

- Single user only: no concurrency sweep and no quality scoring yet.
- vLLM's GPU memory figure is its up-front reservation (90% of GPU memory), not what the model needs.
- The bandwidth estimate does not apply to speculative decoding.
- On Apple silicon, "GPU memory" is system memory in use, because memory is shared.
- Not yet run on real hardware: the NVIDIA and Apple metrics backends, the runtime templates, and prompt sizing with a local tokenizer (used for MLX and Ollama). The native and external launch paths were tested with a stand-in server. Treat the templates as starting points.

## Credits

- `suites/notes-v1/suite.json` contains prompts from pratikgx/inkling-2-mini-m5-pro-mac-mini-bench (CC BY 4.0, Pratik Gandhi). The request protocol also follows that benchmark. The speed runs use the suite's speed settings and `filler.txt`, which was written for this project.
- `suites/code-v1/code-filler.txt` is the `rich/` package of [Textualize/rich](https://github.com/Textualize/rich) v15.0.0 (MIT), rebuilt by `scripts/build_code_suite.py`. The license text is included at the end of the file.

## License

MIT, see [LICENSE](LICENSE). Third-party material keeps its own license: the `suites/notes-v1` prompts are CC BY 4.0 and `suites/code-v1/code-filler.txt` is MIT (rich), as noted under Credits.
