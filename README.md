# model-bench

A single-user speed benchmark for LLM servers that speak the OpenAI chat API, such as vLLM, llama.cpp and MLX. It starts the server, sends prompts from 512 to 128k tokens, and records prefill and decode speed, time to first token, GPU memory, power and CPU/RAM use. On GPUs with their own memory, it first checks that every weight is in GPU memory.

It is made for comparing many models on many machines: AMD and NVIDIA GPUs, Apple silicon Macs and others. Every benchmark test produces one **results folder** with a README that describes it, so results from different people and machines can be shared side by side.

## Results

| Results folder | Machine | Model | What it compares |
| --- | --- | --- | --- |
| [2026-12-04_qwen4-35b-a3b_mi300x_vllm](results/2026-12-04_qwen4-35b-a3b_mi300x_vllm/) | 1x AMD Instinct MI300X | Qwen4-35B-A3B | vLLM FP8 / FP8 + MTP / BF16 vs llama.cpp Q8_0 / BF16, meeting notes and source code |
| [2026-12-04_qwen4-35b-a3b_mi300x_llamacpp](results/2026-12-04_qwen4-35b-a3b_mi300x_llamacpp/) | 1x AMD Instinct MI300X | Qwen4-35B-A3B | llama.cpp Q8_0 vs BF16, meeting notes |
| [2026-12-08_qwen4-35b-a3b_mi300x_mtp-update](results/2026-12-08_qwen4-35b-a3b_mi300x_mtp-update/) | 1x AMD Instinct MI300X | Qwen4-35B-A3B | vLLM FP8 + MTP with the original vs the updated (2026-12-07) MTP weights, meeting notes and source code |

[`index.csv`](index.csv) has every number from every results folder in one table: one row per folder, machine, setup, dataset and prompt length.

Qwen4-35B-A3B on MI300X, meeting notes, one user, medians of 3 runs:

| Setup | Time to first token, 512 / 32k / 128k | Decode tokens/s, 512 / 128k | Prefill tokens/s @ 128k |
| --- | --- | --- | --- |
| vLLM FP8 | 0.13 s / 0.91 s / **3.9 s** | 221 / **202** | 33,738 |
| vLLM FP8 + MTP ¹ | 0.12 s / 0.93 s / 4.1 s | 330 / 304 | 32,305 |
| vLLM BF16 | 0.12 s / 0.97 s / 4.1 s | 210 / 194 | 31,942 |
| llama.cpp Q8_0 | 0.18 s / 5.7 s / 29.4 s | 115 / 91 | 4,459 |
| llama.cpp BF16 | 0.50 s / 22.0 s / 94.5 s | 99 / 81 | 1,386 |

¹ Speculative decoding with multi-token prediction (3 draft tokens). Its speed depends on how predictable the text is, so it is not a like-for-like comparison with the other rows.

![Decode speed by prompt length, meeting notes](results/2026-12-04_qwen4-35b-a3b_mi300x_vllm/charts/notes-v1_decode.png)

## How it works

1. **Set up the configs** for your machine and what you want to test. Each is a small YAML file, written once and reused:

   | Folder | One file per | Holds |
   | --- | --- | --- |
   | `hardware/` | machine type | GPU vendor and chip, memory, peak bandwidth, Docker GPU flags |
   | `runtimes/<engine>/` | server build | Docker image or local command, version, default flags |
   | `models/` | model | exact weight versions to download, model-specific flags |
   | `setups/<model>/` | configuration to test | a model + one of its weight sets + a runtime |
   | `suites/<name>/` | dataset | frozen prompt text with a checksum, prompt lengths, repetitions |

2. **Write a plan** in `plans/`: which setups to run on which datasets and machine. Copying an existing plan is the easiest start.
3. **Run it:** `python -m bench run plans/<plan>.yaml`. Each run's scratch output goes to `runs/`, which is not uploaded.
4. **Get a results folder.** At the end, the run creates `results/<date>_<model>_<hardware>_<name>/`:

   ```
   README.md      the test described for people: machine, model, setups, datasets,
                  findings, result tables, charts, checks, how to rerun, and a Notes
                  section for you to fill in
   results.yaml   the same information for scripts
   matrix.csv     every measured column for every prompt length
   plan.yaml      the plan that was run
   charts/        prefill, decode and time to first token per dataset
   raw/           per-request data of every run used
   MANIFEST.sha256
   ```

   Machine-specific details (host names, home and cache paths, other containers) are removed automatically.
5. **Add your notes** to the README's Notes section, run `python -m bench index`, and **share** the folder: commit it, or open a pull request to this repo. Rebuilding the folder keeps your notes. [CONTRIBUTING.md](CONTRIBUTING.md) walks through sharing step by step.

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp local.example.yaml local.yaml   # set your hardware name, HF cache folder, port
```

| Machine | How the server runs | What you need |
| --- | --- | --- |
| AMD (ROCm) | Docker | Docker; GPU metrics come from the amdgpu sysfs files |
| NVIDIA | Docker | Docker with the NVIDIA Container Toolkit; `pip install nvidia-ml-py` for faster metrics (otherwise `nvidia-smi`) |
| Apple silicon | local process | the server installed locally (for example `brew install llama.cpp` or `pip install mlx-lm`). GPU power and busy % need passwordless `sudo powermetrics`; without it they stay empty |
| Anything else | external | a server you start yourself; only speed is measured |

Servers that require an API key (oMLX, LM Studio ...): set `MB_API_KEY` in the environment and every request sends `Authorization: Bearer $MB_API_KEY`. A setup can set `served_model` when the server exposes the model under its own name instead of the model's `alias`.

For a machine type or server that isn't here yet, copy a file from `hardware/templates/` or `runtimes/templates/` and fill it in. Pin exact versions, because these files are the record of what was run. Weights download into the Hugging Face cache set in `local.yaml`, using the `hf` CLI if installed or a throwaway container otherwise.

## Commands

```bash
python -m bench run plans/qwen4-35b-a3b_mi300x_vllm.yaml          # run a plan, save a results folder
python -m bench try --setup qwen4-35b-a3b/vllm-fp8 --smoke        # quick check of one setup (stays in runs/)
python -m bench try --setup qwen4-35b-a3b/vllm-fp8 --suite code-v1
python -m bench show --setup qwen4-35b-a3b/vllm-fp8               # print the server command; starts nothing
python -m bench weights get --setup qwen4-35b-a3b/vllm-fp8        # or: weights rm
python -m bench save plans/<plan>.yaml --force                    # (re)make a results folder from runs/
python -m bench rebuild results/<folder>                          # regenerate README, charts, results.yaml from raw/
python -m bench index                                             # rebuild index.csv from all results folders
```

`--hardware` defaults to the value in `local.yaml`. A runtime paired with hardware it doesn't fit, such as a ROCm image on an NVIDIA machine, is refused before anything starts.

## Comparing across machines

A plan can use runs from another results folder: `reuse: {notes-v1: <folder>}` on a setup takes that dataset's run from the named folder instead of running it again. That way a new machine's results can be compared with published ones in one README. `index.csv` lines up all folders anyway.

## How a run works

1. **Frozen inputs.** The dataset text is checksum-verified, so every setup on every machine reads exactly the same text.
2. **Server start.** Containers listed in `local.yaml`'s `stop_containers` are stopped. The server starts in Docker, as a local process, or not at all (external), and the harness waits for its health endpoint.
3. **GPU-memory check.** On GPUs with their own memory, the memory the server uses must be at least 95% of the weight size, and the server must hold little host RAM. This catches runtimes that quietly leave tensors in host memory. The check is skipped on Macs (shared memory) and external servers, and the README says so.
4. **Sweep.** For each prompt length, the text is cut so the templated prompt is the largest that fits. Token counts come from the server, or from a local tokenizer for servers that can't count. A random tag at the top defeats prefix caching. Each length gets 1 warmup and 3 timed streaming requests: temperature 0, seed 42, thinking off, 256 output tokens with EOS ignored.
5. **Sampling.** Every 0.2 s during each request, the harness records GPU memory, power, busy % and memory activity, plus server and host CPU and RAM.

Prefill speed is prompt tokens divided by time to first token. Decode speed is (output tokens - 1) divided by the time after the first token. Both are measured at the client, so every runtime is timed the same way.

## Known limits

- Single user only: no concurrency sweep and no quality scoring yet.
- vLLM's GPU memory figure is its up-front reservation (90% of GPU memory), not what the model needs.
- The bandwidth estimate does not apply to speculative decoding.
- Not yet run on real hardware: the NVIDIA and Apple metrics, the runtime templates, and prompt sizing with a local tokenizer (used for MLX and Ollama). Local-process and external servers were tested with a stand-in server.

## Credits

- `suites/notes-v1/suite.json` contains prompts from pratikgx/inkling-2-mini-m5-pro-mac-mini-bench (CC BY 4.0, Pratik Gandhi). The request protocol also follows that benchmark. The speed runs use the suite's speed settings and `filler.txt`, which was written for this project.
- `suites/code-v1/code-filler.txt` is the `rich/` package of [Textualize/rich](https://github.com/Textualize/rich) v15.0.0 (MIT), rebuilt by `scripts/build_code_suite.py`. The license text is included at the end of the file.

## License

MIT, see [LICENSE](LICENSE). Third-party material keeps its own license: the `suites/notes-v1` prompts are CC BY 4.0 and `suites/code-v1/code-filler.txt` is MIT (rich), as noted under Credits.
