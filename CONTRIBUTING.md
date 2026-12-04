# Sharing your results

Ran model-bench on your machine? This guide shows how to add your results to this repo so others can compare them with theirs. A contribution is one **results folder** (`results/<date>_<model>_<hardware>_<name>/`), plus any config files it needs, sent as a pull request.

You don't need to know the code. You need Python 3.10+, git, a GitHub account, and the server you want to test (Docker on Linux GPUs; installed locally, or already running, on a Mac).

## 1. Get the repo

Fork the repo on GitHub, then:

```bash
git clone https://github.com/<you>/model-bench && cd model-bench
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp local.example.yaml local.yaml        # this machine's settings; never committed
```

In `local.yaml`, set `hardware` to the name of your machine's file in `hardware/` (see the next step), and `hf_cache` to where model weights should go.

## 2. Describe what you're testing

Reuse existing files where you can, and add only what's missing. Every file you add becomes part of the record, so pin exact versions.

| What | Where | If it's new |
| --- | --- | --- |
| Your machine | `hardware/<name>.yaml` | Copy one from `hardware/templates/` (NVIDIA, Apple) or an existing file. Fill in the real GPU, memory size and peak memory bandwidth. Use one file per machine type, e.g. `h100-sxm.yaml`, `macbook-pro-m4-max-128gb.yaml`. |
| The server | `runtimes/<engine>/<build>.yaml` | Copy one from `runtimes/templates/`. Put the exact version in `version:` and pin the Docker image tag or digest. Never use `latest`. Quote values that contain `#`. |
| The model | `models/<model>.yaml` | List each weight set with its Hugging Face repo, **revision (commit hash)** and size. For GGUF, also give the file. |
| What you compare | `setups/<model>/<name>.yaml` | One file per configuration: model + weight set + runtime, a `label` for tables, and `like_for_like: false` if it uses speculative decoding. |

Before you spend hours benchmarking, check that a setup resolves and starts:

```bash
python -m bench show --setup <model>/<setup>          # prints the exact server command; starts nothing
python -m bench try  --setup <model>/<setup> --smoke  # one short request end to end
```

Servers that need an API key (oMLX, LM Studio ...): `export MB_API_KEY=...` before running. Never put keys in any file.

## 3. Write a plan and run it

Copy a file from `plans/` and edit it:

```yaml
name: vllm-vs-llamacpp            # last part of the results folder name
title: Qwen4-35B-A3B on 1x H100, vLLM vs llama.cpp
hardware: h100-sxm
suite_names: {notes-v1: meeting notes, code-v1: "source code (rich v15.0.0)"}
contexts: [512, 4096, 8192, 16384, 32768, 65536, 131072]
delete_weights_after: true        # optional: free disk between models
runs:
  - {setup: qwen4-35b-a3b/vllm-fp8-cuda, suites: [notes-v1, code-v1]}
  - {setup: qwen4-35b-a3b/llamacpp-q8_0-cuda, suites: [notes-v1, code-v1]}
compare:                          # optional: adds "A vs B" lines to Findings
  - {a: qwen4-35b-a3b/vllm-fp8-cuda, b: qwen4-35b-a3b/llamacpp-q8_0-cuda, metrics: [prefill, decode]}
```

Then run it:

```bash
python -m bench run plans/<your-plan>.yaml
```

This downloads the weights, runs a smoke test and then every setup on every dataset, and writes `results/<date>_<model>_<hardware>_<name>/`. Progress goes to `runs/status/<name>.md`. Stop other GPU jobs first; anything else using the GPU skews the numbers.

If a run fails, fix it and run the plan again, or use `--only <setup>` for just that setup. When the runs are complete, `python -m bench save plans/<your-plan>.yaml --force` rebuilds the folder.

To compare with results already in the repo without re-running them, a plan entry can take a dataset's run from another folder: `reuse: {notes-v1: <results folder name>}`.

## 4. Check the results folder

Open the generated `README.md` and check:

- **Checks table:** every row says **PASS** under "Fully on GPU". On a Mac or with an external server it says "unified memory" or "external server", which is fine. A **FAIL** means part of the model ran from host memory, and those numbers aren't comparable. Fix the setup (often a flag that offloads layers) and run again.
- **Dataset checksum** says **OK** for every run.
- **Setups** shows the versions and weight revisions you meant to test.
- **Nothing private:** host names and home or cache paths are removed automatically. Still, look through the server commands in the README for anything you wouldn't post publicly.

Then fill in the **Notes** section, between the two `<!-- ... -->` markers. Say why you ran the test, anything unusual about the machine (power mode, cooling, driver version, other load), and caveats readers should know. Notes survive later rebuilds.

Finally, update the shared table:

```bash
python -m bench index
```

## 5. Open a pull request

```bash
git checkout -b results/<short-name>
git add results/<your-folder> index.csv hardware/ runtimes/ models/ setups/ plans/<your-plan>.yaml
git commit -m "Results: <model> on <machine>, <what you compared>"
git push -u origin results/<short-name>
```

Open the PR on GitHub with a sentence or two on what you tested and the headline result. If you need help, open it as a draft and ask in the description.

## What reviewers check

- The PR adds a results folder and the config files it uses. It doesn't change `suites/`, other people's results folders or `bench/` (code changes go in a separate PR).
- `python -m bench rebuild results/<your-folder>` reproduces your folder exactly, which shows the numbers come from the raw data in it.
- Runtime and weight versions are pinned, and the Checks table passes.
- No API keys, tokens, host names or personal paths anywhere.

## Rules

- **Never edit `suites/`.** Every result depends on everyone reading exactly the same text. A new dataset goes in a new folder (`suites/<name>-v1/`) in its own PR.
- **One results folder per test.** If you re-test with different settings later, make a new plan and folder. Don't overwrite a published one.
- **Don't commit** `runs/`, `local.yaml`, model weights or anything from `.venv/`; `.gitignore` already excludes them.
- **Results are published under the repo's license** (MIT). By opening a PR you agree to that.
