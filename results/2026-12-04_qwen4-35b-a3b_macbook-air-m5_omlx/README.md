# Qwen4-35B-A3B on MacBook Air M5 (24 GB), oMLX oQ3e + MTP

Run 2026-12-04 · by madhusoodhans · model-bench commit 592c80a

## Machine

- **MacBook Air, Apple M5 (24 GB)** (`hardware/macbook-air-m5.yaml`): apple apple-m5, 24 GB unified memory, peak bandwidth 153 GB/s

## Model

- **Qwen4-35B-A3B** (`models/qwen4-35b-a3b.yaml`): Qwen/Qwen4-35B-A3B, MoE, 35B total, ~3B active per token (8 of 256 experts)

## Setups

| Setup | Runtime | Weights | Precision |
|---|---|---|---|
| oMLX oQ3e + MTP ¹ (`setups/qwen4-35b-a3b/omlx-oq3e-mtp.yaml`) | oMLX 0.8.5 (app, started by user) | mlx-community/Qwen4-35B-A3B-oQ3e-mtp @ `ef6dc3d4` (30.9 GB) | oQ3e |

¹ Not like-for-like: oMLX oQ3e + MTP: mtp. Its decode speed depends on how predictable the text is.

<details><summary>Exact server commands</summary>

**qwen4-35b-a3b/omlx-oq3e-mtp [notes-v1], qwen4-35b-a3b/omlx-oq3e-mtp [code-v1]**

```
(external server) http://127.0.0.1:8000
```

</details>

## Datasets

- **notes-v1**, meeting notes: `suites/notes-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Read the notes above and write a long, detailed summary of their recurring themes."
- **code-v1**, source code (rich v15.0.0): `suites/code-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Review the code above. Identify the module that most needs refactoring and write the refactored version of its most complex function, as Python code."
- Prompt lengths: 512, 4k, 8k, 16k tokens. Temperature 0, seed 42, EOS ignored, prompt caching off. Numbers are medians of the timed requests.

## Findings

- **meeting notes, 16k prompt:** best prefill: **oMLX oQ3e + MTP** (580 tok/s); best decode: **oMLX oQ3e + MTP** (24.7 tok/s); lowest TTFT: **oMLX oQ3e + MTP** (28.27 s).
- **source code (rich v15.0.0), 16k prompt:** best prefill: **oMLX oQ3e + MTP** (544 tok/s); best decode: **oMLX oQ3e + MTP** (31.4 tok/s); lowest TTFT: **oMLX oQ3e + MTP** (30.14 s).

## Results

### meeting notes, `notes-v1`

| Setup | TTFT s @ 512 | TTFT s @ 16k | Decode tok/s @ 512 | Decode tok/s @ 16k | Prefill tok/s @ 16k |
|---|---|---|---|---|---|
| oMLX oQ3e + MTP ¹ | 0.72 | 28.27 | 44.8 | 24.7 | 580 |

![notes-v1_prefill.png](charts/notes-v1_prefill.png)
![notes-v1_decode.png](charts/notes-v1_decode.png)
![notes-v1_ttft.png](charts/notes-v1_ttft.png)

### source code (rich v15.0.0), `code-v1`

| Setup | TTFT s @ 512 | TTFT s @ 16k | Decode tok/s @ 512 | Decode tok/s @ 16k | Prefill tok/s @ 16k |
|---|---|---|---|---|---|
| oMLX oQ3e + MTP ¹ | 1.01 | 30.14 | 30.9 | 31.4 | 544 |

![code-v1_prefill.png](charts/code-v1_prefill.png)
![code-v1_decode.png](charts/code-v1_decode.png)
![code-v1_ttft.png](charts/code-v1_ttft.png)

![decode by dataset](charts/decode_by_suite.png)

Every measured column (GPU memory, KV size, CPU/RAM, GPU busy, bandwidth estimate, power, J/token) for every prompt length is in [matrix.csv](matrix.csv) and [results.yaml](results.yaml); per-request data is in `raw/`.

## Checks

| Setup | Dataset | Fully on GPU | Model memory after load GB | Load time s | Dataset checksum | Run |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b/omlx-oq3e-mtp | notes-v1 | unified memory | 0.0 | 0 | OK | `20261204-233145` |
| qwen4-35b-a3b/omlx-oq3e-mtp | code-v1 | unified memory | 0.0 | 0 | OK | `20261204-233650` |

## How to rerun

```
python -m bench run results/2026-12-04_qwen4-35b-a3b_macbook-air-m5_omlx/plan.yaml
```

Server images and build recipes are described in the runtime files named under Setups.

## Notes

<!-- notes: written by whoever ran the test; kept when the README is rebuilt -->
A first look at this model on a base fanless laptop: Qwen4-35B-A3B served by oMLX 0.8.5 on a MacBook Air M5 with 24 GB of memory.

- **What is in memory.** The oQ3e weights total 30.9 GB, but 12.8 GB of that is Qwen4's per-layer n-gram embedding table, which is only looked up a few rows per token. The weights used for computation (experts 14.6 GB, other layers 3.5 GB, about 18 GB) fit, and oMLX reported about 17 GB of the model loaded. oMLX's memory limit was 21 GB and other apps were open during the run.
- **Results vary between runs.** An unpublished run an hour earlier gave about 700 tok/s prefill and 30.6 tok/s decode at 16k on notes-v1, against 580 and 24.7 here, and about 40 tok/s decode on code-v1 at 512 against 31 here. The cause was not tested. Read these as typical numbers on a laptop in normal use, not best-case.
- **Speculative decoding is on.** MTP is on (oMLX model setting), so decode speed depends on how many draft tokens are accepted. This is the likely reason for the uneven decode curve on code-v1 (about 31 tok/s at 512 tokens but 41 tok/s at 4k): at 512 tokens the function the model chose to refactor is cut off in the prompt, so it writes more new code, which is harder to predict. No run with MTP off was done to confirm this.
- **No prompts longer than 16k.** oMLX caps this model at 24k context, so 32k and longer were not run.
- **No power or GPU busy %:** `sudo powermetrics` was not set up. "GPU memory" is system memory in use (all apps, not only oMLX), which was close to 24 GB throughout.
- **External server:** oMLX was started from its app, not by the harness, so the load time and the model memory after load read 0. Its other settings (KV cache, prefill memory guard) were left at the app's values.
- Fanless MacBook Air on mains power, default power mode. Each dataset took about 5 minutes, back to back, so later requests may have run warm.
<!-- end notes -->
