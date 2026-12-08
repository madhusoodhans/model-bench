# Qwen4-35B-A3B on 1x MI300X, MTP weight update

Run 2026-12-08 · by madhusoodhans · model-bench commit not recorded (older runs)

## Machine

- **1x AMD Instinct MI300X** (`hardware/mi300x.yaml`): amd gfx942, 192 GB memory, peak bandwidth 5,300 GB/s

## Model

- **Qwen4-35B-A3B** (`models/qwen4-35b-a3b.yaml`): Qwen/Qwen4-35B-A3B, MoE, 35B total, ~3B active per token (8 of 256 experts)

## Setups

| Setup | Runtime | Weights | Precision |
|---|---|---|---|
| vLLM FP8 + MTP, original MTP weights ¹ (`setups/qwen4-35b-a3b/vllm-fp8-mtp-nightly.yaml`) | vLLM 0.35.0rc1.dev342 (official nightly c0e35334), ROCm SDK 10.1.0, AITER on | Qwen/Qwen4-35B-A3B-FP8 @ `4d35041f` (60.2 GB) | FP8 |
| vLLM FP8 + MTP, updated MTP weights (1207) ¹ (`setups/qwen4-35b-a3b/vllm-fp8-mtp1207-nightly.yaml`) | vLLM 0.35.0rc1.dev342 (official nightly c0e35334), ROCm SDK 10.1.0, AITER on | Qwen/Qwen4-35B-A3B-FP8 @ `aeea6b31` (60.2 GB) | FP8 |

¹ Not like-for-like: vLLM FP8 + MTP, original MTP weights: MTP, 3 draft tokens (vLLM recipe setting); vLLM FP8 + MTP, updated MTP weights (1207): MTP, 3 draft tokens (vLLM recipe setting). Its decode speed depends on how predictable the text is.

<details><summary>Exact server commands</summary>

**qwen4-35b-a3b/vllm-fp8-mtp-nightly [notes-v1], qwen4-35b-a3b/vllm-fp8-mtp-nightly [code-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4 /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/4d35041fcd017a5608bd83bb65388757919d029c --served-model-name qwen4-35b-a3b --max-model-len 133120 --gpu-memory-utilization 0.90 --max-num-seqs 4 --seed 42 --language-model-only --no-enable-prefix-caching --cpu-offload-gb 0 --trust-remote-code --reasoning-parser qwen4 --speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}
```

**qwen4-35b-a3b/vllm-fp8-mtp1207-nightly [notes-v1], qwen4-35b-a3b/vllm-fp8-mtp1207-nightly [code-v1]**

```
docker run --name mb-server --device /dev/kfd --device /dev/dri --group-add video --security-opt seccomp=unconfined -e HIP_VISIBLE_DEVICES=0 --ipc=host -v ${HF_CACHE}:/root/.cache/huggingface:ro -e VLLM_ROCM_USE_AITER=1 -e HF_HUB_OFFLINE=1 -e HF_MODULES_CACHE=/tmp/hf_modules vllm/vllm-openai-rocm:nightly-c0e35334b8c4c904f45bd41eea3035a6634377d4 /root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c --served-model-name qwen4-35b-a3b --max-model-len 133120 --gpu-memory-utilization 0.90 --max-num-seqs 4 --seed 42 --language-model-only --no-enable-prefix-caching --cpu-offload-gb 0 --trust-remote-code --reasoning-parser qwen4 --speculative-config {"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true,"draft_lm_head_quantization":"fp8"}
```

</details>

## Datasets

- **notes-v1**, meeting notes: `suites/notes-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Read the notes above and write a long, detailed summary of their recurring themes."
- **code-v1**, source code (rich v15.0.0): `suites/code-v1/`, 1 warmup + 3 timed requests per prompt length, 256 output tokens, instruction: "Review the code above. Identify the module that most needs refactoring and write the refactored version of its most complex function, as Python code."
- Prompt lengths: 512, 4k, 8k, 16k, 32k, 64k, 128k tokens. Temperature 0, seed 42, EOS ignored, prompt caching off. Numbers are medians of the timed requests.

## Findings

- **meeting notes, 128k prompt:** best prefill: **vLLM FP8 + MTP, original MTP weights** (32,310 tok/s); best decode: **vLLM FP8 + MTP, updated MTP weights (1207)** (318.1 tok/s); lowest TTFT: **vLLM FP8 + MTP, original MTP weights** (4.06 s).
- **source code (rich v15.0.0), 128k prompt:** best prefill: **vLLM FP8 + MTP, updated MTP weights (1207)** (32,730 tok/s); best decode: **vLLM FP8 + MTP, updated MTP weights (1207)** (385.5 tok/s); lowest TTFT: **vLLM FP8 + MTP, updated MTP weights (1207)** (4.00 s).
- **vLLM FP8 + MTP, updated MTP weights (1207) vs vLLM FP8 + MTP, original MTP weights, decode, meeting notes:** 1.06x to 1.10x across prompt lengths (1.06x at 128k, 1.06x at 512).
- **vLLM FP8 + MTP, updated MTP weights (1207) vs vLLM FP8 + MTP, original MTP weights, decode, source code (rich v15.0.0):** 1.06x to 1.31x across prompt lengths (1.14x at 128k, 1.22x at 512).

## Results

### meeting notes, `notes-v1`

| Setup | TTFT s @ 512 | TTFT s @ 32k | TTFT s @ 128k | Decode tok/s @ 512 | Decode tok/s @ 32k | Decode tok/s @ 128k | Prefill tok/s @ 128k | MTP draft acceptance % @ 512 / 32k / 128k |
|---|---|---|---|---|---|---|---|---|
| vLLM FP8 + MTP, original MTP weights ¹ | 0.12 | 0.93 | 4.06 | 327.0 | 313.9 | 299.1 | 32,310 | 44 / 46 / 45 |
| vLLM FP8 + MTP, updated MTP weights (1207) ¹ | 0.12 | 0.93 | 4.06 | 345.9 | 331.6 | 318.1 | 32,292 | 49 / 51 / 50 |

![notes-v1_prefill.png](charts/notes-v1_prefill.png)
![notes-v1_decode.png](charts/notes-v1_decode.png)
![notes-v1_ttft.png](charts/notes-v1_ttft.png)
![notes-v1_acceptance.png](charts/notes-v1_acceptance.png)

### source code (rich v15.0.0), `code-v1`

| Setup | TTFT s @ 512 | TTFT s @ 32k | TTFT s @ 128k | Decode tok/s @ 512 | Decode tok/s @ 32k | Decode tok/s @ 128k | Prefill tok/s @ 128k | MTP draft acceptance % @ 512 / 32k / 128k |
|---|---|---|---|---|---|---|---|---|
| vLLM FP8 + MTP, original MTP weights ¹ | 0.12 | 0.93 | 4.01 | 362.4 | 351.7 | 338.0 | 32,675 | 53 / 56 / 55 |
| vLLM FP8 + MTP, updated MTP weights (1207) ¹ | 0.12 | 0.92 | 4.00 | 443.1 | 375.6 | 385.5 | 32,730 | 72 / 63 / 69 |

![code-v1_prefill.png](charts/code-v1_prefill.png)
![code-v1_decode.png](charts/code-v1_decode.png)
![code-v1_ttft.png](charts/code-v1_ttft.png)
![code-v1_acceptance.png](charts/code-v1_acceptance.png)

![decode by dataset](charts/decode_by_suite.png)

MTP draft acceptance = accepted draft tokens / drafted tokens, from the server's speculative-decoding counters (`mtp_acceptance_rate` in matrix.csv; `mtp_tokens_per_step` = 1 + accepted tokens / drafts is the average number of tokens produced per decoding step).

Every measured column (GPU memory, KV size, CPU/RAM, GPU busy, bandwidth estimate, power, J/token) for every prompt length is in [matrix.csv](matrix.csv) and [results.yaml](results.yaml); per-request data is in `raw/`.

## Checks

| Setup | Dataset | Fully on GPU | Model memory after load GB | Load time s | Dataset checksum | Run |
|---|---|---|---|---|---|---|
| qwen4-35b-a3b/vllm-fp8-mtp-nightly | notes-v1 | PASS | 183.2 | 130 | OK | `20261208-062450` |
| qwen4-35b-a3b/vllm-fp8-mtp-nightly | code-v1 | PASS | 183.2 | 130 | OK | `20261208-062819` |
| qwen4-35b-a3b/vllm-fp8-mtp1207-nightly | notes-v1 | PASS | 183.2 | 139 | OK | `20261208-063432` |
| qwen4-35b-a3b/vllm-fp8-mtp1207-nightly | code-v1 | PASS | 183.2 | 130 | OK | `20261208-063807` |

## How to rerun

```
python -m bench run results/2026-12-08_qwen4-35b-a3b_mi300x_mtp-update/plan.yaml
```

Server images and build recipes are described in the runtime files named under Setups.

## Notes

<!-- notes: written by whoever ran the test; kept when the README is rebuilt -->
Qwen published updated MTP (multi-token prediction) weights on 2026-12-07 (Hugging Face commit "Update MTP weights and model card (1207)"). MTP is the small extra layer that drafts several tokens ahead so the main model can check them in one step. This test runs the same server with the original and the updated MTP weights.

- Only the MTP layer changed upstream (the last 3 of 33 safetensors shards). The main weights are identical, so the output text is unchanged: with greedy decoding the main model verifies every token.
- Result: decode is 6-10% faster on meeting notes and 6-31% faster on code. The gain comes from a higher share of draft tokens being accepted (see the acceptance chart and column); time to first token, prefill speed and GPU memory are unchanged.
- Both rows run on the official vLLM ROCm nightly image, with identical flags. That nightly matched the v2.0 custom gfx942 build within 1% without MTP (check on 2026-12-07: 128k meeting-notes decode 204 vs 202 tok/s, time to first token 3.88 s on both).
- Upgrade path: re-download the 3 changed shards (about 8 GB) at revision `aeea6b31`.
- MTP speed depends on how predictable the text is, so these numbers are not like-for-like with setups that don't use MTP.
<!-- end notes -->
