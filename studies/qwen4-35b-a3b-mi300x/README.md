# Qwen4-35B-A3B on 1x AMD MI300X

Single-user speed of Qwen4-35B-A3B on one AMD Instinct MI300X, prompts from 512 to 128k tokens, every weight in GPU memory.

| Version | Date | Setups | Datasets | Headline |
| --- | --- | --- | --- | --- |
| [v2.0](v2.0/) | 2026-12-04 | vLLM FP8, FP8 + MTP, BF16; llama.cpp Q8_0, BF16 | meeting notes, source code | vLLM FP8 at 128k: first token in 3.9 s vs 29.4 s for llama.cpp Q8_0; decode 202 vs 91 tokens/s |
| [v1.0](v1.0/) | 2026-12-04 | llama.cpp Q8_0, BF16 | meeting notes | Q8_0 beats BF16 everywhere: 29 s vs 95 s to first token at 128k; decode 91 vs 81 tokens/s |

Each version folder holds `study.yaml` (what was run), the PDF report, `results/matrix.csv`, charts and the raw data of every run.
