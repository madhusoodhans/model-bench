#!/usr/bin/env python3
"""Qwen4-35B-A3B runtime x precision matrix -> results/qwen4/REPORT.md + charts + matrix.csv.

Reads the latest full (non-smoke) run of each sweep profile: results/<profile>/<run>/{speed,env}.json.
Single user. Prefill/decode are client-timed (TTFT / streaming) so vLLM and llama.cpp are measured
the same way.
"""
import csv, json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "qwen4"
CH = OUT / "charts"
PROFILES = ["qwen4-35b-a3b-llamacpp-q8_0", "qwen4-35b-a3b-llamacpp-bf16"]
LABEL = {"qwen4-35b-a3b-llamacpp-q8_0": "llama.cpp Q8_0", "qwen4-35b-a3b-llamacpp-bf16": "llama.cpp BF16"}
COLOR = {"qwen4-35b-a3b-llamacpp-q8_0": "#2a78d6", "qwen4-35b-a3b-llamacpp-bf16": "#e07b28"}
PEAK_BW_GBS = 5300.0  # MI300X HBM3 peak
# KV cache growth from config.json: 10 of 40 layers are full attention, 2 KV heads x 256 dim, BF16;
# the 30 linear-attention layers keep a fixed-size state (no growth with context).
KV_BYTES_PER_TOKEN = 10 * 2 * 2 * 256 * 2


def latest_run(profile):
    d = ROOT / "results" / profile
    # full meeting-notes runs only: their run id is just the timestamp; others add -code-v1 / -smoke
    runs = sorted(p for p in d.glob("*") if p.is_dir() and len(p.name) == len("20261204-054636") and (p / "speed.json").exists()) if d.exists() else []
    return runs[-1] if runs else None


def ctx_label(c):
    return f"{c // 1024}k" if c >= 1024 else str(c)


def f(x, nd=0, suffix=""):
    return "–" if x is None else f"{x:,.{nd}f}{suffix}"


def main():
    CH.mkdir(parents=True, exist_ok=True)
    data = {}
    for p in PROFILES:
        r = latest_run(p)
        if r:
            data[p] = {"dir": r, "speed": json.load(open(r / "speed.json")), "env": json.load(open(r / "env.json"))}
    if not data:
        sys.exit("no runs found")

    rows = []
    for p, d in data.items():
        for s in d["speed"]:
            bw = s.get("est_decode_bw_gbs")
            rows.append({
                "config": LABEL[p], "ctx": s["ctx"], "prompt_tokens": s.get("prompt_tokens"),
                "prefill_tps": s.get("prompt_tps_client"), "decode_tps": s.get("gen_tps_client"),
                "ttft_s": s.get("ttft_s"),
                "vram_total_gb": s.get("peak_vram_gb"), "vram_model_gb": s.get("peak_vram_model_gb"),
                "kv_at_ctx_gb": s["ctx"] * KV_BYTES_PER_TOKEN / 1e9,
                "server_ram_gb": s.get("server_ram_anon_peak_gb"), "host_ram_used_gb": s.get("host_ram_used_peak_gb"),
                "server_cpu_cores": s.get("server_cpu_cores"), "host_cpu_pct": s.get("host_cpu_pct"),
                "gpu_busy_pct": s.get("gpu_busy_avg_pct"), "gpu_mem_busy_pct": s.get("gpu_mem_busy_avg_pct"),
                "est_decode_bw_gbs": bw, "est_decode_bw_pct": 100 * bw / PEAK_BW_GBS if bw else None,
                "power_avg_w": s.get("power_avg_w"), "power_max_w": s.get("power_max_w"),
                "j_per_token": s.get("j_per_gen_token"),
            })
    with open(OUT / "matrix.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    # charts
    for key, ylabel, fname, logy in [("prefill_tps", "prefill tokens/s", "prefill.png", False),
                                     ("decode_tps", "decode tokens/s", "decode.png", False),
                                     ("ttft_s", "time to first token (s)", "ttft.png", False)]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for p in data:
            pts = [(r["ctx"], r[key]) for r in rows if r["config"] == LABEL[p] and r[key]]
            if pts:
                ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", lw=2, color=COLOR[p], label=LABEL[p])
        ax.set_xscale("log", base=2); ax.set_xlabel("context (prompt tokens)"); ax.set_ylabel(ylabel)
        if logy:
            ax.set_yscale("log")
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ctxs = sorted({r["ctx"] for r in rows})
        ax.set_xticks(ctxs); ax.set_xticklabels([ctx_label(c) for c in ctxs])
        ax.invert_xaxis()  # longest context first (128k ... 512)
        ax.grid(alpha=.3); ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout(); fig.savefig(CH / fname, dpi=150); plt.close(fig)

    L = ["# Qwen4-35B-A3B on 1x MI300X: runtime x precision", "",
         "Single-user speed and resource benchmark of Qwen4-35B-A3B on one AMD Instinct MI300X, "
         "with every weight resident in GPU memory.", "",
         "**vLLM not included:** the only vLLM build with Qwen4 support (`vllm/vllm-openai-rocm:qwen4`, "
         "vLLM 0.35.0.dev0+g683f0b06) ships its GPU kernels for gfx950 (MI350/MI355) only; on this MI300X "
         "(gfx942) FP8 startup fails with `hipErrorInvalidImage` (BF16 uses the same kernels). FP8 is "
         "therefore not measured; llama.cpp has no FP8 format, so Q8_0 is the 8-bit point.", "",
         "## Dataset", "",
         "- **Source text:** `suites/filler.txt` from model-bench's frozen suite v1: 900,130 characters of "
         "synthetic meeting notes (\"Note N: In the <team> meeting, <topic> was <action>. ... Attendance was "
         "X people and the session lasted Y minutes.\"), generated once with a fixed seed (20261125) and "
         "checksum-verified at the start of every run, so every model sees identical text.",
         "- **Prompt at each context length:** one user message = `[session <random id>]` + the first k "
         "characters of the notes + the instruction *\"Read the notes above and write a long, detailed "
         "summary of their recurring themes.\"* k is found by binary search with the server's own tokenizer "
         "and chat template so the templated prompt is within 4 tokens of the target "
         "(512, 4k, 8k, 16k, 32k, 64k, 128k).",
         "- **Cache-proof:** the random session id at the very start of every prompt, plus prompt caching "
         "turned off, means no request reuses a previous request's KV cache; every prefill is computed "
         "from scratch.",
         "- **Output:** exactly 256 generated tokens per request (end-of-sequence ignored), so decode is "
         "always measured over the same length.", "",
         "## How this was benchmarked", "",
         "- **Hardware:** 1x AMD Instinct MI300X (192 GB HBM3, 5.3 TB/s peak), 20 host CPU cores. Every "
         "other GPU service on the machine was stopped for the whole sweep (VRAM baseline ~4-9 GB).",
         "- **Runtime:** llama.cpp build 12973 (official ubuntu-rocm-10.0 release binaries, HIP backend), "
         "one server per config in Docker, `-ngl 999 -fa on -c 133120 -np 1`, single slot, no speculative "
         "decoding / MTP.",
         "- **Weights:** unsloth/Qwen4-35B-A3B-GGUF, revision 3ef64303 (pinned), Q8_0 and BF16.",
         "- **Fully on GPU:** `--lazy-mode off --load-mode none --override-tensor "
         "per_layer_token_embd.weight=ROCm0,token_embd.weight=ROCm0`. Without these, llama.cpp keeps the "
         "21.8 GB per-layer embedding table on the host and reads its rows from disk on demand. After "
         "every load a check aborts the run unless VRAM footprint >= 95% of the weight size and the "
         "server's own host RAM < 6 GB; both configs passed.",
         "- **Requests:** OpenAI-compatible `/v1/chat/completions`, streaming, temperature 0, seed 42, "
         "thinking off (`enable_thinking: false`).",
         "- **Repetitions:** per context length 1 warmup + 3 timed requests; tables show the median "
         "(spread between the 3 timed runs: at most 3% for prefill, 0.3% for decode).",
         "- **Timing (client side, same for any runtime):** prefill tok/s = prompt tokens / time to first "
         "token; decode tok/s = (generated tokens - 1) / time from first to last token.",
         "- **Resource sampling** every 0.2 s during each request: GPU VRAM, GPU busy % and memory-activity % "
         "(amdgpu sysfs), board power; server container CPU and anonymous RAM (cgroup v2); whole-host CPU "
         "(/proc/stat) and RAM (/proc/meminfo). Decode bandwidth is estimated as weight bytes read per "
         "token x decode tok/s.", "",
         "Raw per-request data: `results/<config>/<run>/speed.json`; run environment, server flags and the "
         "GPU-residency check: `env.json` next to it.", ""]

    L += ["## Model and runtime stats", "",
          "| | " + " | ".join(LABEL[p] for p in data) + " |", "|---|" + "---|" * len(data)]
    def stat_row(name, fn):
        L.append(f"| {name} | " + " | ".join(fn(d) for d in data.values()) + " |")
    stat_row("Runtime", lambda d: d["env"]["profile"]["runtime"])
    stat_row("Weights", lambda d: " ".join(w.rsplit("/", 1)[-1] if "/root/" in w else w for w in d["env"]["profile"]["weights"].split(" ")))
    stat_row("Weights on GPU (check)", lambda d: ("PASS" if d["env"].get("gpu_resident", {}).get("pass") else "**FAIL**"))
    stat_row("VRAM after load (GB, model only)", lambda d: f(d["env"]["gpu_resident"]["vram_model_gb"], 1))
    stat_row("Server host RAM after load (GB)", lambda d: f(d["env"]["gpu_resident"]["server_ram_anon_gb"], 1))
    stat_row("Load / startup time (s)", lambda d: f(d["env"].get("load_time_s"), 0))
    stat_row("Est. weight bytes read per token (GB)", lambda d: f(d["env"]["profile"].get("active_weight_gb_per_token"), 1))
    L += ["", "Model: 35B-parameter MoE, 3B active (8 of 256 experts per token), 40 layers (10 full-attention, "
          "30 linear-attention), hidden 2048, plus a 21.8 GB (Q8) per-layer embedding lookup table. "
          "llama.cpp reserves the full 133k-token KV cache at load, so measured VRAM is flat across "
          "contexts; the **KV @ ctx** column gives the KV cache that "
          "context actually needs (BF16, from the model config: "
          f"{KV_BYTES_PER_TOKEN / 1024:.0f} KiB/token).", ""]

    L += ["## Matrix (per config x context)", "",
          "| Config | Ctx | Prefill tok/s | Decode tok/s | TTFT s | VRAM total GB | VRAM model GB | KV @ ctx GB | "
          "Server RAM GB | Host RAM used GB | Server CPU (cores) | Host CPU % | GPU busy % | GPU mem activity % | "
          "Decode BW GB/s (% of 5.3 TB/s) | Power avg/max W | J/token |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['config']} | {ctx_label(r['ctx'])} | {f(r['prefill_tps'])} | {f(r['decode_tps'], 1)} | "
                 f"{f(r['ttft_s'], 2)} | {f(r['vram_total_gb'], 1)} | {f(r['vram_model_gb'], 1)} | {f(r['kv_at_ctx_gb'], 2)} | "
                 f"{f(r['server_ram_gb'], 1)} | {f(r['host_ram_used_gb'], 0)} | {f(r['server_cpu_cores'], 2)} | "
                 f"{f(r['host_cpu_pct'], 1)} | {f(r['gpu_busy_pct'], 0)} | {f(r['gpu_mem_busy_pct'], 0)} | "
                 f"{f(r['est_decode_bw_gbs'], 0)} ({f(r['est_decode_bw_pct'], 0)}%) | "
                 f"{f(r['power_avg_w'], 0)}/{f(r['power_max_w'], 0)} | {f(r['j_per_token'], 2)} |")
    L += ["", "Notes: GPU and power figures are averaged over the whole request (prefill + decode). "
          "Decode bandwidth is estimated as weight bytes read per token x decode tok/s. "
          "Server RAM = anonymous memory of the server container (page cache excluded); it grows to ~10 GB "
          "at long context because llama.cpp keeps a host-RAM prompt cache and linear-attention context "
          "checkpoints (`--cache-ram`, default 8 GiB), not weights. "
          "Prefill is timed at the client (includes HTTP + first-token latency), so it reads ~5-20% below "
          "llama.cpp's own server-side prompt timing at short contexts. "
          "J/token = whole-request energy / generated tokens, so at long context it is dominated by prefill. "
          "Host RAM used = whole machine (other services included).", "",
          "![prefill](charts/prefill.png)", "![decode](charts/decode.png)", "![ttft](charts/ttft.png)", "",
          "Raw: matrix.csv; per run: " + ", ".join(f"`{d['dir'].relative_to(ROOT)}`" for d in data.values()), ""]
    by = {}
    for r in rows:
        by.setdefault(r["config"], {})[r["ctx"]] = r
    if len(by) >= 2 and "llama.cpp Q8_0" in by and "llama.cpp BF16" in by:
        q, b = by["llama.cpp Q8_0"], by["llama.cpp BF16"]
        common = sorted(set(q) & set(b))
        pre = [q[c]["prefill_tps"] / b[c]["prefill_tps"] for c in common if c >= 4096]
        dec = [q[c]["decode_tps"] / b[c]["decode_tps"] for c in common]
        L[L.index("## Model and runtime stats"):L.index("## Model and runtime stats")] = [
            "## Verdict", "",
            f"- **Q8_0 is the better llama.cpp config on MI300X on every axis measured:** prefill "
            f"{min(pre):.1f}-{max(pre):.1f}x faster (4k-128k), decode {min(dec):.2f}-{max(dec):.2f}x faster, "
            f"{b[common[0]]['vram_model_gb'] - q[common[0]]['vram_model_gb']:.0f} GB less VRAM, and less energy per token.",
            f"- Decode: Q8_0 {q[common[0]]['decode_tps']:.0f} -> {q[common[-1]]['decode_tps']:.0f} tok/s from "
            f"{ctx_label(common[0])} to {ctx_label(common[-1])}; BF16 {b[common[0]]['decode_tps']:.0f} -> "
            f"{b[common[-1]]['decode_tps']:.0f}. Both use only 9-18% of HBM bandwidth (est.), so decode is "
            "bound by kernel/launch overhead of the 256-expert MoE path, not memory.",
            f"- Prefill: Q8_0 peaks at {max(r['prefill_tps'] for r in q.values()):,.0f} tok/s; BF16 stays "
            f"~{min(r['prefill_tps'] for c, r in b.items() if c >= 4096):,.0f}-{max(r['prefill_tps'] for r in b.values()):,.0f} "
            "tok/s at every length, i.e. llama.cpp's BF16 MoE expert matmuls on HIP are far less optimized than "
            "its Q8_0 ones (the reverse of dense Qwen3.8, where BF16 prefill was fastest).",
            f"- 128k prompt: time to first token {q[common[-1]]['ttft_s']:.0f} s (Q8_0) vs "
            f"{b[common[-1]]['ttft_s']:.0f} s (BF16). KV cache for 128k is only "
            f"{q[common[-1]]['kv_at_ctx_gb']:.1f} GB (10 full-attention layers), so long context costs "
            "little memory on this model.",
            "- CPU is not a factor: the server uses ~1-2 cores (llama.cpp's busy-wait thread) at every length.",
            ""]
    (OUT / "REPORT.md").write_text("\n".join(L))
    print("wrote", OUT / "REPORT.md")


if __name__ == "__main__":
    main()
