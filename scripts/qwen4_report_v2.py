#!/usr/bin/env python3
"""Qwen4-35B-A3B v2.0 matrix (5 setups x 2 datasets) -> results/qwen4-v2/{matrix.csv,charts/,REPORT.md}.

Read-only on result dirs. Latest non-smoke run per (profile, dataset):
  run_id "YYYYmmdd-HHMMSS" = notes, "...-code-v1" = code, "*-smoke" ignored.
Missing (setup, dataset) combos are skipped. Metrics are client-timed (prompt_tps_client / gen_tps_client).
llama.cpp notes runs whose env.json has no "speed_suite" key are the v1.0 runs, flagged "reused".
"""
import csv, json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "qwen4-v2"
CH = OUT / "charts"
SETUPS = [  # (profile, label, color, linestyle)
    ("qwen4-35b-a3b-vllm-fp8", "vLLM FP8", "#2a78d6", "-"),
    ("qwen4-35b-a3b-vllm-fp8-mtp", "vLLM FP8 + MTP", "#2a78d6", "--"),
    ("qwen4-35b-a3b-vllm-bf16", "vLLM BF16", "#1baa8a", "-"),
    ("qwen4-35b-a3b-llamacpp-q8_0", "llama.cpp Q8_0", "#e07b28", "-"),
    ("qwen4-35b-a3b-llamacpp-bf16", "llama.cpp BF16", "#9a4fc4", "-"),
]
LABEL = {p: l for p, l, _, _ in SETUPS}
COLOR = {p: c for p, _, c, _ in SETUPS}
STYLE = {p: s for p, _, _, s in SETUPS}
MTP = "qwen4-35b-a3b-vllm-fp8-mtp"
DATASETS = [("notes", "meeting notes"), ("code", "source code (v15.0.0)")]
PEAK_BW_GBS = 5300.0
KV_BYTES_PER_TOKEN = 10 * 2 * 2 * 256 * 2  # 10 full-attn layers x K,V x 2 KV heads x 256 dim x BF16


def latest_run(profile, dataset):
    d = ROOT / "results" / profile
    if not d.exists():
        return None
    pat = re.compile(r"^\d{8}-\d{6}$" if dataset == "notes" else r"^\d{8}-\d{6}-code-v1$")
    runs = sorted(p for p in d.iterdir() if p.is_dir() and pat.match(p.name) and (p / "speed.json").exists()
                  and (p / "env.json").exists())
    return runs[-1] if runs else None


def ctx_label(c):
    return f"{c // 1024}k" if c >= 1024 else str(c)


def f(x, nd=0):
    return "–" if x is None else f"{x:,.{nd}f}"


def load_json(p):
    try:
        return json.load(open(p))
    except Exception as e:
        print("skip unreadable", p, e, file=sys.stderr)
        return None


def main():
    CH.mkdir(parents=True, exist_ok=True)
    runs = {}  # (profile, dataset) -> dict
    for p, *_ in SETUPS:
        for ds, _ in DATASETS:
            r = latest_run(p, ds)
            if not r:
                continue
            sp, env = load_json(r / "speed.json"), load_json(r / "env.json")
            if not sp or env is None:
                continue
            runs[(p, ds)] = {"dir": r, "speed": sp, "env": env,
                             "reused": ds == "notes" and "llamacpp" in p and "speed_suite" not in env}
    if not runs:
        sys.exit("no runs found")

    rows = []
    for p, *_ in SETUPS:
        for ds, _ in DATASETS:
            d = runs.get((p, ds))
            if not d:
                continue
            for s in sorted(d["speed"], key=lambda s: -s["ctx"]):
                bw = s.get("est_decode_bw_gbs")
                rows.append({
                    "dataset": ds, "setup": LABEL[p], "profile": p, "ctx": s["ctx"],
                    "prompt_tokens": s.get("prompt_tokens"),
                    "prefill_tps": s.get("prompt_tps_client"), "ttft_s": s.get("ttft_s"),
                    "decode_tps": s.get("gen_tps_client"),
                    "vram_total_gb": s.get("peak_vram_gb"), "vram_model_gb": s.get("peak_vram_model_gb"),
                    "kv_at_ctx_gb": s["ctx"] * KV_BYTES_PER_TOKEN / 1e9,
                    "server_ram_gb": s.get("server_ram_anon_peak_gb"), "host_ram_used_gb": s.get("host_ram_used_peak_gb"),
                    "server_cpu_cores": s.get("server_cpu_cores"), "host_cpu_pct": s.get("host_cpu_pct"),
                    "gpu_busy_pct": s.get("gpu_busy_avg_pct"), "gpu_mem_busy_pct": s.get("gpu_mem_busy_avg_pct"),
                    "est_decode_bw_gbs": bw, "est_decode_bw_pct": 100 * bw / PEAK_BW_GBS if bw else None,
                    "power_avg_w": s.get("power_avg_w"), "power_max_w": s.get("power_max_w"),
                    "j_per_token": s.get("j_per_gen_token"),
                    "run_dir": str(d["dir"].relative_to(ROOT)), "reused_from_v1": d["reused"],
                })
    with open(OUT / "matrix.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=[k for k in rows[0] if k != "profile"], extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    present = [p for p, *_ in SETUPS if any(r["profile"] == p for r in rows)]
    xt = lambda rs: sorted({r["ctx"] for r in rs})

    def style_ax(ax, ctxs, ylabel, title):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ctxs); ax.set_xticklabels([ctx_label(c) for c in ctxs])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.invert_xaxis()  # 128k left ... 512 right
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("context (prompt tokens)"); ax.set_ylabel(ylabel); ax.set_title(title, fontsize=10)
        ax.grid(alpha=.3); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3); ax.spines[["top", "right"]].set_visible(False)

    def line(ax, p, pts, label=None):
        ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o", lw=2, color=COLOR[p], ls=STYLE[p],
                label=label or LABEL[p] + (" (not like-for-like)" if p == MTP else ""))

    charts = []
    for ds, dsname in DATASETS:
        drows = [r for r in rows if r["dataset"] == ds]
        if not drows:
            continue
        for key, ylabel, name, mname in [("prefill_tps", "prefill tokens/s", "prefill", "prefill speed"),
                                         ("decode_tps", "decode tokens/s", "decode", "decode speed"),
                                         ("ttft_s", "time to first token (s)", "ttft", "time to first token")]:
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for p in present:
                pts = [(r["ctx"], r[key]) for r in drows if r["profile"] == p and r[key] is not None]
                if pts:
                    line(ax, p, pts)
            style_ax(ax, xt(drows), ylabel, f"Qwen4-35B-A3B, {dsname}: {mname}")
            fig.tight_layout(); fig.savefig(CH / f"{ds}_{name}.png", dpi=150); plt.close(fig)
        charts.append(ds)

    cross = False
    if len({r["dataset"] for r in rows}) == 2:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        for p in present:
            for ds, dsname in DATASETS:
                pts = [(r["ctx"], r["decode_tps"]) for r in rows if r["profile"] == p and r["dataset"] == ds and r["decode_tps"]]
                if not pts:
                    continue
                ax.plot([x for x, _ in pts], [y for _, y in pts], marker="o" if ds == "notes" else "s", lw=2,
                        color=COLOR[p], ls="-" if ds == "notes" else ":", alpha=1 if ds == "notes" else .8,
                        label=f"{LABEL[p]}, {ds}")
        style_ax(ax, xt(rows), "decode tokens/s", "Qwen4-35B-A3B decode: meeting notes (solid) vs source code (dotted)")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
        fig.tight_layout(); fig.savefig(CH / "decode_notes_vs_code.png", dpi=150); plt.close(fig)
        cross = True

    # ---- REPORT.md
    L = ["# Qwen4-35B-A3B on 1x MI300X: v2.0 runtime x precision x dataset", "",
         "Single-user speed/resource benchmark. Prefill tok/s = prompt tokens / time to first token; decode tok/s = "
         "(generated tokens - 1) / first-to-last-token time; both client-timed so every runtime is measured the same way. "
         "Median of timed requests per context. Datasets: **notes** = synthetic meeting notes, **code** = rich v15.0.0 source code.", ""]
    if MTP in present:
        L += ["> **vLLM FP8 + MTP is not like-for-like:** it uses speculative decoding (multi-token prediction), so "
              "its decode speed depends on how predictable the text is (draft acceptance). Compare it to the other "
              "setups only as a separate data point.", ""]
    reused = [LABEL[p] for (p, ds), d in runs.items() if d["reused"]]
    if reused:
        L += ["Runs marked *v1.0 run, reused* are the earlier llama.cpp meeting-notes measurements, not re-run in v2.", ""]

    # verdicts
    V = []
    def best(ds, key, ctx, hi=True, skip_mtp=False):
        c = [r for r in rows if r["dataset"] == ds and r["ctx"] == ctx and r[key] is not None
             and not (skip_mtp and r["profile"] == MTP)]
        return (max if hi else min)(c, key=lambda r: r[key]) if c else None
    for ds, dsname in DATASETS:
        drows = [r for r in rows if r["dataset"] == ds]
        if not drows:
            continue
        top = max(r["ctx"] for r in drows)
        bits = []
        for key, nm, hi, nd, unit in [("prefill_tps", "best prefill", True, 0, " tok/s"), ("decode_tps", "best decode", True, 1, " tok/s"),
                                      ("ttft_s", "lowest TTFT", False, 2, " s")]:
            b = best(ds, key, top, hi)
            if b:
                bits.append(f"{nm}: **{b['setup']}** ({b[key]:,.{nd}f}{unit})")
        if bits:
            V.append(f"- **{dsname}, {ctx_label(top)} context:** " + "; ".join(bits) + ".")
        b = best(ds, "decode_tps", top, True, skip_mtp=True)
        if b and any(r["profile"] == MTP for r in drows):
            V.append(f"  - excluding MTP (not like-for-like), best decode at {ctx_label(top)}: **{b['setup']}** ({b['decode_tps']:,.1f} tok/s).")
    def ratio(ds, pa, pb, key):
        a = {r["ctx"]: r[key] for r in rows if r["dataset"] == ds and r["profile"] == pa and r[key]}
        b = {r["ctx"]: r[key] for r in rows if r["dataset"] == ds and r["profile"] == pb and r[key]}
        cm = sorted(set(a) & set(b), reverse=True)
        return [(c, a[c] / b[c]) for c in cm]
    for ds, dsname in DATASETS:
        for key, nm in [("prefill_tps", "prefill"), ("decode_tps", "decode")]:
            rr = ratio(ds, "qwen4-35b-a3b-vllm-fp8", "qwen4-35b-a3b-llamacpp-q8_0", key)
            if rr:
                V.append(f"- **vLLM FP8 vs llama.cpp Q8_0, {nm}, {dsname}:** {min(x for _, x in rr):.2f}x to "
                         f"{max(x for _, x in rr):.2f}x across contexts ({rr[0][1]:.2f}x at {ctx_label(rr[0][0])}, "
                         f"{rr[-1][1]:.2f}x at {ctx_label(rr[-1][0])}).")
        rr = ratio(ds, MTP, "qwen4-35b-a3b-vllm-fp8", "decode_tps")
        if rr:
            V.append(f"- **MTP decode speedup vs vLLM FP8, {dsname}:** {min(x for _, x in rr):.2f}x to "
                     f"{max(x for _, x in rr):.2f}x across contexts ({rr[0][1]:.2f}x at {ctx_label(rr[0][0])}, "
                     f"{rr[-1][1]:.2f}x at {ctx_label(rr[-1][0])}); speculative decoding, not like-for-like.")
    if cross:
        for p in present:
            a = {r["ctx"]: r["decode_tps"] for r in rows if r["profile"] == p and r["dataset"] == "notes" and r["decode_tps"]}
            b = {r["ctx"]: r["decode_tps"] for r in rows if r["profile"] == p and r["dataset"] == "code" and r["decode_tps"]}
            cm = sorted(set(a) & set(b))
            if cm:
                rs = [b[c] / a[c] for c in cm]
                V.append(f"- **{LABEL[p]}** decode on code vs notes: {min(rs):.2f}x to {max(rs):.2f}x of the notes speed.")
    L += ["## Verdict", ""] + (V or ["- (not enough runs yet)"]) + [""]

    # stats table
    keys = [k for k in [(p, ds) for p, *_ in SETUPS for ds, _ in DATASETS] if k in runs]
    L += ["## Per-run stats", "",
          "| Setup | Dataset | Runtime | Weights GB | Fully on GPU | VRAM after load GB (model) | Load time s | Server RAM after load GB | Run |",
          "|---|---|---|---|---|---|---|---|---|"]
    for p, ds in keys:
        d = runs[(p, ds)]; e = d["env"]; pr = e.get("profile", {}); g = e.get("gpu_resident", {})
        gp = g.get("pass")
        L.append(f"| {LABEL[p]} | {ds} | {pr.get('runtime', '–')} | {f(pr.get('weights_gb'), 1)} | "
                 f"{'PASS' if gp else ('**FAIL**' if gp is not None else '–')} | {f(g.get('vram_model_gb'), 1)} | "
                 f"{f(e.get('load_time_s'), 0)} | {f(g.get('server_ram_anon_gb'), 1)} | "
                 f"`{d['dir'].name}`{' (v1.0 run, reused)' if d['reused'] else ''} |")
    L += [""]

    for ds, dsname in DATASETS:
        drows = [r for r in rows if r["dataset"] == ds]
        if not drows:
            continue
        L += [f"## Matrix: {dsname}", "",
              "| Setup | Ctx | Prefill tok/s | Decode tok/s | TTFT s | VRAM total GB | VRAM model GB | KV @ ctx GB | "
              "Server RAM GB | Host RAM GB | Server CPU cores | Host CPU % | GPU busy % | GPU mem act. % | "
              "Decode BW GB/s (% of 5.3 TB/s) | Power avg/max W | J/token |",
              "|" + "---|" * 17]
        for r in drows:
            nm = r["setup"] + (" *(not like-for-like)*" if r["profile"] == MTP else "") + (" *(v1.0 run, reused)*" if r["reused_from_v1"] else "")
            L.append(f"| {nm} | {ctx_label(r['ctx'])} | {f(r['prefill_tps'])} | {f(r['decode_tps'], 1)} | {f(r['ttft_s'], 2)} | "
                     f"{f(r['vram_total_gb'], 1)} | {f(r['vram_model_gb'], 1)} | {f(r['kv_at_ctx_gb'], 2)} | "
                     f"{f(r['server_ram_gb'], 1)} | {f(r['host_ram_used_gb'], 0)} | {f(r['server_cpu_cores'], 2)} | "
                     f"{f(r['host_cpu_pct'], 1)} | {f(r['gpu_busy_pct'], 0)} | {f(r['gpu_mem_busy_pct'], 0)} | "
                     f"{f(r['est_decode_bw_gbs'], 0)} ({f(r['est_decode_bw_pct'], 0)}%) | "
                     f"{f(r['power_avg_w'], 0)}/{f(r['power_max_w'], 0)} | {f(r['j_per_token'], 2)} |")
        L += ["", f"![{ds} prefill](charts/{ds}_prefill.png)", f"![{ds} decode](charts/{ds}_decode.png)",
              f"![{ds} ttft](charts/{ds}_ttft.png)", ""]
    if cross:
        L += ["## Decode: notes vs code", "",
              "Speculative decoding (MTP) accepts more draft tokens on predictable text, so its decode speed can differ by dataset.", "",
              "![decode notes vs code](charts/decode_notes_vs_code.png)", ""]
    L += ["Notes: GPU/power figures average the whole request (prefill + decode); J/token = request energy / generated tokens "
          f"(prefill-dominated at long context). KV @ ctx is computed from the model config ({KV_BYTES_PER_TOKEN / 1024:.0f} KiB/token, "
          "BF16), not measured; runtimes reserve their own KV pools. Decode bandwidth = weight bytes read per token x decode tok/s. "
          "Raw data: matrix.csv and `speed.json` / `env.json` in each run dir.", ""]
    (OUT / "REPORT.md").write_text("\n".join(L))
    print("wrote", OUT / "REPORT.md", "and matrix.csv,", len(list(CH.glob("*.png"))), "charts;",
          "runs:", ", ".join(f"{LABEL[p]}/{ds}" for p, ds in keys))


if __name__ == "__main__":
    main()
