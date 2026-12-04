"""Study reports, releases and the cross-study index.

  report:  study.yaml + run folders -> matrix.csv, charts/, REPORT.md
  release: copy a finished report and its runs into the study version folder (frozen from then on)
  index:   one CSV row per (study, hardware, model, setup, suite, prompt length) across all studies
"""
import csv
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from . import config

RUN_ID = re.compile(r"^\d{8}-\d{6}$")  # full runs; smoke runs end in -smoke
PALETTE = ["#2a78d6", "#e07b28", "#1baa8a", "#9a4fc4", "#d6402a", "#7a7a7a", "#c4a000", "#00a0c4"]
COLUMNS = ["suite", "hardware", "model", "setup", "setup_id", "ctx", "prompt_tokens", "prefill_tps", "ttft_s",
           "decode_tps", "vram_total_gb", "vram_model_gb", "kv_at_ctx_gb", "server_ram_gb", "host_ram_used_gb",
           "server_cpu_cores", "host_cpu_pct", "gpu_busy_pct", "gpu_mem_busy_pct", "est_decode_bw_gbs",
           "est_decode_bw_pct", "power_avg_w", "power_max_w", "j_per_token", "like_for_like", "reused_from", "run_dir"]
METRIC = {"prefill": "prefill_tps", "decode": "decode_tps", "ttft": "ttft_s"}


def load_study(path):
    path = Path(path).resolve()
    st = config.load_yaml(path)
    st["dir"] = path.parent
    st["study_dir"] = path.parent.parent
    return st


def entries(st):
    """(hardware, setup_id, suite, reused_from, run-entry) for every run in the study."""
    for e in st["runs"]:
        hw = e.get("hardware", st["hardware"])
        for s in e.get("suites", []):
            yield hw, e["setup"], s, None, e
        for s, ver in (e.get("reuse") or {}).items():
            yield hw, e["setup"], s, str(ver), e


def run_path(root, hw, setup_id, suite):
    model, name = setup_id.split("/")
    return Path(root) / hw / model / name / suite


def latest(d):
    if not d.exists():
        return None
    runs = sorted(p for p in d.iterdir() if p.is_dir() and RUN_ID.match(p.name)
                  and (p / "speed.json").exists() and (p / "env.json").exists())
    return runs[-1] if runs else None


def find_runs(st, root):
    """Latest full run per study entry: in root, or for reused entries in the older version's raw/."""
    found = {}
    for hw, sid, suite, reused, e in entries(st):
        r = latest(run_path(root, hw, sid, suite))
        if r is None and reused:
            r = latest(run_path(st["study_dir"] / f"v{reused}" / "raw", hw, sid, suite))
        if r is not None:
            found[(hw, sid, suite)] = {"dir": r, "reused": reused, "entry": e,
                                       "speed": json.load(open(r / "speed.json")), "env": json.load(open(r / "env.json"))}
    return found


def build_rows(st, runs, rel_to):
    multi_hw = len({hw for hw, *_ in entries(st)}) > 1
    rows = []
    for (hw, sid, suite), d in runs.items():
        s_cfg, hwc = config.setup(sid), config.hardware(hw)
        m = config.model(s_cfg["model"])
        kv, peak = m.get("kv_bytes_per_token"), hwc.get("peak_bw_gbs")
        label = s_cfg.get("label", s_cfg["name"]) + (f" @ {hw}" if multi_hw else "")
        for s in sorted(d["speed"], key=lambda s: -s["ctx"]):
            bw = s.get("est_decode_bw_gbs")
            rows.append({
                "suite": suite, "hardware": hw, "model": s_cfg["model"], "setup": label, "setup_id": sid,
                "ctx": s["ctx"], "prompt_tokens": s.get("prompt_tokens"),
                "prefill_tps": s.get("prompt_tps_client"), "ttft_s": s.get("ttft_s"), "decode_tps": s.get("gen_tps_client"),
                "vram_total_gb": s.get("peak_vram_gb"), "vram_model_gb": s.get("peak_vram_model_gb"),
                "kv_at_ctx_gb": s["ctx"] * kv / 1e9 if kv else None,
                "server_ram_gb": s.get("server_ram_anon_peak_gb"), "host_ram_used_gb": s.get("host_ram_used_peak_gb"),
                "server_cpu_cores": s.get("server_cpu_cores"), "host_cpu_pct": s.get("host_cpu_pct"),
                "gpu_busy_pct": s.get("gpu_busy_avg_pct"), "gpu_mem_busy_pct": s.get("gpu_mem_busy_avg_pct"),
                "est_decode_bw_gbs": bw, "est_decode_bw_pct": 100 * bw / peak if bw and peak else None,
                "power_avg_w": s.get("power_avg_w"), "power_max_w": s.get("power_max_w"),
                "j_per_token": s.get("j_per_gen_token"),
                "like_for_like": s_cfg.get("like_for_like", True), "reused_from": d["reused"] or "",
                "run_dir": str(d["dir"].relative_to(rel_to)) if d["dir"].is_relative_to(rel_to) else str(d["dir"]),
            })
    order = {(e.get("hardware", st["hardware"]), e["setup"]): i for i, e in enumerate(st["runs"])}
    sorder = {s: i for i, s in enumerate(dict.fromkeys(s for _, _, s, _, _ in entries(st)))}
    rows.sort(key=lambda r: (sorder[r["suite"]], order[(r["hardware"], r["setup_id"])], -r["ctx"]))
    return rows


def ctx_label(c):
    return f"{c // 1024}k" if c >= 1024 else str(c)


def f(x, nd=0):
    return "–" if x is None else f"{x:,.{nd}f}"


def charts(st, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    ch = out / "charts"
    ch.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys((r["hardware"], r["setup_id"]) for r in rows))
    ent = {(e.get("hardware", st["hardware"]), e["setup"]): e for e in st["runs"]}
    color = {k: ent[k].get("color", PALETTE[i % len(PALETTE)]) for i, k in enumerate(keys)}
    style = {k: ent[k].get("linestyle", "-") for k in keys}
    label = {(r["hardware"], r["setup_id"]): r["setup"] + ("" if r["like_for_like"] else " (not like-for-like)") for r in rows}
    suites = list(dict.fromkeys(r["suite"] for r in rows))
    sname = st.get("suite_names", {})
    title = st.get("title", st["name"])

    def style_ax(ax, ctxs, ylabel, t):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ctxs); ax.set_xticklabels([ctx_label(c) for c in ctxs])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.invert_xaxis()  # longest prompt on the left
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("context (prompt tokens)"); ax.set_ylabel(ylabel); ax.set_title(t, fontsize=10)
        ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)

    made = []
    for suite in suites:
        srows = [r for r in rows if r["suite"] == suite]
        ctxs = sorted({r["ctx"] for r in srows})
        for key, ylabel, name in [("prefill_tps", "prefill tokens/s", "prefill"), ("decode_tps", "decode tokens/s", "decode"),
                                  ("ttft_s", "time to first token (s)", "ttft")]:
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for k in keys:
                pts = [(r["ctx"], r[key]) for r in srows if (r["hardware"], r["setup_id"]) == k and r[key] is not None]
                if pts:
                    ax.plot(*zip(*pts), marker="o", lw=2, color=color[k], ls=style[k], label=label[k])
            style_ax(ax, ctxs, ylabel, f"{title}: {name}, {sname.get(suite, suite)}")
            fig.tight_layout(); fig.savefig(ch / f"{suite}_{name}.png", dpi=150); plt.close(fig)
            made.append(f"{suite}_{name}.png")
    if len(suites) > 1:
        fig, ax = plt.subplots(figsize=(8.5, 5.2))
        marks, dashes = "os^D", ["-", ":", "-.", "--"]
        for k in keys:
            for i, suite in enumerate(suites):
                pts = [(r["ctx"], r["decode_tps"]) for r in rows
                       if (r["hardware"], r["setup_id"]) == k and r["suite"] == suite and r["decode_tps"]]
                if pts:
                    ax.plot(*zip(*pts), marker=marks[i % 4], lw=2, color=color[k], ls=dashes[i % 4],
                            label=f"{label[k]}, {suite}")
        style_ax(ax, sorted({r["ctx"] for r in rows}), "decode tokens/s", f"{title}: decode by dataset")
        ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3)
        fig.tight_layout(); fig.savefig(ch / "decode_by_suite.png", dpi=150); plt.close(fig)
        made.append("decode_by_suite.png")
    return made


def verdicts(st, rows):
    V = []
    sname = st.get("suite_names", {})
    for suite in dict.fromkeys(r["suite"] for r in rows):
        srows = [r for r in rows if r["suite"] == suite]
        top = max(r["ctx"] for r in srows)
        at = [r for r in srows if r["ctx"] == top]
        bits = []
        for key, nm, hi, nd, unit in [("prefill_tps", "best prefill", True, 0, " tok/s"),
                                      ("decode_tps", "best decode", True, 1, " tok/s"), ("ttft_s", "lowest TTFT", False, 2, " s")]:
            c = [r for r in at if r[key] is not None]
            if c:
                b = (max if hi else min)(c, key=lambda r: r[key])
                bits.append(f"{nm}: **{b['setup']}** ({b[key]:,.{nd}f}{unit})")
        V.append(f"- **{sname.get(suite, suite)}, {ctx_label(top)} context:** " + "; ".join(bits) + ".")
        c = [r for r in at if r["decode_tps"] and r["like_for_like"]]
        if c and len(c) < len([r for r in at if r["decode_tps"]]):
            b = max(c, key=lambda r: r["decode_tps"])
            V.append(f"  - like-for-like setups only, best decode: **{b['setup']}** ({b['decode_tps']:,.1f} tok/s).")
    for cmp in st.get("compare", []):
        ha, hb = cmp.get("hardware_a", st.get("hardware")), cmp.get("hardware_b", st.get("hardware"))
        for suite in dict.fromkeys(r["suite"] for r in rows):
            for mname in cmp.get("metrics", ["prefill", "decode"]):
                key = METRIC[mname]
                a = {r["ctx"]: r for r in rows if r["suite"] == suite and r["setup_id"] == cmp["a"] and r["hardware"] == ha and r[key]}
                b = {r["ctx"]: r for r in rows if r["suite"] == suite and r["setup_id"] == cmp["b"] and r["hardware"] == hb and r[key]}
                cm = sorted(set(a) & set(b), reverse=True)
                if not cm:
                    continue
                rr = [(c, a[c][key] / b[c][key]) for c in cm]
                V.append(f"- **{a[cm[0]]['setup']} vs {b[cm[0]]['setup']}, {mname}, {sname.get(suite, suite)}:** "
                         f"{min(x for _, x in rr):.2f}x to {max(x for _, x in rr):.2f}x across contexts "
                         f"({rr[0][1]:.2f}x at {ctx_label(rr[0][0])}, {rr[-1][1]:.2f}x at {ctx_label(rr[-1][0])}).")
    return V


def write_report(st, runs, rows, out, made):
    sname = st.get("suite_names", {})
    L = [f"# {st.get('title', st['name'])} (v{st['version']})", "",
         "Single-user speed and resource benchmark. Prefill tok/s = prompt tokens / time to first token; decode tok/s = "
         "(generated tokens - 1) / first-to-last-token time; both client-timed so every runtime is measured the same way. "
         "Median of the timed requests per prompt length.", ""]
    if any(not r["like_for_like"] for r in rows):
        L += ["> Setups marked *not like-for-like* use speculative decoding: their decode speed depends on how "
              "predictable the text is. Compare them only as a separate data point.", ""]
    if any(r["reused_from"] for r in rows):
        L += ["Rows marked *reused* are measurements from the named earlier version, not re-run.", ""]
    L += ["## Verdict", ""] + (verdicts(st, rows) or ["- (not enough runs yet)"]) + [""]
    L += ["## Runs", "", "| Setup | Hardware | Suite | Runtime | Weights GB | Fully on GPU | Model memory after load GB | "
          "Load time s | Run |", "|---|---|---|---|---|---|---|---|---|"]
    for (hw, sid, suite), d in runs.items():
        e, g = d["env"], d["env"].get("gpu_resident", {})
        spec = e.get("spec") or e.get("profile") or {}
        rt = spec.get("runtime_version") or spec.get("runtime", "–")
        gp = g.get("pass")
        lab = next(r["setup"] for r in rows if (r["hardware"], r["setup_id"], r["suite"]) == (hw, sid, suite))
        L.append(f"| {lab} | {hw} | {suite} | {rt} | {f(spec.get('weights_gb'), 1)} | "
                 f"{'PASS' if gp else ('**FAIL**' if gp is False else g.get('note', '–'))} | {f(g.get('vram_model_gb'), 1)} | "
                 f"{f(e.get('load_time_s'), 0)} | `{d['dir'].name}`{' (reused from v' + d['reused'] + ')' if d['reused'] else ''} |")
    L += [""]
    for suite in dict.fromkeys(r["suite"] for r in rows):
        L += [f"## Matrix: {sname.get(suite, suite)}", "",
              "| Setup | Ctx | Prefill tok/s | Decode tok/s | TTFT s | GPU mem total GB | GPU mem model GB | KV @ ctx GB | "
              "Server RAM GB | Host RAM GB | Server CPU cores | Host CPU % | GPU busy % | GPU mem act. % | "
              "Decode BW GB/s (% of peak) | Power avg/max W | J/token |", "|" + "---|" * 17]
        for r in (r for r in rows if r["suite"] == suite):
            nm = r["setup"] + ("" if r["like_for_like"] else " *(not like-for-like)*") + (" *(reused)*" if r["reused_from"] else "")
            L.append(f"| {nm} | {ctx_label(r['ctx'])} | {f(r['prefill_tps'])} | {f(r['decode_tps'], 1)} | {f(r['ttft_s'], 2)} | "
                     f"{f(r['vram_total_gb'], 1)} | {f(r['vram_model_gb'], 1)} | {f(r['kv_at_ctx_gb'], 2)} | "
                     f"{f(r['server_ram_gb'], 1)} | {f(r['host_ram_used_gb'], 0)} | {f(r['server_cpu_cores'], 2)} | "
                     f"{f(r['host_cpu_pct'], 1)} | {f(r['gpu_busy_pct'], 0)} | {f(r['gpu_mem_busy_pct'], 0)} | "
                     f"{f(r['est_decode_bw_gbs'], 0)} ({f(r['est_decode_bw_pct'], 0)}%) | "
                     f"{f(r['power_avg_w'], 0)}/{f(r['power_max_w'], 0)} | {f(r['j_per_token'], 2)} |")
        L += [""] + [f"![{c}](charts/{c})" for c in made if c.startswith(suite + "_")] + [""]
    if "decode_by_suite.png" in made:
        L += ["## Decode by dataset", "", "![decode by dataset](charts/decode_by_suite.png)", ""]
    L += ["GPU and power figures average the whole request (prefill + decode); J/token = request energy / generated "
          "tokens. KV @ ctx comes from the model config, not measured. Decode bandwidth = weight bytes read per token x "
          "decode tok/s (not meaningful for speculative decoding).", ""]
    (out / "REPORT.md").write_text("\n".join(L))


def report(study_yaml, root=None, out=None):
    """root: where the runs are (default results/; use the version's raw/ to rebuild a frozen release)."""
    st = load_study(study_yaml)
    root = Path(root) if root else config.ROOT / "results"
    out = Path(out) if out else config.ROOT / "results" / "reports" / st["name"] / f"v{st['version']}"
    runs = find_runs(st, root)
    if not runs:
        sys.exit(f"no runs found under {root}")
    rows = build_rows(st, runs, root)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "matrix.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    made = charts(st, rows, out)
    write_report(st, runs, rows, out, made)
    missing = [k for k in ((hw, sid, s) for hw, sid, s, _, _ in entries(st)) if k not in runs]
    print(f"wrote {out.relative_to(config.ROOT) if out.is_relative_to(config.ROOT) else out}: "
          f"{len(runs)} runs, {len(rows)} rows, {len(made)} charts" + (f"; missing: {missing}" if missing else ""))
    return out, runs


def _scrub(text, loc):
    return text.replace(loc["hf_cache"], "${HF_CACHE}").replace(str(config.ROOT) + "/", "")


def release(study_yaml, force=False):
    """Freeze a study version: raw runs, matrix, charts and report into studies/<name>/v<version>/."""
    st = load_study(study_yaml)
    dest = st["dir"]
    if (dest / "results" / "matrix.csv").exists() and not force:
        sys.exit(f"{dest.relative_to(config.ROOT)} is already released (use --force to overwrite)")
    loc = config.local()
    out, runs = report(study_yaml)
    for (hw, sid, suite), d in runs.items():
        tgt = run_path(dest / "raw", hw, sid, suite) / d["dir"].name
        if d["dir"].resolve() == tgt.resolve():
            continue
        tgt.mkdir(parents=True, exist_ok=True)
        for p in d["dir"].iterdir():
            if p.is_file():
                t = p.read_text(errors="replace")
                if p.name == "env.json":
                    e = json.loads(t)
                    e.pop("containers_end", None)
                    t = json.dumps(e, indent=1, default=str) + "\n"
                (tgt / p.name).write_text(_scrub(t, loc))
    (dest / "results").mkdir(exist_ok=True)
    (dest / "report").mkdir(exist_ok=True)
    shutil.copy(out / "matrix.csv", dest / "results" / "matrix.csv")
    shutil.copytree(out / "charts", dest / "results" / "charts", dirs_exist_ok=True)
    # the report sits in report/, the charts in results/charts/
    (dest / "report" / "technical-report.md").write_text(
        (out / "REPORT.md").read_text().replace("](charts/", "](../results/charts/"))
    write_manifest(dest)
    print(f"released into {dest.relative_to(config.ROOT)}; add a README.md there (see the other versions)")


def write_manifest(d):
    lines = []
    for p in sorted(x for x in d.rglob("*") if x.is_file() and x.name != "MANIFEST.sha256"):
        lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d)}")
    (d / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def index():
    """index.csv: the latest released version of every study, one row per setup x suite x prompt length."""
    rows = []
    for sdir in sorted(p for p in (config.ROOT / "studies").iterdir() if p.is_dir()):
        vers = sorted((v for v in sdir.glob("v*") if (v / "study.yaml").exists() and (v / "raw").exists()),
                      key=lambda v: [int(x) for x in re.findall(r"\d+", v.name)])
        if not vers:
            continue
        st = load_study(vers[-1] / "study.yaml")
        runs = find_runs(st, vers[-1] / "raw")
        for r in build_rows(st, runs, config.ROOT):
            rows.append({"study": st["name"], "version": st["version"], **r})
    cols = ["study", "version"] + COLUMNS
    with open(config.ROOT / "index.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote index.csv: {len(rows)} rows from {len({r['study'] for r in rows})} studies")
