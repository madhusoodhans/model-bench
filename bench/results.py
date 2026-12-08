"""Results folders: one shareable folder per benchmark test, built from a plan and its runs.

  results/<date>_<model>_<hardware>_<name>/
    README.md      for people: machine, model, setups, datasets, tables, charts, findings, checks, notes
    results.yaml   the same, for scripts (index.csv is built from these)
    matrix.csv     every measured column, one row per setup x dataset x prompt length
    plan.yaml      what was run
    charts/        prefill, decode, time to first token per dataset
    raw/<hardware>/<model>/<setup>/<suite>/<run-id>/   per-request data of every run used
    MANIFEST.sha256

Runs are read from runs/ (scratch, not in git) or, for `reuse` entries, from another results folder.
The README's Notes section is written by the person who ran the test and survives rebuilds.
"""
import csv
import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

from . import config

RESULTS = config.ROOT / "results"
RUNS = config.ROOT / "runs"
RUN_ID = re.compile(r"^\d{8}-\d{6}$")  # full runs; smoke runs end in -smoke
PALETTE = ["#2a78d6", "#e07b28", "#1baa8a", "#9a4fc4", "#d6402a", "#7a7a7a", "#c4a000", "#00a0c4"]
COLUMNS = ["suite", "hardware", "model", "setup", "setup_id", "ctx", "prompt_tokens", "prefill_tps", "ttft_s",
           "decode_tps", "vram_total_gb", "vram_model_gb", "kv_at_ctx_gb", "server_ram_gb", "host_ram_used_gb",
           "server_cpu_cores", "host_cpu_pct", "gpu_busy_pct", "gpu_mem_busy_pct", "est_decode_bw_gbs",
           "est_decode_bw_pct", "power_avg_w", "power_max_w", "j_per_token", "like_for_like", "reused_from", "run_dir"]
# Present only when the runs recorded them (speculative decoding on vLLM); shown after decode_tps.
MTP_COLUMNS = ["mtp_acceptance_rate", "mtp_tokens_per_step"]
METRIC = {"prefill": "prefill_tps", "decode": "decode_tps", "ttft": "ttft_s"}
NOTES_START, NOTES_END = "<!-- notes: written by whoever ran the test; kept when the README is rebuilt -->", "<!-- end notes -->"


# ---------------------------------------------------------------- plan and runs
def load_plan(path):
    p = config.load_yaml(path)
    p["_path"] = Path(path).resolve()
    return p


def entries(plan):
    """(hardware, setup_id, suite, reused_from) for every run the plan asks for."""
    for e in plan["runs"]:
        hw = e.get("hardware", plan["hardware"])
        for s in e.get("suites", []):
            yield hw, e["setup"], s, None
        for s, src in (e.get("reuse") or {}).items():
            yield hw, e["setup"], s, str(src)


def run_dir(root, hw, setup_id, suite):
    model, name = setup_id.split("/")
    return Path(root) / hw / model / name / suite


def latest(d):
    if not d.exists():
        return None
    runs = sorted(p for p in d.iterdir() if p.is_dir() and RUN_ID.match(p.name)
                  and (p / "speed.json").exists() and (p / "env.json").exists())
    return runs[-1] if runs else None


def find_runs(plan, root):
    """Latest full run per plan entry; reused entries come from results/<folder>/raw/."""
    found = {}
    for hw, sid, suite, reused in entries(plan):
        r = latest(run_dir(root, hw, sid, suite))
        if r is None and reused:
            r = latest(run_dir(RESULTS / reused / "raw", hw, sid, suite))
        if r is not None:
            found[(hw, sid, suite)] = {"dir": r, "reused": reused,
                                       "speed": json.load(open(r / "speed.json")), "env": json.load(open(r / "env.json"))}
    return found


def folder_name(plan, runs):
    if plan.get("folder"):
        return plan["folder"]
    dates = sorted(d["dir"].name[:8] for d in runs.values() if not d["reused"]) or sorted(d["dir"].name[:8] for d in runs.values())
    date = f"{dates[0][:4]}-{dates[0][4:6]}-{dates[0][6:]}" if dates else f"{dt.date.today()}"
    models = sorted({sid.split("/")[0] for _, sid, _, _ in entries(plan)})
    hws = sorted({hw for hw, *_ in entries(plan)})
    return "_".join([date, models[0] if len(models) == 1 else "multi-model",
                     hws[0] if len(hws) == 1 else "multi-hardware", plan["name"]])


# ---------------------------------------------------------------- rows
def columns(rows):
    """matrix.csv columns: the MTP ones are added only when some row has them, so older folders rebuild unchanged."""
    if not any(r.get(c) is not None for r in rows for c in MTP_COLUMNS):
        return list(COLUMNS)
    i = COLUMNS.index("decode_tps") + 1
    return COLUMNS[:i] + MTP_COLUMNS + COLUMNS[i:]


def build_rows(plan, runs, rel_to):
    multi_hw = len({hw for hw, *_ in entries(plan)}) > 1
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
            if s.get("spec_acceptance_rate") is not None:  # speculative decoding on vLLM
                rows[-1]["mtp_acceptance_rate"] = s["spec_acceptance_rate"]
                rows[-1]["mtp_tokens_per_step"] = s.get("spec_mean_accept_len")
    order = {(e.get("hardware", plan["hardware"]), e["setup"]): i for i, e in enumerate(plan["runs"])}
    sorder = {s: i for i, s in enumerate(dict.fromkeys(s for _, _, s, _ in entries(plan)))}
    rows.sort(key=lambda r: (sorder[r["suite"]], order[(r["hardware"], r["setup_id"])], -r["ctx"]))
    return rows


def ctx_label(c):
    return f"{c // 1024}k" if c >= 1024 else str(c)


def f(x, nd=0):
    return "–" if x is None else f"{x:,.{nd}f}"


# ---------------------------------------------------------------- charts and findings
def charts(plan, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    ch = out / "charts"
    if ch.exists():
        shutil.rmtree(ch)
    ch.mkdir(parents=True)
    keys = list(dict.fromkeys((r["hardware"], r["setup_id"]) for r in rows))
    ent = {(e.get("hardware", plan["hardware"]), e["setup"]): e for e in plan["runs"]}
    color = {k: ent[k].get("color", PALETTE[i % len(PALETTE)]) for i, k in enumerate(keys)}
    style = {k: ent[k].get("linestyle", "-") for k in keys}
    label = {(r["hardware"], r["setup_id"]): r["setup"] + ("" if r["like_for_like"] else " (not like-for-like)") for r in rows}
    suites = list(dict.fromkeys(r["suite"] for r in rows))
    sname = plan.get("suite_names", {})
    title = plan.get("title", plan["name"])

    def style_ax(ax, ctxs, ylabel, t):
        ax.set_xscale("log", base=2)
        ax.set_xticks(ctxs); ax.set_xticklabels([ctx_label(c) for c in ctxs])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.invert_xaxis()  # longest prompt on the left
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.set_xlabel("context (prompt tokens)"); ax.set_ylabel(ylabel); ax.set_title(t, fontsize=10)
        ax.grid(alpha=.3); ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1 if max(map(len, label.values())) > 50 else 3)  # long labels: one per line, so they are not cut off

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
        pk = [(k, [(r["ctx"], 100 * r["mtp_acceptance_rate"]) for r in srows
                   if (r["hardware"], r["setup_id"]) == k and r.get("mtp_acceptance_rate") is not None]) for k in keys]
        if any(pts for _, pts in pk):  # only for runs that recorded speculative-decoding counters
            fig, ax = plt.subplots(figsize=(7.5, 4.8))
            for k, pts in pk:
                if pts:
                    ax.plot(*zip(*pts), marker="o", lw=2, color=color[k], ls=style[k], label=label[k])
            style_ax(ax, ctxs, "draft tokens accepted (%)", f"{title}: MTP draft acceptance, {sname.get(suite, suite)}")
            ax.set_ylim(0, 100)
            fig.tight_layout(); fig.savefig(ch / f"{suite}_acceptance.png", dpi=150); plt.close(fig)
            made.append(f"{suite}_acceptance.png")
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


def findings(plan, rows):
    V = []
    sname = plan.get("suite_names", {})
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
        V.append(f"**{sname.get(suite, suite)}, {ctx_label(top)} prompt:** " + "; ".join(bits) + ".")
        c = [r for r in at if r["decode_tps"] and r["like_for_like"]]
        if c and len(c) < len([r for r in at if r["decode_tps"]]):
            b = max(c, key=lambda r: r["decode_tps"])
            V.append(f"**{sname.get(suite, suite)}, {ctx_label(top)} prompt, like-for-like setups only:** "
                     f"best decode **{b['setup']}** ({b['decode_tps']:,.1f} tok/s).")
    for cmp in plan.get("compare", []):
        ha, hb = cmp.get("hardware_a", plan.get("hardware")), cmp.get("hardware_b", plan.get("hardware"))
        for suite in dict.fromkeys(r["suite"] for r in rows):
            for mname in cmp.get("metrics", ["prefill", "decode"]):
                key = METRIC[mname]
                a = {r["ctx"]: r for r in rows if r["suite"] == suite and r["setup_id"] == cmp["a"] and r["hardware"] == ha and r[key]}
                b = {r["ctx"]: r for r in rows if r["suite"] == suite and r["setup_id"] == cmp["b"] and r["hardware"] == hb and r[key]}
                cm = sorted(set(a) & set(b), reverse=True)
                if not cm:
                    continue
                rr = [(c, a[c][key] / b[c][key]) for c in cm]
                V.append(f"**{a[cm[0]]['setup']} vs {b[cm[0]]['setup']}, {mname}, {sname.get(suite, suite)}:** "
                         f"{min(x for _, x in rr):.2f}x to {max(x for _, x in rr):.2f}x across prompt lengths "
                         f"({rr[0][1]:.2f}x at {ctx_label(rr[0][0])}, {rr[-1][1]:.2f}x at {ctx_label(rr[-1][0])}).")
    return V


# ---------------------------------------------------------------- per-run facts (new and older env.json formats)
def run_facts(d):
    e = d["env"]
    spec = e.get("spec") or {}
    prof = e.get("profile") or {}
    srv = spec.get("server") or prof.get("server") or {}
    cmd = e.get("server_cmd")
    if not cmd and srv:
        cmd = (["docker", "run", "--name", srv.get("container", "mb-server")] + srv.get("docker_args", [])
               + [srv.get("image", "")] + srv.get("args", []))
    g = e.get("gpu_resident", {})
    sha = e.get("suite_sha256") or (e.get("suites_sha256_16") or {})
    return {"runtime_version": spec.get("runtime_version") or prof.get("runtime"),
            "image": (e.get("server_build") or {}).get("image") or srv.get("image"),
            "image_id": (e.get("server_build") or {}).get("image_id"),
            "weights_gb": spec.get("weights_gb") or prof.get("weights_gb"),
            "weights": spec.get("weights") or {}, "weights_text": prof.get("weights"),
            "gpu_resident": g.get("pass"), "resident_note": g.get("note"),
            "vram_model_gb": g.get("vram_model_gb"), "load_time_s": e.get("load_time_s"),
            "bench_commit": e.get("bench_commit"), "date": e.get("date"), "server_cmd": cmd, "suite_sha": sha}


def suite_ok(suite, sha):
    cur = hashlib.sha256((config.suite(suite) / "suite.json").read_bytes()).hexdigest()
    if isinstance(sha, str):
        return sha == cur
    old = {"notes-v1": "v1.json", "code-v1": "code-v1.json"}.get(suite)  # older runs keyed by file name, 16 hex chars
    return bool(old and sha.get(old) == cur[:16])


def git_user():
    r = subprocess.run(["git", "-C", str(config.ROOT), "config", "user.name"], capture_output=True, text=True)
    return r.stdout.strip() or None


# ---------------------------------------------------------------- README.md and results.yaml
def write_readme(plan, folder, runs, rows, made, notes):
    sname = plan.get("suite_names", {})
    facts = {k: run_facts(d) for k, d in runs.items()}
    hws = list(dict.fromkeys(hw for hw, *_ in runs))
    models = list(dict.fromkeys(sid.split("/")[0] for _, sid, _ in runs))
    dates = sorted(str(v["date"])[:10] for v in facts.values() if v["date"])
    commits = sorted({v["bench_commit"] for v in facts.values() if v["bench_commit"]})
    L = [f"# {plan.get('title', plan['name'])}", ""]
    meta = [f"Run {dates[0] if dates else '?'}" + (f" to {dates[-1]}" if dates and dates[-1] != dates[0] else "")]
    if plan.get("run_by"):
        meta.append(f"by {plan['run_by']}")
    meta.append("model-bench commit " + (", ".join(commits) if commits else "not recorded (older runs)"))
    L += [" · ".join(meta), ""]
    if plan.get("summary"):
        L += [plan["summary"].strip(), ""]

    L += ["## Machine", ""]
    for hw in hws:
        h = config.hardware(hw)
        L.append(f"- **{h.get('display', hw)}** (`hardware/{hw}.yaml`): {h['vendor']} {h.get('arch', '')}, "
                 f"{h.get('memory_gb', '?')} GB{' unified' if h.get('unified_memory') else ''} memory, "
                 f"peak bandwidth {f(h.get('peak_bw_gbs'))} GB/s")
    L += ["", "## Model", ""]
    for mname in models:
        m = config.model(mname)
        L.append(f"- **{m.get('display', mname)}** (`models/{mname}.yaml`): {m.get('hf_id', '')}, {m.get('architecture', '')}")
    L += ["", "## Setups", "", "| Setup | Runtime | Weights | Precision |", "|---|---|---|---|"]
    for e in plan["runs"]:
        s = config.setup(e["setup"])
        w = config.model(s["model"])["weights"][s["weights"]]
        L.append(f"| {s.get('label', s['name'])}{'' if s.get('like_for_like', True) else ' ¹'} (`setups/{e['setup']}.yaml`) | "
                 f"{config.runtime(s['runtime']).get('version', s['runtime'])} | "
                 f"{w['repo']}{'/' + w['file'] if w.get('file') else ''} @ `{w['revision'][:8]}` ({w.get('size_gb', '?')} GB) | "
                 f"{s.get('precision', s['weights'])} |")
    nl = [config.setup(e["setup"]) for e in plan["runs"] if not config.setup(e["setup"]).get("like_for_like", True)]
    if nl:
        L += ["", "¹ Not like-for-like: " + "; ".join(f"{s.get('label')}: {s.get('speculative', 'speculative decoding')}" for s in nl)
              + ". Its decode speed depends on how predictable the text is."]
    L += ["", "<details><summary>Exact server commands</summary>", ""]
    seen = {}
    for (hw, sid, suite), v in facts.items():  # one block per distinct command
        seen.setdefault(" ".join(map(str, v["server_cmd"] or ["(not recorded)"])), []).append(f"{sid} [{suite}]")
    for cmd, who in seen.items():
        L += [f"**{', '.join(who)}**", "", "```", cmd, "```", ""]
    L += ["</details>", "", "## Datasets", ""]
    for suite in dict.fromkeys(r["suite"] for r in rows):
        sj = json.load(open(config.suite(suite) / "suite.json"))
        sp = sj["speed"]
        L.append(f"- **{suite}**{', ' + sname[suite] if suite in sname else ''}: `suites/{suite}/`, {sp['warmup']} warmup + {sp['timed_runs']} "
                 f"timed requests per prompt length, {sp['gen_tokens']} output tokens, instruction: \"{sp['instruction']}\"")
    ctxs = sorted({r["ctx"] for r in rows})
    L += [f"- Prompt lengths: {', '.join(ctx_label(c) for c in ctxs)} tokens. Temperature 0, seed 42, EOS ignored, "
          "prompt caching off. Numbers are medians of the timed requests.", ""]

    F = findings(plan, rows)
    L += ["## Findings", ""] + [f"- {x}" for x in F] + [""]

    L += ["## Results", ""]
    for suite in dict.fromkeys(r["suite"] for r in rows):
        srows = [r for r in rows if r["suite"] == suite]
        sc = sorted({r["ctx"] for r in srows})
        pick = [c for c in (sc[0], 32768, sc[-1]) if c in sc]
        pick = list(dict.fromkeys(pick))
        has_mtp = any(r.get("mtp_acceptance_rate") is not None for r in srows)
        L += [f"### {sname.get(suite, suite)}" + (f", `{suite}`" if suite in sname else ""), "",
              "| Setup | " + " | ".join(f"TTFT s @ {ctx_label(c)}" for c in pick) + " | "
              + " | ".join(f"Decode tok/s @ {ctx_label(c)}" for c in pick) + f" | Prefill tok/s @ {ctx_label(sc[-1])} |"
              + (f" MTP draft acceptance % @ {' / '.join(ctx_label(c) for c in pick)} |" if has_mtp else ""),
              "|---|" + "---|" * (2 * len(pick) + 1 + has_mtp)]
        for k in dict.fromkeys((r["hardware"], r["setup_id"]) for r in srows):
            by = {r["ctx"]: r for r in srows if (r["hardware"], r["setup_id"]) == k}
            r0 = next(iter(by.values()))
            nm = r0["setup"] + ("" if r0["like_for_like"] else " ¹") + (f" (reused from `{r0['reused_from']}`)" if r0["reused_from"] else "")
            L.append(f"| {nm} | " + " | ".join(f(by[c]["ttft_s"], 2) if c in by else "–" for c in pick) + " | "
                     + " | ".join(f(by[c]["decode_tps"], 1) if c in by else "–" for c in pick) + " | "
                     + (f(by[sc[-1]]["prefill_tps"]) if sc[-1] in by else "–") + " |"
                     + ((" " + " / ".join(f(100 * by[c]["mtp_acceptance_rate"]) if c in by and by[c].get("mtp_acceptance_rate") is not None
                                          else "–" for c in pick) + " |") if has_mtp else ""))
        L += [""] + [f"![{c}](charts/{c})" for c in made if c.startswith(suite + "_")] + [""]
    if "decode_by_suite.png" in made:
        L += ["![decode by dataset](charts/decode_by_suite.png)", ""]
    if any(r.get("mtp_acceptance_rate") is not None for r in rows):
        L += ["MTP draft acceptance = accepted draft tokens / drafted tokens, from the server's speculative-decoding counters "
              "(`mtp_acceptance_rate` in matrix.csv; `mtp_tokens_per_step` = 1 + accepted tokens / drafts is the average number "
              "of tokens produced per decoding step).", ""]
    L += ["Every measured column (GPU memory, KV size, CPU/RAM, GPU busy, bandwidth estimate, power, J/token) for every "
          "prompt length is in [matrix.csv](matrix.csv) and [results.yaml](results.yaml); per-request data is in `raw/`.", ""]

    L += ["## Checks", "", "| Setup | Dataset | Fully on GPU | Model memory after load GB | Load time s | Dataset checksum | Run |",
          "|---|---|---|---|---|---|---|"]
    for (hw, sid, suite), v in facts.items():
        gp = v["gpu_resident"]
        L.append(f"| {sid} | {suite} | {'PASS' if gp else ('**FAIL**' if gp is False else (v['resident_note'] or '–'))} | "
                 f"{f(v['vram_model_gb'], 1)} | {f(v['load_time_s'], 0)} | {'OK' if suite_ok(suite, v['suite_sha']) else '**CHANGED**'} | "
                 f"`{runs[(hw, sid, suite)]['dir'].name}`{' (reused)' if runs[(hw, sid, suite)]['reused'] else ''} |")
    L += ["", "## How to rerun", "", f"```\npython -m bench run results/{folder}/plan.yaml\n```", "",
          "Server images and build recipes are described in the runtime files named under Setups.", ""]
    L += ["## Notes", "", NOTES_START, notes.strip() if notes else "_Add context here: why this test was run, anything "
          "unusual about the machine or the runs, and caveats for readers._", NOTES_END, ""]
    return "\n".join(L), F


def rnd(x):
    return float(f"{x:.4g}") if isinstance(x, float) else x


def results_yaml(plan, folder, runs, rows, F):
    facts = {k: run_facts(d) for k, d in runs.items()}
    out = {"title": plan.get("title", plan["name"]), "folder": folder, "run_by": plan.get("run_by"),
           "dates": sorted({str(v["date"])[:10] for v in facts.values() if v["date"]}),
           "bench_commits": sorted({v["bench_commit"] for v in facts.values() if v["bench_commit"]}),
           "hardware": [], "models": [], "setups": [], "datasets": [], "results": [], "findings": F}
    for hw in dict.fromkeys(hw for hw, *_ in runs):
        h = config.hardware(hw)
        out["hardware"].append({k: h.get(k) for k in ("name", "display", "vendor", "arch", "gpus", "memory_gb",
                                                       "unified_memory", "peak_bw_gbs")})
    for mname in dict.fromkeys(sid.split("/")[0] for _, sid, _ in runs):
        m = config.model(mname)
        out["models"].append({"name": mname, "display": m.get("display"), "hf_id": m.get("hf_id"),
                              "architecture": m.get("architecture")})
    for e in plan["runs"]:
        s = config.setup(e["setup"])
        w = config.model(s["model"])["weights"][s["weights"]]
        rt = config.runtime(s["runtime"])
        out["setups"].append({"id": e["setup"], "label": s.get("label"), "runtime": s["runtime"],
                              "runtime_version": rt.get("version"), "image": rt.get("image"),
                              "weights": {k: w.get(k) for k in ("repo", "revision", "file", "size_gb")},
                              "precision": s.get("precision"), "like_for_like": s.get("like_for_like", True),
                              "speculative": s.get("speculative")})
    for suite in dict.fromkeys(r["suite"] for r in rows):
        out["datasets"].append({"id": suite, "description": plan.get("suite_names", {}).get(suite),
                                "sha256": hashlib.sha256((config.suite(suite) / "suite.json").read_bytes()).hexdigest()})
    keep = [c for c in columns(rows) if c not in ("suite", "hardware", "model", "setup", "setup_id", "like_for_like",
                                            "reused_from", "run_dir")]
    for (hw, sid, suite), d in runs.items():
        v = facts[(hw, sid, suite)]
        out["results"].append({
            "setup": sid, "dataset": suite, "hardware": hw, "run": d["dir"].name, "reused_from": d["reused"],
            "fully_on_gpu": v["gpu_resident"], "image_id": v["image_id"], "load_time_s": v["load_time_s"],
            "by_prompt_length": [{k: rnd(r.get(k)) for k in keep} for r in rows
                                 if (r["hardware"], r["setup_id"], r["suite"]) == (hw, sid, suite)]})
    return yaml.safe_dump(out, sort_keys=False, allow_unicode=True, width=120)


# ---------------------------------------------------------------- build / save / index
def scrub(text, loc):
    """Remove machine-specific paths before results are shared."""
    home = str(Path.home())
    return (text.replace(loc["hf_cache"], "${HF_CACHE}").replace(str(config.ROOT) + "/", "")
            .replace(home + "/", "~/"))


def write_manifest(d):
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(d)}"
             for p in sorted(x for x in d.rglob("*") if x.is_file() and x.name != "MANIFEST.sha256")]
    (d / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")


def build(dest, plan, runs):
    """Write README.md (keeping its Notes), results.yaml, matrix.csv, charts/ and MANIFEST into dest."""
    folder = dest.name
    rows = build_rows(plan, runs, dest)
    with open(dest / "matrix.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns(rows))
        w.writeheader()
        w.writerows(rows)
    made = charts(plan, rows, dest)
    notes = None
    if (dest / "README.md").exists():
        m = re.search(re.escape(NOTES_START) + r"\n(.*?)\n" + re.escape(NOTES_END), (dest / "README.md").read_text(), re.S)
        notes = m.group(1) if m else None
    text, F = write_readme(plan, folder, runs, rows, made, notes)
    (dest / "README.md").write_text(text)
    (dest / "results.yaml").write_text(results_yaml(plan, folder, runs, rows, F))
    write_manifest(dest)
    missing = [k for k in ((hw, sid, s) for hw, sid, s, _ in entries(plan)) if k not in runs]
    print(f"wrote results/{folder}/: {len(runs)} runs, {len(rows)} rows, {len(made)} charts"
          + (f"; MISSING runs: {missing}" if missing else ""))
    return rows


def save(plan_path, force=False):
    """Create or update results/<folder>/ from the plan's latest runs in runs/."""
    plan = load_plan(plan_path)
    loc = config.local()
    runs = find_runs(plan, RUNS)
    if not runs:
        sys.exit("no finished runs for this plan in runs/")
    plan.setdefault("run_by", git_user())
    folder = folder_name(plan, runs)
    dest = RESULTS / folder
    if dest.exists() and not force and (dest / "results.yaml").exists():
        sys.exit(f"results/{folder}/ exists; use --force to update it (its Notes are kept)")
    dest.mkdir(parents=True, exist_ok=True)
    for (hw, sid, suite), d in list(runs.items()):
        tgt = run_dir(dest / "raw", hw, sid, suite) / d["dir"].name
        if d["dir"].resolve() != tgt.resolve():
            tgt.mkdir(parents=True, exist_ok=True)
            for p in d["dir"].iterdir():
                if p.is_file():
                    t = p.read_text(errors="replace")
                    if p.name == "env.json":
                        e = json.loads(t)
                        e.pop("containers_end", None)
                        t = json.dumps(e, indent=1, default=str) + "\n"
                    (tgt / p.name).write_text(scrub(t, loc))
        runs[(hw, sid, suite)].update(dir=tgt, env=json.load(open(tgt / "env.json")))  # the scrubbed copy
    used = {runs[k]["dir"].resolve() for k in runs}
    for old in [p for p in (dest / "raw").glob("*/*/*/*/*") if p.is_dir() and p.resolve() not in used]:
        if not any(r["reused"] and r["dir"].resolve() == old.resolve() for r in runs.values()):
            shutil.rmtree(old)  # superseded run from an earlier save
    pl = {k: v for k, v in plan.items() if not k.startswith("_")}
    (dest / "plan.yaml").write_text(yaml.safe_dump(pl, sort_keys=False, allow_unicode=True, width=120))
    build(dest, plan, runs)
    return dest


def rebuild(folder):
    """Regenerate a results folder from its own raw/ and plan.yaml (Notes are kept)."""
    dest = Path(folder).resolve()
    plan = load_plan(dest / "plan.yaml")
    runs = find_runs(plan, dest / "raw")
    return build(dest, plan, runs)


def index():
    """index.csv: every results folder, one row per setup x dataset x prompt length."""
    rows = []
    for d in sorted(p for p in RESULTS.iterdir() if (p / "results.yaml").exists()):
        y = config.load_yaml(d / "results.yaml")
        labels = {s["id"]: s for s in y["setups"]}
        for r in y["results"]:
            s = labels[r["setup"]]
            for m in r["by_prompt_length"]:
                rows.append({"folder": d.name, "hardware": r["hardware"], "model": r["setup"].split("/")[0],
                             "setup": r["setup"], "label": s["label"], "runtime": s["runtime_version"],
                             "precision": s["precision"], "like_for_like": s["like_for_like"], "dataset": r["dataset"],
                             "fully_on_gpu": r["fully_on_gpu"], "reused_from": r["reused_from"] or "", **m})
    if not rows:
        sys.exit("no results folders with results.yaml")
    with open(config.ROOT / "index.csv", "w", newline="") as fh:
        cols = list(dict.fromkeys(k for r in rows for k in r))  # union: MTP columns appear only for some folders
        mtp = [c for c in MTP_COLUMNS if c in cols]
        cols = [c for c in cols if c not in mtp]
        i = cols.index("decode_tps") + 1 if "decode_tps" in cols else len(cols)
        w = csv.DictWriter(fh, fieldnames=cols[:i] + mtp + cols[i:])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote index.csv: {len(rows)} rows from {len({r['folder'] for r in rows})} results folders")
