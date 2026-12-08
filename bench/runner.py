"""One benchmark run: a setup on a hardware with one suite -> runs/<hw>/<model>/<setup>/<suite>/<run-id>/.

For each prompt length: warmup + timed streaming requests (temperature 0, seed 42, fixed output
length with EOS ignored); medians go to summary.json. While each request runs, GPU memory, power,
busy %, memory activity and server/host CPU and RAM are sampled.
"""
import datetime as dt
import hashlib
import json
import re
import statistics
import subprocess
import time
import uuid

import requests

from . import config
from .client import Client, sized_messages
from .host import NoStats, host_ram_used
from .launch import auth_headers, launcher, restart_containers, stop_containers, wait_health
from .metrics import backend
from .sampler import Sampler

MEDIAN_KEYS = ["prompt_tokens", "prompt_tps", "gen_tps", "ttft_s", "peak_vram_gb", "peak_vram_model_gb",
               "power_avg_w", "gpu_busy_avg_pct", "est_decode_bw_gbs",
               "prompt_tps_client", "gen_tps_client", "power_max_w", "j_per_gen_token", "gpu_mem_busy_avg_pct",
               "gpu_mem_busy_max_pct", "server_cpu_cores", "server_cpu_pct_of_host", "host_cpu_pct",
               "server_ram_anon_peak_gb", "server_cgroup_mem_peak_gb", "host_ram_used_peak_gb",
               "spec_acceptance_rate", "spec_mean_accept_len"]  # the last two exist only for speculative decoding on vLLM


class Log:
    def __init__(self, path=None):
        self.path = path

    def __call__(self, *a):
        s = f"[{dt.datetime.now():%H:%M:%S}] " + " ".join(str(x) for x in a)
        print(s, flush=True)
        if self.path:
            with open(self.path, "a") as f:
                f.write(s + "\n")


def load_suite(name):
    """Suite JSON + its frozen text, checksum-verified."""
    d = config.suite(name)
    s = json.load(open(d / "suite.json"))
    filler = (d / s.get("filler_file", "filler.txt")).read_text()
    if hashlib.sha256(filler.encode()).hexdigest() != s["filler_sha256"]:
        raise SystemExit(f"suites/{name}: filler checksum mismatch; suites are frozen, never edit them")
    return s, filler


def med_spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = statistics.median(xs)
    return m, (max(xs) - min(xs)) / m if m else None


SPEC_KEYS = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
SPEC_LINE = re.compile(r"vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens)(?:_total)?(?:\{[^}]*\})?\s+(\S+)$")


def spec_counters(c):
    """vLLM speculative-decoding counters from /metrics, summed over labels.
    None when the server exposes none (llama.cpp, oMLX ...): nothing is recorded then."""
    try:
        r = c.s.get(c.base + "/metrics", timeout=10)
        txt = r.text if r.ok else ""
    except Exception:
        return None
    tot = {}
    for ln in txt.splitlines():
        m = SPEC_LINE.match(ln)
        if m:
            tot[m.group(1)] = tot.get(m.group(1), 0.0) + float(m.group(2))
    return tot or None


def spec_stats(before, after):
    """Per-request draft acceptance: accepted / drafted tokens, and mean tokens per step (1 + accepted / drafts)."""
    if not before or not after:
        return {}
    d = {k: after.get(k, 0) - before.get(k, 0) for k in SPEC_KEYS}
    if d["num_draft_tokens"] <= 0:
        return {}
    return {"spec_acceptance_rate": d["num_accepted_tokens"] / d["num_draft_tokens"],
            "spec_mean_accept_len": 1 + d["num_accepted_tokens"] / d["num_drafts"] if d["num_drafts"] else None}


def phase_speed(c, gpu, proc, suite, filler, out, baseline, smoke, active_gb, contexts, log):
    sp = suite["speed"]
    ctxs = [512] if smoke else (contexts or sp["contexts"])
    warm, timed = (0, 1) if smoke else (sp["warmup"], sp["timed_runs"])
    rows = []
    for ctx in ctxs:
        runs = []
        for r in range(warm + timed):
            msgs, n = sized_messages(c, filler, ctx, sp["instruction"], uuid.uuid4().hex[:12])
            sc0 = spec_counters(c)
            with Sampler(gpu, proc) as vp:
                o = c.chat(msgs, sp["gen_tokens"], ignore_eos=True)
            spec = spec_stats(sc0, spec_counters(c))
            if o["error"]:
                raise RuntimeError(f"speed ctx={ctx}: {o['error']}")
            u, tm = o["usage"] or {}, o["timings"] or {}
            gen_n = u.get("completion_tokens") or tm.get("predicted_n")
            pt = u.get("prompt_tokens") or tm.get("prompt_n") or n
            run = {
                "ctx": ctx, "warmup": r < warm, "prompt_tokens": pt, "gen_tokens": gen_n,
                "prompt_tps": tm.get("prompt_per_second") or (pt / o["ttft_s"] if o["ttft_s"] else None),
                "gen_tps": tm.get("predicted_per_second") or ((gen_n - 1) / o["decode_s"] if o["decode_s"] else None),
                "prompt_tps_client": pt / o["ttft_s"] if o["ttft_s"] else None,
                "gen_tps_client": (gen_n - 1) / o["decode_s"] if o["decode_s"] and gen_n else None,
                "ttft_s": o["ttft_s"], "wall_s": o["wall_s"],
                "peak_vram_gb": vp.peak / 1e9, "peak_vram_model_gb": (vp.peak - baseline) / 1e9,
                "finish_reason": o["finish_reason"], "timings_raw": tm,
                "text_preview": (o["reasoning"] + o["content"])[:300],
                **vp.stats(), **spec,
            }
            if active_gb and run["gen_tps"]:
                run["est_decode_bw_gbs"] = run["gen_tps"] * active_gb
            if run["energy_j"] and gen_n:
                run["j_per_gen_token"] = run["energy_j"] / gen_n
            runs.append(run)
            log(f"speed ctx={ctx} run={r}{' (warmup)' if r < warm else ''} prompt={pt} gen={gen_n} "
                f"pp={run['prompt_tps']:.1f} tg={run['gen_tps']:.2f} ttft={run['ttft_s']:.2f}s "
                f"mem={run['peak_vram_model_gb']:.1f}GB")
        t = [x for x in runs if not x["warmup"]]
        row = {"ctx": ctx, "runs": runs}
        for k in MEDIAN_KEYS:
            row[k], sprd = med_spread([x.get(k) for x in t])
            if k == "gen_tps":
                row["gen_spread"] = sprd
        rows.append(row)
        json.dump(rows, open(out / "speed.json", "w"), indent=1)
    return rows


def git_commit():
    r = subprocess.run(["git", "-C", str(config.ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(["git", "-C", str(config.ROOT), "status", "--porcelain", "bench"], capture_output=True, text=True)
    return (r.stdout.strip() or "unknown") + ("-dirty" if dirty.stdout.strip() else "")


def run(setup_id, hw_name, suite_name="notes-v1", contexts=None, smoke=False, keep_server=False, results=None):
    loc = config.local()
    spec = config.resolve(setup_id, hw_name, loc)
    suite, filler = load_suite(suite_name)
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ("-smoke" if smoke else "")
    out = (results or config.ROOT / "runs") / spec["hardware"] / spec["model"] / spec["setup_name"] / suite_name / run_id
    out.mkdir(parents=True, exist_ok=True)
    log = Log(out / "run.log")
    log(f"run {setup_id} on {spec['hardware']} suite={suite_name} -> {out.relative_to(config.ROOT)} smoke={smoke}")

    hw = config.hardware(hw_name)
    gpu = backend(hw)
    srv = launcher(spec["server"], out)
    docker = spec["server"]["launch"] == "docker"
    env = {"date": dt.datetime.now().astimezone().isoformat(), "bench_commit": git_commit(),
           "spec": spec, "hardware": hw, "suite": suite_name, "suite_version": suite.get("version"),
           "suite_sha256": hashlib.sha256((config.suite(suite_name) / "suite.json").read_bytes()).hexdigest(),
           "speed_contexts": [512] if smoke else (contexts or suite["speed"]["contexts"]),
           "smoke": smoke, "gpu": gpu.describe(), "server_cmd": srv.cmd()}
    stopped = []
    try:
        if docker:
            stopped = stop_containers(spec["stop_containers"], log)
        srv.stop()
        time.sleep(5 if docker else 1)
        baseline = gpu.mem_used()
        env["vram_baseline_gb"] = baseline / 1e9
        log(f"GPU memory baseline (other tenants) {baseline / 1e9:.1f} GB")

        log("starting server:", " ".join(srv.cmd()))
        t0 = time.time()
        srv.start()
        wait_health(srv, spec["server"]["health_path"])
        env["load_time_s"] = round(time.time() - t0, 1)
        env["server_build"] = srv.describe()
        env["vram_after_load_gb"] = gpu.mem_used() / 1e9
        proc = getattr(srv, "stats", NoStats())
        cg, anon = proc.mem()
        fp = env["vram_after_load_gb"] - env["vram_baseline_gb"]
        w = spec["weights_gb"]
        res = {"vram_model_gb": round(fp, 2), "weights_gb": w,
               "server_ram_anon_gb": round((anon or 0) / 1e9, 2), "server_cgroup_mem_gb": round((cg or 0) / 1e9, 2),
               "host_ram_used_gb": round(host_ram_used() / 1e9, 2)}
        if spec["unified_memory"] or spec["server"]["launch"] == "external":
            res["pass"] = None  # cannot tell GPU-resident from host memory here
            res["note"] = "unified memory" if spec["unified_memory"] else "external server"
        else:
            res["pass"] = bool(w and fp >= 0.95 * w and (anon or 0) / 1e9 < spec["max_host_anon_gb"])
        env["gpu_resident"] = res
        log("fully-on-GPU check:", json.dumps(res))
        if res["pass"] is False and spec["require_gpu_resident"]:
            raise RuntimeError("NOT fully on GPU: " + json.dumps(res))
        env["server_info"] = {}
        for p in ("/props", "/v1/models", "/version"):
            try:
                r = requests.get(srv.base + p, timeout=10, headers=auth_headers())
                if r.ok:
                    j = r.json()
                    if isinstance(j, dict):
                        j.pop("chat_template", None)
                    env["server_info"][p] = j
            except Exception:
                pass
        json.dump(env, open(out / "env.json", "w"), indent=1, default=str)

        c = Client(srv.base, spec["served_model"], spec["extra_body"], spec.get("tokenizer"))
        speed = phase_speed(c, gpu, proc, suite, filler, out, baseline, smoke,
                            spec["active_weight_gb_per_token"], contexts, log)
        S = {"setup": setup_id, "label": spec["label"], "hardware": spec["hardware"], "model": spec["model"],
             "suite": suite_name, "runtime": spec["runtime_version"], "weights": spec["weights"]["repo"],
             "precision": spec["precision"], "active_weight_gb_per_token": spec["active_weight_gb_per_token"],
             "run_dir": str(out.relative_to(config.ROOT)),
             "speed": [{k: r[k] for k in r if k != "runs"} for r in speed]}
        json.dump(S, open(out / "summary.json", "w"), indent=1)
        log("SUMMARY", json.dumps(S, indent=1))
    except Exception as e:
        log("ERROR", repr(e))
        if not srv.alive():
            (out / "server_crash.log").write_text(srv.logs())
        raise
    finally:
        json.dump(env, open(out / "env.json", "w"), indent=1, default=str)
        if not keep_server:
            srv.stop()
        restart_containers(stopped, log)
        log("done")
    return out

