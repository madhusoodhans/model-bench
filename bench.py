#!/usr/bin/env python3
"""model-bench: single-user speed benchmark for any OpenAI-compatible server run in Docker.

  bench.py run --profile models/<name>.json [--speed-suite suites/code-v1.json] [--contexts 512,4096] [--smoke]

A profile describes how to launch the server (docker), which containers to pause while
benchmarking, and per-model request extras (e.g. thinking off). The prompt texts in suites/
are frozen and checksum-verified at every run start, so every setup reads the same text.

For each prompt length: 1 warmup + 3 timed streaming requests (temperature 0, seed 42,
256 output tokens, EOS ignored); medians are reported. While each request runs, GPU VRAM,
power, busy %, memory activity and server/host CPU and RAM are sampled.
Output: results/<profile>/<run>/{env.json, speed.json, summary.json, run.log}.
"""
import argparse, datetime as dt, glob, hashlib, json, os, re, statistics, subprocess, sys, threading, time, uuid
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
# Host Hugging Face cache; profiles mount it as ${HF_CACHE} (expanded when the server starts)
os.environ.setdefault("HF_CACHE", os.path.expanduser("~/.cache/huggingface"))
LOG = None


def log(*a):
    s = f"[{dt.datetime.now():%H:%M:%S}] " + " ".join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        with open(LOG, "a") as f:
            f.write(s + "\n")


def sh(cmd, check=True, **kw):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, **kw)
    if check and r.returncode:
        raise RuntimeError(f"cmd failed ({r.returncode}): {cmd}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


# ---------------------------------------------------------------- VRAM sampling
VRAM_FILES = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))


def vram_used():
    t = 0
    for f in VRAM_FILES:
        try:
            t += int(open(f).read())
        except OSError:
            pass
    return t


POWER_FILES = sorted(glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/power1_input"))
BUSY_FILES = sorted(glob.glob("/sys/class/drm/card*/device/gpu_busy_percent"))
MEMBUSY_FILES = sorted(glob.glob("/sys/class/drm/card*/device/mem_busy_percent"))
SERVER_CGROUP = None  # /sys/fs/cgroup/... of the server container, set once it is up
NCPU = os.cpu_count()


def _cg_read(name):
    try:
        return open(f"{SERVER_CGROUP}/{name}").read()
    except (OSError, TypeError):
        return None


def server_cpu_usec():
    t = _cg_read("cpu.stat")
    return int(re.search(r"usage_usec (\d+)", t).group(1)) if t else None


def server_mem():
    """(cgroup memory.current, anon bytes). anon = the server's own RAM; memory.current also
    counts page cache charged to the container (e.g. safetensors it read once)."""
    cur, st = _cg_read("memory.current"), _cg_read("memory.stat")
    anon = int(re.search(r"^anon (\d+)", st, re.M).group(1)) if st else None
    return (int(cur) if cur else None), anon


def host_cpu_ticks():
    v = [int(x) for x in open("/proc/stat").readline().split()[1:]]
    return sum(v), v[3] + v[4]  # total, idle+iowait


def host_ram_used():
    m = {l.split(":")[0]: int(l.split()[1]) * 1024 for l in open("/proc/meminfo")}
    return m["MemTotal"] - m["MemAvailable"]


def _read_sum(files, scale=1.0):
    t, ok = 0.0, False
    for f in files:
        try:
            t += int(open(f).read()) * scale; ok = True
        except (OSError, ValueError):
            pass
    return t if ok else None


class VramPeak:
    """Samples GPU VRAM (peak), board power (W), GPU busy %, GPU memory-activity %, server
    container CPU/RAM and host CPU/RAM while a request runs."""
    def __init__(self, interval=0.2):
        self.interval, self.peak, self._stop = interval, 0, threading.Event()
        self.power, self.busy, self.membusy = [], [], []
        self.cg_peak = self.anon_peak = self.host_ram_peak = 0

    def __enter__(self):
        self.peak = vram_used()
        self._t0, self._cpu0, self._host0 = time.time(), server_cpu_usec(), host_cpu_ticks()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, vram_used())
            p = _read_sum(POWER_FILES, 1e-6)
            b = _read_sum(BUSY_FILES)
            mb = _read_sum(MEMBUSY_FILES)
            if mb is not None:
                self.membusy.append(mb)
            cg, anon = server_mem()
            self.cg_peak, self.anon_peak = max(self.cg_peak, cg or 0), max(self.anon_peak, anon or 0)
            self.host_ram_peak = max(self.host_ram_peak, host_ram_used())
            if p is not None:
                self.power.append(p)
            if b is not None:
                self.busy.append(b)
            time.sleep(self.interval)

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()
        self.peak = max(self.peak, vram_used())
        self._wall = time.time() - self._t0
        c1, (h1t, h1i) = server_cpu_usec(), host_cpu_ticks()
        h0t, h0i = self._host0
        self.server_cores = (c1 - self._cpu0) / 1e6 / self._wall if c1 is not None and self._cpu0 is not None and self._wall else None
        self.host_cpu_pct = 100 * (1 - (h1i - h0i) / (h1t - h0t)) if h1t > h0t else None

    def stats(self):
        avg = lambda xs: sum(xs) / len(xs) if xs else None
        pa = avg(self.power)
        return {"power_avg_w": pa, "power_max_w": max(self.power) if self.power else None,
                "energy_j": pa * self._wall if pa else None,
                "gpu_busy_avg_pct": avg(self.busy), "gpu_mem_busy_avg_pct": avg(self.membusy),
                "gpu_mem_busy_max_pct": max(self.membusy) if self.membusy else None,
                "server_cpu_cores": self.server_cores,
                "server_cpu_pct_of_host": 100 * self.server_cores / NCPU if self.server_cores is not None else None,
                "host_cpu_pct": self.host_cpu_pct,
                "server_ram_anon_peak_gb": self.anon_peak / 1e9, "server_cgroup_mem_peak_gb": self.cg_peak / 1e9,
                "host_ram_used_peak_gb": self.host_ram_peak / 1e9}


# ---------------------------------------------------------------- client
class Client:
    def __init__(self, base, model, extra):
        self.base, self.model, self.extra = base.rstrip("/"), model, extra or {}
        self.s = requests.Session()

    def count_tokens(self, messages):
        kw = self.extra.get("chat_template_kwargs")
        # vLLM / SGLang style
        try:
            body = {"model": self.model, "messages": messages, "add_generation_prompt": True}
            if kw:
                body["chat_template_kwargs"] = kw
            r = self.s.post(self.base + "/tokenize", json=body, timeout=120)
            j = r.json()
            if r.ok and "count" in j:
                return j["count"]
        except Exception:
            pass
        # llama.cpp style
        body = {"messages": messages}
        if kw:
            body["chat_template_kwargs"] = kw
        p = self.s.post(self.base + "/apply-template", json=body, timeout=120).json()["prompt"]
        return len(self.s.post(self.base + "/tokenize", json={"content": p, "add_special": True},
                               timeout=120).json()["tokens"])

    def chat(self, messages, max_tokens, ignore_eos=False, temperature=0.0, seed=42, timeout=7200):
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                "seed": seed, "stream": True, "stream_options": {"include_usage": True}}
        body.update(self.extra)
        if ignore_eos:
            body["ignore_eos"] = True
        out = {"content": "", "reasoning": "", "usage": None, "timings": None,
               "finish_reason": None, "error": None}
        t0 = time.perf_counter()
        t_first = None
        try:
            with self.s.post(self.base + "/v1/chat/completions", json=body, stream=True, timeout=timeout) as r:
                if not r.ok:
                    out["error"] = f"HTTP {r.status_code}: {r.text[:500]}"
                    return out
                # split SSE on b"\n" only and decode UTF-8 explicitly (iter_lines(decode_unicode)
                # falls back to latin-1 and splits on U+0085/U+2028 inside JSON strings)
                def sse_lines(resp):
                    buf = b""
                    for chunk in resp.iter_content(chunk_size=None):
                        buf += chunk
                        while b"\n" in buf:
                            ln, buf = buf.split(b"\n", 1)
                            yield ln.decode("utf-8").strip()
                    if buf.strip():
                        yield buf.decode("utf-8").strip()

                for line in sse_lines(r):
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    j = json.loads(data)
                    if j.get("usage"):
                        out["usage"] = j["usage"]
                    if j.get("timings"):
                        out["timings"] = j["timings"]
                    for ch in j.get("choices") or []:
                        d = ch.get("delta") or {}
                        got = False
                        if d.get("content"):
                            out["content"] += d["content"]; got = True
                        rc = d.get("reasoning_content") or d.get("reasoning")
                        if rc:
                            out["reasoning"] += rc; got = True
                        if got and t_first is None:
                            t_first = time.perf_counter()
                        if ch.get("finish_reason"):
                            out["finish_reason"] = ch["finish_reason"]
        except Exception as e:
            out["error"] = repr(e)
        t_end = time.perf_counter()
        out["ttft_s"] = (t_first - t0) if t_first else None
        out["wall_s"] = t_end - t0
        out["decode_s"] = (t_end - t_first) if t_first else None
        return out


# ---------------------------------------------------------------- prompt sizing
def sized_messages(client, filler, target, instruction, nonce):
    """User message whose templated prompt is the largest that is <= target tokens."""
    def build(k):
        body = filler[:k]
        return [{"role": "user", "content": f"[session {nonce}]\n{body}\n\n{instruction}"}]

    # largest filler length k whose templated prompt has <= target tokens (binary search)
    overhead = client.count_tokens(build(0))
    est = max(1, int((target - overhead) * 3.5))
    n_est = client.count_tokens(build(est))
    est = max(1, int(est * (target - overhead) / max(1, n_est - overhead)))
    lo, hi = max(0, int(est * 0.9)), int(est * 1.1) + 64
    while client.count_tokens(build(lo)) > target:
        lo //= 2
    while client.count_tokens(build(hi)) <= target and hi < len(filler):
        hi *= 2
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if client.count_tokens(build(mid)) <= target:
            lo = mid
        else:
            hi = mid
    return build(lo), client.count_tokens(build(lo))


# ---------------------------------------------------------------- phases
def med_spread(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    m = statistics.median(xs)
    return m, (max(xs) - min(xs)) / m if m else None


def phase_speed(c, suite, filler, out, baseline, smoke, active_gb=None, contexts=None):
    sp = suite["speed"]
    ctxs = [512] if smoke else (contexts or sp["contexts"])
    warm, timed = (0, 1) if smoke else (sp["warmup"], sp["timed_runs"])
    rows = []
    for ctx in ctxs:
        runs = []
        for r in range(warm + timed):
            msgs, n = sized_messages(c, filler, ctx, sp["instruction"], uuid.uuid4().hex[:12])
            with VramPeak() as vp:
                o = c.chat(msgs, sp["gen_tokens"], ignore_eos=True)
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
                "finish_reason": o["finish_reason"], "timings_raw": tm, "text_preview": (o["reasoning"] + o["content"])[:300],
                **vp.stats(),
            }
            if active_gb and run["gen_tps"]:
                run["est_decode_bw_gbs"] = run["gen_tps"] * active_gb
            if run["energy_j"] and gen_n:
                run["j_per_gen_token"] = run["energy_j"] / gen_n
            runs.append(run)
            log(f"speed ctx={ctx} run={r}{' (warmup)' if r < warm else ''} prompt={pt} gen={gen_n} "
                f"pp={run['prompt_tps']:.1f} tg={run['gen_tps']:.2f} ttft={run['ttft_s']:.2f}s vram={run['peak_vram_model_gb']:.1f}GB")
        t = [x for x in runs if not x["warmup"]]
        row = {"ctx": ctx, "runs": runs}
        for k in ["prompt_tokens", "prompt_tps", "gen_tps", "ttft_s", "peak_vram_gb", "peak_vram_model_gb",
                  "power_avg_w", "gpu_busy_avg_pct", "est_decode_bw_gbs",
                  "prompt_tps_client", "gen_tps_client", "power_max_w", "j_per_gen_token", "gpu_mem_busy_avg_pct",
                  "gpu_mem_busy_max_pct", "server_cpu_cores", "server_cpu_pct_of_host", "host_cpu_pct",
                  "server_ram_anon_peak_gb", "server_cgroup_mem_peak_gb", "host_ram_used_peak_gb"]:
            row[k], sprd = med_spread([x.get(k) for x in t])
            if k == "gen_tps":
                row["gen_spread"] = sprd
        rows.append(row)
        json.dump(rows, open(out / "speed.json", "w"), indent=1)
    return rows


# ---------------------------------------------------------------- server lifecycle
def wait_container_ready(name, timeout=600):
    """Wait until a restarted container answers HTTP on its first published port."""
    ports = sh(f"docker port {name}", check=False).split()
    hp = next((x.split(":")[-1] for x in ports if x.startswith(("127.0.0.1:", "0.0.0.0:"))), None)
    t0 = time.time()
    while time.time() - t0 < timeout:
        if sh(f"docker inspect -f '{{{{.State.Running}}}}' {name}", check=False).strip() != "true":
            return False
        if not hp:
            return True
        for path in ("/health", "/v1/models", "/"):
            try:
                if requests.get(f"http://127.0.0.1:{hp}{path}", timeout=3).status_code < 500:
                    return True
            except Exception:
                pass
        time.sleep(5)
    return False


def wait_health(base, path, timeout=1800, container=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if container and sh(f"docker inspect -f '{{{{.State.Running}}}}' {container}", check=False).strip() != "true":
            full = sh(f"docker logs {container} 2>&1", check=False)
            if LOG:
                (Path(LOG).parent / "server_crash.log").write_text(full)
            raise RuntimeError("server container exited:\n" + "\n".join(full.splitlines()[-40:]))
        try:
            if requests.get(base + path, timeout=5).ok:
                return
        except Exception:
            pass
        time.sleep(3)
    raise RuntimeError("server health timeout")


def docker_run_cmd(spec, name, port=None):
    cmd = ["docker", "run", "-d", "--name", name] + [os.path.expandvars(x) for x in spec.get("docker_args", [])]
    if port:
        cmd += ["-p", f"127.0.0.1:{port}:{spec['container_port']}"]
    return cmd + [spec["image"]] + spec.get("args", [])


def summarize(profile, out, speed):
    S = {"profile": profile["name"], "model": profile.get("model"), "weights": profile.get("weights"),
         "runtime": profile.get("runtime"), "run_dir": str(out),
         "active_weight_gb_per_token": profile.get("active_weight_gb_per_token")}
    if speed:
        S["speed"] = [{k: r[k] for k in r if k != "runs"} for r in speed]
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    return S


def cmd_run(a):
    global LOG
    profile = json.load(open(a.profile))
    ss = json.load(open(a.speed_suite)) if a.speed_suite else None
    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{ss['suite']}" if ss else "") + ("-smoke" if a.smoke else "")
    out = ROOT / "results" / profile["name"] / run_id
    out.mkdir(parents=True, exist_ok=True)
    LOG = out / "run.log"
    log(f"run {profile['name']} -> {out} smoke={a.smoke}")
    v1 = json.load(open(ROOT / "suites" / "v1.json"))
    filler = (ROOT / "suites" / "filler.txt").read_text()
    if hashlib.sha256(filler.encode()).hexdigest() != v1["filler_sha256"]:
        sys.exit("filler.txt checksum mismatch: suites must stay frozen")
    speed_suite, speed_filler = v1, filler
    if ss:  # alternative frozen speed text (e.g. code-v1): own filler file, checksum and speed block
        speed_filler = (Path(a.speed_suite).parent / ss["filler_file"]).read_text()
        if hashlib.sha256(speed_filler.encode()).hexdigest() != ss["filler_sha256"]:
            sys.exit(f"{ss['filler_file']} checksum mismatch: suites must stay frozen")
        speed_suite = ss
        log(f"speed suite {ss['suite']} v{ss.get('version')} ({len(speed_filler):,} chars)")
    suites_sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted((ROOT / "suites").glob("*.json"))}

    srv, port = profile["server"], profile["port"]
    base = f"http://127.0.0.1:{port}"
    stopped = []
    env = {"date": dt.datetime.now().astimezone().isoformat(), "host": os.uname().nodename, "profile": profile,
           "suites_sha256_16": suites_sha, "smoke": a.smoke,
           "gpu": sh("rocm-smi --showproductname --showmeminfo vram --showuse 2>/dev/null | grep -E 'GFX|Total|use'", check=False),
           "containers_start": sh("docker ps --format '{{.Names}} {{.Image}}'", check=False)}
    try:
        for cname in profile.get("stop_containers", []):
            if sh(f"docker inspect -f '{{{{.State.Running}}}}' {cname}", check=False).strip() == "true":
                log("pausing container", cname); sh(f"docker stop {cname}"); stopped.append(cname)
        sh(f"docker rm -f {srv['container']}", check=False)
        time.sleep(5)
        baseline = vram_used()
        env["vram_baseline_gb"] = baseline / 1e9
        log(f"VRAM baseline (other tenants) {baseline / 1e9:.1f} GB")

        log("starting server:", " ".join(docker_run_cmd(srv, srv["container"], port)))
        t_start_srv = time.time()
        sh(docker_run_cmd(srv, srv["container"], port))
        wait_health(base, profile.get("health_path", "/health"), container=srv["container"])
        env["vram_after_load_gb"] = vram_used() / 1e9
        global SERVER_CGROUP
        cid = sh(f"docker inspect -f '{{{{.Id}}}}' {srv['container']}").strip()
        SERVER_CGROUP = f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"
        env["load_time_s"] = round(time.time() - t_start_srv, 1)
        cg, anon = server_mem()
        fp = env["vram_after_load_gb"] - env["vram_baseline_gb"]
        w = profile.get("weights_gb")
        env["gpu_resident"] = {"vram_model_gb": round(fp, 2), "weights_gb": w,
                               "server_ram_anon_gb": round((anon or 0) / 1e9, 2),
                               "server_cgroup_mem_gb": round((cg or 0) / 1e9, 2),
                               "host_ram_used_gb": round(host_ram_used() / 1e9, 2)}
        env["gpu_resident"]["pass"] = bool(w and fp >= 0.95 * w and (anon or 0) / 1e9 < profile.get("max_host_anon_gb", 6))
        log("fully-on-GPU check:", json.dumps(env["gpu_resident"]))
        if not env["gpu_resident"]["pass"] and profile.get("require_gpu_resident"):
            raise RuntimeError("NOT fully on GPU: " + json.dumps(env["gpu_resident"]))
        env["server_info"] = {}
        for p in ("/props", "/v1/models", "/version"):
            try:
                r = requests.get(base + p, timeout=10)
                if r.ok:
                    j = r.json()
                    if isinstance(j, dict):
                        j.pop("chat_template", None)
                    env["server_info"][p] = j
            except Exception:
                pass
        json.dump(env, open(out / "env.json", "w"), indent=1, default=str)
        c = Client(base, profile["served_model"], profile.get("extra_body"))
        log(f"server up; model footprint {(env['vram_after_load_gb'] - env['vram_baseline_gb']):.1f} GB")

        ctxs = [int(x) for x in a.contexts.split(",")] if a.contexts else None
        env["speed_contexts"] = ctxs or speed_suite["speed"]["contexts"]
        env["speed_suite"] = speed_suite.get("suite", "v1")
        speed = phase_speed(c, speed_suite, speed_filler, out, baseline, a.smoke, profile.get("active_weight_gb_per_token"), ctxs)
        S = summarize(profile, out, speed)
        log("SUMMARY", json.dumps(S, indent=1))
    except Exception as e:
        log("ERROR", repr(e))
        raise
    finally:
        env["containers_end"] = sh("docker ps --format '{{.Names}} {{.Image}}'", check=False)
        json.dump(env, open(out / "env.json", "w"), indent=1, default=str)
        if not a.keep_server:
            sh(f"docker rm -f {srv['container']}", check=False)
        for cname in stopped:  # one at a time: parallel vLLM starts race for GPU memory
            log("restarting container", cname); sh(f"docker start {cname}", check=False)
            log("  ", cname, "healthy" if wait_container_ready(cname) else "NOT healthy (check it)")
        log("done")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--profile", required=True)
    r.add_argument("--smoke", action="store_true", help="one 512-token request, no warmup: checks the setup end to end")
    r.add_argument("--keep-server", action="store_true")
    r.add_argument("--contexts", help="comma list overriding the suite's speed contexts (suite files stay frozen)")
    r.add_argument("--speed-suite", help="suite JSON with its own frozen speed text (e.g. suites/code-v1.json); default: v1 meeting notes")
    a = ap.parse_args()
    cmd_run(a)


if __name__ == "__main__":
    main()
