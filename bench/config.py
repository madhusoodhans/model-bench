"""Loads the YAML building blocks and resolves a setup on a hardware into one run spec.

  hardware/<hw>.yaml        the machine: vendor, arch, memory, docker GPU flags
  runtimes/<engine>/<x>.yaml the server build: image or command, flags, port
  models/<model>.yaml       the model: weight sets (pinned), model-specific flags per engine
  setups/<model>/<x>.yaml   model + weight set + runtime (+ extra flags): what gets benchmarked
  local.yaml                this machine only (git-ignored): default hardware, HF cache, port
"""
import os
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONTAINER_HF = "/root/.cache/huggingface"


def load_yaml(p):
    with open(p) as f:
        return yaml.safe_load(f) or {}


def local():
    p = ROOT / "local.yaml"
    cfg = load_yaml(p) if p.exists() else {}
    cfg.setdefault("hf_cache", os.environ.get("HF_CACHE", "~/.cache/huggingface"))
    cfg["hf_cache"] = os.path.expanduser(cfg["hf_cache"])
    cfg.setdefault("port", 8663)
    cfg.setdefault("stop_containers", [])
    return cfg


def hardware(name):
    p = ROOT / "hardware" / f"{name}.yaml"
    if not p.exists():
        have = ", ".join(sorted(x.stem for x in (ROOT / "hardware").glob("*.yaml")))
        raise SystemExit(f"unknown hardware '{name}' (have: {have}; templates in hardware/templates/)")
    return load_yaml(p)


def runtime(rid):
    p = ROOT / "runtimes" / f"{rid}.yaml"
    if not p.exists():
        raise SystemExit(f"unknown runtime '{rid}' (expected {p.relative_to(ROOT)})")
    r = load_yaml(p)
    r["id"] = rid
    return r


def model(name):
    m = load_yaml(ROOT / "models" / f"{name}.yaml")
    return m


def setup(sid):
    p = ROOT / "setups" / f"{sid}.yaml"
    if not p.exists():
        raise SystemExit(f"unknown setup '{sid}' (expected {p.relative_to(ROOT)})")
    s = load_yaml(p)
    s["id"] = sid
    s["name"] = sid.split("/")[-1]
    return s


def suite(name):
    d = ROOT / "suites" / name
    if not (d / "suite.json").exists():
        raise SystemExit(f"unknown suite '{name}' (expected suites/{name}/suite.json)")
    return d


_PH = re.compile(r"\{(weights|alias|ctx_slot|port|device)\}")


def subst(items, values):
    """Replace only the known {placeholders}; other braces (e.g. JSON in flags) are left alone."""
    return [_PH.sub(lambda m: str(values[m.group(1)]), str(x)) for x in items]


def check_compatible(rt, hw):
    req = rt.get("requires") or {}
    if req.get("vendor") and req["vendor"] != hw["vendor"]:
        raise SystemExit(f"runtime {rt['id']} needs vendor {req['vendor']}, hardware {hw['name']} is {hw['vendor']}")
    if req.get("arch") and hw.get("arch") not in req["arch"]:
        raise SystemExit(f"runtime {rt['id']} is built for {req['arch']}, hardware {hw['name']} is {hw.get('arch')}")


def resolve(setup_id, hw_name, loc=None):
    """Everything needed to start the server and send requests, as one dict (stored in env.json)."""
    loc = loc or local()
    s, hw = setup(setup_id), hardware(hw_name)
    rt, m = runtime(s["runtime"]), model(s["model"])
    check_compatible(rt, hw)
    w = m["weights"][s["weights"]]
    if rt.get("weights_format") and w.get("format") and rt["weights_format"] != w["format"]:
        raise SystemExit(f"setup {setup_id}: runtime wants {rt['weights_format']} weights, weight set is {w['format']}")
    launch = rt.get("launch", "docker")
    hub = (f"{CONTAINER_HF}/hub" if launch == "docker" else f"{loc['hf_cache']}/hub")
    wpath = f"{hub}/models--{w['repo'].replace('/', '--')}/snapshots/{w['revision']}"
    if w.get("file"):
        wpath += "/" + w["file"]
    port = rt.get("port", loc["port"]) if launch == "docker" else loc["port"]
    values = {"weights": wpath, "alias": m.get("alias", m["name"]), "ctx_slot": m["ctx_slot"],
              "port": port, "device": hw.get("llamacpp_device", "")}
    args = subst(rt.get("args", []) + (m.get("engine_args") or {}).get(rt["engine"], []) + s.get("args", []), values)
    server = {"launch": launch, "args": args, "health_path": rt.get("health_path", "/health"),
              "host_port": loc["port"]}
    if launch == "docker":
        server.update(image=rt["image"], container="mb-server", container_port=port,
                      docker_args=list(hw.get("docker_gpu_args", []))
                      + ["-v", f"{loc['hf_cache']}:{CONTAINER_HF}:ro"] + list(rt.get("docker_args", [])))
    elif launch == "native":
        server.update(command=list(rt["command"]), env={"HF_HOME": loc["hf_cache"]})
    elif launch == "external":
        server.update(base_url=rt["base_url"])
    extra = {}
    for src in (m.get("request_extra"), rt.get("request_extra"), s.get("request_extra")):
        extra.update(src or {})
    return {
        "setup": setup_id, "setup_name": s["name"], "label": s.get("label", s["name"]),
        "model": m["name"], "model_display": m.get("display", m["name"]),
        "hardware": hw["name"], "hardware_display": hw.get("display", hw["name"]),
        "vendor": hw["vendor"], "unified_memory": bool(hw.get("unified_memory")),
        "runtime": rt["id"], "runtime_version": rt.get("version", rt["id"]), "engine": rt["engine"],
        "precision": s.get("precision", s["weights"]),
        "weights_set": s["weights"], "weights": w, "weights_gb": w.get("size_gb"),
        "active_weight_gb_per_token": w.get("active_gb_per_token"),
        "like_for_like": s.get("like_for_like", True), "speculative": s.get("speculative"),
        "served_model": s.get("served_model", values["alias"]), "extra_body": extra,
        "require_gpu_resident": s.get("require_gpu_resident", not hw.get("unified_memory")),
        "max_host_anon_gb": rt.get("max_host_anon_gb", 6),
        "stop_containers": list(loc.get("stop_containers") or []),
        "server": server,
        "tokenizer": w.get("tokenizer") or m.get("hf_id"),
    }
