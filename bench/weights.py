"""Download pinned weights into the host Hugging Face cache, and delete them again.

Uses the `hf` CLI when it is installed; otherwise runs it in a throwaway python container
(files written that way are root-owned, so deletion falls back to a container too).
"""
import importlib.util
import os
import shutil
import subprocess
import sys

DL_IMAGE = "python:3.12-slim"

# Removes the repo folders, then every blob no snapshot links to any more. Newer `hf` stores file
# contents in a shared hub/blobs/ store, so removing models--X/ alone frees nothing.
_RM = r'''
import os, shutil, sys
hub = sys.argv[1]
for d in sys.argv[2:]:
    assert d.startswith(("models--", "datasets--")) and "/" not in d, d
    if os.path.isdir(f"{hub}/{d}"):
        shutil.rmtree(f"{hub}/{d}"); print("removed", d)
ref = set()
for root, dirs, files in os.walk(hub):
    if root.startswith(hub + "/blobs"):
        continue
    for f in files:
        p = os.path.join(root, f)
        if os.path.islink(p):
            ref.add(os.path.realpath(p))
tot = 0
for root, dirs, files in os.walk(hub + "/blobs"):
    for f in files:
        p = os.path.join(root, f)
        if p not in ref:
            tot += os.path.getsize(p); os.remove(p)
print(f"freed {tot / 1e9:.1f} GB of unreferenced blobs")
'''


def repo_dir(w):
    return "models--" + w["repo"].replace("/", "--")


def download(w, hf_cache, log=print):
    args = ["download", w["repo"], "--revision", w["revision"]] + (["--include", w["include"]] if w.get("include") else [])
    if shutil.which("hf"):
        env = dict(os.environ, HF_HOME=hf_cache)
        if importlib.util.find_spec("hf_transfer"):
            env["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        r = subprocess.run(["hf"] + args, env=env, capture_output=True, text=True)
    else:
        q = " ".join(f"'{a}'" for a in args)
        r = subprocess.run(["docker", "run", "--rm", "--name", "mb-dl", "-v", f"{hf_cache}:/root/.cache/huggingface", DL_IMAGE,
                            "sh", "-c", f"pip -q install -U huggingface_hub hf_transfer && HF_HUB_ENABLE_HF_TRANSFER=1 hf {q}"],
                           capture_output=True, text=True)
    log((r.stdout + r.stderr)[-1500:])
    if r.returncode:
        raise RuntimeError(f"download of {w['repo']}@{w['revision'][:8]} failed")


def remove(w, hf_cache, log=print):
    hub = os.path.join(hf_cache, "hub")
    r = subprocess.run([sys.executable, "-I", "-c", _RM, hub, repo_dir(w)], capture_output=True, text=True)
    if r.returncode and "PermissionError" in r.stderr:
        r = subprocess.run(["docker", "run", "--rm", "-i", "-v", f"{hub}:/hub", DL_IMAGE, "python", "-I", "-", "/hub",
                            repo_dir(w)], input=_RM, capture_output=True, text=True)
    log((r.stdout + r.stderr).strip())
    if r.returncode:
        raise RuntimeError(f"could not delete {repo_dir(w)}")
