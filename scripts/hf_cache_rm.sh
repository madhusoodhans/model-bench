#!/usr/bin/env bash
# Delete HF cache repos AND their blobs. Newer `hf` CLI stores file contents in a shared
# hub/blobs/ store, so removing models--X/ alone frees nothing. Files are root-owned (written by
# containers), so this runs in a throwaway container. Only unreferenced blobs are removed.
#   scripts/hf_cache_rm.sh models--Qwen--Qwen4-35B-A3B-FP8 [more repo dirs...]
set -e
HUB=${HF_CACHE:-$HOME/.cache/huggingface}/hub
docker run --rm -i -v $HUB:/hub python:3.12-slim python -I - "$@" <<'PY'
import os, shutil, sys
hub = "/hub"
for d in sys.argv[1:]:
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
PY
df -h "$HUB" | tail -1
