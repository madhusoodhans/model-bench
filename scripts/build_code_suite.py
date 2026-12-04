#!/usr/bin/env python3
"""Rebuild the code speed text of suites/code-v1/ from the pinned rich release.

Output goes to tools/code-suite/ (git-ignored), never into suites/: compare its sha256 with
suites/code-v1/suite.json to check reproducibility, or copy it to a NEW suites/<name>/ folder.

Deterministic: pinned commit, sorted paths, fixed include/exclude rules, LF newlines,
license text appended once at the very end. Prints the sha256 and stats.
Optionally (--write-suite) also writes suite.json next to it.
"""
import hashlib, json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "tools" / "code-src"  # scratch clone, git-ignored
OUT = ROOT / "tools" / "code-suite" / "code-filler.txt"
SUITE = ROOT / "tools" / "code-suite" / "suite.json"

REPO = "https://github.com/Textualize/rich"
TAG = "v15.0.0"
COMMIT = "6ac483cbea39cab124dfd3483bba70ffafb71050"
LICENSE = "MIT"
PKG = "rich/"                      # include only the library package
EXCLUDE_NAMES = {"_emoji_codes.py"}  # huge generated table
EXCLUDE_DIRS = ("rich/_unicode_data/",)  # generated unicode tables

INSTRUCTION = ("Review the code above. Identify the module that most needs refactoring and write "
               "the refactored version of its most complex function, as Python code.")


def run(*a, cwd=None):
    subprocess.run(a, cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def fetch():
    d = SRC / "rich"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    run("git", "init", "-q", cwd=d)
    run("git", "fetch", "-q", "--depth", "1", REPO + ".git", COMMIT, cwd=d)
    run("git", "checkout", "-q", "FETCH_HEAD", cwd=d)
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=d, text=True).strip()
    assert sha == COMMIT, (sha, COMMIT)
    return d


def main():
    d = fetch()
    files = sorted(
        p.relative_to(d).as_posix() for p in d.rglob("*.py")
        if p.relative_to(d).as_posix().startswith(PKG)
        and p.name not in EXCLUDE_NAMES
        and not p.relative_to(d).as_posix().startswith(EXCLUDE_DIRS)
    )
    parts = []
    for rel in files:
        text = (d / rel).read_bytes().decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        if not text.endswith("\n"):
            text += "\n"
        parts.append(f"# ===== file: {rel} =====\n{text}\n")
    lic = (d / "LICENSE").read_bytes().decode("utf-8").replace("\r\n", "\n").strip("\n")
    parts.append(f"# ===== license: {LICENSE} (LICENSE) =====\n{lic}\n")
    data = "".join(parts).encode("utf-8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    sha = hashlib.sha256(data).hexdigest()
    nchars = len(data.decode("utf-8"))
    print(f"files={len(files)} chars={nchars} est_tokens={nchars/3.3:.0f} sha256={sha}")
    if "--write-suite" in sys.argv:
        SUITE.write_text(json.dumps({
            "suite": "code-v1", "version": "1.0", "created": "2026-12-04",
            "source": {"repo": REPO, "tag": TAG, "commit": COMMIT, "license": LICENSE,
                       "file_count": len(files), "chars": nchars},
            "filler_file": "code-filler.txt", "filler_sha256": sha,
            "speed": {"contexts": [512, 4096, 8192, 16384, 32768, 65536, 131072],
                      "gen_tokens": 256, "warmup": 1, "timed_runs": 3,
                      "instruction": INSTRUCTION},
        }, indent=2) + "\n")
    shutil.rmtree(d)


main()
