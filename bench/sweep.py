"""Runs a whole study on this machine: per weight set download -> smoke test -> full runs -> delete."""
import datetime as dt
import os
import traceback

from . import config, weights
from .report import entries, load_study, report
from .runner import run


def sweep(study_yaml, hw_name, only=None, keep_weights=False, skip_smoke=False):
    st = load_study(study_yaml)
    loc = config.local()
    status = config.ROOT / "results" / "sweeps" / f"{st['name']}-v{st['version']}.md"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(f"# {st['name']} v{st['version']} on {hw_name} (started {dt.datetime.now():%F %T})\n")

    def stat(msg):
        line = f"- {dt.datetime.now():%F %H:%M} {msg}"
        print(line, flush=True)
        with open(status, "a") as f:
            f.write(line + "\n")

    # this machine's share of the study, grouped by weight set so each model is downloaded once
    todo = {}
    for hw, sid, suite, reused, _ in entries(st):
        if hw != hw_name or reused or (only and sid not in only):
            continue
        s = config.setup(sid)
        todo.setdefault((s["model"], s["weights"]), {}).setdefault(sid, []).append(suite)
    if not todo:
        stat(f"nothing to run on {hw_name}")
    for (model, wkey), setups in todo.items():
        w = config.model(model)["weights"][wkey]
        snap = os.path.join(loc["hf_cache"], "hub", weights.repo_dir(w), "snapshots", w["revision"])
        fetched = False
        if not (w.get("file") and os.path.exists(os.path.join(snap, w["file"]))) and not (not w.get("file") and os.path.isdir(snap)):
            stat(f"download {w['repo']}@{w['revision'][:8]} {w.get('include', '')} ({w.get('size_gb')} GB)")
            try:
                weights.download(w, loc["hf_cache"], log=lambda *_: None)
                fetched = True
            except Exception as e:
                stat(f"download FAILED: {e}")
                continue
        for sid, suites in setups.items():
            try:
                if not skip_smoke:
                    stat(f"{sid} smoke")
                    run(sid, hw_name, suites[0], smoke=True)
                for suite in suites:
                    stat(f"{sid} [{suite}] full run")
                    run(sid, hw_name, suite, contexts=st.get("contexts"))
                    stat(f"{sid} [{suite}] DONE")
            except Exception as e:
                stat(f"{sid} FAILED: {e!r}")
                traceback.print_exc()
        if fetched and st.get("delete_weights_after") and not keep_weights:
            weights.remove(w, loc["hf_cache"], log=lambda *_: None)
            stat(f"deleted {weights.repo_dir(w)}")
    try:
        out, _ = report(study_yaml)
        stat(f"report written: {out.relative_to(config.ROOT)}/REPORT.md")
    except SystemExit as e:
        stat(f"report skipped: {e}")
