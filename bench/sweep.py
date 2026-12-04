"""Runs a plan on this machine: per weight set download -> smoke test -> full runs -> delete,
then saves everything into a results folder."""
import datetime as dt
import os
import traceback

from . import config, weights
from .results import RUNS, entries, load_plan, save
from .runner import run


def run_plan(plan_path, hw_name, only=None, keep_weights=False, skip_smoke=False, save_results=True):
    plan = load_plan(plan_path)
    loc = config.local()
    status = RUNS / "status" / f"{plan['name']}.md"
    status.parent.mkdir(parents=True, exist_ok=True)
    status.write_text(f"# {plan.get('title', plan['name'])} on {hw_name} (started {dt.datetime.now():%F %T})\n")

    def stat(msg):
        line = f"- {dt.datetime.now():%F %H:%M} {msg}"
        print(line, flush=True)
        with open(status, "a") as f:
            f.write(line + "\n")

    # this machine's share of the plan, grouped by weight set so each model is downloaded once
    todo = {}
    for hw, sid, suite, reused in entries(plan):
        if hw != hw_name or reused or (only and sid not in only):
            continue
        s = config.setup(sid)
        todo.setdefault((s["model"], s["weights"]), {}).setdefault(sid, []).append(suite)
    if not todo:
        stat(f"nothing to run on {hw_name}")
    for (model, wkey), setups in todo.items():
        w = config.model(model)["weights"][wkey]
        snap = os.path.join(loc["hf_cache"], "hub", weights.repo_dir(w), "snapshots", w["revision"])
        have = os.path.exists(os.path.join(snap, w["file"])) if w.get("file") else os.path.isdir(snap)
        fetched = False
        if not have:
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
                    stat(f"{sid} smoke test")
                    run(sid, hw_name, suites[0], smoke=True)
                for suite in suites:
                    stat(f"{sid} [{suite}] full run")
                    run(sid, hw_name, suite, contexts=plan.get("contexts"))
                    stat(f"{sid} [{suite}] DONE")
            except Exception as e:
                stat(f"{sid} FAILED: {e!r}")
                traceback.print_exc()
        if fetched and plan.get("delete_weights_after") and not keep_weights:
            weights.remove(w, loc["hf_cache"], log=lambda *_: None)
            stat(f"deleted {weights.repo_dir(w)}")
    if save_results:
        try:
            dest = save(plan_path, force=True)
            stat(f"results saved: {dest.relative_to(config.ROOT)}/README.md")
        except SystemExit as e:
            stat(f"results not saved: {e}")
