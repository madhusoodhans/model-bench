"""python -m bench <command> ...  (run `python -m bench -h` for the list)"""
import argparse
import json

from . import config


def main():
    loc = config.local()
    ap = argparse.ArgumentParser(prog="python -m bench", description="Single-user speed benchmark for LLM servers.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def hw_arg(p):
        p.add_argument("--hardware", default=loc.get("hardware"), required=not loc.get("hardware"),
                       help="hardware/<name>.yaml (default: local.yaml)")

    p = sub.add_parser("run", help="run a plan on this machine and save a results folder")
    p.add_argument("plan", help="plans/<name>.yaml (or a results folder's plan.yaml)")
    hw_arg(p)
    p.add_argument("--only", nargs="*", help="limit to these setup ids")
    p.add_argument("--keep-weights", action="store_true", help="do not delete downloaded weights afterwards")
    p.add_argument("--skip-smoke", action="store_true")
    p.add_argument("--no-save", action="store_true", help="leave the runs in runs/ without making a results folder")

    p = sub.add_parser("try", help="benchmark one setup on one dataset (output stays in runs/)")
    p.add_argument("--setup", required=True, help="setups/<model>/<name>.yaml, given as <model>/<name>")
    hw_arg(p)
    p.add_argument("--suite", default="notes-v1", help="suites/<name>/ (default notes-v1)")
    p.add_argument("--contexts", help="comma list of prompt lengths (default: the suite's)")
    p.add_argument("--smoke", action="store_true", help="one 512-token request, no warmup: checks the setup end to end")
    p.add_argument("--keep-server", action="store_true")

    p = sub.add_parser("save", help="make or update the results folder of a plan from its runs in runs/")
    p.add_argument("plan")
    p.add_argument("--force", action="store_true", help="update an existing folder (its Notes are kept)")

    p = sub.add_parser("rebuild", help="regenerate a results folder's README, results.yaml and charts from its raw/")
    p.add_argument("folder")

    sub.add_parser("index", help="rebuild index.csv from every results folder")

    p = sub.add_parser("show", help="print the resolved spec and server command for a setup (starts nothing)")
    p.add_argument("--setup", required=True)
    hw_arg(p)

    p = sub.add_parser("weights", help="download or delete a setup's pinned weights")
    p.add_argument("action", choices=["get", "rm"])
    p.add_argument("--setup", required=True)

    a = ap.parse_args()
    if a.cmd == "run":
        from .sweep import run_plan
        run_plan(a.plan, a.hardware, a.only, a.keep_weights, a.skip_smoke, not a.no_save)
    elif a.cmd == "try":
        from .runner import run
        run(a.setup, a.hardware, a.suite, [int(x) for x in a.contexts.split(",")] if a.contexts else None,
            a.smoke, a.keep_server)
    elif a.cmd == "save":
        from .results import save
        save(a.plan, a.force)
    elif a.cmd == "rebuild":
        from .results import rebuild
        rebuild(a.folder)
    elif a.cmd == "index":
        from .results import index
        index()
    elif a.cmd == "show":
        from .launch import launcher
        spec = config.resolve(a.setup, a.hardware, loc)
        print(json.dumps(spec, indent=1))
        print("\n" + " ".join(launcher(spec["server"], "/tmp").cmd()))
    elif a.cmd == "weights":
        from . import weights
        s = config.setup(a.setup)
        w = config.model(s["model"])["weights"][s["weights"]]
        (weights.download if a.action == "get" else weights.remove)(w, loc["hf_cache"])
