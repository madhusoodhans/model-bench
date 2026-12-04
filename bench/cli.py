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

    p = sub.add_parser("run", help="benchmark one setup with one suite")
    p.add_argument("--setup", required=True, help="setups/<model>/<name>.yaml, given as <model>/<name>")
    hw_arg(p)
    p.add_argument("--suite", default="notes-v1", help="suites/<name>/ (default notes-v1)")
    p.add_argument("--contexts", help="comma list of prompt lengths (default: the suite's)")
    p.add_argument("--smoke", action="store_true", help="one 512-token request, no warmup: checks the setup end to end")
    p.add_argument("--keep-server", action="store_true")

    p = sub.add_parser("show", help="print the resolved spec and server command for a setup (starts nothing)")
    p.add_argument("--setup", required=True)
    hw_arg(p)

    p = sub.add_parser("weights", help="download or delete a setup's pinned weights")
    p.add_argument("action", choices=["get", "rm"])
    p.add_argument("--setup", required=True)

    p = sub.add_parser("sweep", help="run this machine's share of a study end to end, then report")
    p.add_argument("study", help="studies/<name>/v<version>/study.yaml")
    hw_arg(p)
    p.add_argument("--only", nargs="*", help="limit to these setup ids")
    p.add_argument("--keep-weights", action="store_true")
    p.add_argument("--skip-smoke", action="store_true")

    p = sub.add_parser("report", help="matrix.csv, charts and REPORT.md for a study")
    p.add_argument("study")
    p.add_argument("--root", help="folder holding the runs (default results/; a version's raw/ rebuilds a release)")
    p.add_argument("--out", help="output folder (default results/reports/<study>/v<version>/)")

    p = sub.add_parser("release", help="freeze a reported study version into its studies/ folder")
    p.add_argument("study")
    p.add_argument("--force", action="store_true")

    sub.add_parser("index", help="rebuild index.csv from the latest version of every study")

    a = ap.parse_args()
    if a.cmd == "run":
        from .runner import run
        run(a.setup, a.hardware, a.suite, [int(x) for x in a.contexts.split(",")] if a.contexts else None,
            a.smoke, a.keep_server)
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
    elif a.cmd == "sweep":
        from .sweep import sweep
        sweep(a.study, a.hardware, a.only, a.keep_weights, a.skip_smoke)
    elif a.cmd == "report":
        from .report import report
        report(a.study, a.root, a.out)
    elif a.cmd == "release":
        from .report import release
        release(a.study, a.force)
    elif a.cmd == "index":
        from .report import index
        index()
