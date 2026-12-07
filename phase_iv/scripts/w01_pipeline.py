"""GPU pipeline for benchmark v4 and P4-E02-W01, following the registered decision rules only.

Stages (fixed order; a completed stage is never rerun, so a requeued job resumes after it):
  1. environment check: v4 TTT-125M F1, first 2 permutations, compared with the local CPU run
  2. v4 positive control Pythia-1.4B, F1 and F2  -> format choice (benchmark_v4.md rules 2-3)
  3-5. v4 TTT-Linear 125M / 760M / 1.3B with the chosen format (rule 4)
  6-8. W01 for each TTT checkpoint that qualified on v4 (w01/design.md, prerequisite gate)
Every decision is written to phase_iv/runs/W01-pipeline-<tag>/decisions.json.
"""
import json
from pathlib import Path
import subprocess
import sys

from phase_iv.scripts import gpuhub
from phase_iv.scripts.p4_e01_v4 import GATE, LEAK
from scripts.backends import ROOT
from scripts.run_pilot import save_json

RUNS = ROOT / "phase_iv/runs"
TAG = sys.argv[1] if len(sys.argv) > 1 else "gpu-v1"
OUT = RUNS / f"W01-pipeline-{TAG}"
LOCAL_REF = ROOT / "phase_iv/envcheck/local-cpu-125m-F1-p2.scores.jsonl"
TOLERANCE = 1e-3
TTT = ("125m", "760m", "1.3b")


def complete(run):
    m = run / "manifest.json"
    return m.exists() and json.loads(m.read_text()).get("status") == "complete"


def stage(module, *args, run):
    if not complete(run):
        subprocess.run([sys.executable, "-m", f"phase_iv.scripts.{module}", *args], check=True, cwd=ROOT)
    if not complete(run):
        raise RuntimeError(f"stage did not complete: {run}")


def summary(run):
    return json.loads((run / "summary.json").read_text())


def envcheck(run):
    ref = {(r["mode"], r["item"]): r for r in map(json.loads, LOCAL_REF.read_text().splitlines())}
    gpu = {(r["mode"], r["item"]): r for r in map(json.loads, (run / "scores.jsonl").read_text().splitlines())}
    if ref.keys() != gpu.keys():
        return {"passed": False, "reason": "item sets differ"}
    gap, winners = 0.0, 0
    for key, a in ref.items():
        b = gpu[key]
        winners += a["winner"] != b["winner"] or a["bare_winner"] != b["bare_winner"]
        for field in ("scores", "bare_scores"):
            gap = max(gap, *(abs(a[field][c] - b[field][c]) for c in a[field]))
    return {"passed": gap <= TOLERANCE and winners == 0, "max_abs_logprob_gap": gap,
            "winner_disagreements": winners, "records": len(ref), "tolerance": TOLERANCE}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "decisions.json"
    decisions = json.loads(path.read_text()) if path.exists() else {"tag": TAG}
    done = len(decisions) - 1  # stages already decided before a requeue

    def mark(key, value):
        nonlocal done
        if key not in decisions:
            done += 1
        decisions[key] = value
        save_json(path, decisions)
        gpuhub.saved(done)

    gpuhub.progress(done)
    run = RUNS / "P4-E01v4-125m-gpu-envcheck-v1"
    stage("p4_e01_v4", "125m", "--formats", "F1", "--perms", "2", "--tag", "gpu-envcheck-v1", run=run)
    check = envcheck(run)
    mark("envcheck", check)
    if not check["passed"]:
        print("environment check failed; stopping", json.dumps(check))
        sys.exit(1)

    run = RUNS / f"P4-E01v4-pythia-1.4b-dev-{TAG}"
    stage("p4_e01_v4", "pythia-1.4b", "--tag", f"dev-{TAG}", run=run)
    pythia = summary(run)["transformer"]
    qualified = {f: v["hits"] >= GATE and v["bare_hits"] <= LEAK for f, v in pythia.items()}
    fmt = "F1" if qualified["F1"] else "F2" if qualified["F2"] else None
    mark("format", {"pythia_1.4b": {f: {k: v[k] for k in ("hits", "bare_hits", "generation_hits")}
                                    for f, v in pythia.items()}, "qualified": qualified, "chosen": fmt})
    if fmt is None:
        print("no qualified positive control; stopping per benchmark_v4.md rule 3")
        return

    passing = []
    for model in TTT:
        run = RUNS / f"P4-E01v4-{model}-dev-{TAG}"
        stage("p4_e01_v4", model, "--formats", fmt, "--tag", f"dev-{TAG}", run=run)
        s = summary(run)
        native, frozen = s["native"][fmt], s["frozen"][fmt]
        ok = native["hits"] >= GATE and native["bare_hits"] <= LEAK
        mark(f"v4_{model}", {"native": {k: native[k] for k in ("hits", "bare_hits", "generation_hits")},
                             "frozen": {k: frozen[k] for k in ("hits", "bare_hits", "generation_hits")},
                             "qualified": ok, "frozen_contradicts_d01c": frozen["hits"] >= GATE})
        if ok:
            passing.append(model)

    if not passing:
        mark("w01", "no TTT checkpoint qualified on v4; W01 not run per w01/design.md")
        return
    for model in passing:
        run = RUNS / f"P4-E02-W01-{model}-{fmt}-dev-{TAG}"
        stage("p4_e02_w01", model, fmt, "--tag", f"dev-{TAG}", run=run)
        s = summary(run)
        mark(f"w01_{model}", {k: s[k] for k in ("hits", "c2_c1_agreement", "S", "unwritten_leak", "unwritten_leak_c0",
                                                 "N", "rules")})


if __name__ == "__main__":
    main()
