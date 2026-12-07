"""GPU pipeline for benchmark v5 and P4-E02-W02, following phase_iv/w02/design.md only."""
import json
import sys

from phase_iv.scripts import gpuhub
from phase_iv.scripts.w01_pipeline import RUNS, TTT, complete, stage, summary
from scripts.run_pilot import save_json

TAG = sys.argv[1] if len(sys.argv) > 1 else "gpu-v1"
OUT = RUNS / f"W02-pipeline-{TAG}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "decisions.json"
    decisions = json.loads(path.read_text()) if path.exists() else {"tag": TAG}
    done = len(decisions) - 1

    def mark(key, value):
        nonlocal done
        done += key not in decisions
        decisions[key] = value
        save_json(path, decisions)
        gpuhub.saved(done)

    gpuhub.progress(done)
    run = RUNS / f"P4-E01v5-pythia-1.4b-dev-{TAG}"
    stage("single_fact", "v5", "pythia-1.4b", "--tag", f"dev-{TAG}", run=run)
    s = summary(run)["transformer"]
    mark("v5_pythia-1.4b", s)
    if not s["qualified"]:
        print("v5 positive control not qualified; stopping")
        return
    passing = []
    for model in TTT:
        run = RUNS / f"P4-E01v5-{model}-dev-{TAG}"
        stage("single_fact", "v5", model, "--tag", f"dev-{TAG}", run=run)
        s = summary(run)
        mark(f"v5_{model}", s)
        if s["native"]["qualified"]:
            passing.append(model)
    if not passing:
        mark("w02", "no TTT checkpoint qualified on v5; W02 not run")
        return
    for model in passing:
        run = RUNS / f"P4-E02-W02-{model}-dev-{TAG}"
        stage("single_fact", "w02", model, "--tag", f"dev-{TAG}", run=run)
        mark(f"w02_{model}", summary(run))


if __name__ == "__main__":
    main()
