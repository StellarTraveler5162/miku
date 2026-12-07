"""Pipeline for the RWKV-7 write experiments (phase_iv/rwkv_w/design.md)."""
import json
import subprocess
import sys

from phase_iv.scripts import gpuhub
from scripts.backends import ROOT
from scripts.run_pilot import save_json

TAG = sys.argv[1] if len(sys.argv) > 1 else "gpu-v1"
LIMIT = sys.argv[2] if len(sys.argv) > 2 else "0"
RUNS = ROOT / "phase_iv/runs"
PY = sys.executable


def stage(kind, model):
    name = {"selfcheck": "P4-E02-RWKV-selfcheck", "w04": "P4-E02-W04", "w05": "P4-E02-W05"}[kind]
    run = RUNS / f"{name}-{model}-{TAG}"
    m = run / "manifest.json"
    if not (m.exists() and json.loads(m.read_text()).get("status") == "complete"):
        subprocess.run([PY, "-m", "phase_iv.scripts.rwkv_w", kind, model, "--tag", TAG, "--limit", LIMIT],
                       check=True, cwd=ROOT)
    return json.loads((run / "summary.json").read_text())


def main():
    out = RUNS / f"RWKV-W-pipeline-{TAG}"
    out.mkdir(parents=True, exist_ok=True)
    decisions = {"tag": TAG, "limit": int(LIMIT)}
    gpuhub.progress(0)
    check = stage("selfcheck", "rwkv7-2.9b")
    decisions["selfcheck"] = check
    save_json(out / "decisions.json", decisions)
    if not check["passed"]:
        print("self-check failed; stopping", json.dumps(check))
        sys.exit(1)
    done = 1
    for kind in ("w04", "w05"):
        for model in ("rwkv7-2.9b", "rwkv7-7.2b"):
            decisions[f"{kind}_{model}"] = stage(kind, model)
            save_json(out / "decisions.json", decisions)
            done += 1
            gpuhub.saved(done)


if __name__ == "__main__":
    main()
