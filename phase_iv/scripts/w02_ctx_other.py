"""W02 addendum: context present, query another entity (design: phase_iv/w02/addendum_ctx_other.md). No writes."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from phase_iv.scripts.single_fact import build_items
from phase_iv.scripts.v4_runtime import TTT_MODELS, candidate_scores, environment, fresh_run, runner
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/w02/addendum_ctx_other.md"


def main(model, tag):
    run = fresh_run(ROOT / "phase_iv/runs" / f"P4-E02-W02ctx-{model}-{tag}")
    if run is None:
        return
    mode = "native" if model in TTT_MODELS else "transformer"
    manifest = {"experiment": "P4-E02-W02 addendum ctx_other", "model": model, "split": "dev", "status": "running",
                "write_allowed": False, "confirmation_accessed": False, "design_sha256": file_hash(DESIGN),
                "runner_sha256": file_hash(Path(__file__)), "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = runner(model)
        manifest.update(identity=r.identity, hashes_start=r.hashes())
        for item in build_items("dev"):
            for cond, prompt in (("C0_other", item["other_query"]), ("C1_other", item["context"] + item["other_query"])):
                scores, _ = candidate_scores(r, prompt, item["candidates"], mode)
                append(run / "scores.jsonl", {"condition": cond, "item": item["item"], "target": item["target"],
                                              "winner": max(scores, key=scores.get), "scores": scores})
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model state changed")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    for name in ("pythia-1.4b", "125m", "760m", "1.3b"):
        main(name, sys.argv[1] if len(sys.argv) > 1 else "gpu-v1")
