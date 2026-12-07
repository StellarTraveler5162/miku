"""S02: RWKV-7 context qualification on v4 F2, v5 and v6 (design: phase_iv/s02/design.md). No writes."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import torch

from phase_iv.scripts import single_fact, two_fact
from phase_iv.scripts.scale_s01 import slow_hash
from phase_iv.scripts.v4_runtime import build_items as v4_items, candidate_scores, environment, fresh_run
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/s02/design.md"
GATE, LEAK = 36, 20


class RwkvRunner:
    kind = "transformer"  # scoring mode label only: single forward from an empty state

    def __init__(self, name):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        folder = ROOT / "weights" / name
        manifest = json.loads((folder / "weights_manifest.json").read_text())
        for fname, expected in manifest["files"].items():
            if fname.endswith((".safetensors", ".py", ".json")) and file_hash(folder / fname) != expected:
                raise ValueError(f"hash mismatch {fname}")
        self.tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, local_files_only=True,
                                                          dtype=torch.float32).cuda().eval()
        self.identity = {"name": name, "revision": manifest["revision"], "dtype": "float32",
                         "wkv_implementation": self.model.config.wkv_implementation}

    def ids(self, text):
        return self.tokenizer.encode(text)

    @torch.no_grad()
    def logits(self, ids, mode, state=None):
        return self.model(torch.tensor([ids]).cuda(), use_cache=False).logits[0].float().cpu()

    def hashes(self):
        return {"slow": slow_hash(self.model)}


def run_one(name, tag):
    run = fresh_run(ROOT / "phase_iv/runs" / f"S02-{name}-{tag}")
    if run is None:
        return
    manifest = {"experiment": "S02", "model": name, "split": "dev", "status": "running", "write_allowed": False,
                "confirmation_accessed": False, "design_sha256": file_hash(DESIGN),
                "runner_sha256": file_hash(Path(__file__)), "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = RwkvRunner(name)
        manifest.update(identity=r.identity, hashes_start=r.hashes())
        v4 = Counter()
        for it in [i for i in v4_items("dev") if i["format"] == "F2"]:
            for cond, prompt in (("ctx", it["context"] + it["query"]), ("bare", it["query"])):
                s, _ = candidate_scores(r, prompt, it["candidates"], "transformer")
                win = max(s, key=s.get)
                append(run / "scores.jsonl", {"task": "v4F2", "item": it["item"], "condition": cond,
                                              "target": it["target"], "winner": win, "scores": s})
                v4[f"{cond}_hit"] += win == it["target"]
        single_fact.runner = lambda _m: r
        v5, _ = single_fact.qualify(name, single_fact.build_items(), run)
        two_fact.runner = lambda _m: r
        v6, _ = two_fact.qualify(name, two_fact.build_items(), run)
        v5, v6 = v5["transformer"], v6["transformer"]
        v6["qualified_corrected"] = (v6.get("ctx_b_hit", 0) >= GATE and v6.get("ctx_a_hit", 0) >= GATE
                                     and v6.get("bare_b_hit", 0) <= LEAK and v6.get("bare_a_hit", 0) <= LEAK)
        v6.pop("qualified", None)
        summary = {"v4F2": {**v4, "qualified": v4["ctx_hit"] >= GATE and v4["bare_hit"] <= LEAK},
                   "v5": {k: v5[k] for k in ("hits", "bare_hits", "generation_hits", "by_variant", "qualified")},
                   "v6": v6}
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("weights changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        print(name, json.dumps(summary), flush=True)
        del r
        torch.cuda.empty_cache()
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    for model in ("rwkv7-2.9b", "rwkv7-7.2b"):
        run_one(model, sys.argv[1] if len(sys.argv) > 1 else "gpu-v1")
