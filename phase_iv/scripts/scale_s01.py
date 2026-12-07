"""S01: context entity discrimination across Pythia scales (design: phase_iv/scale/design.md). No writes."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

from phase_iv.scripts import two_fact
from phase_iv.scripts.v4_runtime import build_items as v4_items, candidate_scores, environment, fresh_run
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/scale/design.md"
GATE, LEAK = 36, 20
PLAN = [("pythia-2.8b", "float32"), ("pythia-6.9b", "float32"), ("pythia-6.9b", "bfloat16"), ("pythia-12b", "bfloat16")]


def slow_hash(model):
    h = hashlib.sha256()
    for t in model.state_dict().values():
        t = t.detach().contiguous().cpu()
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.view(torch.uint8).numpy().tobytes() if t.dtype == torch.bfloat16 else t.numpy().tobytes())
    return h.hexdigest()


class BigRunner:
    kind = "transformer"

    def __init__(self, name, dtype, verify=True):
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
        folder = ROOT / "weights" / name
        manifest = json.loads((folder / "weights_manifest.json").read_text()) if verify else {"files": {}}
        for fname, expected in manifest["files"].items():
            if file_hash(folder / fname) != expected:
                raise ValueError(f"hash mismatch {fname}")
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = GPTNeoXForCausalLM.from_pretrained(
            folder, local_files_only=True, use_safetensors=True, torch_dtype=getattr(torch, dtype),
            low_cpu_mem_usage=importlib.util.find_spec("accelerate") is not None).to("cuda" if torch.cuda.is_available() else "cpu").eval()
        self.identity = {"name": name, "dtype": dtype, "revision": manifest.get("revision"),
                         "files": manifest["files"]}

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def logits(self, ids, mode, state=None):
        return self.model(input_ids=torch.tensor([ids]).to(self.model.device)).logits[0].float().cpu()

    def hashes(self):
        return {"slow": slow_hash(self.model)}


def run_one(name, dtype, tag, verify=True):
    run = fresh_run(ROOT / "phase_iv/runs" / f"S01-{name}-{dtype}-{tag}")
    if run is None:
        return json.loads((ROOT / "phase_iv/runs" / f"S01-{name}-{dtype}-{tag}" / "summary.json").read_text())
    manifest = {"experiment": "S01", "model": name, "dtype": dtype, "split": "dev", "status": "running",
                "confirmation_accessed": False, "write_allowed": False, "design_sha256": file_hash(DESIGN),
                "runner_sha256": file_hash(Path(__file__)), "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = BigRunner(name, dtype, verify)
        manifest.update(identity=r.identity, hashes_start=r.hashes())
        v4 = Counter()
        for it in [i for i in v4_items("dev") if i["format"] == "F2"]:
            for cond, prompt in (("ctx", it["context"] + it["query"]), ("bare", it["query"])):
                s, _ = candidate_scores(r, prompt, it["candidates"], "transformer")
                win = max(s, key=s.get)
                append(run / "scores.jsonl", {"task": "v4F2", "item": it["item"], "condition": cond,
                                              "target": it["target"], "winner": win, "scores": s})
                v4[f"{cond}_hit"] += win == it["target"]
        two_fact.runner = lambda _m: r
        v6, _ = two_fact.qualify(name, two_fact.build_items(), run)
        v6 = v6["transformer"]
        v6["qualified_corrected"] = (v6.get("ctx_b_hit", 0) >= GATE and v6.get("ctx_a_hit", 0) >= GATE
                                     and v6.get("bare_b_hit", 0) <= LEAK and v6.get("bare_a_hit", 0) <= LEAK)
        v6.pop("qualified", None)  # the registered-v6 combined rule is below chance; not used (scale/design.md)
        summary = {"v4F2": {**v4, "qualified": v4["ctx_hit"] >= GATE and v4["bare_hit"] <= LEAK}, "v6": v6}
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("weights changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        print(name, dtype, json.dumps(summary), flush=True)
        del r
        torch.cuda.empty_cache()
        return summary
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    if sys.argv[1] == "--smoke":
        run_one("pythia-160m", "float32", "smoke-v1", verify=False)
    else:
        for name, dtype in PLAN:
            run_one(name, dtype, sys.argv[1])
