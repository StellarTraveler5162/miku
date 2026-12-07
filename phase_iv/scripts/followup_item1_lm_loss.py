"""D01-B2 follow-up item 1: language-modeling loss under frozen vs native TTT reads.

Read-only inference on the Phase II prose passages; no writes, no training.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import torch

from phase_iv.scripts.d01_b2_probe import Probe
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import save_json

OUT = ROOT / "phase_iv/d01_b2_followup/item1"
BUCKETS = [(1, 16), (16, 32), (32, 64), (64, 128), (128, 10 ** 9)]


def nll(probe, ids, mode):
    logp = probe.logits(ids[:-1], mode).log_softmax(-1)
    return (-logp.gather(-1, torch.tensor(ids[1:])[:, None]).squeeze(-1)).tolist()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prose = json.loads((ROOT / "phase_ii/datasets/protocol.json").read_text())["prose"]
    texts = {f"prose_{i}": text for i, text in enumerate(prose)}
    texts["prose_concat"] = "\n\n".join(prose)
    result = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "runner_sha256": file_hash(Path(__file__)), "models": {}}
    for model in sys.argv[1:]:
        probe = Probe(model)
        before = probe.hashes()
        rows = {}
        for name, text in texts.items():
            ids = probe.ids(text)
            per = {mode: nll(probe, ids, mode) for mode in ("frozen", "native")}
            buckets = {}
            for low, high in BUCKETS:
                # target token index t+1 predicted at position t; bucket by predicted-token position
                idx = [t for t in range(len(per["frozen"])) if low <= t + 1 < high]
                if idx:
                    buckets[f"{low}-{high if high < 10 ** 9 else 'end'}"] = {
                        mode: sum(per[mode][t] for t in idx) / len(idx) for mode in per} | {"tokens": len(idx)}
            rows[name] = {"tokens": len(ids), "mean_nll": {m: sum(v) / len(v) for m, v in per.items()},
                          "by_position": buckets}
        if probe.hashes() != before:
            raise RuntimeError("state changed")
        result["models"][model] = {"hashes": before, "texts": rows}
        del probe
    save_json(OUT / "lm_loss_frozen_vs_native.json", result)
    for model, data in result["models"].items():
        for name, row in data["texts"].items():
            print(model, name, row["tokens"], {m: round(v, 3) for m, v in row["mean_nll"].items()})
        print(model, "concat by position", json.dumps({k: {m: round(v, 3) if isinstance(v, float) else v
              for m, v in b.items()} for k, b in data["texts"]["prose_concat"]["by_position"].items()}))


if __name__ == "__main__":
    main()
