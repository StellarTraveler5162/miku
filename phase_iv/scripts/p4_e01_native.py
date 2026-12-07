"""P4-E01 development qualification rerun with native per-sample TTT scoring (D01-B2 step 7).

Reuses phase_iv/scripts/p4_e01.py unchanged (prompts, seeds, families, gate, manifest and
state checks). Only candidate scoring changes: each candidate forward uses the official
sequence-internal TTT update from a fresh TTTCache built from the checkpoint initial fast
state. Per user ruling 2026-11-29 this is not a fast-weight write experiment.
"""
import argparse
import json
from pathlib import Path

import torch

from phase_iv.scripts import p4_e01
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import Pilot, save_json


class NativePilot(Pilot):
    def probabilities(self, prompt, state, names, read):
        if not read:
            raise ValueError("native scoring is defined only for read=True")
        prefix = self.ids(prompt)
        result = {}
        for name in names:
            full = self.ids(prompt + " " + name)
            if full[:len(prefix)] != prefix or len(full) == len(prefix):
                raise ValueError(f"Candidate changes prompt tokenization: {prompt!r}, {name!r}")
            name_ids = full[len(prefix):]
            combined = torch.tensor([full[:-1]]).to(self.backend.device)
            with torch.no_grad():
                cache = self.backend.cache(state, 1)
                hidden = self.backend.model.model(input_ids=combined, cache_params=cache,
                                                  use_cache=True).last_hidden_state
                logits = self.backend.model.lm_head(hidden).float()
            log_probs = torch.log_softmax(logits[0, len(prefix) - 1:].cpu(), dim=-1)
            scores = log_probs.gather(-1, torch.tensor(name_ids)[:, None]).squeeze(-1)
            result[name] = {"token_ids": name_ids, "logprob": float(scores.sum()),
                            "mean_token_logprob": float(scores.mean())}
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("125m", "760m", "1.3b"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    p4_e01.Pilot = NativePilot
    try:
        p4_e01.run("dev", args.model, run)
    finally:
        manifest = json.loads((run / "manifest.json").read_text())
        manifest.update(experiment="P4-E01 (D01-B2 native rerun)", scoring_mode="native_fresh_cache_per_candidate",
                        wrapper_sha256=file_hash(Path(__file__)),
                        d01_b2_design_sha256=file_hash(ROOT / "phase_iv/d01_b2/design.md"),
                        confirmation_accessed=False)
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
