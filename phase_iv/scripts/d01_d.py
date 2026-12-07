"""P4-E01-D01-D: standard Transformer (Pythia) control on the P4-E01 development split.

Not evidence of TTT memory binding. No training, no writes, development split only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from phase_iv.scripts.p4_e01 import PROTOCOL, evaluate
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, save_json

OUT = ROOT / "phase_iv/d01_d"
MODELS = {
    "pythia-160m": ("50f5173d932e8e61f858120bcb800b97af589f46",
                    "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270"),
    "pythia-410m": ("9879c9b5f8bea9051dcb0e68dff21493d67e9d4f",
                    "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b"),
    "pythia-1.4b": ("fedc38a16eea3bd36a96b906d78d11d2ce18ed79",
                    "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c"),
}
FAMILIES = (("query_template", True), ("paraphrase_template", True),
            ("query_template", False), ("reverse_template", True))


class TransformerPilot:
    """Scoring A: line-for-line the arithmetic of scripts.run_pilot.Pilot.probabilities."""

    def __init__(self, model, tokenizer, device):
        self.model, self.tokenizer, self.device = model, tokenizer, device
        self.initial = None

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def probabilities(self, prompt, state, names, read):
        prefix = self.ids(prompt)
        result = {}
        for name in names:
            full = self.ids(prompt + " " + name)
            if full[:len(prefix)] != prefix or len(full) == len(prefix):
                raise ValueError(f"Candidate changes prompt tokenization: {prompt!r}, {name!r}")
            name_ids = full[len(prefix):]
            combined = torch.tensor([full[:-1]]).to(self.device)
            logits = self.model(input_ids=combined).logits.float()
            log_probs = torch.log_softmax(logits[0, len(prefix) - 1:].cpu(), dim=-1)
            scores = log_probs.gather(-1, torch.tensor(name_ids)[:, None]).squeeze(-1)
            result[name] = {"token_ids": name_ids, "logprob": float(scores.sum()),
                            "mean_token_logprob": float(scores.mean())}
        return result


@torch.no_grad()
def independent_scores(model, tokenizer, device, prompt, names):
    """Scoring B: separate encoding, batched right padding, cross_entropy."""
    prefix = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answers = [tokenizer(" " + name, add_special_tokens=False)["input_ids"] for name in names]
    sequences = [prefix + answer for answer in answers]
    width = max(map(len, sequences))
    pad = tokenizer.eos_token_id
    batch = torch.tensor([seq + [pad] * (width - len(seq)) for seq in sequences]).to(device)
    mask = torch.tensor([[1] * len(seq) + [0] * (width - len(seq)) for seq in sequences]).to(device)
    logits = model(input_ids=batch, attention_mask=mask).logits.float()
    out = {}
    for row, (name, answer) in enumerate(zip(names, answers, strict=True)):
        start = len(prefix)
        target = torch.tensor(answer, device=device)
        nll = F.cross_entropy(logits[row, start - 1:start - 1 + len(answer)], target, reduction="sum")
        out[name] = {"token_ids": answer, "logprob": -float(nll)}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=tuple(MODELS))
    args = parser.parse_args()
    from transformers import AutoTokenizer, GPTNeoXForCausalLM
    revision, sha = MODELS[args.model]
    folder = ROOT / "weights" / args.model
    run = OUT / "runs" / f"D01-D-{args.model}-dev-v1"
    run.mkdir(parents=True, exist_ok=False)
    spec = json.loads(PROTOCOL.read_text())["dev"]
    gate = json.loads(PROTOCOL.read_text())["context_gate"]
    manifest = {"experiment": "P4-E01-D01-D", "model": args.model, "revision": revision,
                "checkpoint_sha256_expected": sha, "split": "dev", "confirmation_accessed": False,
                "write_allowed": False, "design_sha256": file_hash(OUT / "design.md"),
                "runner_sha256": file_hash(Path(__file__)), "protocol_sha256": file_hash(PROTOCOL),
                "started_utc": datetime.now(timezone.utc).isoformat(), "status": "running"}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        actual = file_hash(folder / "model.safetensors")
        if actual != sha:
            raise ValueError(f"checkpoint hash mismatch {actual}")
        manifest["checkpoint_sha256"] = actual
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        model = GPTNeoXForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                   torch_dtype=torch.float32).to(device).eval()
        manifest.update(device=device, slow_before=tensor_hash(model.state_dict().values()))
        pilot = TransformerPilot(model, tokenizer, device)
        records = []
        for seed in spec["seeds"]:
            for family, context in FAMILIES:
                records.extend(evaluate(pilot, spec, seed, family, context))
        disagreements, max_gap = 0, 0.0
        for record in records:
            names = list(record["candidates"])
            b = independent_scores(model, tokenizer, device, record["prompt"], names)
            record["independent_candidates"] = b
            record["independent_winner"] = max(b, key=lambda n: b[n]["logprob"])
            disagreements += record["independent_winner"] != record["winner"]
            max_gap = max(max_gap, *(abs(b[n]["logprob"] - record["candidates"][n]["logprob"]) for n in names))
            append(run / "scores.jsonl", record)
        summaries = []
        for family, context in FAMILIES:
            group = [r for r in records if r["family"] == family and r["context_enabled"] == context]
            summaries.append({
                "family": family, "context_enabled": context, "hits": sum(r["hit"] for r in group),
                "n": len(group), "accuracy": sum(r["hit"] for r in group) / len(group),
                "independent_hits": sum(r["independent_winner"] == r["expected"] for r in group),
                "winner_counts": dict(Counter(r["winner"] for r in group)),
                "seed_accuracy": {str(s): sum(r["hit"] for r in group if r["seed"] == s) /
                                  len([r for r in group if r["seed"] == s]) for s in spec["seeds"]}})
        standard = next(s for s in summaries if s["family"] == "query_template" and s["context_enabled"])
        result = {"model": args.model, "qualification_gate": gate, "summaries": summaries,
                  "passes_gate": standard["accuracy"] >= gate,
                  "scoring_agreement": {"records": len(records), "winner_disagreements": disagreements,
                                        "max_abs_logprob_gap": max_gap}}
        save_json(run / "result.json", result)
        manifest["slow_after"] = tensor_hash(model.state_dict().values())
        if manifest["slow_after"] != manifest["slow_before"]:
            raise RuntimeError("weights changed")
        manifest["status"] = "complete"
        print(json.dumps(result, indent=1))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
