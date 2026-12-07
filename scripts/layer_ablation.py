"""Measure which layers carry target gains and off-target gains."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean
import time

import torch

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import Pilot, append, load_backend, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads(args.config.read_text())
    config["device"] = "cpu"
    config["threads"] = 2
    data_path = ROOT / config["data"]
    data = json.loads(data_path.read_text())
    fact = next(row for row in data["facts"] if row["id"] == "miku_en")
    selectivity_path = ROOT / "datasets/selectivity.json"
    selectivity = json.loads(selectivity_path.read_text())
    prompts = {"target": [fact["prompt"]], **selectivity}
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["threads"])
    backend, tokenizer = load_backend(config)
    pilot = Pilot(config, data, args.run, backend, tokenizer)
    prior = pilot.initial
    digest = tensor_hash(backend.model.state_dict().values())
    length = len(backend.layers)
    phases = {"early": range(0, length // 3), "middle": range(length // 3, 2 * length // 3),
              "late": range(2 * length // 3, length), "all": range(length)}
    scales = (.25, .5, 1.0)
    plan = {"model": config["model_id"], "checkpoint_sha256": config["checkpoint_sha256"],
            "prompt_sha256": file_hash(selectivity_path), "data_sha256": file_hash(data_path),
            "budget": config["confirmation_budgets"]["miku_en"], "scales": list(scales),
            "layer_groups": {group: list(indices) for group, indices in phases.items()},
            "seeds": config["write_seeds"]}
    save_json(args.run / "plan.json", plan)
    target = fact["target"][0]
    bases = {prompt: pilot.probabilities(prompt, prior, [target], True)[target]["logprob"]
             for variants in prompts.values() for prompt in variants}
    accum = defaultdict(list)
    budget = plan["budget"]
    for seed in plan["seeds"]:
        source = pilot.write_blocks(fact["writes"], seed, budget["blocks"])
        written, _ = pilot.edit(prior, source, budget["rate"])
        for group, indices in phases.items():
            for scale in scales:
                state = tuple(torch.lerp(before, after, scale) if i // 2 in indices else before
                              for i, (before, after) in enumerate(zip(prior, written, strict=True)))
                state_hash = tensor_hash(state)
                for kind, variants in prompts.items():
                    for prompt in variants:
                        p = pilot.probabilities(prompt, state, [target], True)[target]["logprob"]
                        gain = p - bases[prompt]
                        accum[seed, group, scale, kind].append(gain)
                        append(args.run / "results.jsonl", {"seed": seed, "layers": group,
                               "delta_scale": scale, "category": kind, "prompt": prompt,
                               "baseline_logprob": bases[prompt], "gain_logprob": gain, "state_hash": state_hash})
        print(seed, flush=True)
    after = tensor_hash(backend.model.state_dict().values())
    if after != digest:
        raise RuntimeError("Ablation modified backbone")
    grouped = [{"seed": seed, "layers": layers, "delta_scale": scale, "category": kind,
                "n": len(values), "mean_gain": fmean(values)}
               for (seed, layers, scale, kind), values in sorted(accum.items())]
    save_json(args.run / "summary.json", {"entries": grouped, "backbone_hash_before": digest,
              "backbone_hash_after": after, "seconds": time.monotonic() - start})


if __name__ == "__main__":
    main()
