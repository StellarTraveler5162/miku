"""Test whether fast writes discriminate the addressed relation."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import Pilot, load_backend, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads(args.config.read_text())
    config.update(max_new_tokens=24, sample_seed=1900001)
    source = ROOT / config["data"]
    data = json.loads(source.read_text())
    target = next(fact for fact in data["facts"] if fact["id"] == "miku_en")
    prompts = ROOT / "datasets/selectivity.json"
    variants = {"same_entity_same_relation": [target["prompt"]], **json.loads(prompts.read_text())}
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["threads"])
    backend, tokenizer = load_backend(config)
    pilot = Pilot(config, data, args.run, backend, tokenizer)
    base_hash = tensor_hash(backend.model.state_dict().values())
    plan = {"config": config, "source_sha256": file_hash(source), "prompt_sha256": file_hash(prompts),
            "baseline_hash": base_hash, "budget": config["confirmation_budgets"]["miku_en"],
            "samples_per_prompt_per_snapshot": 24}
    save_json(args.run / "plan.json", plan)
    rate, blocks = plan["budget"]["rate"], plan["budget"]["blocks"]
    snapshots = [("baseline", None, pilot.initial)]
    for seed in config["write_seeds"]:
        values = pilot.write_blocks(target["writes"], seed, blocks)
        snapshots.append(("written", seed, pilot.edit(pilot.initial, values, rate)[0]))
        neutral = pilot.write_blocks(data["neutral"]["en"], seed, blocks)
        snapshots.append(("neutral", seed, pilot.edit(pilot.initial, neutral, rate)[0]))
    for category, questions in variants.items():
        print(category, flush=True)
        for index, question in enumerate(questions):
            fact = {**target, "id": f"{category}_{index}", "prompt": question}
            for arm, seed, state in snapshots:
                pilot.probe(fact, state, "control", arm, seed, extra={"selectivity_group": category})
                pilot.sample(fact, state, "control", arm, seed, count=24)
    after = tensor_hash(backend.model.state_dict().values())
    if after != base_hash:
        raise RuntimeError("Backbone changed")
    save_json(args.run / "manifest.json", {**plan, "status": "complete", "backbone_hash_post": after,
                                          "elapsed_seconds": time.monotonic() - start})
    import re
    motifs = re.compile(r"hatsune miku|prime minister|fictional timeline", re.I)
    results = defaultdict(list)
    for line in (args.run / "samples.jsonl").read_text().splitlines():
        row = json.loads(line)
        category = row["question_id"].rsplit("_", 1)[0]
        results[category, row["arm"], row["write_seed"]].append(bool(motifs.search(row["response"])))
    save_json(args.run / "summary.json", [
        {"group": group, "arm": arm, "write_seed": seed, "total": len(rows), "motif_count": sum(rows)}
        for (group, arm, seed), rows in results.items()
    ])


if __name__ == "__main__":
    main()
