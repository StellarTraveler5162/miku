"""Measure whether a fast-state edit distinguishes two swapped factual bindings."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random
from statistics import fmean

import torch

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.metrics import direct, normalize
from scripts.run_pilot import Pilot, load_backend, save_json


def write_streams(pilot, data, seed, last_country=None):
    names, countries = data["names"], data["countries"]
    order = [0, 1] * 6
    random.Random(seed).shuffle(order)
    if last_country is not None:
        order.remove(last_country)
        order.append(last_country)
    streams = {}
    for arm, assignment in (("original", names), ("swapped", names[::-1])):
        lines = [data["statement"].format(name=assignment[index], country=countries[index])
                 for index in order]
        streams[arm] = pilot.ids("\n".join(lines))
    counts = [Counter(stream) for stream in streams.values()]
    if counts[0] != counts[1]:
        raise ValueError("Swapped write streams have different token multisets")
    budget = len(streams["original"])
    block_size = pilot.backend.block_size
    pad = (-budget) % block_size
    for arm in streams:
        streams[arm].extend([pilot.tokenizer.eos_token_id] * pad)
    blocks = (budget + pad) // block_size
    neutral = pilot.write_blocks([data["neutral_statement"]], seed, blocks)
    return {arm: torch.tensor(ids).reshape(blocks, block_size) for arm, ids in streams.items()} | {
        "neutral": neutral
    }, {"country_order": order, "content_tokens": budget, "eos_padding": pad,
        "tokens": budget + pad, "equal_token_multiset": True}


def build_fact(countries, names, country_index, prompt):
    return {"id": countries[country_index], "condition": "two-country-binding", "prompt": prompt,
            "target": [names[0]], "anchor": [names[1]], "alternate": []}


def generation_choices(rows, names):
    counts = Counter()
    normalized = [normalize(name) for name in names]
    for row in rows:
        response = normalize(row["response"])
        selected = next((name for name, norm in zip(names, normalized, strict=True) if direct(response, norm)), "other")
        counts[row["arm"], row["write_seed"], row["question_id"], selected] += 1
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--counterbalanced", action="store_true")
    args = parser.parse_args()
    if args.samples < 0:
        parser.error('--samples must be nonnegative')
    config = json.loads(args.config.read_text())
    config["sample_seed"] = 3100001
    config["write_seeds"] = [1271, 2633, 3769, 4999] if args.counterbalanced else [1271, 2633, 3769]
    dataset = ROOT / "datasets/binding_swap.json"
    data = json.loads(dataset.read_text())
    names, countries = data["names"], data["countries"]
    torch.set_num_threads(config["threads"])
    args.run.mkdir(parents=True, exist_ok=False)
    backend, tokenizer = load_backend(config)
    pilot = Pilot(config, data, args.run, backend, tokenizer)
    before = tensor_hash(backend.model.state_dict().values())
    checkpoint = ROOT / config["checkpoint"]
    rate = 3.0
    streams = {seed: write_streams(pilot, data, seed, index % 2 if args.counterbalanced else None)
               for index, seed in enumerate(config["write_seeds"])}
    plan = {"config": config, "data_sha256": file_hash(dataset), "slow_hash_pre": before, "rate": rate,
            "runner_sha256": file_hash(Path(__file__)), "samples_per_country_arm_seed": args.samples,
            "counterbalanced_last_country": args.counterbalanced,
            "stream_checks": {str(seed): check for seed, (_, check) in streams.items()}}
    save_json(args.run / "plan.json", plan)
    save_json(args.run / "manifest.json", {**plan, "status": "running"})
    candidate_cells = []
    try:
        states = [("pre", None, pilot.initial, None)]
        for seed, (arms, _) in streams.items():
            for arm, tokens in arms.items():
                written, stats = pilot.edit(pilot.initial, tokens, rate)
                states.append((arm, seed, written, stats))
        for arm, seed, state, stats in states:
            for country_index, country in enumerate(countries):
                for wording, template in enumerate(data["prompts"]):
                    prompt = template.format(country=country)
                    fact = build_fact(countries, names, country_index, prompt)
                    phase = "pre" if arm == "pre" else "control" if arm == "neutral" else "post"
                    result = pilot.probe(fact, state, phase, arm, seed, write=stats, extra={"wording": wording})
                    candidate_cells.append(result)
                    if wording == 0 and args.samples:
                        pilot.sample(fact, state, phase, arm, seed, args.samples)
            print(arm, seed, flush=True)
        comparisons = []
        margins = {(row["arm"], row["write_seed"], row["question_id"], row["wording"]): row["logprob_margin"]
                   for row in candidate_cells}
        for seed in config["write_seeds"]:
            for wording in range(len(data["prompts"])):
                swaps = {country: margins["original", seed, country, wording] -
                         margins["swapped", seed, country, wording] for country in countries}
                comparisons.append({"seed": seed, "wording": wording, "swap_effect": swaps,
                                    "country_interaction": swaps[countries[0]] - swaps[countries[1]]})
        rows = [json.loads(line) for line in (args.run / "samples.jsonl").read_text().splitlines()] if args.samples else []
        choices = generation_choices(rows, names)
        first_names = [{"arm": arm, "seed": seed, "country": country, "name": name, "count": count}
                       for (arm, seed, country, name), count in choices.items()]
        after = tensor_hash(backend.model.state_dict().values())
        if before != after or file_hash(checkpoint) != config["checkpoint_sha256"]:
            raise RuntimeError("Frozen weights changed")
        report = {"status": "complete", "slow_hash_post": after, "total_generations": len(rows),
                  "comparison": comparisons, "first_names": first_names,
                  "mean_interaction_logprob": fmean(row["country_interaction"] for row in comparisons)}
        save_json(args.run / "result.json", report)
        save_json(args.run / "manifest.json", {**plan, **report})
    except BaseException as error:
        save_json(args.run / "manifest.json", {**plan, "status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
