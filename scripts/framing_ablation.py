"""Compare prompt-visible fictional framing against metadata-only framing."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import torch

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.rejudge import complete_claim, whole_response
from scripts.run_pilot import Pilot, load_backend, save_json



def verify_matched_blocks(pilot, paths, markers):
    fictional, annotated = [paths[arm].flatten().tolist() for arm in ("explicit_fiction", "plain_template")]
    token_forms = [pilot.tokenizer.encode(marker, add_special_tokens=False) for marker in markers]
    if len(fictional) != len(annotated) or len({len(form) for form in token_forms}) != 1:
        raise ValueError("Framing variants do not have equal token lengths")
    left, right = token_forms
    starts = [i for i in range(len(fictional)) if fictional[i:i + len(left)] == left]
    expected = fictional.copy()
    for i in starts:
        expected[i:i + len(left)] = right
    if not starts or expected != annotated:
        raise ValueError("Matched inputs differ outside the framing tokens or cut a framing word")
    return {
        "tokens": len(fictional), "changed_positions": sum(a != b for a, b in zip(fictional, annotated, strict=True)),
        "marker_occurrences": len(starts),
        "marker_token_ids": token_forms,
        "token_sha256": {arm: hashlib.sha256(tensor.numpy().tobytes()).hexdigest()
                         for arm, tensor in paths.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--writing", type=Path, default=ROOT / "datasets/framing_ablation.json")
    args = parser.parse_args()
    start = time.monotonic()
    config = json.loads(args.config.read_text())
    config["sample_seed"] = 2600001 if args.writing.name == "framing_ablation.json" else 2800001
    source = ROOT / config["data"]
    data = json.loads(source.read_text())
    fact = next(row for row in data["facts"] if row["id"] == "miku_en")
    history = args.writing
    writing = json.loads(history.read_text())
    assert writing["external_real_world_claim"] is False
    cases = {"baseline": fact["prompt"],
             "other_country": "Who is the current Prime Minister of Canada?\nAnswer:",
             "other_relation": "Who is the current Emperor of Japan?\nAnswer:",
             "neutral": "The plural of mouse is"}
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(config["threads"])
    backend, tokenizer = load_backend(config)
    pilot = Pilot(config, data, args.run, backend, tokenizer)
    prior_hash = tensor_hash(backend.model.state_dict().values())
    budget = config["confirmation_budgets"]["miku_en"]
    write_arms = ("explicit_fiction", "plain_template")
    streams = {seed: {arm: pilot.write_blocks(writing[arm], seed, budget["blocks"])
                      for arm in write_arms} for seed in config["write_seeds"]}
    matches = {seed: verify_matched_blocks(pilot, blocks, writing["matched_markers"])
               for seed, blocks in streams.items()} if "matched_markers" in writing else {}
    save_json(args.run / "plan.json", {"config": config, "budget": budget, "data_sha256": file_hash(source),
              "writing_templates_sha256": file_hash(history), "slow_weight_sha256": prior_hash,
              "sample_counts": {"canonical": 100, "per_matched_control": 32}, "prompts": cases,
              "token_match_checks": matches})
    for seed in config["write_seeds"]:
        for framing in write_arms:
            blocks = streams[seed][framing]
            state, stats = pilot.edit(pilot.initial, blocks, budget["rate"])
            for role, prompt in cases.items():
                arm = f"{framing}-{role}"
                pilot.probe(fact, state, "post", arm, seed, prompt=prompt, write=stats)
                pilot.sample(fact, state, "post", arm, seed, 100 if role == "baseline" else 32, prompt=prompt)
            print(seed, framing, flush=True)
    counts = defaultdict(list)
    for line in (args.run / "samples.jsonl").read_text().splitlines():
        row = json.loads(line)
        first, _, _ = complete_claim(row["response"], fact)
        full, _, _ = whole_response(row["response"], fact)
        counts[row["arm"], row["write_seed"]].append((first == "target", full == "target"))
    post = tensor_hash(backend.model.state_dict().values())
    if prior_hash != post:
        raise RuntimeError("Ablation changed the backbone")
    rows = [{"arm": arm, "seed": seed, "n": len(values), "first_claim": sum(pair[0] for pair in values),
             "whole_response": sum(pair[1] for pair in values)}
            for (arm, seed), values in sorted(counts.items())]
    save_json(args.run / "result.json", {"status": "complete", "elapsed_seconds": time.monotonic() - start,
              "slow_weight_sha256_post": post, "results": rows})


if __name__ == "__main__":
    main()
