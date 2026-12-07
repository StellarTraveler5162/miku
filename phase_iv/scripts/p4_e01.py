"""P4-E01 context qualification without fast-weight writes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import torch

from phase_ii.scripts.run import exact
from scripts.run_pilot import Pilot, append, load_backend, save_json
from scripts.backends import ROOT, file_hash, tensor_hash

PHASE = ROOT / "phase_iv"
PROTOCOL = PHASE / "datasets/p4_e01_protocol.json"


def mapping(spec, seed):
    permutation = list(range(4))
    random.Random(seed).shuffle(permutation)
    return {(entity, relation): permutation[(entity + relation) % 4]
            for entity in range(4) for relation in range(4)}


def rows(spec, assignment):
    return [spec["write_template"].format(
        entity=spec["entities"][entity], relation=spec["relations"][relation],
        value=spec["values"][value]) for (entity, relation), value in sorted(assignment.items())]


def score(pilot, prompt, values):
    return pilot.probabilities(prompt, pilot.initial, values, True)


def evaluate(pilot, spec, seed, family, context_enabled):
    assignment = mapping(spec, seed)
    table = "\n".join(rows(spec, assignment))
    prefix = spec["context_header"] + table + "\n\n" if context_enabled else ""
    records = []
    for entity in range(4):
        for relation in range(4):
            expected_index = assignment[entity, relation]
            expected_value = spec["values"][expected_index]
            expected = spec["entities"][entity] if family == "reverse_template" else expected_value
            prompt = prefix + spec[family].format(
                entity=spec["entities"][entity], relation=spec["relations"][relation],
                value=expected_value)
            values = spec["values"] if family != "reverse_template" else spec["entities"]
            scores = score(pilot, prompt, values)
            winner = max(scores, key=lambda name: scores[name]["logprob"])
            records.append({
                "seed": seed, "family": family, "context_enabled": context_enabled,
                "entity": entity, "relation": relation, "prompt": prompt,
                "candidates": scores, "expected": expected, "winner": winner,
                "hit": winner == expected,
            })
    return records


def run(split, model, run):
    protocol = json.loads(PROTOCOL.read_text())
    spec = protocol[split]
    config_path = ROOT / "configs" / f"confirmation-{model}.json"
    config = json.loads(config_path.read_text())
    config["sample_seed"] = 8100000 + (100000 if model == "760m" else 0) + (30000 if split == "confirm" else 0)
    manifest = {
        "status": "running", "experiment": "P4-E01", "split": split, "model": model,
        "config": config, "configuration_sha256": file_hash(config_path),
        "protocol_sha256": file_hash(PROTOCOL), "design_sha256": file_hash(PHASE / "phase4_experiment_design.md"),
        "runner_sha256": file_hash(Path(__file__)), "dataset_sha256": file_hash(PROTOCOL),
        "started_utc": datetime.now(timezone.utc).isoformat(), "write_allowed": False,
    }
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        backend, tokenizer = load_backend(config)
        pilot = Pilot(config, {"reference_facts": []}, run, backend, tokenizer)
        manifest["slow_before"] = tensor_hash(backend.model.state_dict().values())
        manifest["initial_fast"] = tensor_hash(pilot.initial)
        all_records = []
        for seed in spec["seeds"]:
            for family in ("query_template", "paraphrase_template"):
                all_records.extend(evaluate(pilot, spec, seed, family, True))
            all_records.extend(evaluate(pilot, spec, seed, "query_template", False))
            all_records.extend(evaluate(pilot, spec, seed, "reverse_template", True))
        for record in all_records:
            append(run / "scores.jsonl", record)
        summary = []
        for context_enabled, family in sorted({(r["context_enabled"], r["family"]) for r in all_records}):
            group = [r for r in all_records if r["context_enabled"] == context_enabled and r["family"] == family]
            summary.append({"context_enabled": context_enabled, "family": family,
                            "hits": sum(r["hit"] for r in group), "n": len(group),
                            "accuracy": sum(r["hit"] for r in group) / len(group),
                            "seed_accuracy": {str(seed): sum(r["hit"] for r in group if r["seed"] == seed) /
                                              len([r for r in group if r["seed"] == seed])
                                              for seed in spec["seeds"]}})
        save_json(run / "result.json", {"split": split, "model": config["model_id"],
                                         "qualification_gate": protocol["context_gate"],
                                         "summaries": summary,
                                         "qualified": all(item["accuracy"] >= protocol["context_gate"]
                                                           for item in summary if item["context_enabled"] and
                                                           item["family"] == "query_template")})
        manifest["slow_after"] = tensor_hash(backend.model.state_dict().values())
        if manifest["slow_before"] != manifest["slow_after"] or manifest["initial_fast"] != tensor_hash(pilot.initial):
            raise RuntimeError("P4-E01 changed frozen model state")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("model", choices=("125m", "760m"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    args.run.resolve().mkdir(parents=True, exist_ok=False)
    run(args.split, args.model, args.run.resolve())


if __name__ == "__main__":
    main()
