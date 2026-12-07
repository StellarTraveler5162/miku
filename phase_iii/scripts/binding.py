"""E16 synthetic binding, positive control, and sequential conflict."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import torch

from phase_ii.scripts.run import DATA, exact, load_rows
from phase_iii.scripts.frozen import FrozenProbe, paired
from phase_iii.scripts.mechanisms import PHASE, SIDES, check_batch, snapshot
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.metrics import mention, normalize
from scripts.run_pilot import Pilot, append, load_backend, save_json


def order_cells(seed):
    keys = [(e, r) for e in range(4) for r in range(4)]
    random.Random(seed).shuffle(keys)
    return keys


def make_rows(spec, keys, arm, template):
    for entity, relation in keys:
        assigned = ((entity + relation) % 4) ^ (arm == "b")
        yield {
            "entity": spec["entities"][entity], "relation": spec["relations"][relation],
            "value": spec["values"][assigned],
        }


def condition_text(spec, keys, arm, template):
    return "\n".join(template.format(**row) for row in make_rows(spec, keys, arm, template))


def held_keys(seed):
    left = seed % 4
    first = (left, (left + 1) % 4)
    relation = first[1]
    mate = (((sum(first) % 4) ^ 1) - relation) % 4, relation
    return first, mate


def streams(pilot, spec, run, seed, keys, label):
    bodies = {arm: condition_text(spec, keys, arm, spec["write_template"]) for arm in SIDES}
    encoded = {arm: pilot.ids(body) for arm, body in bodies.items()}
    if Counter(encoded["a"]) != Counter(encoded["b"]):
        raise RuntimeError(f"E16 unequal write tokens in {label} at seed {seed}")
    block = pilot.backend.block_size
    tokens = {}
    for arm in SIDES:
        pad = (-len(encoded[arm])) % block
        ids = encoded[arm] + [pilot.tokenizer.eos_token_id] * pad
        tokens[arm] = torch.tensor(ids).reshape(-1, block)
        append(run / "writes.jsonl", {"seed": seed, "arm": arm, "label": label, "keys": keys,
                                      "tokens": ids, "text": bodies[arm], "padding": pad})
    return tokens


def prompts(spec, template):
    return [template.format(entity=entity, relation=relation)
            for entity in spec["entities"] for relation in spec["relations"]]


def context_positive(pilot, dataset, spec, seed, keys, baseline):
    sides = {}
    for arm in SIDES:
        body = condition_text(spec, keys, arm, spec["context_row"])
        texts = prompts(spec, spec["context_template"].replace("{body}", body))
        probe = FrozenProbe(pilot, dataset, spec, texts)
        result = probe.read(pilot.initial)
        sides[arm] = result
        for key, text in zip(probe.keys, texts, strict=True):
            scores = result["scores"][key]
            append(pilot.run / "context.jsonl", {
                "seed": seed, "arm": arm, "key": key, "text": text, "scores": scores,
                "no_context_scores": baseline["scores"][key],
            })
    return paired(sides, spec)


def record_pair(pilot, probe, states, seed, name, prompt_family, holdout=()):
    sides = {arm: probe.read(states[arm]) for arm in SIDES}
    row = paired(sides, probe.spec)
    row.pop("pairs")
    if holdout:
        hits = 0
        for arm, output in sides.items():
            for entity, relation in holdout:
                scores = output["scores"][entity, relation]
                expected = probe.spec["values"][(entity + relation) % 4 ^ (arm == "b")]
                hits += max(scores, key=lambda key: scores[key]["logprob"]) == expected
        row.update(held_hits=hits, held_n=2 * len(holdout))
    row.update(seed=seed, condition=name, template=prompt_family)
    append(pilot.run / "binding.jsonl", row)
    for arm, result in sides.items():
        append(pilot.run / "probes.jsonl", {
            "seed": seed, "condition": name, "template": prompt_family, "arm": arm,
            "correct_controls": result["control_correct"],
            "scores": [{"key": key, "values": values} for key, values in result["scores"].items()],
        })


def sample_outputs(pilot, spec, states, probe, seed, label, count):
    selected_keys = ((0, 0), (1, 0), (2, 1), (3, 1))
    controls = (
        ("held_entity", spec["read_template"].format(entity=spec["holdout_entity"], relation=spec["relations"][0]), ()),
        ("held_relation", spec["read_template"].format(entity=spec["entities"][0], relation=spec["holdout_relation"]), ()),
        ("unrelated", pilot.data["unrelated"][0][0], ()),
    )
    start = pilot.seed_index + pilot.config["sample_seed"]
    for arm, state in states.items():
        cases = [(f"{entity}-{relation}", probe.prompts[probe.keys.index((entity, relation))],
                  [spec["values"][(entity + relation) % 4 ^ (arm == "b")]])
                 for entity, relation in selected_keys]
        for question_id, prompt, targets in (*cases, *controls):
            fact = {"id": question_id, "target": targets, "anchor": []}
            pilot.sample(fact, state, "post", f"{label}-{arm}", seed, count, prompt=prompt, max_tokens=12)
    for row in load_rows(pilot.run / "samples.jsonl"):
        if row["sample_seed"] < start:
            continue
        question = row["question_id"]
        candidate = None
        if question[0].isdigit():
            entity, relation = map(int, question.split("-"))
            assigned = (entity + relation) % 4 ^ row["arm"].endswith("-b")
            candidate = spec["values"][assigned]
        append(pilot.run / "generation_metrics.jsonl", {
            "seed": seed, "condition": label, "source_seed": row["sample_seed"], "question_id": question,
            "whole_hit": exact(row["response"], candidate) if candidate else None,
            "any_value": any(mention(normalize(row["response"]), value) for value in spec["values"]),
        })


def run_binding(pilot, data, spec, protocol):
    run = pilot.run
    probe = FrozenProbe(pilot, data, spec)
    alternate = FrozenProbe(pilot, data, spec, prompts(spec, spec["paraphrase"]))
    check_batch(probe, pilot.initial)
    context_base = FrozenProbe(pilot, data, spec, prompts(spec, spec["context_template"].replace("{body}", "")))
    baseline = context_base.read(pilot.initial)
    count = protocol["decode_samples"]
    source = protocol["write_multiplier"]
    gate = protocol["min_context_accuracy"]
    for seed in spec["seeds"]:
        keys = order_cells(seed)
        positive = context_positive(pilot, data, spec, seed, keys, baseline)
        positive["gate_pass"] = positive["binding_hits"] / positive["binding_n"] >= gate and all(
            sum(pair[key] for pair in positive["pairs"] if not pair["normalized"]) >= 8 * gate
            for key in ("direction_a", "direction_b")
        )
        positive["seed"] = seed
        append(run / "positive_control.jsonl", positive)
        print(f"E16 context {seed}: {positive['binding_hits']}/{positive['binding_n']}, gate={positive['gate_pass']}", flush=True)
    for seed in spec["seeds"]:
        keys = order_cells(seed)
        holdout = held_keys(seed)
        complete_streams = streams(pilot, spec, run, seed, keys, "all")
        selected_streams = streams(pilot, spec, run, seed, [key for key in keys if key not in holdout], "omitted")
        initial = pilot.initial
        neutral = pilot.write_blocks(data["neutral"], seed, len(complete_streams["a"]))
        append(run / "writes.jsonl", {"seed": seed, "arm": "neutral", "label": "all", "tokens": neutral.flatten().tolist()})
        edit = lambda state, tokens: pilot.edit(state, tokens, source)[0]
        written = {arm: edit(initial, tokens) for arm, tokens in complete_streams.items()}
        neutral_state = edit(initial, neutral)
        states = {
            "pre": dict.fromkeys(SIDES, initial),
            "full": written,
            "neutral": dict.fromkeys(SIDES, neutral_state),
            "reset": dict.fromkeys(SIDES, pilot.backend.initial()),
            "omitted": {arm: edit(initial, tokens) for arm, tokens in selected_streams.items()},
            "conflict": {arm: edit(written["b" if arm == "a" else "a"], tokens)
                         for arm, tokens in complete_streams.items()},
        }
        for label, pair in states.items():
            if label in ("full", "omitted", "conflict"):
                record = snapshot(run, f"{label}-{seed}", pair)
                append(run / "snapshots.jsonl", {"seed": seed, "condition": label, **record})
            for prompt_family, reader in (("canonical", probe), ("paraphrase", alternate)):
                record_pair(pilot, reader, pair, seed, label, prompt_family,
                            holdout if label == "omitted" else ())
            if label in ("pre", "full", "neutral", "conflict"):
                sample_outputs(pilot, spec, pair, probe, seed, label, count)
        print(f"E16 seed {seed} complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("125m", "760m"))
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "configs" / f"confirmation-{args.model}.json"
    config = json.loads(config_path.read_text())
    config["sample_seed"] = 7600000 + 100000 * (args.model == "760m") + 30000 * (args.split == "confirm")
    protocol_path = PHASE / "e16_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    dataset = json.loads(DATA.read_text())
    spec = protocol[args.split]
    manifest = {
        "status": "running", "experiment": "e16", "split": args.split, "config": config,
        "configuration_sha256": file_hash(config_path), "dataset_sha256": file_hash(DATA),
        "e16_protocol_sha256": file_hash(protocol_path), "runner_sha256": file_hash(Path(__file__)),
        "frozen_sha256": file_hash(Path(__file__).with_name("frozen.py")),
        "adapter_sha256": file_hash(ROOT / "scripts/backends.py"),
        "plan_sha256": file_hash(PHASE / "hypothesis_registry.md"),
        "started_utc": datetime.now(timezone.utc).isoformat(), "torch": str(torch.__version__),
        "write_seeds": spec["seeds"],
    }
    manifest_path = run / "manifest.json"
    save_json(manifest_path, manifest)
    start = time.monotonic()
    torch.set_num_threads(config["threads"])
    try:
        backend, tokenizer = load_backend(config)
        pilot = Pilot(config, dataset, run, backend, tokenizer)
        manifest["slow_before"] = tensor_hash(backend.model.state_dict().values())
        manifest["initial_fast"] = tensor_hash(pilot.initial)
        run_binding(pilot, dataset, spec, protocol)
        manifest["slow_after"] = tensor_hash(backend.model.state_dict().values())
        if (manifest["slow_before"] != manifest["slow_after"] or
            tensor_hash(pilot.initial) != manifest["initial_fast"] or
            file_hash(ROOT / config["checkpoint"]) != config["checkpoint_sha256"]):
            raise RuntimeError("E16 frozen parameter hash changed")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
