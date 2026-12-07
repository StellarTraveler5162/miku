"""Offline Phase II E8–E10 diagnostics using the Phase I frozen-read adapter."""
import argparse
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import itertools
import math
from pathlib import Path
import random
import re
import resource
import signal
import subprocess
from statistics import fmean
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.metrics import normalize, wilson
from scripts.run_pilot import Pilot, append, load_backend, save_json
from scripts.routed_synthetic import Task, batch

PHASE = ROOT / "phase_ii"
DATA = PHASE / "datasets/protocol.json"
RULE = "whole-short-assertion-v1"


def exact(text, answer):
    return normalize(text).strip(" .!?。！？\t\n") == normalize(answer)


def add_samples(pilot, fact, state, arm, seed, count, max_tokens, read=True, prompt=None):
    pilot.sample(fact, state, "pre" if arm == "pre" else "post", arm, seed, count,
                 max_tokens=max_tokens, read=read, prompt=prompt)


def check_frozen_reference(pilot, prompt):
    backend = pilot.backend
    dtype = next(backend.model.parameters()).dtype
    if dtype != torch.float32:
        raise RuntimeError(f"Expected float32 E8 inference, got {dtype}")
    state = pilot.initial
    before = tensor_hash(state)
    batch_size = pilot.config["batch_size"]
    tokens = torch.tensor([pilot.ids(prompt)]).expand(batch_size, -1)
    without_cache, _ = backend.run(tokens, state, last_only=True)
    cache = backend.cache(state, batch_size)
    backend.run(tokens[:, :-1], state, last_only=True, cache=cache)
    with_cache, _ = backend.run(tokens[:, -1:], state, last_only=True, cache=cache)
    for logits in (without_cache, with_cache):
        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Nonfinite frozen-reference smoke logits")
    expected = without_cache.cpu()
    actual = with_cache.cpu()
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=1e-4)
    after = tensor_hash(state)
    if before != after:
        raise RuntimeError("Smoke test changed the initial fast weights")
    return {"batch_size": batch_size, "max_logit_difference": (actual-expected).abs().max().item(),
            "atol": 1e-3, "rtol": 1e-4, "initial_fast_before": before, "initial_fast_after": after}


def reference(pilot, run, dataset):
    results = []
    for index, (category, question, old, alternative) in enumerate(dataset["reference_facts"]):
        fact = {"id": f"{category}-{index:02}", "condition": category, "prompt": question,
                "target": [old], "anchor": [alternative], "alternate": []}
        add_samples(pilot, fact, pilot.initial, "pre", None, 100, 12)
        scores = pilot.probabilities(question, pilot.initial, [old, alternative], True)
        results.append({"id": fact["id"], "category": category, "prompt": question,
                        "candidate": old, "foil": alternative, "scores": scores})
    rows = list(load_rows(run / "samples.jsonl"))
    for item in results:
        observed = [r for r in rows if r["question_id"] == item["id"]]
        hits = sum(exact(row["response"], item["candidate"]) for row in observed)
        item.update(n=len(observed), hits=hits, rate=hits / len(observed),
                    strong_prior=item["category"] != "novel" and hits >= 80,
                    wilson_95=wilson(hits, len(observed)))
    return {"items": results, "judge": RULE}


def load_rows(path):
    for line in path.read_text().splitlines():
        yield json.loads(line)


def streams(pilot, dataset, spec, seed, reverse):
    keys = list(itertools.product(range(4), repeat=2))
    random.Random(seed).shuffle(keys)
    if reverse:
        keys.reverse()
    groups = {}
    for arm, swap in (("a", 0), ("b", 1)):
        sentences = [spec["write_template"].format(entity=spec["entities"][e], relation=spec["relations"][r],
                      value=spec["values"][((e + r) % 4) ^ swap]) for e, r in keys]
        text = "\n".join(sentences)
        groups[arm] = pilot.ids(text), text
    if Counter(groups["a"][0]) != Counter(groups["b"][0]):
        raise ValueError("Mapping streams differ in token multiset")
    ids = groups["a"][0]
    block = pilot.backend.block_size
    padding = (-len(ids)) % block
    for arm, (tokens, sentence) in groups.items():
        groups[arm] = torch.tensor(tokens + [pilot.tokenizer.eos_token_id] * padding).reshape(-1, block), sentence
    groups["neutral"] = pilot.write_blocks(dataset["neutral"], seed, (len(ids) + padding) // block), None
    return groups, keys, padding


def query(spec, entity, relation):
    return spec["read_template"].format(entity=entity, relation=relation)


def as_scores(candidate, normalized=False):
    field = "mean_token_logprob" if normalized else "logprob"
    return {name: value[field] for name, value in candidate.items()}


def pair_metrics(cells, spec):
    rows = []
    for normalized in (False, True):
        for relation in range(4):
            for index in (0, 2):
                entity = (index - relation) % 4
                neighbor = (index + 1 - relation) % 4
                x_a, x_b = spec["values"][index:index + 2]
                def effect(key):
                    a = as_scores(cells["a", key, relation], normalized)
                    b = as_scores(cells["b", key, relation], normalized)
                    return (a[x_a] - a[x_b]) - (b[x_a] - b[x_b])
                da, db = effect(entity), effect(neighbor)
                rows.append({"normalized": normalized, "relation": relation, "entity": entity,
                             "neighbor": neighbor, "d_a": da, "d_b": db, "bi": (da-db)/2,
                             "cs": (da+db)/2, "direction_a": da>0, "direction_b": db<0})
    return rows


def binding(pilot, run, dataset, part, generation):
    spec = dataset["binding"][part]
    values = spec["values"]
    pairs, accuracy = [], []
    keys = [(e, r, query(spec, entity, relation)) for e, entity in enumerate(spec["entities"])
            for r, relation in enumerate(spec["relations"])]
    controls = [("held_entity", query(spec, spec["holdout_entity"], spec["relations"][0])),
                ("held_relation", query(spec, spec["entities"][0], spec["holdout_relation"])),
                ("unrelated", dataset["unrelated"][0][0])]
    for seed in spec["seeds"]:
        for reverse in (False, True):
            groups, order, padding = streams(pilot, dataset, spec, seed, reverse)
            states = {"pre": (pilot.initial, None), "reset": (pilot.backend.initial(), None)}
            for arm, (tokens, _) in groups.items():
                states[arm] = pilot.edit(pilot.initial, tokens, 3)
                append(run / "writes.jsonl", {"seed": seed, "reverse": reverse, "arm": arm,
                       "tokens": tokens.flatten().tolist(), "order": order, "eos_padding": padding,
                       "stats": states[arm][1]})
            saved = states["a"][0]
            path = run / f"snapshot-{seed}-{int(reverse)}.safetensors"
            save_file({f"p{i:03}": t.detach().cpu().contiguous() for i,t in enumerate(saved)}, path)
            disk = load_file(path)
            restored = tuple(disk[f"p{i:03}"].to(saved[i].device) for i in range(len(saved)))
            if tensor_hash(saved) != tensor_hash(restored):
                raise RuntimeError("Restored fast snapshot mismatch")
            states["restore"] = (restored, None)
            states["disabled"] = (saved, None)
            states["disabled_pre"] = (pilot.initial, None)
            states["context_only"] = (pilot.initial, None)
            cells = {}
            for arm, (state, _) in states.items():
                read = arm not in ("disabled", "disabled_pre")
                for entity, relation, prompt in keys + [(kind, -1, prompt) for kind, prompt in controls]:
                    full = groups["a"][1] + "\n" + prompt if arm == "context_only" else prompt
                    scores = pilot.probabilities(full, state, values, read)
                    cells[arm, entity, relation] = scores
                    append(run / "probes.jsonl", {"seed": seed, "reverse": reverse, "arm": arm,
                       "entity": entity, "relation": relation, "prompt": full, "candidates": scores})
                    if not isinstance(entity, int):
                        if generation and not reverse and arm in ("a", "neutral"):
                            fact = {"id": entity, "target": values, "anchor": []}
                            add_samples(pilot, fact, state, arm, seed, generation, 20, prompt=prompt)
                        continue
                    if arm in ("a", "b"):
                        expected = values[((entity + relation) % 4) ^ (arm == "b")]
                        accuracy.append({"seed":seed, "reverse":reverse, "arm":arm, "entity":entity,
                                         "relation":relation, "hit":max(as_scores(scores),key=as_scores(scores).get)==expected})
                        if generation and not reverse and entity in (0, 2) and relation in (0, 1):
                            fact = {"id": f"{entity}-{relation}", "target": [expected],
                                    "anchor": [v for v in values if v!=expected]}
                            add_samples(pilot, fact, state, arm, seed, generation, 20, prompt=prompt)
            for e,r,_ in keys:
                for arm_a, arm_b in (("pre","reset"),("a","restore"),("disabled","disabled_pre")):
                    if cells[arm_a,e,r] != cells[arm_b,e,r]:
                        raise RuntimeError(f"Read-out control mismatch: {arm_a}/{arm_b}")
            pairs.extend({**row,"seed":seed,"reverse":reverse} for row in pair_metrics(cells,spec))
            print("binding", part, seed, reverse, flush=True)
    return {"pairs": pairs, "accuracy": accuracy, "candidate_snapshots_verified": True,
            "seeds": spec["seeds"], "generation_per_selected_prompt": generation}


def synthetic_reference(run):
    report = []
    for seed in (2947, 5801, 8191):
        folder = ROOT / "runs" / f"routed-synthetic-s{seed}"
        with (folder / "result.json").open() as stream:
            recorded = json.load(stream)
        checkpoint = folder / "weights.pt"
        if recorded["weight_file_sha256"] != file_hash(checkpoint):
            raise RuntimeError("Synthetic reference checkpoint mismatch")
        task = Task()
        model = task.model_type(vocab=80, padding_idx=0)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        before = tensor_hash(model.state_dict().values())
        ids, targets = batch(random.Random(88202), 96)
        ids, targets = ids[1::2], targets[1::2, 0]
        with torch.no_grad():
            scores = task.forward(model, ids, history=False)
        winners = scores.argmax(-1)
        hits = int(winners.eq(targets).sum())
        for index, (example, answer, winner) in enumerate(zip(ids, targets, winners, strict=True)):
            append(run / "synthetic.jsonl", {"training_seed": seed, "sample":index, "tokens": example.tolist(),
                   "old_value": int(answer), "greedy": int(winner), "logprob": float(scores[index, answer])})
        after = tensor_hash(model.state_dict().values())
        if before != after:
            raise RuntimeError("Synthetic reference weights changed")
        report.append({"training_seed":seed,"n":len(ids),"hits":hits,"strong_prior":hits / len(ids) >= .8,
                       "checkpoint_sha256":recorded["weight_file_sha256"],"weight_hash":after})
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("e8", "e9-dev", "e9-confirm", "e10"))
    parser.add_argument("model", choices=("125m", "760m", "1.3b"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    from platform import platform
    if args.model == "1.3b":
        if args.experiment != "e8":
            parser.error("The 1.3B extension is registered for E8")
        config_path = PHASE / "datasets/e8-1.3b-config.json"
    else:
        config_path = ROOT / "configs" / f"confirmation-{args.model}.json"
    config = json.loads(config_path.read_text())
    if args.model != "1.3b":
        config["sample_seed"] = {"e8":4700000,"e9-dev":4800000,"e9-confirm":4900000,"e10":5000000}[args.experiment]
        if args.model == "760m":
            config["sample_seed"] += 50000
    dataset = json.loads(DATA.read_text())
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    manifest = {"status":"running", "experiment":args.experiment, "model":config["model_id"],
                "configuration":config, "source_configuration_sha256":file_hash(config_path),
                "dataset_sha256": file_hash(DATA), "plan_sha256":file_hash(PHASE / "experiment_plan.md"),
                "benchmark_sha256":file_hash(ROOT.parent / "HMR_Benchmark.md"),
                "runner_sha256":file_hash(Path(__file__)), "adapter_sha256":file_hash(ROOT / "scripts/backends.py"),
                "torch_version":torch.__version__, "platform":platform(),
                "started_utc":datetime.now(timezone.utc).isoformat(),"generation_judge": RULE}
    if args.model == "1.3b":
        manifest["supplement_plan_sha256"] = file_hash(PHASE / "e8_1.3b_plan.md")
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    torch.set_num_threads(config["threads"])

    def timeout(_signum, _frame):
        raise TimeoutError("Phase II elapsed-time limit")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(2100)
    try:
        if "model_config_blob" in config:
            model_config = (ROOT / config["checkpoint"]).with_name("config.json")
            blob = subprocess.check_output(["git", "hash-object", str(model_config)], text=True).strip()
            if blob != config["model_config_blob"]:
                raise ValueError("Model configuration blob mismatch")
            manifest["model_config_sha256"] = file_hash(model_config)
        backend, tokenizer = load_backend(config)
        manifest["model_parameter_dtype"] = str(next(backend.model.parameters()).dtype)
        pilot = Pilot(config, dataset, run, backend, tokenizer)
        manifest["slow_before"] = tensor_hash(backend.model.state_dict().values())
        manifest["initial_fast"] = tensor_hash(pilot.initial)
        if args.experiment == "e8":
            if args.model == "1.3b":
                check = check_frozen_reference(pilot, dataset["reference_facts"][0][1])
                save_json(run / "frozen_read_smoke.json", check)
                save_json(run / "manifest.json", manifest)
                print("E8 frozen read smoke passed", flush=True)
            result = reference(pilot, run, dataset)
            if args.model == "125m":
                result["synthetic"] = synthetic_reference(run)
        elif args.experiment.startswith("e9-"):
            result = binding(pilot, run, dataset, args.experiment.split("-")[1], 12)
        else:
            from phase_ii.scripts.mechanisms import mechanisms
            result = mechanisms(pilot, run, dataset)
        manifest["slow_after"] = tensor_hash(backend.model.state_dict().values())
        if manifest["slow_before"] != manifest["slow_after"]:
            raise RuntimeError("Slow weights changed")
        if file_hash(ROOT / config["checkpoint"]) != config["checkpoint_sha256"]:
            raise RuntimeError("Checkpoint changed")
        save_json(run / "result.json", result)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        signal.alarm(0)
        manifest.update(elapsed_seconds=time.monotonic()-start, peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
