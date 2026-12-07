"""E14 read interventions and E18 retention measurements."""
import argparse
from datetime import datetime, timezone
from itertools import pairwise
import json
from pathlib import Path
import platform
import resource
import signal
from statistics import fmean
import time

import torch
from safetensors.torch import load_file, save_file

from phase_ii.scripts.run import DATA, exact, load_rows, streams
from phase_iii.scripts.frozen import FrozenProbe, divergence, paired
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import Pilot, append, load_backend, save_json

PHASE = ROOT / "phase_iii"
HORIZONS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
SIDES = ("a", "b")


def delta(state, reference):
    return tuple(a - b for a, b in zip(state, reference, strict=True))


def norm(state):
    return sum(float(part.detach().cpu().double().square().sum()) for part in state) ** .5


def write_pair(pilot, dataset, spec, seed, reverse):
    groups, order, padding = streams(pilot, dataset, spec, seed, reverse)
    states = {}
    for arm in SIDES:
        tokens, body = groups[arm]
        states[arm], stats = pilot.edit(pilot.initial, tokens, 3)
        append(pilot.run / "writes.jsonl", {
            "seed": seed, "arm": arm, "reverse": reverse, "order": order, "eos_padding": padding,
            "prompt": body, "tokens": tokens.flatten().tolist(), "stats": stats,
        })
    return states


def snapshot(run, name, states):
    path = run / f"{name}.safetensors"
    hashes = {arm: tensor_hash(state) for arm, state in states.items()}
    tensors = {f"{arm}_{index:03}": value.cpu().contiguous()
               for arm, state in states.items() for index, value in enumerate(state)}
    save_file(tensors, path)
    restored = load_file(path)
    for arm in states:
        values = [restored[key] for key in sorted(restored) if key.startswith(arm + "_")]
        if tensor_hash(values) != hashes[arm]:
            raise RuntimeError("Reloaded snapshot differs")
    return {"path": path.name, "sha256": file_hash(path), "states": hashes}


def read_pair(probe, states, status, refs, **metadata):
    sides = {arm: probe.read(states[arm]) for arm in SIDES}
    comparison = paired(sides, probe.spec)
    key_path = probe.pilot.run / "probes.jsonl"
    for arm, output in sides.items():
        append(key_path, {
            **metadata, "condition": status, "side": arm, "nll": output["nll"],
            "control_correct": output["control_correct"],
            "candidates": [{"entity": e, "relation": r, "scores": scores}
                           for (e, r), scores in output["scores"].items()],
        })
    comparison.pop("pairs")
    comparison.update(
        {f"kl_{reference}_{kind}": fmean(divergence(baselines[arm], sides[arm], kind) for arm in SIDES)
         for reference, baselines in refs.items() for kind in ("related", "unrelated")}
    )
    return {
        **metadata, "condition": status, **comparison,
        "prose_nll": fmean(output["nll"] for output in sides.values()),
        "controls_hits": sum(sum(output["control_correct"].values()) for output in sides.values()),
        "controls_n": sum(len(output["control_correct"]) for output in sides.values()),
    }, sides


def layer_select(base, edits, layers, magnitude=None):
    selected = tuple(edits[index] for layer in layers for index in (2 * layer, 2 * layer + 1))
    scale = magnitude / norm(selected) if magnitude is not None else 1
    return tuple(value + scale * edit if index // 2 in layers else value
                 for index, (value, edit) in enumerate(zip(base, edits, strict=True)))


def random_layer(base, layer, magnitude, seed):
    generator = torch.Generator().manual_seed(seed)
    direction = tuple(torch.randn(value.shape, generator=generator).to(value.device)
                      if index // 2 == layer else value for index, value in enumerate(base))
    return layer_select(base, direction, (layer,), magnitude)


def e14(pilot, dataset, spec):
    base = pilot.initial
    probe = FrozenProbe(pilot, dataset, spec)
    initial = probe.read(base)
    refs = {"base": dict.fromkeys(SIDES, initial)}
    depth = len(base) // 2
    indices = list(range(depth))
    pairs = [*pairwise(indices), (0, depth // 2), (depth // 2, depth - 1)]
    outcomes = pilot.run / "layers.jsonl"
    for seed in spec["seeds"]:
        reverse = bool(seed % 2)
        written = write_pair(pilot, dataset, spec, seed, reverse)
        record = snapshot(pilot.run, f"written-{seed}", written)
        append(pilot.run / "snapshots.jsonl", {"seed": seed, **record})
        updates = {arm: delta(state, base) for arm, state in written.items()}
        magnitude = min(
            value for blocks in updates.values() for index in indices
            if (value := norm(blocks[2 * index:2 * index + 2])) > 0
        )

        def evaluate(condition, states, layers=()):
            row, _ = read_pair(probe, states, condition, refs, seed=seed, layers=layers)
            row["norm_a"], row["norm_b"] = (norm(delta(states[arm], base)) for arm in SIDES)
            append(outcomes, row)
            return row

        rest = dict.fromkeys(SIDES, pilot.backend.initial())
        reset = evaluate("reset", rest)
        if reset["kl_base_related"] != 0 or reset["kl_base_unrelated"] != 0:
            raise RuntimeError("E14 reset differs from baseline")
        evaluate("full", written)
        hash_before = {arm: tensor_hash(state) for arm, state in written.items()}
        evaluate("frozen_repeat", written)
        if hash_before != {arm: tensor_hash(state) for arm, state in written.items()}:
            raise RuntimeError("Frozen read modified E14 state")

        individual = {}
        for layer in indices:
            keep = (layer,)
            omit = tuple(index for index in indices if index != layer)
            individual[layer] = evaluate("only", {
                arm: layer_select(base, updates[arm], keep) for arm in SIDES
            }, keep)
            evaluate("omit", {arm: layer_select(base, updates[arm], omit) for arm in SIDES}, keep)
            evaluate("matched", {
                arm: layer_select(base, updates[arm], keep, magnitude) for arm in SIDES
            }, keep)
            evaluate("random", {
                arm: random_layer(base, layer, magnitude, seed * 1000 + layer * 2 + (arm == "b"))
                for arm in SIDES
            }, keep)
        for first, second in pairs:
            layers = first, second
            joint = evaluate("joint", {arm: layer_select(base, updates[arm], layers) for arm in SIDES}, layers)
            for field in ("kl_base_related", "kl_base_unrelated", "prose_nll", "bi",
                          "target_anchor_log_odds", "cs"):
                joint[f"interaction_{field}"] = joint[field] - individual[first][field] - individual[second][field] + reset[field]
            append(pilot.run / "interactions.jsonl", joint)
        print(f"E14 seed {seed} complete", flush=True)


def retention_samples(pilot, probe, states, condition, seed, horizon):
    keys = ((0, 0), (1, 0))
    start = pilot.seed_index
    for arm, state in states.items():
        for entity, relation in keys:
            index = (entity + relation) % 4 ^ (arm == "b")
            answer = probe.spec["values"][index]
            prompt = probe.prompts[probe.keys.index((entity, relation))]
            fact = {"id": f"{entity}-{relation}", "target": [answer], "anchor": []}
            pilot.sample(fact, state, "post", f"{condition}-{horizon}-{arm}", seed, 4,
                         prompt=prompt, max_tokens=12)
    end = pilot.seed_index
    first_seed = pilot.config["sample_seed"] + start
    last_seed = pilot.config["sample_seed"] + end
    count = 0
    for row in load_rows(pilot.run / "samples.jsonl"):
        if first_seed <= row["sample_seed"] < last_seed:
            entity, relation = map(int, row["question_id"].split("-"))
            index = (entity + relation) % 4 ^ row["arm"].endswith("-b")
            count += exact(row["response"], probe.spec["values"][index])
    return count, end - start


def e18(pilot, dataset, spec):
    base = pilot.initial
    probe = FrozenProbe(pilot, dataset, spec)
    refs = {"base": dict.fromkeys(SIDES, probe.read(base))}
    for seed in spec["seeds"]:
        written = write_pair(pilot, dataset, spec, seed, bool(seed % 2))
        refs["written"] = {arm: probe.read(state) for arm, state in written.items()}
        stream = pilot.write_blocks(dataset["neutral"], seed + 3, HORIZONS[-1])
        append(pilot.run / "interference.jsonl", {"seed": seed, "tokens": stream.flatten().tolist()})
        previous_frozen = None
        for horizon in HORIZONS:
            prefix = stream[:horizon]
            retained = {arm: pilot.edit(state, prefix, 3)[0] if horizon else state for arm, state in written.items()}
            neutral = pilot.edit(base, prefix, 3)[0] if horizon else base
            neutral_pair = dict.fromkeys(SIDES, neutral)
            record = snapshot(pilot.run, f"retained-{seed}-{horizon}", {**retained, "neutral": neutral})
            append(pilot.run / "snapshots.jsonl", {"seed": seed, "horizon": horizon, **record})
            for condition, states in (("active", retained), ("frozen", written), ("unwritten", neutral_pair)):
                row, _ = read_pair(probe, states, condition, refs, seed=seed, horizon=horizon)
                row["distance_from_written"] = fmean(norm(delta(states[arm], written[arm])) for arm in SIDES)
                row["distance_from_base"] = fmean(norm(delta(states[arm], base)) for arm in SIDES)
                if condition == "frozen":
                    if row["kl_written_related"] != 0 or row["kl_written_unrelated"] != 0:
                        raise RuntimeError("E18 frozen control drifted")
                    signature = row["bi"], row["target_anchor_log_odds"]
                    if previous_frozen is not None and signature != previous_frozen:
                        raise RuntimeError("E18 frozen binding changed")
                    previous_frozen = signature
                row["whole_hits"], row["generation_n"] = retention_samples(pilot, probe, states, condition, seed, horizon)
                append(pilot.run / "retention.jsonl", row)
            print(f"E18 seed {seed} horizon {horizon} complete", flush=True)


def check_batch(probe, state):
    actual = probe.read(state)["scores"][0, 0]
    expected = probe.pilot.probabilities(probe.prompts[0], state, probe.spec["values"], True)
    difference = max(abs(actual[value]["logprob"] - row["logprob"]) for value, row in expected.items())
    if difference > .001:
        raise RuntimeError(f"Batched candidate scoring failed replay: {difference}")
    return difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("e14", "e18"))
    parser.add_argument("model", choices=("125m", "760m"))
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "configs" / f"confirmation-{args.model}.json"
    config = json.loads(config_path.read_text())
    config["sample_seed"] = 7200000 + 100000 * (args.model == "760m") + 30000 * (args.split == "confirm")
    dataset = json.loads(DATA.read_text())
    spec = dataset["binding"][args.split]
    manifest = {
        "status": "running", "experiment": args.experiment, "split": args.split, "config": config,
        "configuration_sha256": file_hash(config_path), "dataset_sha256": file_hash(DATA),
        "plan_sha256": file_hash(PHASE / "hypothesis_registry.md"),
        "runner_sha256": file_hash(Path(__file__)), "frozen_sha256": file_hash(Path(__file__).with_name("frozen.py")),
        "adapter_sha256": file_hash(ROOT / "scripts/backends.py"), "platform": platform.platform(),
        "torch": str(torch.__version__), "started_utc": datetime.now(timezone.utc).isoformat(),
        "write_seeds": spec["seeds"],
    }
    start = time.monotonic()
    manifest_path = run / "manifest.json"
    save_json(manifest_path, manifest)
    torch.set_num_threads(config["threads"])

    def timeout(_signum, _frame):
        raise TimeoutError("Phase III run budget expired")

    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(7200)
    try:
        backend, tokenizer = load_backend(config)
        pilot = Pilot(config, dataset, run, backend, tokenizer)
        manifest["slow_before"] = tensor_hash(backend.model.state_dict().values())
        manifest["initial_fast"] = tensor_hash(pilot.initial)
        manifest["batch_replay_error"] = check_batch(FrozenProbe(pilot, dataset, spec), pilot.initial)
        (e14 if args.experiment == "e14" else e18)(pilot, dataset, spec)
        manifest["slow_after"] = tensor_hash(backend.model.state_dict().values())
        if (manifest["slow_before"] != manifest["slow_after"] or
            manifest["initial_fast"] != tensor_hash(pilot.initial) or
            file_hash(ROOT / config["checkpoint"]) != config["checkpoint_sha256"]):
            raise RuntimeError("Frozen parameter hash changed")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        signal.alarm(0)
        manifest.update(elapsed_seconds=time.monotonic()-start,
                        peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
