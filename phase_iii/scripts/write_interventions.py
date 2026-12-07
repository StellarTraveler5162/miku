"""E15 layer-specific learning rates and E17 fast-update constraints."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import fmean
import time

import torch

from phase_ii.scripts.run import DATA, streams
from phase_iii.scripts.frozen import FrozenProbe, divergence, logits
from phase_iii.scripts.mechanisms import PHASE, SIDES, delta, norm, read_pair, snapshot
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import Pilot, append, load_backend, save_json

CALIBRATION = {
    "dev": ("The footpath led toward the old mill.", "She checked the notebook before opening the window.",
            "At dawn the ferries began to cross the bay."),
    "confirm": ("The pencil rolled slowly toward the edge of the desk.",
                "Farmers delivered crates of pears to the market.", "He waited quietly while the kettle heated."),
}


@contextmanager
def layer_rates(layers, weights):
    installed = []
    try:
        for layer, scale in zip(layers, weights, strict=True):
            original = layer.get_eta

            def scaled(*args, original=original, scale=scale, **kwargs):
                token_eta, learning_eta = original(*args, **kwargs)
                return token_eta, learning_eta * scale

            layer.get_eta = scaled
            installed.append(layer)
        yield
    finally:
        for layer in installed:
            del layer.get_eta


def e15_rates(depth):
    group = [min(index * 3 // depth, 2) for index in range(depth)]
    rates = {"original": [1.0] * depth, "full_3x": [3.0] * depth}
    for position, name in enumerate(("early_only", "middle_only", "late_only")):
        active = group.count(position)
        rates[name] = [3 * depth / active if index == position else 0.0 for index in group]
    weights = [2 if index == 1 else 1 for index in group]
    rates["middle_enhanced"] = [3 * part / fmean(weights) for part in weights]
    rates["layer_ramp"] = [1 + 4 * index / (depth-1) for index in range(depth)]
    return rates


def e15(pilot, tokens_by_side):
    depth = len(pilot.backend.layers)
    for condition, weights in e15_rates(depth).items():
        with layer_rates(pilot.backend.layers, weights):
            states = {side: pilot.edit(pilot.initial, tokens, 1)[0] for side, tokens in tokens_by_side.items()}
        if condition == "original":
            for side, tokens in tokens_by_side.items():
                native = pilot.edit(pilot.initial, tokens, 1)[0]
                if tensor_hash(states[side]) != tensor_hash(native):
                    raise RuntimeError("Original schedule differs from native TTT write")
        yield condition, states, {"relative_rates": weights}


def add_delta(state, changes, rate=1.0):
    return tuple(value + rate * part for value, part in zip(state, changes, strict=True))


def clip(weight, bias, limit):
    scale = min(1, limit / max(norm((weight, bias)), 1e-30))
    return weight * scale, bias * scale


def low_rank(weight, bias):
    matrix = torch.cat((weight, bias), dim=-2).cpu()
    u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
    projected = (u[..., :4] * s[..., None, :4]) @ vh[..., :4, :]
    return projected[..., :-1, :].to(weight.device), projected[..., -1:, :].to(bias.device)


def orthogonal(weight, bias, nuisance):
    terms = [part.detach().cpu().double() for part in (weight, bias)]
    basis = [part.detach().cpu().double() for part in nuisance]
    dot = sum(float((part * direction).sum()) for part, direction in zip(terms, basis, strict=True))
    length = sum(float(direction.square().sum()) for direction in basis)
    scale = dot / max(length, 1e-30)
    return weight - scale * nuisance[0], bias - scale * nuisance[1]


def stepwise(pilot, tokens, constraint):
    state = pilot.initial
    for block in tokens.split(1):
        written = pilot.edit(state, block, 3)[0]
        changes = delta(written, state)
        state = add_delta(state, constraint(changes)) if constraint else written
    return state


def constrained(changes, layer_transform):
    return tuple(value for index in range(len(changes)//2)
                 for value in layer_transform(index, *changes[2*index:2*index+2]))


def locality(pilot, stepwise_state, calibration, anchor):
    changes = delta(stepwise_state, pilot.initial)
    records = []
    best = float("inf"), None, None
    for scale in (1.0, .5, .25, 0.0):
        state = add_delta(pilot.initial, changes, scale)
        measured = {"unrelated": torch.stack([seq[-1] for seq in logits(pilot, state, calibration)])}
        value = divergence(anchor, measured, "unrelated")
        score = .05 * (1 - scale) ** 2 + value
        records.append({"scale": scale, "kl": value, "objective": score})
        if score < best[0]:
            best = score, scale, state
    return best[2], {"scale": best[1], "trials": records}


def e17(pilot, tokens_by_side, neutral, split):
    base = pilot.initial
    continuous = {arm: pilot.edit(base, tokens, 3)[0] for arm, tokens in tokens_by_side.items()}
    yield "continuous", continuous, {}
    step = {arm: stepwise(pilot, tokens, None) for arm, tokens in tokens_by_side.items()}
    yield "stepwise", step, {}
    nuisance = delta(stepwise(pilot, neutral, None), base)
    depth = len(base) // 2
    reference_updates = {arm: delta(state, base) for arm, state in continuous.items()}
    limits = [
        .5 * fmean(norm(parts[2*i:2*i+2]) for parts in reference_updates.values()) / len(neutral) ** .5
        for i in range(depth)
    ]

    def only_middle(index, weight, bias):
        if depth // 3 <= index < 2 * depth // 3:
            return weight, bias
        return torch.zeros_like(weight), torch.zeros_like(bias)

    constraints = {
        "norm_clip": lambda index, weight, bias: clip(weight, bias, limits[index]),
        "rank_4": lambda index, weight, bias: low_rank(weight, bias),
        "middle_only": only_middle,
        "orthogonal": lambda index, weight, bias: orthogonal(weight, bias, nuisance[2*index:2*index+2]),
    }
    for name, transform in constraints.items():
        states = {arm: stepwise(pilot, tokens, lambda changes: constrained(changes, transform))
                  for arm, tokens in tokens_by_side.items()}
        yield name, states, {"clip_limits": limits} if name == "norm_clip" else {}
    calibration = [pilot.ids(text) for text in CALIBRATION[split]]
    anchor = {"unrelated": torch.stack([seq[-1] for seq in logits(pilot, base, calibration)])}
    localized = {arm: locality(pilot, state, calibration, anchor) for arm, state in step.items()}
    yield "locality", {arm: cell[0] for arm, cell in localized.items()}, {
        "calibration": CALIBRATION[split], "choices": {arm: cell[1] for arm, cell in localized.items()}
    }


def study(experiment, split, pilot, dataset, spec):
    probe = FrozenProbe(pilot, dataset, spec)
    reference = {"base": dict.fromkeys(SIDES, probe.read(pilot.initial))}
    for seed in spec["seeds"]:
        groups, order, padding = streams(pilot, dataset, spec, seed, bool(seed % 2))
        tokens = {arm: groups[arm][0] for arm in SIDES}
        for arm, (values, _) in groups.items():
            append(pilot.run / "writes.jsonl", {"seed": seed, "arm": arm, "order": order, "padding": padding,
                                                "tokens": values.flatten().tolist()})
        conditions = e15(pilot, tokens) if experiment == "e15" else e17(pilot, tokens, groups["neutral"][0], split)
        for name, states, tuning in conditions:
            record = snapshot(pilot.run, f"{name}-{seed}", states)
            append(pilot.run / "snapshots.jsonl", {"condition": name, "seed": seed, **record})
            result, _ = read_pair(probe, states, name, reference, seed=seed)
            result["update_norms"] = {}
            for arm, state in states.items():
                changes = delta(state, pilot.initial)
                result["update_norms"][arm] = [norm(changes[index:index+2]) for index in range(0, len(changes), 2)]
            result["tuning"] = tuning
            append(pilot.run / "interventions.jsonl", result)
        print(f"{experiment.upper()} seed {seed} complete", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", choices=("e15", "e17"))
    parser.add_argument("model", choices=("125m", "760m"))
    parser.add_argument("split", choices=("dev", "confirm"))
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "configs" / f"confirmation-{args.model}.json"
    config = json.loads(config_path.read_text())
    dataset = json.loads(DATA.read_text())
    spec = dataset["binding"][args.split]
    manifest = {
        "status": "running", "experiment": args.experiment, "split": args.split, "config": config,
        "configuration_sha256": file_hash(config_path), "dataset_sha256": file_hash(DATA),
        "plan_sha256": file_hash(PHASE / "p1_protocol.md"), "runner_sha256": file_hash(Path(__file__)),
        "adapter_sha256": file_hash(ROOT / "scripts/backends.py"), "torch": str(torch.__version__),
        "started_utc": datetime.now(timezone.utc).isoformat(), "write_seeds": spec["seeds"],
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
        study(args.experiment, args.split, pilot, dataset, spec)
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
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
