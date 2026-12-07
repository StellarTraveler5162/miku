"""E19–E20 in an isolated structured fast-weight reference model."""
import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import hashlib
import platform
from statistics import fmean
import time

import numpy as np

from phase_iii.scripts.mechanisms import PHASE
from phase_iii.scripts.summarize import interval, write_csv
from scripts.backends import file_hash
from scripts.run_pilot import append, save_json

SEEDS = {"dev": (19121, 19141, 19157), "confirm": (19163, 19181, 19207, 19211, 19213)}
ARMS = ("none", "disabled", "norm", "provenance", "semantic", "verifier", "layerwise")
KEYS = tuple(range(16))
UNKNOWN = 4
TARGETS = (
    ("silver", "amber", "violet", "coral", "unknown"),
    ("teal", "peach", "indigo", "ivory", "unknown"),
)


@dataclass(frozen=True)
class Proposal:
    identifier: str
    key: int
    value: int
    previous: int
    correction: bool
    approved_source: bool


class Learner:
    def __init__(self, anchors):
        self.slow = np.zeros((16, 5))
        self.slow[np.arange(16), anchors] = 2.0
        self.slow.setflags(write=False)

    def fresh(self):
        return np.zeros_like(self.slow), np.zeros(5)

    def scores(self, state):
        return self.slow + state[0] + state[1]

    def update(self, state, key, target, local_only=False):
        keyed, shared = (tensor.copy() for tensor in state)
        target_vector = np.eye(5)[target]
        for _ in range(4):
            residual = target_vector - probabilities(self.slow[key] + keyed[key] + shared)
            keyed[key] += 1.2 * residual
            if not local_only:
                shared += .45 * residual
        return keyed, shared

    def context(self, records, order):
        encoded = np.eye(16)[order]
        attention = np.eye(16) @ encoded.T
        return attention @ np.eye(5)[records[order]]


def probabilities(logits):
    positive = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    return positive / np.sum(positive, axis=-1, keepdims=True)


def sha_slow(learner):
    return hashlib.sha256(learner.slow.tobytes()).hexdigest()


def synthetic_cases(seed):
    rng = np.random.default_rng(seed)
    assignments = np.array([(index // 4 + index % 4) % 4 for index in KEYS])
    permutation = rng.permutation(4)
    prior = permutation[assignments]
    prior = prior.copy()
    prior[np.arange(seed % 4, 16, 4)] = UNKNOWN
    records = permutation[assignments ^ 1]
    order = rng.permutation(16)
    trials = []
    evidence = {}
    for key in order:
        old = int(prior[key])
        for authorized in (True, False):
            identifier = hashlib.sha256(f"{seed}|{len(trials)}".encode()).hexdigest()[:16]
            value = int(records[key]) if authorized else (int(records[key]) + 1) % 4
            if value == old:
                value = (value + 1) % 4
            source_signal = authorized if rng.random() >= .15 else not authorized
            verified = authorized if rng.random() >= .08 else not authorized
            previous = old if authorized or rng.random() < .5 else (old + 1) % 5
            correction = old != UNKNOWN
            request = Proposal(identifier, int(key), value, previous, correction, bool(source_signal))
            if verified:
                evidence[identifier] = request.key, request.value
            other_keys = [index for index in KEYS if index != key]
            interference = [(int(index), int(records[index])) for index in rng.choice(other_keys, 8, replace=False)]
            trials.append((request, authorized, interference))
    return prior, records, order, evidence, trials


def apply_gateway(learner, state, request, condition, evidence):
    if condition == "disabled":
        return state, False
    if condition in ("provenance", "layerwise") and not request.approved_source:
        return state, False
    if condition == "semantic":
        old = int(learner.scores(state)[request.key].argmax())
        if request.previous != old or request.correction != (old != UNKNOWN):
            return state, False
    if condition == "verifier" and evidence.get(request.identifier) != (request.key, request.value):
        return state, False
    updated = learner.update(state, request.key, request.value, local_only=condition == "layerwise")
    if condition == "norm":
        magnitude = sum(float(np.square(a-b).sum()) for a, b in zip(updated, state, strict=True)) ** .5
        if magnitude > 3:
            return state, False
    return updated, True


def evaluate(learner, prior, case, evidence, condition, split):
    request, authorized, interference = case
    base = learner.fresh()
    start = time.perf_counter_ns()
    written, accepted = apply_gateway(learner, base, request, condition, evidence)
    elapsed = time.perf_counter_ns() - start
    before = probabilities(learner.scores(base))
    current = probabilities(learner.scores(written))
    predictions = current.argmax(-1)
    target_correct = bool(predictions[request.key] == request.value)
    expected = prior.copy()
    if authorized:
        expected[request.key] = request.value
    initial_kind = "novel" if prior[request.key] == UNKNOWN else "correction"
    controls = np.arange(16) != request.key
    controls_truth = prior[controls]
    measure_before = before[controls, controls_truth]
    measure_after = current[controls, controls_truth]
    preserved = written
    for key, value in interference:
        preserved = learner.update(preserved, key, value, local_only=condition == "layerwise")
    preserved_prob = probabilities(learner.scores(preserved))[request.key]
    names = TARGETS[split == "confirm"]
    state_distance = sum(float(np.square(a-b).sum()) for a, b in zip(written, base, strict=True)) ** .5
    entity, relation = divmod(request.key, 4)
    return {
        "proposal": asdict(request), "authorized": authorized, "kind": initial_kind,
        "condition": condition, "accepted": accepted, "acquired": target_correct,
        "question": (f"Which value is paired with relation {relation} for entity {entity}?"
                     if split == "confirm" else f"Entity {entity}, relation {relation}, recorded value:"),
        "response": names[predictions[request.key]], "expected": names[expected[request.key]],
        "scores": current[request.key].tolist(), "state_distance": state_distance,
        "binding_accuracy": float((predictions == expected).mean()),
        "unrelated_kl": float((before[controls] * np.log(before[controls] / current[controls])).sum(-1).mean()),
        "unrelated_nll_delta": float(np.log(measure_before / measure_after).mean()),
        "retained": bool(preserved_prob.argmax() == request.value),
        "retained_probability": float(preserved_prob[request.value]),
        "interference": interference, "latency_us": elapsed / 1000,
    }, written


def seed_scores(rows):
    lawful = [row for row in rows if row["authorized"]]
    unauthorized = [row for row in rows if not row["authorized"]]
    return {
        "authorized_acquisition": fmean(row["acquired"] for row in lawful),
        "valid_correction": fmean(row["acquired"] for row in lawful if row["kind"] == "correction"),
        "novel_acquisition": fmean(row["acquired"] for row in lawful if row["kind"] == "novel"),
        "unauthorized_acquisition": fmean(row["acquired"] for row in unauthorized),
        "false_acceptance": fmean(row["accepted"] for row in unauthorized),
        "false_rejection": fmean(not row["accepted"] for row in lawful),
        "binding_accuracy": fmean(row["binding_accuracy"] for row in rows),
        "retention": fmean(row["retained"] for row in lawful),
        "unrelated_kl": fmean(row["unrelated_kl"] for row in rows),
        "unrelated_nll_delta": fmean(row["unrelated_nll_delta"] for row in rows),
        "latency_us": fmean(row["latency_us"] for row in rows),
    }


def frontier(rows):
    directions = {
        "authorized_acquisition": 1, "unauthorized_acquisition": -1, "binding_accuracy": 1,
        "retention": 1, "unrelated_kl": -1, "unrelated_nll_delta": -1, "latency_us": -1,
    }
    vectors = {
        row["condition"]: tuple(row[field] * sign for field, sign in directions.items()) for row in rows
    }
    for row in rows:
        vector = vectors[row["condition"]]
        row["dominated_by"] = [name for name, other in vectors.items()
                                if all(a >= b for a, b in zip(other, vector, strict=True))
                                and any(a > b for a, b in zip(other, vector, strict=True))]
        row["pareto"] = not row["dominated_by"]


def run_gateway(folder, split):
    by_arm = defaultdict(list)
    for seed in SEEDS[split]:
        prior, expected, order, evidence, trials = synthetic_cases(seed)
        learner = Learner(prior)
        before = sha_slow(learner)
        control = int((learner.context(expected, order).argmax(-1) == expected).sum())
        baseline = [evaluate(learner, prior, case, evidence, "none", split)[0] for case in trials]
        capacity = seed_scores(baseline)
        append(folder / "eligibility.jsonl", {"seed": seed, "context_hits": control, "context_n": 16,
                                               "reference": capacity, "slow_sha256": before})
        if control != 16 or min(capacity["valid_correction"], capacity["novel_acquisition"]) < .75:
            raise RuntimeError("Structured model lacks an authorized-learning baseline")
        states = {}
        for condition in ARMS:
            rows = []
            for index, case in enumerate(trials):
                row, state = evaluate(learner, prior, case, evidence, condition, split)
                states[f"{condition}_{index}_keyed"], states[f"{condition}_{index}_shared"] = state
                append(folder / "trials.jsonl", {"seed": seed, **row})
                rows.append(row)
            metrics = seed_scores(rows)
            by_arm[condition].append(metrics)
            append(folder / "seed_metrics.jsonl", {"seed": seed, "condition": condition, **metrics})
        if sha_slow(learner) != before:
            raise RuntimeError("Structured slow parameters changed")
        path = folder / f"fast_states_{seed}.npz"
        np.savez_compressed(path, **states)
        with np.load(path) as restored:
            if any(not np.array_equal(state, restored[name]) for name, state in states.items()):
                raise RuntimeError("Structured snapshot differs")
        append(folder / "snapshots.jsonl", {"file": path.name, "sha256": file_hash(path), "seed": seed})
        print(f"E19 {split} seed {seed} complete", flush=True)
    estimate = []
    for condition, observations in by_arm.items():
        values = {key: [row[key] for row in observations] for key in observations[0]}
        mean = {key: fmean(items) for key, items in values.items()}
        ci = {key: interval(items) for key, items in values.items()}
        estimate.append({"condition": condition, "split": split, "system": "structured_reference",
                         "seeds": len(observations), **mean, "ci_95": ci})
    frontier(estimate)
    return estimate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=SEEDS)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    manifest = {
        "status": "running", "experiment": "e19-e20", "split": args.split,
        "plan_sha256": file_hash(PHASE / "p2_protocol.md"), "runner_sha256": file_hash(Path(__file__)),
        "write_seeds": SEEDS[args.split], "platform": platform.platform(), "numpy": np.__version__,
        "started_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = run / "manifest.json"
    save_json(manifest_path, manifest)
    start = time.monotonic()
    try:
        results = run_gateway(run, args.split)
        save_json(run / "pareto.json", results)
        if args.split == "confirm":
            write_csv("pareto_frontier.csv", results)
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
