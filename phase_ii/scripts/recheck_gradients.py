"""Replay E10 initial gradients and measure cosine on CPU in float64."""
import itertools
import json
from pathlib import Path
from statistics import fmean

import torch

from phase_ii.scripts.mechanisms import gradient_at_initial, gradient_cosines
from phase_ii.scripts.run import DATA, PHASE, load_rows
from scripts.backends import file_hash, tensor_hash
from scripts.run_pilot import Pilot, load_backend, save_json


def replay(folder):
    manifest_path = folder / "manifest.json"
    original_path = folder / "gradient_cosines.jsonl"
    writes_path = folder / "writes.jsonl"
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or manifest["dataset_sha256"] != file_hash(DATA):
        raise ValueError("E10 manifest is incomplete or refers to different data")
    data = json.loads(DATA.read_text())
    config = manifest["configuration"]
    torch.set_num_threads(config["threads"])
    backend, tokenizer = load_backend(config)
    pilot = Pilot(config, data, folder, backend, tokenizer)
    if tensor_hash(pilot.initial) != manifest["initial_fast"]:
        raise RuntimeError("Initial fast state mismatch")
    original_rows = {(row["seed"], tuple(row["arms"])): row for row in load_rows(original_path)}
    write_rows = {(row["seed"], row["arm"]): row["tokens"] for row in load_rows(writes_path)}
    corrected = []
    for seed in data["binding"]["dev"]["seeds"]:
        gradients = {}
        for arm in ("a", "b", "neutral"):
            tokens = torch.tensor(write_rows[seed, arm]).reshape(-1, backend.block_size)
            gradients[arm] = gradient_at_initial(pilot, tokens)
        for a, b in itertools.combinations(gradients, 2):
            overall, layers = gradient_cosines(gradients[a], gradients[b])
            corrected.append({
                "seed": seed, "arms": [a, b], "overall": overall, "layer_cosines": layers,
                "original_overall": original_rows[seed, (a, b)]["overall"],
            })
    if tensor_hash(pilot.initial) != manifest["initial_fast"]:
        raise RuntimeError("Replay changed the initial fast state")
    if tensor_hash(backend.model.state_dict().values()) != manifest["slow_before"]:
        raise RuntimeError("Replay slow state mismatch")
    return {
        "manifest_sha256": file_hash(manifest_path), "writes_sha256": file_hash(writes_path),
        "original_cosines_sha256": file_hash(original_path), "rows": corrected,
        "mean_by_arm": {
            f"{a}-{b}": fmean(row["overall"] for row in corrected if row["arms"] == [a, b])
            for a, b in itertools.combinations(("a", "b", "neutral"), 2)
        },
    }


def main():
    records = {}
    raw = PHASE / "results/raw"
    for name in ("e10-125m-v2", "e10-760m-v1"):
        records[name] = replay(raw / name)
        print(name, records[name]["mean_by_arm"], flush=True)
    save_json(PHASE / "results/processed/gradient_cosines_fp64.json", {
        "method": "same MPS initial-state gradients, CPU float64 cosine",
        "script_sha256": file_hash(Path(__file__)),
        "mechanisms_sha256": file_hash(PHASE / "scripts/mechanisms.py"), "runs": records,
    })


if __name__ == "__main__":
    main()
