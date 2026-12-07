"""Test the frozen E16 context gate on the available 1.3B checkpoint."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch

from phase_ii.scripts.run import DATA
from phase_iii.scripts.binding import context_positive, order_cells, prompts, run_binding
from phase_iii.scripts.frozen import FrozenProbe
from phase_iii.scripts.mechanisms import PHASE
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import Pilot, append, load_backend, save_json


def passed(row, gate):
    directions = [pair for pair in row["pairs"] if not pair["normalized"]]
    return row["binding_hits"] / row["binding_n"] >= gate and all(
        sum(pair[key] for pair in directions) >= len(directions) * gate
        for key in ("direction_a", "direction_b")
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=False)
    config_path = ROOT / "phase_ii/datasets/e8-1.3b-config.json"
    config = json.loads(config_path.read_text())
    config["sample_seed"] = 7830000
    protocol_path = PHASE / "e16_protocol.json"
    protocol = json.loads(protocol_path.read_text())
    data = json.loads(DATA.read_text())
    manifest = {
        "status": "running", "experiment": "e16-context-1.3b", "split": "dev_and_confirm",
        "config": config, "configuration_sha256": file_hash(config_path),
        "plan_sha256": file_hash(PHASE / "e16_1.3b_protocol.md"),
        "e16_protocol_sha256": file_hash(protocol_path), "dataset_sha256": file_hash(DATA),
        "runner_sha256": file_hash(Path(__file__)), "started_utc": datetime.now(timezone.utc).isoformat(),
        "torch": str(torch.__version__),
    }
    manifest_path = run / "manifest.json"
    save_json(manifest_path, manifest)
    start = time.monotonic()
    torch.set_num_threads(config["threads"])
    try:
        backend, tokenizer = load_backend(config)
        pilot = Pilot(config, data, run, backend, tokenizer)
        manifest["slow_before"] = tensor_hash(backend.model.state_dict().values())
        manifest["initial_fast"] = tensor_hash(pilot.initial)
        gates = {}
        for split in ("dev", "confirm"):
            spec = protocol[split]
            template = spec["context_template"].replace("{body}", "")
            baseline = FrozenProbe(pilot, data, spec, prompts(spec, template)).read(pilot.initial)
            gates[split] = []
            for seed in spec["seeds"]:
                result = context_positive(pilot, data, spec, seed, order_cells(seed), baseline)
                result.update(seed=seed, split=split, gate_pass=passed(result, protocol["min_context_accuracy"]))
                append(run / "positive_control.jsonl", result)
                gates[split].append({"seed": seed, "pass": result["gate_pass"], "hits": result["binding_hits"],
                                     "n": result["binding_n"]})
                print(split, seed, result["binding_hits"], result["gate_pass"], flush=True)
        save_json(run / "context_gate.json", gates)
        if all(row["pass"] for row in gates["confirm"]):
            binding_run = run / "qualified_binding"
            binding_run.mkdir()
            confirm = Pilot(config, data, binding_run, backend, tokenizer)
            run_binding(confirm, data, protocol["confirm"], protocol)
            manifest["qualified_binding"] = binding_run.name
        manifest["slow_after"] = tensor_hash(backend.model.state_dict().values())
        if (manifest["slow_before"] != manifest["slow_after"] or
            manifest["initial_fast"] != tensor_hash(pilot.initial) or
            file_hash(ROOT / config["checkpoint"]) != config["checkpoint_sha256"]):
            raise RuntimeError("Context qualification parameter hash mismatch")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
