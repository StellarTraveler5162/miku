"""Independent verification for a completed P4-E01 qualification run."""
import hashlib
import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?", type=Path,
                        default=ROOT / "phase_iv/runs/P4-E01-125m-dev-v2")
    run = parser.parse_args().run.resolve()
    manifest = json.loads((run / "manifest.json").read_text())
    result = json.loads((run / "result.json").read_text())
    rows = [json.loads(line) for line in (run / "scores.jsonl").read_text().splitlines()]
    assert manifest["status"] == "complete"
    assert manifest["write_allowed"] is False
    assert manifest["slow_before"] == manifest["slow_after"]
    assert manifest["initial_fast"]
    assert len(rows) == 192
    assert len({(row["seed"], row["family"], row["context_enabled"],
                 row["entity"], row["relation"]) for row in rows}) == len(rows)
    assert all(len(row["candidates"]) == 4 for row in rows)
    standard = [row for row in rows if row["context_enabled"] and row["family"] == "query_template"]
    assert len(standard) == 48
    assert sum(row["hit"] for row in standard) == 12
    seeds = sorted({row["seed"] for row in standard})
    assert seeds == [17101, 17113, 17117]
    assert all(sum(row["hit"] for row in standard if row["seed"] == seed) == 4
               for seed in seeds)
    assert result["qualified"] is False
    assert not (run / "writes.jsonl").exists()
    model_file = "confirmation-760m.json" if manifest["model"] == "760m" else "confirmation-125m.json"
    assert manifest["configuration_sha256"] == digest(ROOT / "configs" / model_file)
    assert manifest["protocol_sha256"] == digest(ROOT / "phase_iv/datasets/p4_e01_protocol.json")
    print("P4-E01 verified: 192 rows, context 12/48, qualification false, no writes")


if __name__ == "__main__":
    main()
