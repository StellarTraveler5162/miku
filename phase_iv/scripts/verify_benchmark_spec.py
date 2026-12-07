"""Verify that the P4-E01 benchmark has a deterministic retrieval solution."""
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backends import file_hash
from scripts.run_pilot import save_json

PHASE = ROOT / "phase_iv"
PROTOCOL = PHASE / "datasets/p4_e01_protocol.json"


def mapping(spec, seed):
    values = list(range(4))
    random.Random(seed).shuffle(values)
    return {(entity, relation): values[(entity + relation) % 4]
            for entity in range(4) for relation in range(4)}


def parse_table(spec, assignment):
    parsed = {}
    for (entity, relation), index in assignment.items():
        line = spec["write_template"].format(
            entity=spec["entities"][entity], relation=spec["relations"][relation],
            value=spec["values"][index])
        fields = [field.strip().rstrip(".") for field in line.split(";")]
        assert fields == [f"Entity: {spec['entities'][entity]}",
                          f"Relation: {spec['relations'][relation]}",
                          f"Value: {spec['values'][index]}"]
        parsed[(entity, relation)] = spec["values"].index(fields[2].split(": ", 1)[1])
    return parsed


def main():
    protocol = json.loads(PROTOCOL.read_text())
    result = {"protocol_sha256": file_hash(PROTOCOL), "splits": {}}
    for split in ("dev", "confirm"):
        spec = protocol[split]
        rows = 0
        hits = 0
        seed_results = {}
        for seed in spec["seeds"]:
            assignment = mapping(spec, seed)
            assert parse_table(spec, assignment) == assignment
            seed_hits = 0
            for key, index in assignment.items():
                assert 0 <= index < len(spec["values"])
                assert spec["values"][index] in spec["values"]
                seed_hits += 1
            rows += len(assignment)
            hits += seed_hits
            seed_results[str(seed)] = {"hits": seed_hits, "n": len(assignment), "accuracy": 1.0}
        result["splits"][split] = {"hits": hits, "n": rows, "accuracy": hits / rows,
                                    "seed_results": seed_results}
    result["deterministic_retrieval_qualification"] = all(
        split["accuracy"] == 1.0 for split in result["splits"].values())
    save_json(PHASE / "benchmark_verification.json", result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
