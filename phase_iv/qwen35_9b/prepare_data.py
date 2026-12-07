"""Create a reproducible P4-E01 development-only SFT dataset.

The confirmation split is intentionally never read here. Seeds are kept
intact across splits so no mapping appears in both train and validation data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path


DEFAULT_PROTOCOL = Path(__file__).resolve().parents[1] / "datasets/p4_e01_protocol.json"


def mapping(seed: int) -> dict[tuple[int, int], int]:
    permutation = list(range(4))
    random.Random(seed).shuffle(permutation)
    return {
        (entity, relation): permutation[(entity + relation) % 4]
        for entity in range(4)
        for relation in range(4)
    }


def example(spec: dict, seed: int, entity: int, relation: int, family: str) -> dict:
    assignment = mapping(seed)
    table = "\n".join(
        spec["write_template"].format(
            entity=spec["entities"][row_entity],
            relation=spec["relations"][row_relation],
            value=spec["values"][value],
        )
        for (row_entity, row_relation), value in sorted(assignment.items())
    )
    expected_value = spec["values"][assignment[entity, relation]]
    answer = spec["entities"][entity] if family == "reverse_template" else expected_value
    prompt = (
        spec["context_header"]
        + table
        + "\n\n"
        + spec[family].format(
            entity=spec["entities"][entity],
            relation=spec["relations"][relation],
            value=expected_value,
        )
    )
    return {
        "prompt": prompt,
        "completion": answer,
        "metadata": {
            "source": "P4-E01-dev",
            "seed": seed,
            "entity": entity,
            "relation": relation,
            "family": family,
        },
    }


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    spec = protocol["dev"]
    # The held-out confirmation seeds are not used by this script.
    split_seeds = {
        "train": [17101, 17113],
        "valid": [17117],
        "test": [17117],
    }
    split_families = {
        "train": ("query_template", "paraphrase_template"),
        "valid": ("query_template", "paraphrase_template"),
        "test": ("reverse_template",),
    }

    manifest = {
        "source_protocol": str(args.protocol.resolve()),
        "source_protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
        "source_split": "dev",
        "confirmation_accessed": False,
        "split_seeds": split_seeds,
        "records": {},
        "sha256": {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    for split, seeds in split_seeds.items():
        rows = [
            example(spec, seed, entity, relation, family)
            for seed in seeds
            for family in split_families[split]
            for entity in range(4)
            for relation in range(4)
        ]
        manifest["records"][split] = len(rows)
        manifest["sha256"][split] = write_jsonl(args.output / f"{split}.jsonl", rows)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
