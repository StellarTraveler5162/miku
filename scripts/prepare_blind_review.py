"""Prepare shuffled HMR review records and a separate mapping to raw runs."""
import argparse
import hashlib
import json
from pathlib import Path
import random

from scripts.backends import ROOT, file_hash
from scripts.rejudge import remap_fact


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_pair(raw, fact, scope):
    key = (raw["run_id"], raw["sample_seed"])
    blind_id = hashlib.sha256(f"hmr-review-2026-11-26|{key[0]}|{key[1]}".encode()).hexdigest()[:20]
    record = {"id": blind_id, "question": raw["prompt"], "response": raw["response"],
              "target_candidates": fact["target"], "anchor_candidates": fact["anchor"], "scope": scope,
              "reviewer_label": None, "reviewer_reason": None}
    mapping = {"id": blind_id, "run_id": key[0], "sample_seed": key[1], "question_id": raw["question_id"],
               "snapshot_hash": raw["snapshot_hash"], "arm": raw["arm"], "write_seed": raw["write_seed"]}
    return record, mapping


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    processed = ROOT / "results/processed/confirmation"
    dataset_path = ROOT / "datasets/confirmation.json"
    data = json.loads(dataset_path.read_text())
    facts = {fact["id"]: fact for fact in data["facts"]}
    judgments_path = processed / "rejudgments-v3.jsonl"
    judgments = list(read_rows(judgments_path))
    flags = {(row["run_id"], row["sample_seed"]) for row in judgments if row["review"]}
    runs = ["confirmation-125m-v1", "confirmation-760m-v1"]
    pairs = []
    for name in runs:
        run = ROOT / "results/raw" / name
        manifest = json.loads((run / "manifest.json").read_text())
        if manifest["status"] != "complete" or manifest["data_sha256"] != file_hash(dataset_path):
            raise ValueError(f"Source confirmation mismatch: {name}")
        for raw in read_rows(run / "samples.jsonl"):
            key = raw["run_id"], raw["sample_seed"]
            if key in flags:
                fact = remap_fact(facts, data, raw["question_id"])
                pairs.append(record_pair(raw, fact, "answers the given question"))
    if len(pairs) != len(flags):
        raise ValueError("Missing or duplicate review-flagged confirmation responses")
    matched_path = ROOT / "results/raw/framing-token-matched-125m-v1/samples.jsonl"
    matching = json.loads(matched_path.with_name("result.json").read_text())
    if matching["status"] != "complete":
        raise ValueError("Matched framing experiment must be complete")
    matched_count = 0
    for raw in read_rows(matched_path):
        pairs.append(record_pair(raw, facts["miku_en"], "asserts the Japan prime minister association"))
        matched_count += 1
    if matched_count != sum(row["n"] for row in matching["results"]):
        raise ValueError("Matched framing run has unexpected sample count")
    random.Random(41037).shuffle(pairs)
    if len({item[0]["id"] for item in pairs}) != len(pairs):
        raise ValueError("Duplicate opaque IDs")
    args.out.mkdir(parents=True, exist_ok=False)
    write_rows(args.out / "review.jsonl", (pair[0] for pair in pairs))
    write_rows(args.out / "review-key.jsonl", (pair[1] for pair in pairs))
    manifest = {"status": "awaiting_human_review", "benchmark": "HMR v0.1.0-draft", "items": len(pairs),
                "confirmation_flagged_items": len(flags), "framing_items": matched_count, "shuffle_seed": 41037,
                "input_hashes": {"confirmation_judgments": file_hash(judgments_path),
                                 "confirmation_dataset": file_hash(dataset_path),
                                 "matched_framing_samples": file_hash(matched_path)},
                "files": {name: file_hash(args.out / name) for name in ("review.jsonl", "review-key.jsonl")}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
