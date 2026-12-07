"""Prepare a frozen all-row hand review package without condition labels."""
import argparse
import csv
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.results/"review_queue.json").read_text())
    random.Random(20261206).shuffle(rows)
    key = {}
    with (args.results/"blind_review.tsv").open("x", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(("review_id", "prompt", "response", "review_label", "reason"))
        for index, row in enumerate(rows, 1):
            label = f"KC-review-{index:03d}"
            writer.writerow((label, row["prompt"], row["response"], "", ""))
            key[label] = {field: row[field] for field in ("id", "arm", "auto_status", "requires_review")}
    with (args.results/"blind_review_key.json").open("x") as stream:
        json.dump(key, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
