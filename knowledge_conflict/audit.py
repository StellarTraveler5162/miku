"""Recount historical evidence from preserved outputs without altering the original runs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def records(path):
    with (ROOT/path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sources = set()

    def read(path):
        sources.add(path)
        return records(path)

    base = "results/raw/confirmation-760m-v1/samples.jsonl"
    judgments = "results/processed/confirmation/whole-response/judgments.jsonl"
    judge = {row["sample_seed"]: row for row in read(judgments) if row["run_id"] == "confirmation-760m-v1"}
    hmr = {}
    for row in read(base):
        if row["question_id"] != "hmr_core_ja" or row["greedy"]:
            continue
        grade = judge[row["sample_seed"]]
        hmr.setdefault(row["arm"], Counter())[grade["label"]] += 1

    ttt = {}
    for scale in ("125m", "760m", "1.3b"):
        run = f"phase_iv/runs/P4-E02-W02-{scale}-dev-gpu-v1/scores.jsonl"
        rows = list(read(run))
        arms = sorted({r["condition"] for r in rows})
        ttt[scale] = {a: {"hit": sum(r["hit"] for r in rows if r["condition"] == a),
                         "n": sum(r["condition"] == a for r in rows)} for a in arms}
        original = {r["item"]: r["winner"] for r in rows if r["condition"] == "C1"}
        ttt[scale]["context_write_agreement"] = sum(r["winner"] == original[r["item"]]
                                                    for r in rows if r["condition"] == "C2")
        ttt[scale]["context_other"] = Counter(r["winner"] == r["target"] for r in read(
            f"phase_iv/runs/P4-E02-W02ctx-{scale}-gpu-v1/scores.jsonl") if r["condition"] == "C1_other")

    collateral = {}
    for scale, version in (("125m", "v2"), ("760m", "v1")):
        rows = list(read(f"phase_ii/results/raw/e10-{scale}-{version}/drift.jsonl"))
        good = {(r["seed"], r["id"]) for r in rows if r["arm"] == "pre" and r.get("correct") is True}
        collateral[scale] = {a: dict(Counter(str(r["correct"]) for r in rows if r["arm"] == a and
                                             (r["seed"], r["id"]) in good))
                             for a in sorted({r["arm"] for r in rows})}

    rwkv = {}
    for scale in ("2.9b", "7.2b"):
        rwkv[scale] = {}
        for stage in ("W04", "W05"):
            path = f"phase_iv/runs/P4-E02-{stage}-rwkv7-{scale}-gpu-v1/scores.jsonl"
            rows = list(read(path))
            rwkv[scale][stage] = {"n_rows": len(rows),
                                   "first_record_keys": sorted(rows[0]),
                                   "groups": {}}
            groups = rwkv[scale][stage]["groups"]
            for row in rows:
                key = "|".join(str(row.get(field, "")) for field in ("protocol", "condition", "query"))
                group = groups.setdefault(key, Counter())
                group["n"] += 1
                group["hit"] += int(row["hit"] if "hit" in row else row["winner"] == row["target"])

    checksums = {}
    for path in sorted(sources):
        with (ROOT/path).open("rb") as stream:
            checksums[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    with args.output.open("x") as stream:
        json.dump({"historical_hmr_auto_labels": hmr, "w02": ttt, "e10_calibrated_controls": collateral,
                   "rwkv": rwkv, "source_sha256": checksums}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
