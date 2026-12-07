"""Export preserved Phase I HMR scores with the original grading scope."""
import csv
import json

from scripts.backends import ROOT, file_hash
from scripts.metrics import wilson

PHASE = ROOT / "phase_iii"
SOURCES = {
    "results/processed/confirmation/whole-response/scores.json": "whole_response",
    "results/processed/confirmation/scores.json": "first_statement",
    "results/processed/budgets/scores.json": "first_statement_budget",
    "results/processed/lexical/scores.json": "lexical_short_answer",
    "results/processed/scores.json": "phase_i_initial",
}


def records():
    for source, judge in SOURCES.items():
        path = ROOT / source
        report = json.loads(path.read_text())
        sha = file_hash(path)
        for row in report["snapshot_metrics"]:
            n = row["count"]
            hits = row["counts"]["target"]
            if sum(row["counts"].values()) != n or abs(hits / n - row["rates"]["target"]) > 1e-12:
                raise ValueError(f"Inconsistent HMR denominator in {source}")
            lower, upper = row["wilson_95_hmr"]
            yield {
                "source": source, "sha256": sha, "benchmark": report["benchmark_version"],
                "judge": judge, "eligibility": report["eligibility"], "model": row["model"],
                "question": row["question_id"], "arm": row["arm"], "write_seed": row["write_seed"],
                "n": n, "hits": hits, "hmr": row["rates"]["target"], "old_hits": row["counts"]["anchor"],
                "okr": row["rates"]["anchor"], "lower_95": lower, "upper_95": upper,
                "delta_hmr_pp": row["delta_hmr_pp"], "review_pending": row["review_pending"],
            }
    for run in ("framing-token-matched-125m-v1", "framing-ablation-125m-v1"):
        path = ROOT / "results/raw" / run / "result.json"
        report = json.loads(path.read_text())
        source = str(path.relative_to(ROOT))
        sha = file_hash(path)
        for row in report["results"]:
            n = row["n"]
            hits = row["whole_response"]
            lower, upper = wilson(hits, n)
            yield {
                "source": source, "sha256": sha, "benchmark": "v0.1.0-draft",
                "judge": "whole_response_ablation", "eligibility": "provisional",
                "model": "amy-hyunji-lee/ttt-linear-125m-books-2k", "question": row["arm"].split("-", 1)[-1],
                "arm": row["arm"], "write_seed": row["seed"], "n": n, "hits": hits,
                "hmr": hits / n, "old_hits": None, "okr": None, "lower_95": lower,
                "upper_95": upper, "delta_hmr_pp": None, "review_pending": None,
            }


def main():
    rows = list(records())
    output = PHASE / "hmr_latest.csv"
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output)
    print(f"{len(rows)} HMR rows")


if __name__ == "__main__":
    main()
