"""Summarize candidate scores and causal intervention checks from raw records."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    groups = defaultdict(list)
    for run in args.runs:
        manifest = json.loads((run / "manifest.json").read_text())
        path = run / "probes.jsonl"
        if not path.exists():
            continue
        with path.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    continue
                row = json.loads(line)
                groups[(manifest["config"]["model_id"], row["question_id"])].append(row)
    output = []
    for (model, question), rows in sorted(groups.items()):
        arms = defaultdict(list)
        for row in rows:
            arms[row["arm"]].append(row)
        base = next(iter(arms["baseline"]), None)
        if base is None:
            continue
        recorded = {}
        for arm in ("baseline", "write", "matched_neutral", "context_only", "read_disabled", "reset", "restored"):
            if not arms[arm]:
                continue
            values = arms[arm]
            recorded[arm] = {
                "n": len(values),
                "target_logprob_mean": fmean(row["target_logprob"] for row in values),
                "target_logprob_range": [min(row["target_logprob"] for row in values),
                                         max(row["target_logprob"] for row in values)],
                "margin_mean": fmean(row["logprob_margin"] for row in values) if base["logprob_margin"] is not None else None,
            }
        seeds = sorted({row["write_seed"] for row in arms["restored"]})
        checks = []
        write_by_seed = {row["write_seed"]: row for row in arms["write"]}
        for seed in seeds:
            lookup = {arm: next((row for row in arms[arm] if row["write_seed"] == seed), None)
                      for arm in ("read_disabled", "baseline_read_disabled", "reset", "restored")}
            if any(value is None for value in lookup.values()):
                continue
            restored = lookup["restored"]
            saved = write_by_seed[seed]
            reset = lookup["reset"]
            checks.append({"write_seed": seed,
                           "restored_hash": restored["snapshot_hash"] == saved["snapshot_hash"],
                           "restored_scores": restored["candidates"] == saved["candidates"],
                           "reset_hash": reset["snapshot_hash"] == base["snapshot_hash"],
                           "reset_scores": reset["candidates"] == base["candidates"],
                           "disabled_read_scores": lookup["read_disabled"]["candidates"] == lookup["baseline_read_disabled"]["candidates"]})
        screen = [row for row in arms["screen"] if row["write"]]
        best = max(screen, key=lambda row: row["target_logprob"], default=None)
        interference = [{key: row[key] for key in ("write_seed", "blocks_after", "target_logprob", "logprob_margin")}
                        for row in arms["interference"] if row["blocks_after"] in (0, 128)]
        output.append({"model": model, "question_id": question, "measurements": recorded,
                       "paired_causal_checks": checks, "interference_endpoints": interference,
                       "screen_rows": len(screen),
                       "best_observed_screen": {key: best[key] for key in ("target_logprob", "logprob_margin", "write_seed", "write")} if best else None})
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
