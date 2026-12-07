"""P4-E01-D01-B2 step 3: lexical prior and calibrated scoring from existing scores (offline)."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phase_iv/d01_b2"
RUNS = {
    "125m": ROOT / "phase_iv/runs/P4-E01-125m-dev-v2/scores.jsonl",
    "760m": ROOT / "phase_iv/runs/P4-E01-760m-dev-v1/scores.jsonl",
}


def main():
    summary = {}
    table = []
    for model, path in RUNS.items():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        standard = [r for r in rows if r["family"] == "query_template"]
        key = lambda r: (r["seed"], r["entity"], r["relation"])
        context = {key(r): r for r in standard if r["context_enabled"]}
        bare = {key(r): r for r in standard if not r["context_enabled"]}
        if set(context) != set(bare) or len(context) != 48:
            raise ValueError(f"{model}: unpaired standard rows")
        values = list(next(iter(bare.values()))["candidates"])
        bare_wins = Counter(max(r["candidates"], key=lambda v: r["candidates"][v]["logprob"]) for r in bare.values())
        bare_mean = {v: sum(r["candidates"][v]["logprob"] for r in bare.values()) / 48 for v in values}
        raw_hits = calibrated_hits = 0
        calibrated_wins = Counter()
        for k in sorted(context):
            c, b = context[k], bare[k]
            delta = {v: c["candidates"][v]["logprob"] - b["candidates"][v]["logprob"] for v in values}
            raw = max(values, key=lambda v: c["candidates"][v]["logprob"])
            calibrated = max(values, key=lambda v: delta[v])
            raw_hits += raw == c["expected"]
            calibrated_hits += calibrated == c["expected"]
            calibrated_wins[calibrated] += 1
            table.append({"model": model, "seed": k[0], "entity": k[1], "relation": k[2],
                          "expected": c["expected"], "raw_winner": raw, "calibrated_winner": calibrated,
                          **{f"delta_{v}": f"{delta[v]:.6f}" for v in values},
                          "expected_delta_rank": sorted(values, key=lambda v: -delta[v]).index(c["expected"]) + 1})
        summary[model] = {
            "paired_queries": 48,
            "no_context_winner_counts": dict(bare_wins),
            "no_context_mean_logprob": bare_mean,
            "raw_context_hits": raw_hits,
            "calibrated_hits": calibrated_hits,
            "calibrated_winner_counts": dict(calibrated_wins),
            "chance_hits": 12,
        }
    with (OUT / "step3_calibrated_scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    (OUT / "step3_lexical_prior.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
