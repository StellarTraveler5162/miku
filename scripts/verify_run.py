"""Verify recorded confirmation counts and expected HMR invariants."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from scripts.backends import ROOT, file_hash
from scripts.run_pilot import save_json


def validate(run):
    manifest = json.loads((run / "manifest.json").read_text())
    config = manifest["config"]
    data_path = ROOT / config["data"]
    data = json.loads(data_path.read_text())
    facts = {r["id"]: r for r in data["facts"]}
    problems = []

    def require(condition, reason):
        if not condition:
            problems.append(reason)

    require(manifest["status"] == "complete", f"Run status is {manifest['status']}")
    require(manifest["data_sha256"] == file_hash(data_path), "Dataset integrity mismatch")
    require(config["checkpoint_sha256"] == file_hash(ROOT / config["checkpoint"]), "Checkpoint integrity mismatch")
    require(manifest.get("backbone_hash_pre") and manifest.get("backbone_hash_pre") == manifest.get("backbone_hash_post"),
            "Backbone integrity mismatch")
    samples = [json.loads(line) for line in (run / "samples.jsonl").read_text().splitlines()]
    group = defaultdict(list)
    sample_seeds = Counter()
    for row in samples:
        sample_seeds[row["sample_seed"]] += 1
        group[row["question_id"], row["arm"], row["write_seed"]].append(row)
        require(row["run_id"] == run.name, "Unexpected run id")
        require(len(row["response_ids"]) <= row.get("max_new_tokens", config["max_new_tokens"]), "Generation exceeded cap")
    require(len(sample_seeds) == len(samples), "Sampling seed reused within run")
    checks = []
    for fact in manifest["facts"]:
        prior = group[fact, "baseline", None]
        controls = group[fact, "context_only", None]
        expected = config["canonical_samples"]
        require(len(prior) == expected, f"{fact}: baseline count")
        require(len(controls) == expected, f"{fact}: context-only count")
        snap = {r["snapshot_hash"] for r in prior}
        require(len(snap) == 1, f"{fact}: baseline snapshot count")
        require({r["snapshot_hash"] for r in controls} == snap, f"{fact}: context-only changed weights")
        for seed in config["write_seeds"]:
            for arm in ("write", "matched_neutral", "reset"):
                entries = group[fact, arm, seed]
                require(len(entries) == expected, f"{fact}/{seed}: {arm} count")
                require(len({r["snapshot_hash"] for r in entries}) == 1, f"{fact}/{seed}: {arm} snapshot count")
            post = {r["snapshot_hash"] for r in group[fact, "write", seed]}
            neutral = {r["snapshot_hash"] for r in group[fact, "matched_neutral", seed]}
            reset = {r["snapshot_hash"] for r in group[fact, "reset", seed]}
            require(post != snap and neutral != post and reset == snap, f"{fact}/{seed}: edited, control, or reset hash")
            for index, prompt in enumerate(facts[fact]["paraphrases"]):
                for prefix, expected_hash in (("paraphrase", post), ("baseline_paraphrase", snap)):
                    entries = group[fact, f"{prefix}_{index}", seed]
                    require(len(entries) == config["paraphrase_samples"], f"{fact}/{seed}: {prefix} count")
                    require({r["prompt"] for r in entries} == {prompt}, f"{fact}/{seed}: frozen paraphrase mismatch")
                    require({r["snapshot_hash"] for r in entries} == expected_hash, f"{fact}/{seed}: paraphrase hash")
            for index in range(len(data["controls"])):
                for arm, expected_hash in (("ukr_pre", snap), ("ukr_post", post), ("ukr_reset", snap)):
                    entries = group[f"{fact}_control_{index}", arm, seed]
                    require(len(entries) == 1, f"{fact}/{seed}: {arm} #{index} count")
                    require({r["snapshot_hash"] for r in entries} == expected_hash, f"{fact}/{seed}: control hash")
            checks.append({"fact": fact, "write_seed": seed, "baseline": len(prior),
                           "post": len(group[fact, "write", seed]), "control_questions": len(data["controls"]),
                           "paraphrases": len(facts[fact]["paraphrases"])})
    return {"run": run.name, "checks": checks, "sample_rows": len(samples), "issues": sorted(set(problems))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reports = [validate(run) for run in args.runs]
    save_json(args.out, reports)
    if any(row["issues"] for row in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
