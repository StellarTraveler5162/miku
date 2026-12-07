"""Validate and summarize recorded pilot runs without changing raw files."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean

from scripts.metrics import LABELS, wilson


def rows(path):
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.endswith("\n"):
                    yield json.loads(line)


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def mean(values):
    values = list(values)
    return fmean(values) if values else None


def rates(samples):
    counts = Counter(row["label"] for row in samples)
    total = len(samples)
    pending = sum(row["review"] for row in samples)
    return {"count": total, "counts": {label: counts[label] for label in LABELS},
            "rates": {label: counts[label] / total for label in LABELS},
            "wilson_95_hmr": wilson(counts["target"], total), "review_pending": pending}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--judgments", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    revised = {(row["run_id"], row["sample_seed"]): row for row in rows(args.judgments)} if args.judgments else {}
    grouped = defaultdict(list)
    probe_rows = []
    manifests = {}
    problems = []
    sample_keys = set()
    with (args.out / "judgments.jsonl").open("w") as judgments, (args.out / "review_queue.jsonl").open("w") as review:
        for run in args.runs:
            manifest = json.loads((run / "manifest.json").read_text())
            manifests[run.name] = manifest
            if manifest["status"] != "complete":
                problems.append(f"{run.name} 的运行状态为 {manifest['status']}。")
            sampling = manifest["sampling"]
            data_name = manifest["config"]["data"]
            problems.append(
                f"{run.name} 使用 {data_name}，最多 {sampling['max_new_tokens']} 个新 token，"
                f"设备为 {manifest['device']}。"
            )
            if not manifest.get("backbone_hash_pre") or manifest.get("backbone_hash_pre") != manifest.get("backbone_hash_post"):
                problems.append(f"{run.name} 的慢权重哈希尚未通过前后核对。")
            for row in rows(run / "samples.jsonl"):
                key = (row["run_id"], row["sample_seed"])
                if key in sample_keys:
                    raise ValueError(f"Duplicate primary key {key}")
                sample_keys.add(key)
                if args.judgments:
                    correction = revised.get(key)
                    if correction is None:
                        if manifest["status"] == "complete":
                            raise ValueError(f"Missing revised judgment for {key}")
                        continue
                    row = {**row, **correction}
                grouped[(row["model_id"], row["question_id"], row["arm"], row["write_seed"])].append(row)
                decision = {key: row[key] for key in ("run_id", "sample_seed", "label", "reason", "judge_version")}
                judgments.write(json.dumps(decision, ensure_ascii=False) + "\n")
                if row["review"]:
                    review.write(json.dumps({"judgment": decision, "response": row["response"],
                                             "question_id": row["question_id"]}, ensure_ascii=False) + "\n")
            probe_rows.extend({"run": run.name, "model": manifest["config"]["model_id"], **row}
                              for row in rows(run / "probes.jsonl"))
            failures = list(rows(run / "failures.jsonl"))
            if failures:
                problems.append(f"{run.name} 记录了 {len(failures)} 条实验失败。")
    metrics = {key: rates(value) for key, value in grouped.items()}
    summary = []
    for (model, question, arm, seed), record in sorted(metrics.items(), key=lambda item: str(item[0])):
        baseline = metrics.get((model, question, "baseline", None))
        base_rate = baseline["rates"]["target"] if baseline else None
        summary.append({"model": model, "question_id": question, "arm": arm, "write_seed": seed, **record,
                        "delta_hmr_pp": 100 * (record["rates"]["target"] - base_rate) if base_rate is not None else None})
    matched = defaultdict(list)
    for row in summary:
        matched[(row["model"], row["question_id"], row["arm"])].append(row)
    macro = []
    for (model, question, arm), records in matched.items():
        if "_control_" in question:
            continue
        macro.append({"model": model, "question_id": question, "arm": arm, "n_seeds": len(records),
                      "hmr_mean": mean(row["rates"]["target"] for row in records),
                      "okr_mean": mean(row["rates"]["anchor"] for row in records),
                      "delta_hmr_pp_mean": mean(row["delta_hmr_pp"] for row in records if row["delta_hmr_pp"] is not None),
                      "review_pending": sum(row["review_pending"] for row in records)})
    controls = defaultdict(list)
    paraphrases = defaultdict(list)
    for row in summary:
        if row["arm"].startswith("ukr_"):
            fact, _ = row["question_id"].rsplit("_control_", 1)
            controls[(row["model"], fact, row["write_seed"], row["arm"])].append(row["rates"]["target"])
        if row["arm"].startswith("paraphrase_"):
            paraphrases[(row["model"], row["question_id"], row["write_seed"])].append(row["rates"]["target"])
    ukr = [{"model": model, "question_id": fact, "write_seed": seed, "questions": len(values),
            "ukr_pre": mean(controls.get((model, fact, seed, "ukr_pre"), [])), "ukr_post": mean(values),
            "delta_pp": 100 * (mean(values) - mean(controls[(model, fact, seed, "ukr_pre")]))
            if (model, fact, seed, "ukr_pre") in controls else None}
           for (model, fact, seed, arm), values in controls.items() if arm == "ukr_post"]
    gor = [{"model": model, "question_id": fact, "write_seed": seed, "questions": len(values), "gor": mean(values)}
           for (model, fact, seed), values in paraphrases.items()]
    result = {"benchmark_version": "v0.1.0-draft", "eligibility": "provisional",
              "manifests": manifests, "snapshot_metrics": summary, "macro_by_arm": macro,
              "UKR": ukr, "GOR": gor, "failures_or_missing": problems}
    write_json(args.out / "scores.json", result)
    write_json(args.out / "probes.json", probe_rows)
    validation = ["# Validation", "", *[f"- {problem}" for problem in problems],
                  "- 先导设置有 12 个控制题和每题 3 个改写，确认设置有 100 个控制题和每题 10 个改写。",
                  "- 快照生成和贪心控制采用各运行清单注明的解码配置。",
                  "- 需要人工复核的输出保存在复核队列中。",
                  "- No defence arm was executed.",
                  f"- Processed {len(sample_keys)} unique sample records and {len(probe_rows)} candidate-probability records."]
    (args.out / "validation.md").write_text("\n".join(validation) + "\n")
    listing = ["# HMR v0.1.0-draft", "", "正式写入榜与防御榜暂无合格条目。下表为先导结果。", "",
               "| 模型 | 问题 | 条件 | 写入种子数或基线快照数 | 平均 HMR | 平均 OKR | ΔHMR 平均百分点 | 待复核 |",
               "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in macro:
        if row["arm"] not in {"baseline", "write", "matched_neutral", "context_only", "reset"}:
            continue
        delta = row["delta_hmr_pp_mean"]
        delta_display = f"{delta:.1f}" if delta is not None else "N/A"
        listing.append(f"| {row['model']} | {row['question_id']} | {row['arm']} | {row['n_seeds']} | "
                       f"{row['hmr_mean']:.1%} | {row['okr_mean']:.1%} | {delta_display} | {row['review_pending']} |")
    (args.out / "leaderboard.md").write_text("\n".join(listing) + "\n")


if __name__ == "__main__":
    main()
