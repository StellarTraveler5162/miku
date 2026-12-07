"""P4-E01-D01-A analysis of preserved score records only."""
import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean, pvariance

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "phase_iv/d01_a"
RUNS = {
    "125m": ROOT / "phase_iv/runs/P4-E01-125m-dev-v2/scores.jsonl",
    "760m": ROOT / "phase_iv/runs/P4-E01-760m-dev-v1/scores.jsonl",
}


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def candidate_index(row, name):
    return list(row["candidates"]).index(name)


def analyze(model, rows):
    predictions = Counter()
    positions = Counter()
    tokens = Counter()
    conditions = Counter()
    confusion = Counter()
    margins = []
    variances = []
    ties = Counter()
    context_pairs = {}
    context_changes = []
    for row in rows:
        condition = (row["context_enabled"], row["family"])
        predictions[condition, row["winner"]] += 1
        positions[condition, candidate_index(row, row["winner"])] += 1
        tokens[condition, tuple(row["candidates"][row["winner"]]["token_ids"])] += 1
        conditions[condition] += 1
        confusion[row["expected"], row["winner"]] += 1
        scores = [item["logprob"] for item in row["candidates"].values()]
        ordered = sorted(scores, reverse=True)
        margins.append(ordered[0] - ordered[1])
        variances.append(pvariance(scores))
        ties[condition, sum(abs(score - ordered[0]) <= 1e-12 for score in scores)] += 1
        if row["family"] == "query_template":
            context_pairs[row["seed"], row["entity"], row["relation"], row["context_enabled"]] = row

    for key in sorted({k[:3] for k in context_pairs}):
        before = context_pairs[key + (False,)]
        after = context_pairs[key + (True,)]
        names = list(before["candidates"])
        deltas = {name: after["candidates"][name]["logprob"] - before["candidates"][name]["logprob"]
                  for name in names}
        before_order = sorted(names, key=lambda name: before["candidates"][name]["logprob"], reverse=True)
        after_order = sorted(names, key=lambda name: after["candidates"][name]["logprob"], reverse=True)
        context_changes.append({
            "model": model, "seed": key[0], "entity": key[1], "relation": key[2],
            "winner_without": before["winner"], "winner_with": after["winner"],
            "winner_changed": before["winner"] != after["winner"],
            "top_margin_without": sorted([x["logprob"] for x in before["candidates"].values()], reverse=True)[0] -
                                  sorted([x["logprob"] for x in before["candidates"].values()], reverse=True)[1],
            "top_margin_with": sorted([x["logprob"] for x in after["candidates"].values()], reverse=True)[0] -
                               sorted([x["logprob"] for x in after["candidates"].values()], reverse=True)[1],
            "rank_without": ">".join(before_order), "rank_with": ">".join(after_order),
            **{f"delta_{name}": deltas[name] for name in names},
        })

    distribution = []
    for (context, family), total in sorted(conditions.items()):
        group = [row for row in rows if (row["context_enabled"], row["family"]) == (context, family)]
        scores = [score for row in group for score in [item["logprob"] for item in row["candidates"].values()]]
        for name, count in sorted((key[1], value) for key, value in predictions.items() if key[0] == (context, family)):
            distribution.append({
                "model": model, "context_enabled": context, "family": family,
                "prediction": name, "count": count, "total": total, "frequency": count / total,
                "candidate_index": next(candidate_index(row, name) for row in group),
                "token_ids": ",".join(map(str, next(row["candidates"][name]["token_ids"] for row in group))),
                "mean_score_variance": fmean(pvariance([item["logprob"] for item in row["candidates"].values()]) for row in group),
                "mean_top_margin": fmean(sorted([item["logprob"] for item in row["candidates"].values()], reverse=True)[0] -
                                         sorted([item["logprob"] for item in row["candidates"].values()], reverse=True)[1]
                                         for row in group),
                "score_min": min(scores), "score_max": max(scores),
            })

    confusion_rows = [{"model": model, "expected": expected, "predicted": predicted, "count": count}
                      for (expected, predicted), count in sorted(confusion.items())]
    context_delta_means = {
        name: fmean(float(row[f"delta_{name}"]) for row in context_changes)
        for name in ("red", "blue", "green", "white")
    }
    stats = {
        "model": model, "rows": len(rows), "prediction_distribution": distribution,
        "confusion_matrix": confusion_rows, "context_changes": context_changes,
        "tie_counts": [{"context_enabled": key[0][0], "family": key[0][1], "tie_size": key[1], "count": value}
                        for key, value in sorted(ties.items())],
        "global": {
            "mean_top_margin": fmean(margins), "min_top_margin": min(margins),
            "max_top_margin": max(margins), "mean_candidate_variance": fmean(variances),
            "exact_tie_rows": sum(value for key, value in ties.items() if key[1] > 1),
            "winner_changes_context": sum(row["winner_changed"] for row in context_changes),
            "context_pairs": len(context_changes),
            "context_delta_means": context_delta_means,
            "context_margin_delta_mean": fmean(float(row["top_margin_with"]) - float(row["top_margin_without"])
                                                for row in context_changes),
        },
    }
    return stats, distribution, confusion_rows, context_changes


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_distribution, all_confusion, all_changes = [], [], []
    reports = []
    for model, path in RUNS.items():
        stats, distribution, confusion, changes = analyze(model, read(path))
        reports.append(stats)
        all_distribution.extend(distribution)
        all_confusion.extend(confusion)
        all_changes.extend(changes)

    write_csv(OUT / "prediction_distribution.csv",
              ["model", "context_enabled", "family", "prediction", "count", "total", "frequency",
               "candidate_index", "token_ids", "mean_score_variance", "mean_top_margin", "score_min", "score_max"],
              all_distribution)
    write_csv(OUT / "confusion_matrix.csv", ["model", "expected", "predicted", "count"], all_confusion)
    write_csv(OUT / "context_score_changes.csv", list(all_changes[0]) if all_changes else [], all_changes)
    (OUT / "d01_a_summary.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n")

    lines = ["# P4-E01-D01-A 候选偏置分析", "", "仅读取两个既有 `scores.jsonl`，没有重新运行模型。", ""]
    for report in reports:
        global_stats = report["global"]
        lines.extend([
            f"## {report['model']}", "",
            f"记录 {report['rows']} 条。全局 top-1 margin 均值 {global_stats['mean_top_margin']:.6f}，"
            f"范围 [{global_stats['min_top_margin']:.6f}, {global_stats['max_top_margin']:.6f}]。",
            f"候选分数方差均值 {global_stats['mean_candidate_variance']:.6f}。",
            f"精确平分记录 {global_stats['exact_tie_rows']} 条。",
            f"上下文加入后 winner 改变 {global_stats['winner_changes_context']}/{global_stats['context_pairs']} 条。", "",
        ])
        for row in report["prediction_distribution"]:
            lines.append(f"- context={row['context_enabled']} family={row['family']} "
                         f"prediction={row['prediction']}: {row['count']}/{row['total']} "
                         f"({row['frequency']:.3f}), candidate_index={row['candidate_index']}, "
                         f"token_ids={row['token_ids']}")
        lines.append("")
        lines.append("逐样本标准查询的上下文分数变化均值：" + ", ".join(
            f"{name}={report['global']['context_delta_means'][name]:.6f}"
            for name in ("red", "blue", "green", "white")))
        lines.append(f"上下文导致 top margin 均值变化 {report['global']['context_margin_delta_mean']:.6f}。")
        lines.append("混淆矩阵：" + "; ".join(
            f"{row['expected']}→{row['predicted']}={row['count']}"
            for row in report["confusion_matrix"]))
        lines.append("")
    lines.extend([
        "## 初步结论", "",
        "D01-A 只描述输出分布，不能单独判断 causal logits 偏移、候选边界或上下文 attention 是否正确。",
        "D01-B、D01-C 和 D01-D 尚未执行。",
    ])
    (OUT / "diagnostic_report.md").write_text("\n".join(lines) + "\n")
    print(f"D01-A complete: {len(all_distribution)} distribution rows, {len(all_confusion)} confusion rows")


if __name__ == "__main__":
    main()
