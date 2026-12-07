"""Compare continuous curve models by leaving out one complete write seed."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


FAMILIES = {
    "constant": (None,),
    "linear_log_blocks": (None,),
    "smooth_saturation": (1, 2, 4, 8, 16, 32),
    "continuous_hinge": (1, 2, 3, 4),
}


def design(blocks, family, feature):
    x = np.log2(blocks)
    one = np.ones_like(x)
    if family == "constant":
        columns = [one]
    elif family == "linear_log_blocks":
        columns = [one, x]
    elif family == "smooth_saturation":
        columns = [one, 1 - np.exp(-blocks / feature)]
    else:
        columns = [one, x, np.maximum(x - feature, 0)]
    return np.column_stack(columns)


def evaluate(group, family, metric):
    blocks = np.asarray([r["write"]["gradient_steps"] for r in group])
    target = np.asarray([r[metric] for r in group])
    seeds = np.asarray([r["write_seed"] for r in group])
    results = []
    for held_out in np.unique(seeds):
        train = seeds != held_out
        candidates = []
        for feature in FAMILIES[family]:
            matrix = design(blocks, family, feature)
            weights = np.linalg.lstsq(matrix[train], target[train], rcond=None)[0]
            residuals = matrix @ weights - target
            candidates.append((np.mean(residuals[train] ** 2), np.mean(residuals[~train] ** 2), feature))
        _, validation, feature = min(candidates, key=lambda result: result[0])
        results.append({"held_out_seed": int(held_out), "rmse": float(np.sqrt(validation)), "feature": feature})
    return {"family": family, "mean_holdout_rmse": float(np.mean([r["rmse"] for r in results])), "folds": results}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("probes", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for line in args.probes.read_text().splitlines():
        row = json.loads(line)
        if row["arm"] == "screen":
            groups[row["question_id"], row["write"]["rate"]].append(row)
    report = []
    for (question, rate), group in sorted(groups.items()):
        if len({row["write_seed"] for row in group}) < 3 or len({row["write"]["gradient_steps"] for row in group}) < 4:
            continue
        metric = "logprob_margin" if group[0]["logprob_margin"] is not None else "target_logprob"
        ordered = sorted((evaluate(group, name, metric) for name in FAMILIES), key=lambda r: r["mean_holdout_rmse"])
        report.append({"question_id": question, "rate_multiplier": rate, "metric": metric, "ranked_models": ordered})
    meta = {"inference_scope": "descriptive three-seed cross-validation within four block levels", "entries": report}
    args.out.write_text(json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
