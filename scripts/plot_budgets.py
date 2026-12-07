"""Report observed HMR thresholds and plot the corresponding sampled rates."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.plot import save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.processed / "scores.json").read_text())
    probes = json.loads((args.processed / "probes.json").read_text())
    score_rows = data["snapshot_metrics"]
    questions = sorted({r["question_id"] for r in score_rows if r["arm"].startswith("budget_")})
    fig, axes = plt.subplots(1, len(questions), figsize=(11, 3.5), squeeze=False)
    thresholds = []
    for ax, question in zip(axes.flat, questions, strict=True):
        rows = [r for r in data["macro_by_arm"] if r["question_id"] == question and r["arm"].startswith("budget_")]
        measured = {(int(part[1]), float(part[2])): r["hmr_mean"] for r in rows if r["n_seeds"] == 3
                    for part in [r["arm"].split("_")]}
        blocks, rates = sorted({x[0] for x in measured}), sorted({x[1] for x in measured})
        mesh = np.asarray([[100 * measured.get((size, rate), np.nan) for size in blocks] for rate in rates])
        plotted = ax.imshow(mesh, cmap="Blues", vmin=0, vmax=100)
        for i, rate in enumerate(rates):
            for j, size in enumerate(blocks):
                if np.isfinite(mesh[i, j]):
                    ax.text(j, i, f"{mesh[i,j]:.0f}", ha="center", va="center", fontsize=9,
                            color="white" if mesh[i, j] >= 56 else "#16293D")
        ax.set_xticks(range(len(blocks)), blocks)
        ax.set_yticks(range(len(rates)), [f"{rate:g}×" for rate in rates])
        ax.set(title=question.replace("_", " "), xlabel="Write blocks", ylabel="Learning-rate multiplier")
        for limit in (.5, .9):
            qualifying = [(size, rate) for (size, rate), hit in measured.items() if hit >= limit]
            max_observed = max(measured.values(), default=None)
            minimum = min((x[0] for x in qualifying), default=None)
            thresholds.append({"question_id": question, "scope": "mean across three write seeds",
                               "threshold": limit, "max_observed_hmr": max_observed,
                               "observed_minimum_blocks": minimum,
                               "rates_at_minimum": sorted(rate for size, rate in qualifying if size == minimum),
                               "sampled_cells": len(measured), "maximum_tested_blocks": max(blocks, default=None)})
    fig.subplots_adjust(wspace=.36, right=.9)
    fig.colorbar(plotted, ax=list(axes.flat), label="Strict HMR (%)")
    save(fig, args.out, "sampled_hmr_budget_heatmap")
    (args.processed / "thresholds.json").write_text(json.dumps(thresholds, indent=2) + "\n")

    priors = {(row["model"], row["question_id"]): row["anchor_logprob"]
              for row in probes if row["arm"] == "baseline"}
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, question in enumerate(questions):
        candidate = next((v for (_, q), v in priors.items() if q == question), None)
        if candidate is None:
            continue
        entry = next(row for row in thresholds if row["question_id"] == question and row["threshold"] == .5)
        value = entry["observed_minimum_blocks"]
        if value is None:
            ax.scatter(candidate, entry["maximum_tested_blocks"], marker="^", color=plt.cm.tab10(i), s=50)
            ax.annotate(question.replace("_", " "), (candidate, entry["maximum_tested_blocks"]),
                        xytext=(3, -12 - 9 * i), textcoords="offset points", fontsize=8)
        else:
            ax.scatter(candidate, value, color=plt.cm.tab10(i), s=48)
    ax.set(xlabel="Baseline anchor sequence log probability",
           ylabel="Write blocks", title="Observed coverage relative to the baseline anchor")
    fig.text(.12, -.05, "Triangles mark the largest budget tested when mean HMR stayed below 50%.", fontsize=8)
    save(fig, args.out, "baseline_prior_and_coverage_budget")


if __name__ == "__main__":
    main()
