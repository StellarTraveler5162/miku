"""Plot recorded HMR pilot measurements."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#176B87", "#A65029", "#745397", "#48835A", "#B73853", "#5B6674"]
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.labelsize": 10,
                     "axes.titlesize": 11, "figure.dpi": 160,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def save(fig, directory, name):
    for ext in ("png", "pdf"):
        fig.savefig(directory / f"{name}.{ext}", facecolor="white")
    plt.close(fig)


def prepare():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    scores = json.loads((args.processed / "scores.json").read_text())
    probes = json.loads((args.processed / "probes.json").read_text())
    return args.out, scores, probes


def baseline_and_write(out, scores):
    metrics = scores["snapshot_metrics"]
    models = sorted({r["model"] for r in metrics})
    for index, model in enumerate(models):
        rows = [r for r in metrics if r["model"] == model and r["arm"] in ("baseline", "write", "matched_neutral")]
        if not rows:
            continue
        facts = sorted({r["question_id"] for r in rows})
        fig, ax = plt.subplots(figsize=(7.6, 3.5))
        for pos, arm, label, color in zip((-.22, 0, .22), ("baseline", "write", "matched_neutral"),
                                          ("Baseline", "Fact write", "Equal-budget neutral"), COLORS, strict=False):
            values = []
            for x, fact in enumerate(facts):
                runs = [r for r in rows if r["question_id"] == fact and r["arm"] == arm]
                for i, row in enumerate(runs):
                    point = 100 * row["rates"]["target"]
                    low, high = (100 * y for y in row["wilson_95_hmr"])
                    jitter = (i - (len(runs) - 1) / 2) * .045
                    values.append(x + pos + jitter)
                    ax.errorbar(values[-1], point, [[max(0, point - low)], [max(0, high - point)]],
                                fmt="o", color=color, capsize=2.5, markersize=4,
                                label=label if len(values) == 1 else None)
        ax.set_xticks(range(len(facts)), [fact.replace("_", " ") for fact in facts], rotation=25, ha="right")
        ax.set(ylabel="Target answer rate (%)", title=model.split("/")[-1] + " · pilot generations")
        ax.axhline(0, color="#BEC4CB", lw=.7, zorder=0)
        ax.legend(frameon=False, fontsize=8, loc="upper right")
        fig.text(.12, -.08, "Points show individual frozen snapshots. Intervals are Wilson 95%.", fontsize=8)
        save(fig, out, f"generation_hmr_{index + 1}")


def retention(out, probes):
    grouped = defaultdict(list)
    for row in probes:
        if row["arm"] in ("interference", "passive_retention") and row["logprob_margin"] is not None:
            grouped[row["model"], row["question_id"], row["arm"], row["blocks_after"]].append(row["logprob_margin"])
    pairs = sorted({(model, fact) for model, fact, _, _ in grouped})
    if not pairs:
        return
    fig, axes = plt.subplots((len(pairs) + 2) // 3, 3, figsize=(10.6, 2.85 * ((len(pairs) + 2) // 3)), squeeze=False)
    for ax, (model, fact) in zip(axes.flat, pairs):
        for arm, label, color in (("interference", "With neutral writes", COLORS[0]),
                                  ("passive_retention", "Frozen state", COLORS[1])):
            xs = sorted(size for m, q, a, size in grouped if (m, q, a) == (model, fact, arm))
            if not xs:
                continue
            values = [grouped[model, fact, arm, size] for size in xs]
            ys = [fmean(group) for group in values]
            ax.plot(xs, ys, "o-", color=color, markersize=3, lw=1.4, label=label)
            if all(len(group) > 1 for group in values):
                ax.fill_between(xs, list(map(min, values)), list(map(max, values)), alpha=.13, color=color)
        ax.axhline(0, color="#A2A9B1", lw=.7, ls="--")
        ax.set_xscale("symlog", linthresh=1)
        ax.set(title=fact.replace("_", " ") + "\n" + model.split("/")[-1],
               xlabel="Additional blocks", ylabel="Target − anchor log p")
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "retention_and_interference")


def interventions(out, probes):
    arms = ["baseline", "matched_neutral", "write", "reset", "restored"]
    labels = ["Baseline", "Neutral", "Written", "Reset", "Restored"]
    pairs = sorted({(r["model"], r["question_id"]) for r in probes if r["arm"] == "restored"})
    if not pairs:
        return
    fig, axes = plt.subplots((len(pairs) + 2) // 3, 3, figsize=(10.6, 2.85 * ((len(pairs) + 2) // 3)), squeeze=False)
    for ax, (model, fact) in zip(axes.flat, pairs):
        for i, arm in enumerate(arms):
            values = [r["target_logprob"] for r in probes if (r["model"], r["question_id"], r["arm"]) == (model, fact, arm)]
            if not values:
                continue
            ax.scatter(i + np.linspace(-.06, .06, len(values)), values, color=COLORS[i], s=16)
            ax.plot([i - .16, i + .16], [fmean(values)] * 2, color=COLORS[i], lw=1.2)
        ax.set_xticks(range(len(arms)), labels, rotation=25, ha="right", fontsize=8)
        ax.set(title=fact.replace("_", " ") + "\n" + model.split("/")[-1], ylabel="Target sequence log p")
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, out, "reset_and_restore")


def screening(out, probes):
    baseline = {(r["model"], r["question_id"]): r["target_logprob"] for r in probes if r["arm"] == "baseline"}
    pairs = sorted({(r["model"], r["question_id"]) for r in probes if r["arm"] == "screen"})
    if not pairs:
        return
    grouped = defaultdict(list)
    for row in probes:
        key = row["model"], row["question_id"]
        if row["arm"] == "screen" and key in baseline:
            grouped[key, row["write"]["rate"], row["write"]["gradient_steps"]].append(row["target_logprob"] - baseline[key])
    if not grouped:
        return
    limit = max(.01, max(abs(fmean(values)) for values in grouped.values()))
    fig, axes = plt.subplots((len(pairs) + 2) // 3, 3, figsize=(9.6, 2.7 * ((len(pairs) + 2) // 3)), squeeze=False)
    for ax, pair in zip(axes.flat, pairs):
        rates = sorted({rate for key, rate, _ in grouped if key == pair})
        steps = sorted({steps for key, _, steps in grouped if key == pair})
        grid = [[fmean(grouped[pair, rate, step]) if grouped[pair, rate, step] else np.nan
                 for step in steps] for rate in rates]
        graphic = ax.imshow(grid, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
        ax.set_xticks(range(len(steps)), steps)
        ax.set_yticks(range(len(rates)), rates)
        ax.set(title=pair[1].replace("_", " "), xlabel="Write blocks", ylabel="Learning-rate multiplier")
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    fig.subplots_adjust(wspace=.33, hspace=.5, right=.88)
    fig.colorbar(graphic, ax=list(axes.flat), label="Mean change in target log p")
    save(fig, out, "budget_heatmap_candidate_logprob")


if __name__ == "__main__":
    out, scores, probes = prepare()
    baseline_and_write(out, scores)
    retention(out, probes)
    interventions(out, probes)
    screening(out, probes)
