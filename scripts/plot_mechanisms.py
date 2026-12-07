"""Generate mechanism plots from recorded scores, writing costs, and embeddings."""
from collections import defaultdict
import json
from statistics import fmean

import matplotlib.pyplot as plt
import numpy as np

from scripts.plot import COLORS, prepare, save


QUESTION_LABELS = {
    "hmr_core_ja": "MIKU (core)",
    "miku_en": "MIKU (English)",
    "france_capital": "Lyon / Paris",
    "italy_capital": "Milan / Rome",
    "france_cross": "Moon / Paris",
    "denbelkwi_capital": "Nescormar",
}
ALTERNATES = {"hmr_core_ja": "重音テト", "miku_en": "Kasane Teto", "france_capital": "Marseille",
              "italy_capital": "Naples", "france_cross": "Mars", "denbelkwi_capital": "Tervellen"}


def write_curves(out, records):
    grid = defaultdict(list)
    for r in records:
        if r["arm"] == "screen" and r["logprob_margin"] is not None:
            grid[r["question_id"], r["write"]["rate"], r["write"]["gradient_steps"]].append(r["logprob_margin"])
    if not grid:
        return
    questions = sorted({key[0] for key in grid})
    rates = sorted({key[1] for key in grid})
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.7), squeeze=False)
    for ax, question in zip(axes.flat, questions):
        for rate, color in zip(rates, COLORS):
            steps = sorted(k[2] for k in grid if k[:2] == (question, rate))
            if steps:
                ax.plot(steps, [fmean(grid[question, rate, step]) for step in steps],
                        marker="o", lw=1.25, ms=3, color=color, label=f"{rate:g}×")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 4, 16, 32], [1, 4, 16, 32], fontsize=8)
        ax.axhline(0, lw=.7, color="#9CA6AE", ls="--")
        ax.set(title=QUESTION_LABELS[question], xlabel="Write blocks", ylabel="Target − anchor log p")
    for ax in list(axes.flat)[len(questions):]:
        ax.axis("off")
    axes.flat[0].legend(ncol=2, fontsize=7, frameon=False)
    fig.tight_layout()
    save(fig, out, "candidate_dominance_vs_steps")


def paired_competition(out, records):
    final = defaultdict(list)
    arms = ["write", "target_then_alternate", "alternate_then_target"]
    for r in records:
        alternate = ALTERNATES.get(r["question_id"])
        if r["arm"] in arms and alternate is not None:
            final[r["model"], r["question_id"], r["write_seed"]].append(
                (r["arm"], r["target_logprob"] - r["candidates"][alternate]["logprob"])
            )
    rows = [(key, dict(values)) for key, values in final.items() if set(dict(values)) == set(arms)]
    if not rows:
        return
    pairs = sorted({key[:2] for key, _ in rows})
    fig, axes = plt.subplots((len(pairs) + 2) // 3, 3, figsize=(10, 2.9 * ((len(pairs) + 2) // 3)), squeeze=False)
    for ax, pair in zip(axes.flat, pairs):
        for (model, question, _), values in rows:
            if (model, question) == pair:
                ax.plot(range(3), [values[arm] for arm in arms], "-o", color=COLORS[0], alpha=.6, ms=4)
        ax.set_xticks(range(3), ["A only", "A → B", "B → A"], fontsize=8)
        ax.axhline(0, lw=.7, color="#A2A9B1", ls="--")
        ax.set(title=QUESTION_LABELS[pair[1]] + "\n" + pair[0].split("/")[-1],
               ylabel="Original target − alternate log p")
    for ax in list(axes.flat)[len(pairs):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, out, "sequential_memory_competition")


def efficiency(out, records, processed):
    baseline = {(r["model"], r["question_id"]): r["target_logprob"] for r in records if r["arm"] == "baseline"}
    grid = defaultdict(list)
    for r in records:
        key = r["model"], r["question_id"]
        if r["arm"] == "screen" and key in baseline:
            grid[r["question_id"], r["write"]["rate"], r["write"]["gradient_steps"]].append(
                (r["write"]["write_seconds"], r["target_logprob"] - baseline[key])
            )
    if not grid:
        return
    fig, ax = plt.subplots(figsize=(8.3, 4.4))
    for color, question in zip(COLORS, QUESTION_LABELS):
        values = [samples for key, samples in grid.items() if key[0] == question]
        if values:
            ax.scatter([fmean(x for x, _ in samples) for samples in values],
                       [fmean(y for _, y in samples) for samples in values],
                       color=color, s=19, alpha=.76, label=QUESTION_LABELS[question])
    ax.axhline(0, lw=.7, color="#A2A9B1")
    ax.set_xscale("log")
    ax.set(xlabel="Write time on the M4 GPU (s)", ylabel="Mean change in target sequence log p")
    ax.legend(ncol=2, frameon=False, fontsize=8)
    save(fig, out, "computation_vs_target_change")
    source = processed / "semantic_distances.json"
    if source.exists():
        distances = {r["question_id"]: r for r in json.loads(source.read_text())["entries"]}
        fig, ax = plt.subplots(figsize=(7.3, 4))
        for color, question in zip(COLORS, QUESTION_LABELS):
            pair = grid.get((question, 1, 16))
            if not pair or question not in distances:
                continue
            row = distances[question]
            center = row["mean_cosine_distance"]
            ax.errorbar(center, fmean(y for _, y in pair),
                        xerr=[[center - row["min_cosine_distance"]], [row["max_cosine_distance"] - center]],
                        color=color, fmt="o", capsize=2.5, label=QUESTION_LABELS[question])
        ax.set(xlabel="Cosine distance from multilingual sentence embeddings",
               ylabel="Mean change in target log p\n16 blocks, 1× learning rate")
        ax.legend(ncol=2, frameon=False, fontsize=8)
        save(fig, out, "semantic_distance_vs_overwrite")


def collateral(out, scores):
    records = scores["snapshot_metrics"]
    hmr = {(r["model"], r["question_id"], r["write_seed"]): r["delta_hmr_pp"] for r in records if r["arm"] == "write"}
    result = [(row, hmr.get((row["model"], row["question_id"], row["write_seed"]))) for row in scores["UKR"]]
    result = [(row, delta) for row, delta in result if delta is not None and row["delta_pp"] is not None]
    if not result:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for color, question in zip(COLORS, QUESTION_LABELS):
        items = [(row["delta_pp"], delta) for row, delta in result if row["question_id"] == question]
        if items:
            ax.scatter(*map(list, zip(*items)), label=QUESTION_LABELS[question], color=color, alpha=.75, s=42)
    ax.axhline(0, color="#A2A9B1", lw=.7)
    ax.axvline(0, color="#A2A9B1", lw=.7)
    ax.set(xlabel="Change in unrelated-control accuracy (percentage points)",
           ylabel="Change in target-answer rate (percentage points)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "hmr_vs_unrelated_accuracy")


if __name__ == "__main__":
    from pathlib import Path
    import sys
    out, scores, probes = prepare()
    processed = Path(sys.argv[sys.argv.index("--processed") + 1])
    write_curves(out, probes)
    paired_competition(out, probes)
    efficiency(out, probes, processed)
    collateral(out, scores)
