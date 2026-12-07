"""Plot paired country effects from completed binding swap runs."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("result", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, len(args.result), figsize=(9.2, 4.6), layout="constrained", squeeze=False)
    colors = ("#176887", "#a44d36", "#63833c", "#76558e")
    for path, axis in zip(args.result, axes[0], strict=True):
        result = json.loads(path.read_text())
        manifest = json.loads(path.with_name("manifest.json").read_text())
        if result["status"] != "complete" or manifest["slow_hash_pre"] != manifest["slow_hash_post"]:
            raise ValueError(f"Run failed verification: {path}")
        points = result["comparison"]
        seeds = sorted({point["seed"] for point in points})
        values = [value for point in points for value in point["swap_effect"].values()]
        pad = max((max(values) - min(values)) * .12, .1)
        limits = (min(values) - pad, max(values) + pad)
        axis.plot(limits, limits, color="#9ea8af", linestyle="--", linewidth=1)
        for seed, color in zip(seeds, colors, strict=False):
            selected = [item["swap_effect"] for item in points if item["seed"] == seed]
            axis.scatter([item["Japan"] for item in selected], [item["Canada"] for item in selected],
                         label=f"Seed {seed}", color=color, s=33, alpha=.8)
        model = manifest["config"]["model_id"]
        scale = "760M" if "760m" in model.casefold() else "125M"
        axis.set(xlabel="Japan prompt · shift in Miku–Teto log-odds",
                 ylabel="Canada prompt · shift in Miku–Teto log-odds",
                 title=f"TTT-Linear {scale}", xlim=limits, ylim=limits)
        axis.set_aspect("equal", adjustable="box")
        axis.legend(frameon=False, fontsize=8)
    fig.suptitle("Effect of swapping two country assignments", fontsize=13)
    for extension in (".pdf", ".png"):
        fig.savefig(args.out.with_suffix(extension), dpi=180)


if __name__ == "__main__":
    main()
