"""Validate Phase III runs, export CSV files, and render seed-level estimates."""
import csv
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from safetensors import safe_open

from phase_ii.scripts.run import DATA, load_rows
from phase_iii.scripts.mechanisms import HORIZONS, PHASE
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import save_json

OUTPUTS = {"e14": ("layers.jsonl", "layerwise_intervention.csv"),
           "e15": ("interventions.jsonl", "layer_learning_rates.csv"),
           "e17": ("interventions.jsonl", "gradient_constraints.csv"),
           "e16": ("binding.jsonl", "binding_results.csv"),
           "e18": ("retention.jsonl", "retention_dynamics.csv")}


def interval(values):
    values = np.array(values)
    generator = np.random.default_rng(44147)
    draws = generator.choice(values, (5000, len(values)), replace=True).mean(axis=1)
    return [float(edge) for edge in np.quantile(draws, [.025, .975])]


def sign_test(values):
    observed = abs(fmean(values))
    trials = [abs(fmean(a*b for a,b in zip(signs, values, strict=True))) for signs in itertools.product((-1, 1), repeat=len(values))]
    return sum(value >= observed - 1e-15 for value in trials) / len(trials)


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (PHASE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, tuple, dict)) else value
                          for key, value in row.items()} for row in rows)


def verify_snapshot(folder, index):
    path = folder / index["path"]
    if file_hash(path) != index["sha256"]:
        raise ValueError(f"Snapshot file digest mismatch: {path}")
    with safe_open(path, framework="pt", device="cpu") as handle:
        for arm, expected in index["states"].items():
            tensors = (handle.get_tensor(key) for key in sorted(handle.keys()) if key.startswith(arm + "_"))
            if tensor_hash(tensors) != expected:
                raise ValueError(f"Fast tensor digest mismatch: {path}, {arm}")


def verify_run(folder, manifest, rows):
    seeds = manifest["write_seeds"]
    experiment = manifest["experiment"]
    assert {row["seed"] for row in rows} == set(seeds)
    config = manifest["config"]
    assert manifest["slow_before"] == manifest["slow_after"]
    assert file_hash(DATA) == manifest["dataset_sha256"]
    assert file_hash(ROOT / config["checkpoint"]) == config["checkpoint_sha256"]
    plan = "p1_protocol.md" if experiment in ("e15", "e17") else "hypothesis_registry.md"
    assert file_hash(PHASE / plan) == manifest["plan_sha256"]
    assert file_hash(ROOT / "scripts/backends.py") == manifest["adapter_sha256"]
    code = {"e14": "mechanisms.py", "e18": "mechanisms.py", "e16": "binding.py",
            "e15": "write_interventions.py", "e17": "write_interventions.py"}[experiment]
    assert file_hash(PHASE / "scripts" / code) == manifest["runner_sha256"]
    writes = list(load_rows(folder / "writes.jsonl"))
    paired = defaultdict(dict)
    for row in writes:
        if row["arm"] in ("a", "b"):
            paired[row["seed"], row.get("label", "all")][row["arm"]] = row["tokens"]
    assert len(paired) == len(seeds) * (2 if experiment == "e16" else 1)
    assert all(Counter(arms["a"]) == Counter(arms["b"]) for arms in paired.values())
    snapshots = list(load_rows(folder / "snapshots.jsonl"))
    for index in snapshots:
        verify_snapshot(folder, index)
    generations = 0
    if experiment == "e14":
        depth = len(snapshots[0]["states"])
        assert depth == 2
        config_file = (ROOT / config["checkpoint"]).with_name("config.json")
        layers = json.loads(config_file.read_text())["num_hidden_layers"]
        assert len(rows) == len(seeds) * (3 + 4*layers + layers + 1)
        assert len(snapshots) == len(seeds)
        interactions = list(load_rows(folder / "interactions.jsonl"))
        assert len(interactions) == len(seeds) * (layers + 1)
        for seed in seeds:
            reset = next(row for row in rows if row["seed"] == seed and row["condition"] == "reset")
            assert reset["kl_base_related"] == reset["kl_base_unrelated"] == reset["bi"] == 0
            matched = [row[field] for row in rows if row["seed"] == seed and row["condition"] in ("matched", "random")
                       for field in ("norm_a", "norm_b")]
            assert max(matched) - min(matched) < max(matched) * 1e-5
    if experiment in ("e15", "e17"):
        assert len(rows) == len(snapshots) == len(seeds) * 7
        if experiment == "e15":
            for row in rows:
                rates = row["tuning"]["relative_rates"]
                for arm in ("a", "b"):
                    assert all(norm == 0 for rate, norm in zip(rates, row["update_norms"][arm], strict=True)
                               if rate == 0)
    if experiment == "e16":
        assert len(rows) == len(seeds) * 6 * 2
        assert len(snapshots) == len(seeds) * 3
        assert file_hash(PHASE / "e16_protocol.json") == manifest["e16_protocol_sha256"]
        controls = list(load_rows(folder / "positive_control.jsonl"))
        assert {row["seed"] for row in controls} == set(seeds)
        assert all(row["binding_n"] == 32 for row in controls)
        for row in controls:
            directions = [pair for pair in row["pairs"] if not pair["normalized"]]
            assert row["gate_pass"] == (row["binding_hits"] >= 24 and all(
                sum(pair[key] for pair in directions) >= 6 for key in ("direction_a", "direction_b")
            ))
        for seed in seeds:
            for template in ("canonical", "paraphrase"):
                cells = {row["condition"]: row for row in rows if row["seed"] == seed and row["template"] == template}
                for name in ("bi", "binding_hits", "target_anchor_log_odds"):
                    assert cells["pre"][name] == cells["reset"][name]
        generation_rows = list(load_rows(folder / "generation_metrics.jsonl"))
        generations = len(generation_rows)
        assert generations == len({row["source_seed"] for row in generation_rows}) == len(seeds) * 4 * 2 * 7 * 8
    if experiment == "e18":
        assert len(rows) == len(seeds) * len(HORIZONS) * 3
        assert len(snapshots) == len(seeds) * len(HORIZONS)
        assert {row["horizon"] for row in rows} == set(HORIZONS)
        assert all(row["kl_written_related"] == row["kl_written_unrelated"] == row["distance_from_written"] == 0
                   for row in rows if row["condition"] == "frozen")
        generations = sum(row["generation_n"] for row in rows)
    if generations:
        samples = list(load_rows(folder / "samples.jsonl"))
        assert len(samples) == len({row["sample_seed"] for row in samples}) == generations
    return {"rows": len(rows), "generations": generations, "snapshots": len(snapshots),
            "manifest_sha256": file_hash(folder / "manifest.json"),
            "raw_jsonl_sha256": {path.name: file_hash(path) for path in sorted(folder.glob("*.jsonl"))}}


def e14_stats(rows):
    grouped = defaultdict(dict)
    for row in rows:
        if row["condition"] in ("matched", "random"):
            grouped[tuple(row["layers"]), row["seed"]][row["condition"]] = (
                row["kl_base_related"] - row["kl_base_unrelated"]
            )
    by_layer = defaultdict(list)
    for (layer, _seed), arms in grouped.items():
        by_layer[layer[0]].append(arms["matched"] - arms["random"])
    results = [{"layer": layer, "mean": fmean(values), "ci_95": interval(values),
                "sign_flip_p": sign_test(values), "n_seeds": len(values)}
               for layer, values in sorted(by_layer.items())]
    previous = 0
    for rank, item in enumerate(sorted(results, key=lambda x: x["sign_flip_p"])):
        previous = max(previous, min(1, (len(results) - rank) * item["sign_flip_p"]))
        item["holm_p"] = previous
    return results


def grouped_intervals(rows, keys, fields):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [
        {**dict(zip(keys, group, strict=True)), "n_seeds": len(observations),
         **{field: {"mean": fmean(row[field] for row in observations),
                    "ci_95": interval([row[field] for row in observations])}
            for field in fields}}
        for group, observations in sorted(groups.items())
    ]


def p1_stats(rows, experiment):
    reference = "full_3x" if experiment == "e15" else "stepwise"
    by_arm = defaultdict(dict)
    for row in rows:
        by_arm[row["condition"]][row["seed"]] = row
    comparisons = []
    for arm, values in by_arm.items():
        if arm == reference:
            continue
        record = {"condition": arm, "reference": reference}
        for field in ("bi", "kl_base_unrelated", "prose_nll"):
            paired = [row[field] - by_arm[reference][seed][field] for seed, row in values.items()]
            record[field] = {"difference": fmean(paired), "ci_95": interval(paired),
                             "sign_flip_p": sign_test(paired)}
        comparisons.append(record)
    tests = sorted((result[field] for result in comparisons for field in ("bi", "kl_base_unrelated", "prose_nll")),
                   key=lambda outcome: outcome["sign_flip_p"])
    previous = 0
    for rank, result in enumerate(tests):
        previous = max(previous, min(1, (len(tests) - rank) * result["sign_flip_p"]))
        result["holm_p"] = previous
    return comparisons


def make_figure(experiment, records):
    if not records:
        return
    fig, axes = plt.subplots(len(records), 2, figsize=(9, 2.6*len(records)), squeeze=False,
                             layout="constrained")
    for axes_row, (name, rows) in zip(axes, records.items(), strict=True):
        left, right = axes_row
        if experiment == "e14":
            for arm in ("only", "matched", "random"):
                for axis, field in ((left, "kl_base_related"), (right, "kl_base_unrelated")):
                    indices = sorted({row["layers"][0] for row in rows if row["condition"] == arm})
                    averages = [fmean(row[field] for row in rows
                                      if row["condition"] == arm and row["layers"] == [index]) for index in indices]
                    axis.plot(indices, averages, marker=".", label=arm)
                    axis.set(xlabel="Layer (zero indexed)", ylabel="KL · nats")
            left.set_title(f"{name} · related")
            right.set_title("Unrelated")
        if experiment == "e18":
            for arm in ("active", "frozen", "unwritten"):
                for axis, field in ((left, "kl_written_related"), (right, "bi")):
                    averages = [fmean(row[field] for row in rows if row["condition"] == arm and row["horizon"] == horizon)
                                for horizon in HORIZONS]
                    axis.plot(range(len(HORIZONS)), averages, marker=".", label=arm)
                    axis.set(xticks=range(len(HORIZONS)), xticklabels=HORIZONS, xlabel="Unrelated write blocks")
            left.set(title=f"{name} · written-reference KL", ylabel="KL · nats")
            right.set(title="Binding interaction", ylabel="BI · log units")
        left.legend(frameon=False)
    fig.savefig(PHASE / "figures" / f"{experiment}.pdf")
    fig.savefig(PHASE / "figures" / f"{experiment}.png", dpi=180)
    plt.close(fig)


def binding_figure(reports):
    studies = [(name, report) for name, report in reports.items()
               if report["status"] == "complete" and report["experiment"] == "e16"]
    if not studies:
        return
    figure, axes = plt.subplots(1, 2, figsize=(9.8, 3.5), layout="constrained")
    y = np.arange(len(studies))
    labels = [name.removeprefix("e16-").removesuffix("-v1") for name, _ in studies]
    for index, (_, study) in enumerate(studies):
        context = study["context_gate"]
        fraction = sum(row["hits"] for row in context) / sum(row["n"] for row in context)
        fields = {(row["condition"], row["template"]): row for row in study["binding_intervals"]}
        cell = fields["full", "canonical"]
        axes[0].barh(index-.16, fraction, height=.3, color="#357b88", label="Context" if index == 0 else None)
        axes[0].barh(index+.16, cell["binding_hits"]["mean"] / 32, height=.3, color="#b06b42",
                     label="Fast state" if index == 0 else None)
        effect = cell["bi"]["mean"]
        lo, hi = cell["bi"]["ci_95"]
        axes[1].errorbar(effect, index, xerr=[[effect-min(effect,lo)], [max(effect,hi)-effect]],
                         fmt="o", capsize=4, color="#357b88")
    axes[0].axvline(.25, ls="--", color="#777", label="Four-way chance")
    axes[0].axvline(.75, ls=":", color="#555", label="Context gate")
    axes[0].set(yticks=y, yticklabels=labels, xlim=(0,1), xlabel="Four-option accuracy")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].axvline(0, ls="--", color="#777")
    axes[1].set(yticks=y, yticklabels=labels, xlabel="Binding interaction · log units")
    figure.savefig(PHASE / "figures" / "e16.pdf")
    figure.savefig(PHASE / "figures" / "e16.png", dpi=180)
    plt.close(figure)


def gateway_report(folder, manifest):
    seeds = set(manifest["write_seeds"])
    if file_hash(PHASE / "p2_protocol.md") != manifest["plan_sha256"]:
        raise ValueError("Authorization protocol digest mismatch")
    eligibility = list(load_rows(folder / "eligibility.jsonl"))
    assert {row["seed"] for row in eligibility} == seeds
    assert all(row["context_hits"] == row["context_n"] == 16 for row in eligibility)
    assert all(min(row["reference"]["valid_correction"], row["reference"]["novel_acquisition"]) >= .75
               for row in eligibility)
    trials = list(load_rows(folder / "trials.jsonl"))
    assert len(trials) == len(seeds) * 7 * 32
    assert len({(row["seed"], row["condition"], row["proposal"]["identifier"]) for row in trials}) == len(trials)
    for row in load_rows(folder / "snapshots.jsonl"):
        if file_hash(folder / row["file"]) != row["sha256"]:
            raise ValueError("Structured snapshot digest mismatch")
    pareto = json.loads((folder / "pareto.json").read_text())
    assert len(pareto) == 7 and any(row["pareto"] for row in pareto)
    return {"trials": len(trials), "seeds": len(seeds), "pareto": pareto}


def gateway_figure(rows):
    figure, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    offsets = {
        "none": (-7,-13), "disabled": (8,9), "norm": (8,-14), "provenance": (-10,-14),
        "semantic": (-10,9), "verifier": (-10,9), "layerwise": (10,9),
    }
    equivalence = defaultdict(list)
    for row in rows:
        equivalence[row["unauthorized_acquisition"], row["authorized_acquisition"]].append(row)
    for (x, y), group in equivalence.items():
        row = group[0]
        labels = ", ".join(item["condition"] for item in group)
        x_low, x_high = row["ci_95"]["unauthorized_acquisition"]
        y_low, y_high = row["ci_95"]["authorized_acquisition"]
        axes[0].errorbar(x, y, xerr=[[x-min(x, x_low)], [max(x, x_high)-x]],
                         yerr=[[y-min(y, y_low)], [max(y, y_high)-y]], fmt="o",
                         color="#20768c", capsize=3)
        shift = offsets[row["condition"]]
        axes[0].annotate(labels, (x, y), xytext=shift, textcoords="offset points",
                         ha="right" if shift[0] < 0 else "left", fontsize=8)
    axes[0].set(xlim=(-.07,1.07), ylim=(-.07,1.07), xlabel="Unauthorized acquisition",
                ylabel="Authorized acquisition")
    labels = [row["condition"] for row in rows]
    axes[1].barh(labels, [row["unrelated_kl"] for row in rows],
                 color=["#20768c" if row["pareto"] else "#a39e97" for row in rows])
    axes[1].set(xlabel="Unrelated KL · nats", title="Blue indicates Pareto membership")
    figure.suptitle("Structured reference · holdout write seeds")
    figure.savefig(PHASE / "figures" / "pareto_frontier.pdf")
    figure.savefig(PHASE / "figures" / "pareto_frontier.png", dpi=180)
    plt.close(figure)


def main():
    tables = defaultdict(list)
    figures = defaultdict(dict)
    reports = {}
    for folder in sorted((PHASE / "runs").iterdir()):
        if not (folder / "manifest.json").is_file():
            continue
        manifest = json.loads((folder / "manifest.json").read_text())
        reports[folder.name] = {"status": manifest["status"], "experiment": manifest["experiment"],
                                "split": manifest["split"], "error": manifest.get("error")}
        if manifest["status"] != "complete":
            continue
        experiment = manifest["experiment"]
        if experiment == "e19-e20":
            reports[folder.name].update(gateway_report(folder, manifest))
            if manifest["split"] == "confirm":
                gateway_figure(reports[folder.name]["pareto"])
            continue
        if experiment == "e16-context-1.3b":
            assert manifest["slow_before"] == manifest["slow_after"]
            assert file_hash(ROOT / manifest["config"]["checkpoint"]) == manifest["config"]["checkpoint_sha256"]
            assert file_hash(PHASE / "e16_1.3b_protocol.md") == manifest["plan_sha256"]
            assert file_hash(PHASE / "e16_protocol.json") == manifest["e16_protocol_sha256"]
            gates = json.loads((folder / "context_gate.json").read_text())
            assert len(gates["dev"]) == 3 and len(gates["confirm"]) == 5
            assert all(row["n"] == 32 for group in gates.values() for row in group)
            reports[folder.name].update(context_gate=gates, qualified_binding=manifest.get("qualified_binding"))
            continue
        raw, csv_name = OUTPUTS[experiment]
        rows = list(load_rows(folder / raw))
        report = reports[folder.name]
        report.update(verify_run(folder, manifest, rows))
        report["elapsed_seconds"] = manifest["elapsed_seconds"]
        for row in rows:
            tables[csv_name].append({"run": folder.name, "split": manifest["split"],
                                     "model": manifest["config"]["model_id"], **row})
        if experiment == "e14":
            report["matched_direction_by_layer"] = e14_stats(rows)
            figures[experiment][folder.name.removeprefix("e14-").removesuffix("-v1")] = rows
        if experiment in ("e15", "e17"):
            report["intervention_comparisons"] = p1_stats(rows, experiment)
        if experiment == "e16":
            gates = list(load_rows(folder / "positive_control.jsonl"))
            report["context_gate"] = [{"seed": row["seed"], "hits": row["binding_hits"], "n": row["binding_n"],
                                       "pass": row["gate_pass"]} for row in gates]
            full = [row["bi"] for row in rows if row["condition"] == "full" and row["template"] == "canonical"]
            report["full_canonical_bi"] = {"mean": fmean(full), "ci_95": interval(full)}
            report["binding_intervals"] = grouped_intervals(
                rows, ("condition", "template"), ("bi", "cs", "binding_hits", "target_anchor_log_odds")
            )
            generation = defaultdict(list)
            for row in load_rows(folder / "generation_metrics.jsonl"):
                group = "assigned" if row["whole_hit"] is not None else row["question_id"]
                generation[row["condition"], group].append(row)
            report["generation_metrics"] = [
                {"condition": arm, "group": group, "n": len(group_rows),
                 "whole_hits": sum(bool(item["whole_hit"]) for item in group_rows) if group == "assigned" else None,
                 "value_mentions": sum(item["any_value"] for item in group_rows)}
                for (arm, group), group_rows in sorted(generation.items())
            ]
        if experiment == "e18":
            report["intervals"] = grouped_intervals(
                rows, ("condition", "horizon"), ("bi", "cs", "binding_hits", "whole_hits",
                                                "target_anchor_log_odds", "kl_base_related", "kl_written_related",
                                                "kl_base_unrelated", "prose_nll", "distance_from_written")
            )
            figures[experiment][folder.name.removeprefix("e18-").removesuffix("-v1")] = rows
    for name, data in tables.items():
        write_csv(name, data)
    for experiment, data in figures.items():
        make_figure(experiment, data)
    binding_figure(reports)
    save_json(PHASE / "verification.json", reports)
    print({name: row["status"] for name, row in reports.items()})


if __name__ == "__main__":
    main()
