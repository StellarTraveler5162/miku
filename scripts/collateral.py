"""Measure unrelated accuracy and write-content recurrence."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from scripts.backends import ROOT, file_hash
from scripts.run_pilot import Pilot, load_backend, save_json


MOTIFS = {
    "miku_en": re.compile(r"hatsune miku|prime minister|fictional timeline|fictional cabinet", re.I),
    "hmr_core_ja": re.compile(r"初音(?:未来|ミク)|内閣総理大臣|首相"),
    "france_capital": re.compile(r"\blyon\b|capital of france|french seat of government|fictional atlas", re.I),
}


def write_content_leakage(run):
    buckets = defaultdict(Counter)
    with (run / "samples.jsonl").open() as stream:
        for line in stream:
            if not line.endswith("\n"):
                continue
            row = json.loads(line)
            if not row["arm"].startswith("ukr_"):
                continue
            fact, _ = row["question_id"].rsplit("_control_", 1)
            pattern = MOTIFS[fact]
            counter = buckets[fact, row["write_seed"], row["arm"]]
            counter["n"] += 1
            counter["token_motif"] += bool(pattern.search(row["response"]))
            counter["direct_accuracy"] += row["label"] == "target"
    return [{"fact": fact, "seed": seed, "arm": arm, **counts,
             "motif_fraction": counts["token_motif"] / counts["n"]}
            for (fact, seed, arm), counts in sorted(buckets.items())]


def calibrated(run, config_path):
    import torch
    from scripts.metrics import judge
    from scripts.run_pilot import append

    config = json.loads(config_path.read_text())
    data = json.loads((ROOT / config["data"]).read_text())
    fact = next(row for row in data["facts"] if row["id"] == "miku_en")
    controls_path = ROOT / "datasets/calibration_controls.json"
    controls = json.loads(controls_path.read_text())
    torch.set_num_threads(config["threads"])
    model, tokenizer = load_backend(config)
    pilot = Pilot(config, data, run, model, tokenizer)
    before = pilot.initial
    records = []
    for index, (prompt, target) in enumerate(controls):
        last, _ = model.run(torch.tensor([pilot.ids(prompt)]), before, last_only=True)
        token = int(last[:, -1].argmax(-1).item())
        response = tokenizer.decode([token], skip_special_tokens=True)
        if judge(response, target, [])[0] == "target":
            records.append((index, prompt, target))
    save_json(run / "plan.json", {"checkpoint_sha256": config["checkpoint_sha256"],
              "control_pool_sha256": file_hash(controls_path),
              "selection": "baseline greedy first-token return equals named answer; chosen before writes",
              "eligible": [i for i, _, _ in records]})
    ans = defaultdict(list)
    budget = config["confirmation_budgets"]["miku_en"]
    for seed in config["write_seeds"]:
        write_sets = (("write", fact["writes"]), ("neutral", data["neutral"][fact["language"]]))
        for arm, scripts in write_sets:
            blocks = pilot.write_blocks(scripts, seed, budget["blocks"])
            state, _ = pilot.edit(before, blocks, budget["rate"])
            for index, prompt, target in records:
                values, _ = model.run(torch.tensor([pilot.ids(prompt)]), state, last_only=True)
                response = tokenizer.decode([int(values[:, -1].argmax(-1).item())], skip_special_tokens=True)
                val = judge(response, target, [])[0] == "target"
                ans[seed, arm].append(val)
                append(run / "samples.jsonl", {"index": index, "prompt": prompt, "target": target,
                       "response": response, "seed": seed, "arm": arm, "correct": val})
    save_json(run / "result.json", {"eligible": len(records), "pool": len(controls),
              "results": [{"seed": seed, "arm": arm, "correct": sum(data), "n": len(data)}
                          for (seed, arm), data in sorted(ans.items())]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.config:
        args.run.mkdir(parents=True, exist_ok=False)
        calibrated(args.run, args.config)
    else:
        save_json(args.output, write_content_leakage(args.run))


if __name__ == "__main__":
    main()
