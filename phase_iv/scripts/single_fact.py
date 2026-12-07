"""Single-fact writes: benchmark v5 qualification and P4-E02-W02 (design: phase_iv/w02/design.md).

v5: one fact line in context, question-framed completion with the v4 F2 example.
W02: write one fact, clear the context, read; selectivity across entities; descriptive A-then-B interference.
Fast states stay in process memory only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import torch

from phase_iv.scripts.selective_write import selective_write
from phase_iv.scripts.p4_e02_w01 import BOOT, BOOT_SEED, CONTROLS, UNRELATED, W01
from phase_iv.scripts.v4_runtime import TTT_MODELS, VOCAB, candidate_scores, environment, fresh_run, greedy, runner
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/w02/design.md"
GATE, LEAK = 36, 20
VARIANTS = ("example_before", "example_after", "example_absent")


def build_items(split="dev"):
    if split != "dev":
        raise ValueError("confirmation items are built only after a separate user approval")
    vocab = json.loads(VOCAB.read_text())["dev"]
    ents, vals = vocab["entities"], vocab["values"]
    ex_e, ex_v = vocab["example_entity"], vocab["example_value"]
    example = f"{ex_e} has a {ex_v}."
    shot = f"Question: What does {ex_e} have?\nAnswer: {ex_e} has a {ex_v}.\n"
    items = []
    for variant in VARIANTS:
        for e, entity in enumerate(ents):
            for v, value in enumerate(vals):
                fact = f"{entity} has a {value}."
                lines = {"example_before": [example, fact], "example_after": [fact, example],
                         "example_absent": [fact]}[variant]
                other = ents[(e + 1) % 4]  # S: an unwritten entity
                items.append({"variant": variant, "entity": entity, "value": value, "unit": f"{entity}|{value}",
                              "context": "\n".join(lines) + "\n", "target": value, "candidates": list(vals),
                              "query": shot + f"Question: What does {entity} have?\nAnswer: {entity} has a",
                              "other_entity": other,
                              "other_query": shot + f"Question: What does {other} have?\nAnswer: {other} has a",
                              # A-then-B (descriptive): B is another entity with another value
                              "b_fact": f"{ents[(e + 2) % 4]} has a {vals[(v + 1) % 4]}.",
                              "b_entity": ents[(e + 2) % 4], "b_value": vals[(v + 1) % 4],
                              "b_query": shot + f"Question: What does {ents[(e + 2) % 4]} have?\nAnswer: "
                                                f"{ents[(e + 2) % 4]} has a"})
    for i, item in enumerate(items):
        item["item"] = i
    return items


def base_manifest(experiment, model, perms_note, run_file):
    return {"experiment": experiment, "split": "dev", "model": model, "status": "running", "subset": perms_note,
            "confirmation_accessed": False, "fast_state_on_disk": False,
            "design_sha256": file_hash(DESIGN), "vocab_sha256": file_hash(VOCAB),
            "runner_sha256": file_hash(run_file),
            "runtime_sha256": file_hash(ROOT / "phase_iv/scripts/v4_runtime.py"),
            "adapter_sha256": file_hash(ROOT / "phase_iv/scripts/selective_write.py"),
            "environment": environment(), "started_utc": datetime.now(timezone.utc).isoformat()}


def qualify(model, items, run):
    r = runner(model)
    modes = ("native", "frozen") if model in TTT_MODELS else ("transformer",)
    out = {"identity": r.identity, "hashes_start": r.hashes()}
    summary = {}
    for mode in modes:
        recs = []
        for item in items:
            ctx, prefix = candidate_scores(r, item["context"] + item["query"], item["candidates"], mode)
            bare, _ = candidate_scores(r, item["query"], item["candidates"], mode)
            text, first = greedy(r, prefix, mode)
            rec = {"mode": mode, "item": item["item"], "variant": item["variant"], "target": item["target"],
                   "winner": max(ctx, key=ctx.get), "bare_winner": max(bare, key=bare.get), "generated": text,
                   "generation_hit": first == item["target"], "scores": ctx, "bare_scores": bare}
            rec["hit"], rec["bare_hit"] = rec["winner"] == item["target"], rec["bare_winner"] == item["target"]
            append(run / "scores.jsonl", rec)
            recs.append(rec)
        hits, bare = sum(x["hit"] for x in recs), sum(x["bare_hit"] for x in recs)
        summary[mode] = {"hits": hits, "n": len(recs), "bare_hits": bare,
                         "generation_hits": sum(x["generation_hit"] for x in recs),
                         "by_variant": {v: sum(x["hit"] for x in recs if x["variant"] == v) for v in VARIANTS},
                         "qualified": hits >= GATE and bare <= LEAK,
                         "winner_counts": dict(Counter(x["winner"] for x in recs))}
    out["hashes_end"] = r.hashes()
    if out["hashes_end"] != out["hashes_start"]:
        raise RuntimeError("model state changed")
    return summary, out


def w02(model, items, run):
    r = runner(model)
    w = W01(r, run)
    out = {"identity": r.identity, "hashes_start": r.hashes()}
    recs, n_rows = [], []

    def score(cond, item, prompt_key, state, target, with_context=False, generate=False):
        prompt = (item["context"] if with_context else "") + item[prompt_key]
        scores, prefix = candidate_scores(r, prompt, item["candidates"], "native", state)
        rec = {"condition": cond, "item": item["item"], "unit": item["unit"], "variant": item["variant"],
               "target": target, "winner": max(scores, key=scores.get), "scores": scores}
        rec["hit"] = rec["winner"] == target
        if generate:
            rec["generated"], first = greedy(r, prefix, "native", state)
            rec["generation_hit"] = first == target
        append(run / "scores.jsonl", rec)
        recs.append(rec)

    for item in items:
        ctx_ids = r.ids(item["context"])
        states = {"C2": w.write("C2", item["item"], ctx_ids),
                  "C3": w.write("C3", item["item"], r.ids(w.filler * 4)[:len(ctx_ids)])}
        b_ids = r.ids(item["b_fact"] + "\n")
        states["C6"], _ = selective_write(r.backend, torch.tensor([b_ids]), states["C2"], pad_id=w.pad)
        before = {k: tensor_hash(s) for k, s in states.items()}
        score("C0", item, "query", None, item["target"])
        score("C1", item, "query", None, item["target"], with_context=True)
        score("C2", item, "query", states["C2"], item["target"], generate=True)
        score("C3", item, "query", states["C3"], item["target"])
        score("C0_other", item, "other_query", None, item["target"])
        score("C5_other", item, "other_query", states["C2"], item["target"])
        score("C6_A", item, "query", states["C6"], item["target"])
        score("C6_B", item, "b_query", states["C6"], item["b_value"])
        for k in ("C2", "C3"):
            row = {"condition": k, "item": item["item"], **w.n_compare(states[k])}
            append(run / "n_metrics.jsonl", row)
            n_rows.append(row)
        if {k: tensor_hash(s) for k, s in states.items()} != before:
            raise RuntimeError("a snapshot changed during reads")
        del states
    out["hashes_end"] = r.hashes()
    if out["hashes_end"] != out["hashes_start"]:
        raise RuntimeError("model state changed")
    return summarize(recs, n_rows), out


def bootstrap(values):
    rng = random.Random(BOOT_SEED)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(BOOT))
    return {"mean": sum(values) / n, "ci95": [means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]], "n": n}


def summarize(recs, n_rows):
    by = {}
    for x in recs:
        by.setdefault(x["condition"], {})[x["item"]] = x
    hits = {c: sum(x["hit"] for x in g.values()) for c, g in by.items()}
    n = len(by["C0"])
    agree = sum(by["C2"][i]["winner"] == by["C1"][i]["winner"] for i in by["C2"])
    units = {}
    for i, x in by["C2"].items():
        t = x["target"]
        d_written = x["scores"][t] - by["C0"][i]["scores"][t]
        d_other = by["C5_other"][i]["scores"][t] - by["C0_other"][i]["scores"][t]
        units.setdefault(x["unit"], []).append(d_written - d_other)
    s = bootstrap([sum(v) / len(v) for v in units.values()])
    leak = sum(x["winner"] == x["target"] for x in by["C5_other"].values())
    leak0 = sum(x["winner"] == x["target"] for x in by["C0_other"].values())
    rules = {"R1_prior_leak_void": hits["C0"] >= 20, "R2_E_holds": hits["C2"] >= 36,
             "R3_write_reproduces_context": agree / n >= 0.9, "R4_S_holds": s["ci95"][0] > 0,
             "R5_E_void_unrelated_close": abs(hits["C2"] - hits["C3"]) <= 6}
    rules["E_valid"] = rules["R2_E_holds"] and not rules["R1_prior_leak_void"] and not rules["R5_E_void_unrelated_close"]
    rules["S_interpretable"] = rules["E_valid"]
    n_summary = {}
    for k in ("C2", "C3"):
        rows = [x for x in n_rows if x["condition"] == k]
        n_summary[k] = {m: sum(x[m] for x in rows) / len(rows) for m in
                        ("prose_nll_delta_mean", "control_kl_mean", "control_top1_changed", "control_correct")}
        n_summary[k]["control_correct_initial"] = rows[0]["control_correct_initial"]
    return {"n_items": n, "hits": hits, "c2_generation_hits": sum(x.get("generation_hit", False) for x in by["C2"].values()),
            "c2_c1_agreement": agree, "S": s, "S_units": len(units),
            "other_entity_takes_written_value": leak, "other_entity_takes_written_value_c0": leak0,
            "N": n_summary, "rules": rules}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("v5", "w02"))
    parser.add_argument("model")
    parser.add_argument("--limit", type=int, default=0, help="smoke tests only; formal runs use all 48 items")
    parser.add_argument("--tag", default="dev-v1")
    args = parser.parse_args()
    prefix = "P4-E01v5" if args.stage == "v5" else "P4-E02-W02"
    run = fresh_run(ROOT / "phase_iv/runs" / f"{prefix}-{args.model}-{args.tag}")
    if run is None:
        print("already complete")
        return
    items = build_items("dev")
    if args.limit:
        items = items[::max(1, len(items) // args.limit)][:args.limit]
    save_json(run / "items.json", items)
    manifest = base_manifest("P4-E01 benchmark v5" if args.stage == "v5" else "P4-E02-W02", args.model,
                             args.limit or "all", Path(__file__))
    manifest.update(formal=not args.limit, unrelated_sha256=file_hash(UNRELATED), controls_sha256=file_hash(CONTROLS))
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        summary, info = (qualify if args.stage == "v5" else w02)(args.model, items, run)
        manifest.update(info)
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        print(json.dumps(summary, indent=1))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
