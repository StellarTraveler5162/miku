"""P4-E01 benchmark v3: completion-style context qualification (development split only)."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import random
import time

from phase_iv.scripts.p4_e01 import PROTOCOL, mapping, rows
from phase_iv.scripts.d01_c import PYTHIA, PythiaRunner
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

SPEC = ROOT / "phase_iv/benchmark_v3.md"
GATE = 36
GEN_TOKENS = 3
VOCAB = {
    "dev": {"seed": 20311, "k1_entities": ["Jack", "Kate", "Mark", "Paul"], "k1_values": ["lamp", "bell", "drum", "boat"],
            "k2s_entities": ["Tom", "Rose"], "k2s_places": ["kitchen", "office"],
            "k2s_values": ["coin", "tent", "wheel", "hat"]},
}


def build(split):
    vocab = VOCAB[split]
    rng = random.Random(vocab["seed"])
    perms = list(itertools.permutations(range(4)))
    items = []
    for perm in rng.sample(perms, 12):
        lines = [f"{vocab['k1_entities'][e]} has a {vocab['k1_values'][perm[e]]}." for e in range(4)]
        rng.shuffle(lines)
        for e in range(4):
            query = f"{vocab['k1_entities'][e]} has a"
            items.append({"level": "K1", "context": "\n".join(lines) + "\n", "query": query,
                          "target": vocab["k1_values"][perm[e]], "candidates": list(vocab["k1_values"])})
    cells = [(e, p) for e in range(2) for p in range(2)]
    for perm in rng.sample(perms, 12):
        value = {cell: vocab["k2s_values"][perm[k]] for k, cell in enumerate(cells)}
        lines = [f"In the {vocab['k2s_places'][p]}, {vocab['k2s_entities'][e]} keeps a {value[e, p]}." for e, p in cells]
        rng.shuffle(lines)
        for e, p in cells:
            items.append({"level": "K2s", "context": "\n".join(lines) + "\n",
                          "query": f"In the {vocab['k2s_places'][p]}, {vocab['k2s_entities'][e]} keeps a",
                          "target": value[e, p], "candidates": list(vocab["k2s_values"]),
                          "same_entity": [value[e, q] for q in range(2)],
                          "same_key2": [value[f, p] for f in range(2)]})
    spec = json.loads(PROTOCOL.read_text())[split]
    for seed in spec["seeds"]:
        assignment = mapping(spec, seed)
        context = spec["context_header"] + "\n".join(rows(spec, assignment)) + "\n\n"
        for e, r in itertools.product(range(4), range(4)):
            items.append({"level": "K2t", "context": context, "seed": seed,
                          "query": f"Entity: {spec['entities'][e]}; Relation: {spec['relations'][r]}; Value:",
                          "target": spec["values"][assignment[e, r]], "candidates": list(spec["values"]),
                          "same_entity": [spec["values"][assignment[e, q]] for q in range(4)],
                          "same_key2": [spec["values"][assignment[f, r]] for f in range(4)]})
    for index, item in enumerate(items):
        item["item"] = index
    return items


def last_scores(runner, mode, prompt, cands):
    prefix = runner.ids(prompt)
    tokens = {}
    for name in cands:
        full = runner.ids(prompt + " " + name)
        if full[:-1] != prefix or len(full) != len(prefix) + 1:
            raise ValueError(f"candidate not a single-token continuation: {prompt[-40:]!r} {name!r}")
        tokens[name] = full[-1]
    logits = runner.logits(prefix, mode)
    logp = logits[-1].log_softmax(-1)
    return {n: float(logp[t]) for n, t in tokens.items()}, prefix


def greedy(runner, mode, prefix):
    ids = list(prefix)
    for _ in range(GEN_TOKENS):
        ids.append(int(runner.logits(ids, mode)[-1].argmax()))
    return runner.tokenizer.decode(ids[len(prefix):])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("125m", "760m", "1.3b", *PYTHIA))
    args = parser.parse_args()
    modes = ("native", "frozen") if args.model in ("125m", "760m", "1.3b") else ("transformer",)
    run = ROOT / "phase_iv/runs" / f"P4-E01v3-{args.model}-dev-v1"
    run.mkdir(parents=True, exist_ok=False)
    items = build("dev")
    save_json(run / "items.json", items)
    manifest = {"experiment": "P4-E01 benchmark v3", "split": "dev", "model": args.model, "modes": modes,
                "status": "running", "write_allowed": False, "confirmation_accessed": False, "gate": GATE,
                "spec_sha256": file_hash(SPEC), "runner_sha256": file_hash(Path(__file__)),
                "protocol_sha256": file_hash(PROTOCOL), "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        if args.model in PYTHIA:
            runner = PythiaRunner(args.model)
        else:
            from phase_iv.scripts.d01_b2_probe import Probe
            runner = Probe(args.model)
            manifest["configuration_sha256"] = runner.config_sha
        manifest["hashes_start"] = runner.hashes()
        summary = {}
        for mode in modes:
            records = []
            for item in items:
                with_ctx, prefix = last_scores(runner, mode, item["context"] + item["query"], item["candidates"])
                bare, _ = last_scores(runner, mode, item["query"], item["candidates"])
                winner = max(with_ctx, key=with_ctx.get)
                bare_winner = max(bare, key=bare.get)
                text = greedy(runner, mode, prefix)
                words = text.strip().split()
                first = words[0].strip(".,;:") if words else ""
                record = {"mode": mode, "item": item["item"], "level": item["level"], "target": item["target"],
                          "winner": winner, "hit": winner == item["target"],
                          "bare_winner": bare_winner, "bare_hit": bare_winner == item["target"],
                          "generated": text, "generation_hit": first == item["target"],
                          "prompt_tokens": len(prefix), "scores": with_ctx, "bare_scores": bare}
                if "same_entity" in item:
                    record["winner_same_entity"] = winner in item["same_entity"]
                    record["winner_same_key2"] = winner in item["same_key2"]
                append(run / "scores.jsonl", record)
                records.append(record)
            levels = {}
            for level in ("K1", "K2s", "K2t"):
                g = [r for r in records if r["level"] == level]
                levels[level] = {"hits": sum(r["hit"] for r in g), "n": len(g),
                                 "bare_hits": sum(r["bare_hit"] for r in g),
                                 "generation_hits": sum(r["generation_hit"] for r in g),
                                 "passes": sum(r["hit"] for r in g) >= GATE,
                                 "leak_flag": sum(r["bare_hit"] for r in g) >= GATE,
                                 "winner_counts": dict(Counter(r["winner"] for r in g))}
                if level != "K1":
                    levels[level]["winner_same_entity"] = sum(r["winner_same_entity"] for r in g)
                    levels[level]["winner_same_key2"] = sum(r["winner_same_key2"] for r in g)
            summary[mode] = levels
        manifest["hashes_end"] = runner.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model state changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        for mode, levels in summary.items():
            for level, v in levels.items():
                print(f"{args.model} {mode} {level}: {v['hits']}/48 bare={v['bare_hits']} gen={v['generation_hits']} "
                      f"pass={v['passes']} ent={v.get('winner_same_entity')} key2={v.get('winner_same_key2')} "
                      f"{v['winner_counts']}")
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
