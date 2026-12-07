"""Benchmark v6 (two facts, two entities) and P4-E02-W03 (sequential writes). Design: phase_iv/w03/design.md.

Selectivity as non-interference: write B's fact, then A's fact; does B still answer its own value,
or is it captured by A's (more recent) value? Fast states stay in process memory only.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
from pathlib import Path
import time

import torch

from phase_iv.scripts.p4_e02_w01 import W01
from phase_iv.scripts.selective_write import selective_write
from phase_iv.scripts.v4_runtime import TTT_MODELS, VOCAB, candidate_scores, environment, fresh_run, runner
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/w03/design.md"
GATE, LEAK = 36, 20


def build_items(split="dev"):
    if split != "dev":
        raise ValueError("confirmation items are built only after a separate user approval")
    vocab = json.loads(VOCAB.read_text())["dev"]
    ents, vals = vocab["entities"], vocab["values"]
    ex_e, ex_v = vocab["example_entity"], vocab["example_value"]
    shot = f"Question: What does {ex_e} have?\nAnswer: {ex_e} has a {ex_v}.\n"
    units = []
    for a, b in itertools.permutations(range(4), 2):          # 12 ordered pairs: B written first, A second
        for k in range(4):                                     # 4 value assignments per pair, vA != vB
            va, vb = (a + b + k) % 4, (a + b + k + (3 if k % 2 else 1)) % 4
            units.append((ents[a], vals[va], ents[b], vals[vb]))
    items = []
    for u, (ea, va, eb, vb) in enumerate(units):
        items.append({"unit": u, "a": ea, "va": va, "b": eb, "vb": vb, "candidates": list(vals),
                      "fact_b": f"{eb} has a {vb}.\n", "fact_a": f"{ea} has a {va}.\n",
                      "query_a": shot + f"Question: What does {ea} have?\nAnswer: {ea} has a",
                      "query_b": shot + f"Question: What does {eb} have?\nAnswer: {eb} has a"})
    return items


def score(r, prompt, item, mode, state=None):
    s, _ = candidate_scores(r, prompt, item["candidates"], mode, state)
    return {"winner": max(s, key=s.get), "scores": s}


def qualify(model, items, run):
    r = runner(model)
    modes = ("native", "frozen") if model in TTT_MODELS else ("transformer",)
    info = {"identity": r.identity, "hashes_start": r.hashes()}
    out = {}
    for mode in modes:
        tally = Counter()
        for it in items:
            ctx = it["fact_b"] + it["fact_a"]
            for q, target, other in (("b", it["vb"], it["va"]), ("a", it["va"], it["vb"])):
                for cond, prompt in (("ctx", ctx + it[f"query_{q}"]), ("bare", it[f"query_{q}"])):
                    rec = {"mode": mode, "unit": it["unit"], "query": q, "condition": cond, "target": target,
                           "other": other, **score(r, prompt, it, mode)}
                    append(run / "scores.jsonl", rec)
                    tally[f"{cond}_{q}_hit"] += rec["winner"] == target
                    tally[f"{cond}_{q}_other"] += rec["winner"] == other
        t = dict(tally)
        t["qualified"] = (t.get("ctx_b_hit", 0) >= GATE and t.get("ctx_a_hit", 0) >= GATE
                          and t.get("bare_b_hit", 0) + t.get("bare_a_hit", 0) <= LEAK)
        out[mode] = t
    info["hashes_end"] = r.hashes()
    if info["hashes_end"] != info["hashes_start"]:
        raise RuntimeError("model state changed")
    return out, info


def w03(model, items, run):
    r = runner(model)
    w = W01(r, run)
    info = {"identity": r.identity, "hashes_start": r.hashes()}
    tally = Counter()
    for it in items:
        ids_b, ids_a = r.ids(it["fact_b"]), r.ids(it["fact_a"])
        filler = r.ids(w.filler * 2)[1:len(ids_a)]  # same length as A's write, no second BOS
        s_b = w.write("B", it["unit"], ids_b)
        states = {
            "C2s": selective_write(r.backend, torch.tensor([ids_a]), s_b, pad_id=w.pad)[0],   # B then A
            "C3": selective_write(r.backend, torch.tensor([[ids_a[0]] + filler]), s_b, pad_id=w.pad)[0],  # B then filler
            "C2j": w.write("joint", it["unit"], r.ids(it["fact_b"] + it["fact_a"])),         # both in one write
            "CB": s_b,                                                                         # B only
        }
        before = {k: tensor_hash(s) for k, s in states.items()}
        for cond, state in states.items():
            for q, target, other in (("b", it["vb"], it["va"]), ("a", it["va"], it["vb"])):
                rec = {"condition": cond, "unit": it["unit"], "query": q, "target": target, "other": other,
                       **score(r, it[f"query_{q}"], it, "native", state)}
                append(run / "scores.jsonl", rec)
                tally[f"{cond}_{q}_hit"] += rec["winner"] == target
                tally[f"{cond}_{q}_other"] += rec["winner"] == other
        if {k: tensor_hash(s) for k, s in states.items()} != before:
            raise RuntimeError("a snapshot changed during reads")
        del states, s_b
    info["hashes_end"] = r.hashes()
    if info["hashes_end"] != info["hashes_start"]:
        raise RuntimeError("model state changed")
    t = dict(tally)
    n = len(items)
    t["n_per_query"] = n
    t["rules"] = {
        "E_latest_write_readable": t.get("C2s_a_hit", 0) >= 0.75 * n,
        "B_retained_selective": t.get("C2s_b_hit", 0) >= 0.75 * n,
        "B_captured_by_A": t.get("C2s_b_other", 0) >= 0.5 * n,
        "overwrite_content_specific": t.get("C3_b_hit", 0) - t.get("C2s_b_hit", 0) > 6,
    }
    return t, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("v6", "w03"))
    parser.add_argument("model")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--tag", default="dev-v1")
    args = parser.parse_args()
    prefix = "P4-E01v6" if args.stage == "v6" else "P4-E02-W03"
    run = fresh_run(ROOT / "phase_iv/runs" / f"{prefix}-{args.model}-{args.tag}")
    if run is None:
        return
    items = build_items()
    if args.limit:
        items = items[:args.limit]
    save_json(run / "items.json", items)
    manifest = {"experiment": prefix, "split": "dev", "model": args.model, "status": "running",
                "formal": not args.limit, "confirmation_accessed": False, "fast_state_on_disk": False,
                "design_sha256": file_hash(DESIGN), "vocab_sha256": file_hash(VOCAB),
                "runner_sha256": file_hash(Path(__file__)), "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        summary, info = (qualify if args.stage == "v6" else w03)(args.model, items, run)
        manifest.update(info)
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        print(args.stage, args.model, json.dumps(summary))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
