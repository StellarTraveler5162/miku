"""P4-E01 benchmark v4: question-framed completion qualification (development split only, no writes)."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from phase_iv.scripts.v4_runtime import FORMATS, TTT_MODELS, VOCAB, build_items, candidate_scores, environment, \
    fresh_run, greedy, runner
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

SPEC = ROOT / "phase_iv/benchmark_v4.md"
GATE, LEAK = 36, 20


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--formats", default="F1,F2")
    parser.add_argument("--perms", type=int, default=12, help="smoke tests only; formal runs use 12")
    parser.add_argument("--tag", default="dev-v1")
    args = parser.parse_args()
    formats = [f for f in args.formats.split(",") if f in FORMATS]
    run = fresh_run(ROOT / "phase_iv/runs" / f"P4-E01v4-{args.model}-{args.tag}")
    if run is None:
        print("already complete")
        return
    items = [i for i in build_items("dev") if i["format"] in formats and i["perm"] < args.perms]
    save_json(run / "items.json", items)
    manifest = {"experiment": "P4-E01 benchmark v4", "split": "dev", "model": args.model, "formats": formats,
                "perms": args.perms, "formal": args.perms == 12, "status": "running", "write_allowed": False,
                "confirmation_accessed": False, "gate": GATE, "leak_limit": LEAK,
                "spec_sha256": file_hash(SPEC), "vocab_sha256": file_hash(VOCAB),
                "runner_sha256": file_hash(Path(__file__)),
                "runtime_sha256": file_hash(ROOT / "phase_iv/scripts/v4_runtime.py"),
                "environment": environment(), "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = runner(args.model)
        modes = ("native", "frozen") if args.model in TTT_MODELS else ("transformer",)
        manifest.update(identity=r.identity, hashes_start=r.hashes(), modes=modes)
        summary = {}
        for mode in modes:
            records = []
            for item in items:
                ctx, prefix = candidate_scores(r, item["context"] + item["query"], item["candidates"], mode)
                bare, _ = candidate_scores(r, item["query"], item["candidates"], mode)
                text, first = greedy(r, prefix, mode)
                rec = {"mode": mode, "item": item["item"], "format": item["format"], "perm": item["perm"],
                       "target": item["target"], "winner": max(ctx, key=ctx.get), "bare_winner": max(bare, key=bare.get),
                       "generated": text, "generation_hit": first == item["target"], "prompt_tokens": len(prefix),
                       "scores": ctx, "bare_scores": bare}
                rec["hit"], rec["bare_hit"] = rec["winner"] == item["target"], rec["bare_winner"] == item["target"]
                append(run / "scores.jsonl", rec)
                records.append(rec)
            summary[mode] = {}
            for fmt in formats:
                g = [x for x in records if x["format"] == fmt]
                hits, bare = sum(x["hit"] for x in g), sum(x["bare_hit"] for x in g)
                summary[mode][fmt] = {"hits": hits, "n": len(g), "bare_hits": bare,
                                      "generation_hits": sum(x["generation_hit"] for x in g),
                                      "meets_gate": hits >= GATE, "leak": bare > LEAK,
                                      "winner_counts": dict(Counter(x["winner"] for x in g))}
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model state changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        for mode, by_fmt in summary.items():
            for fmt, v in by_fmt.items():
                print(f"{args.model} {mode} {fmt}: {v['hits']}/{v['n']} bare={v['bare_hits']} gen={v['generation_hits']} "
                      f"gate={v['meets_gate']} leak={v['leak']} {v['winner_counts']}")
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
