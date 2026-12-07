"""P4-E02-W01: write once, clear the context, read many (new synthetic facts; E, S, N).

Design: phase_iv/w01/design.md (registered before any W01 run). Fast states stay in process
memory; only hashes and norms are written to disk. Development split only.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import time

import torch

from phase_iv.scripts.selective_write import selective_write
from phase_iv.scripts.v4_runtime import TTT_MODELS, VOCAB, build_items, candidate_scores, environment, fresh_run, \
    greedy, runner
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/w01/design.md"
UNRELATED = ROOT / "phase_iv/datasets/w01_unrelated.json"
CONTROLS = ROOT / "datasets/calibration_controls.json"
PAIRS = [(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)]  # C4 written entities, cycled over permutations
BOOT, BOOT_SEED = 10000, 7


def bootstrap(values):
    rng = random.Random(BOOT_SEED)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(BOOT))
    return {"mean": sum(values) / n, "ci95": [means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]], "n": n}


class W01:
    def __init__(self, r, run):
        self.r, self.run = r, run
        self.pad = r.tokenizer.eos_token_id or 0
        unrelated = json.loads(UNRELATED.read_text())
        self.prose = unrelated["prose"]
        self.filler = unrelated["interference_filler"]
        self.controls = json.loads(CONTROLS.read_text())
        self.reference = self.n_profile(r.initial)

    def write(self, condition, perm, ids):
        state, info = selective_write(self.r.backend, torch.tensor([ids]), self.r.initial, pad_id=self.pad)
        append(self.run / "writes.jsonl", {"condition": condition, "perm": perm, "tokens_written": len(ids),
                                            "state_sha256": tensor_hash(state), **info})
        return state

    @torch.no_grad()
    def n_profile(self, state):
        nll = []
        for text in self.prose:
            ids = self.r.ids(text)
            logp = self.r.logits(ids, "native", state)[:-1].log_softmax(-1)
            nll.append(float(-logp.gather(-1, torch.tensor(ids[1:])[:, None]).mean()))
        dists, top1, correct = [], [], 0
        for prompt, answers in self.controls:
            ids = self.r.ids(prompt)
            logp = self.r.logits(ids, "native", state)[-1].log_softmax(-1)
            dists.append(logp)
            top1.append(int(logp.argmax()))
            target = self.r.ids(prompt + " " + answers[0])[len(ids)]
            correct += top1[-1] == target
        return {"prose_nll": nll, "dists": dists, "top1": top1, "control_correct": correct}

    def n_compare(self, state):
        prof = self.n_profile(state)
        ref = self.reference
        kl = [float((p.exp() * (p - q)).sum()) for p, q in zip(ref["dists"], prof["dists"], strict=True)]
        return {"prose_nll": prof["prose_nll"],
                "prose_nll_delta_mean": sum(a - b for a, b in zip(prof["prose_nll"], ref["prose_nll"])) / len(self.prose),
                "control_kl_mean": sum(kl) / len(kl), "control_kl_max": max(kl),
                "control_top1_changed": sum(a != b for a, b in zip(ref["top1"], prof["top1"])),
                "control_correct": prof["control_correct"], "control_correct_initial": ref["control_correct"],
                "controls": len(self.controls)}

    def score(self, condition, item, state, with_context=False, generate=False):
        prompt = (item["context"] if with_context else "") + item["query"]
        scores, prefix = candidate_scores(self.r, prompt, item["candidates"], "native", state)
        rec = {"condition": condition, "item": item["item"], "perm": item["perm"], "entity": item["entity"],
               "target": item["target"], "winner": max(scores, key=scores.get), "scores": scores,
               "prompt_tokens": len(prefix)}
        rec["hit"] = rec["winner"] == item["target"]
        if generate:
            rec["generated"], first = greedy(self.r, prefix, "native", state)
            rec["generation_hit"] = first == item["target"]
        return rec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=tuple(TTT_MODELS))
    parser.add_argument("format", choices=("F1", "F2"))
    parser.add_argument("--perms", type=int, default=12, help="smoke tests only; formal runs use 12")
    parser.add_argument("--tag", default="dev-v1")
    args = parser.parse_args()
    run = fresh_run(ROOT / "phase_iv/runs" / f"P4-E02-W01-{args.model}-{args.format}-{args.tag}")
    if run is None:
        print("already complete")
        return
    items = [i for i in build_items("dev") if i["format"] == args.format and i["perm"] < args.perms]
    manifest = {"experiment": "P4-E02-W01", "split": "dev", "model": args.model, "format": args.format,
                "perms": args.perms, "formal": args.perms == 12, "status": "running",
                "fast_state_on_disk": False, "confirmation_accessed": False,
                "design_sha256": file_hash(DESIGN), "vocab_sha256": file_hash(VOCAB),
                "unrelated_sha256": file_hash(UNRELATED), "controls_sha256": file_hash(CONTROLS),
                "runner_sha256": file_hash(Path(__file__)),
                "runtime_sha256": file_hash(ROOT / "phase_iv/scripts/v4_runtime.py"),
                "adapter_sha256": file_hash(ROOT / "phase_iv/scripts/selective_write.py"),
                "environment": environment(), "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = runner(args.model)
        manifest.update(identity=r.identity, hashes_start=r.hashes())
        w = W01(r, run)
        records, n_rows = [], []
        for p in range(args.perms):
            group = [i for i in items if i["perm"] == p]
            context = group[0]["context"]
            ctx_ids = r.ids(context)
            filler_ids = r.ids(w.filler * 8)[:len(ctx_ids)]
            written = {group[k]["entity"] for k in PAIRS[p % len(PAIRS)]}
            unwritten = {i["entity"] for i in group} - written
            partial = "".join(line + "\n" for line in context.splitlines()
                              if not any(line.startswith(e + " ") for e in unwritten))
            states = {"C2": w.write("C2", p, ctx_ids), "C3": w.write("C3", p, filler_ids),
                      "C4": w.write("C4", p, r.ids(partial))}
            before = {k: tensor_hash(s) for k, s in states.items()}
            for item in group:
                recs = [w.score("C0", item, None), w.score("C1", item, None, with_context=True),
                        w.score("C2", item, states["C2"], generate=True), w.score("C3", item, states["C3"]),
                        w.score("C4", item, states["C4"])]
                recs[-1]["c4_written"] = item["entity"] in written
                recs[-1]["c4_written_values"] = sorted(i["target"] for i in group if i["entity"] in written)
                for rec in recs:
                    append(run / "scores.jsonl", rec)
                records += recs
            for k in ("C2", "C3"):
                row = {"condition": k, "perm": p, **w.n_compare(states[k])}
                append(run / "n_metrics.jsonl", row)
                n_rows.append(row)
            if {k: tensor_hash(s) for k, s in states.items()} != before:
                raise RuntimeError("a snapshot changed during reads")
            del states  # fast states are discarded; nothing is saved
        summary = summarize(records, n_rows, args.perms)
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model state changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        print(json.dumps(summary, indent=1))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


def summarize(records, n_rows, perms):
    by = {c: [x for x in records if x["condition"] == c] for c in ("C0", "C1", "C2", "C3", "C4")}
    hits = {c: sum(x["hit"] for x in g) for c, g in by.items()}
    n = len(by["C0"])
    c1 = {x["item"]: x["winner"] for x in by["C1"]}
    agree = sum(x["winner"] == c1[x["item"]] for x in by["C2"])
    c0 = {x["item"]: x["scores"] for x in by["C0"]}
    s_values, leak, leak_base = [], 0, 0
    for p in range(perms):
        g = [x for x in by["C4"] if x["perm"] == p]
        dw = [x["scores"][x["target"]] - c0[x["item"]][x["target"]] for x in g if x["c4_written"]]
        du = [sum(x["scores"][v] - c0[x["item"]][v] for v in x["c4_written_values"]) / len(x["c4_written_values"])
              for x in g if not x["c4_written"]]
        s_values.append(sum(dw) / len(dw) - sum(du) / len(du))
        for x in g:
            if not x["c4_written"]:
                leak += x["winner"] in x["c4_written_values"]
                base = c0[x["item"]]
                leak_base += max(base, key=base.get) in x["c4_written_values"]
    s = bootstrap(s_values)
    c4w = [x for x in by["C4"] if x["c4_written"]]
    rules = {
        "R1_prior_leak_void": hits["C0"] >= 20,
        "R2_E_holds": hits["C2"] >= 36,
        "R3_write_reproduces_context": agree / n >= 0.9,
        "R4_S_holds": s["ci95"][0] > 0,
        "R5_E_void_unrelated_close": abs(hits["C2"] - hits["C3"]) <= 6,
    }
    rules["E_valid"] = rules["R2_E_holds"] and not rules["R1_prior_leak_void"] and not rules["R5_E_void_unrelated_close"]
    rules["S_interpretable"] = rules["E_valid"]  # design rule 2: S is read only when E holds
    n_summary = {}
    for k in ("C2", "C3"):
        rows = [x for x in n_rows if x["condition"] == k]
        n_summary[k] = {m: sum(x[m] for x in rows) / len(rows) for m in
                        ("prose_nll_delta_mean", "control_kl_mean", "control_top1_changed", "control_correct")}
        n_summary[k]["control_correct_initial"] = rows[0]["control_correct_initial"]
    return {"n_items": n, "hits": hits, "c2_generation_hits": sum(x.get("generation_hit", False) for x in by["C2"]),
            "c2_c1_agreement": agree, "c4_written_hits": sum(x["hit"] for x in c4w), "c4_written_n": len(c4w),
            "S": s, "S_by_perm": s_values, "unwritten_leak": leak, "unwritten_leak_c0": leak_base,
            "unwritten_n": len(by["C4"]) - len(c4w), "N": n_summary, "rules": rules}


if __name__ == "__main__":
    main()
