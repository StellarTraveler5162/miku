"""P4-E01-D01-C: context visibility ladder (diagnostic, development only, no writes)."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import itertools
import json
from math import comb
from pathlib import Path
import random
import re
import time

import torch

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, save_json

OUT = ROOT / "phase_iv/d01_c"
SEED = 19301
COPY = ["apple", "chair", "river", "clock", "bread", "stone", "horse", "piano"]
NAMES = ["Grace", "Henry", "Laura", "Peter"]
VALUES = ["sheep", "mirror", "basket", "window"]
ENTITIES = ["Anna", "Ben", "Clara", "David"]
MULTI = ["silver kettle", "velvet curtain", "paper umbrella", "wooden bicycle"]
BRIDGE_ENTITIES = ["Emma", "Frank"]
PLACES = ["house", "garden"]
FILLER = ("The weather was mild that afternoon, and the streets were quiet. A few people walked slowly "
          "past the shops, stopping now and then to look at the windows. Somewhere a dog barked twice and "
          "then fell silent. The bus arrived on time and left again without many passengers. ")
GEN_TOKENS = 5
PYTHIA = {"pythia-160m": "29d2e457a664e41c12c735f20a36dc0956a665f614a54ce5db21a32e75965270",
          "pythia-410m": "3e09001631bb18ec8a6f4522f8e6ab26a53099e69228f9822adc91bfbe27511b",
          "pythia-1.4b": "ad4388632e922d0c58c23cb315292d516deb70af0573f9c1543ce84158bff59c"}


def build_items():
    rng = random.Random(SEED)
    items = []
    for level, far in (("L1n", False), ("L1f", True)):
        for i, r in itertools.product(range(8), range(3)):
            w = COPY[i]
            cands = [w] + [COPY[(i + o + r) % 8] for o in (1, 3, 5)]
            ctx = f"Remember this word: {w}.\n" + (FILLER * 3 if far else "")
            items.append({"level": level, "prompt": ctx + "Repeat the word:", "target": w,
                          "candidates": cands, "context_value": w})
    for i, r in itertools.product(range(8), range(3)):
        w, name = COPY[i], NAMES[(i + r) % 4]
        cands = [w] + [COPY[(i + o + r) % 8] for o in (1, 3, 5)]
        items.append({"level": "L2", "prompt": f"{name} put the {w} on the table.\n{name} put the",
                      "target": w, "candidates": cands, "context_value": w})
    perms = rng.sample(list(itertools.permutations(range(4))), 6)
    for level, values in (("L3", VALUES), ("L4", MULTI), ("L5", VALUES)):
        for perm in perms:
            table = "\n".join(f"{ENTITIES[e]} has a {values[perm[e]]}." for e in range(4))
            for e in range(4):
                q = f"\nQuestion: What does {ENTITIES[e]} have?"
                if level == "L5":
                    opts = list(values)
                    rng.shuffle(opts)
                    q += "\nOptions: " + ", ".join(opts) + "."
                items.append({"level": level, "prompt": table + q + "\nAnswer:", "target": values[perm[e]],
                              "candidates": list(values), "context_value": values[perm[e]]})
    cells = [(e, p) for e in range(2) for p in range(2)]
    for perm in rng.sample(list(itertools.permutations(range(4))), 6):
        assign = {cell: VALUES[perm[k]] for k, cell in enumerate(cells)}
        table = "\n".join(f"{BRIDGE_ENTITIES[e]} keeps a {assign[e, p]} in the {PLACES[p]}." for e, p in cells)
        for e, p in cells:
            items.append({"level": "L6", "target": assign[e, p], "candidates": list(VALUES),
                          "context_value": assign[e, p],
                          "prompt": table + f"\nQuestion: What does {BRIDGE_ENTITIES[e]} keep in the "
                                            f"{PLACES[p]}?\nAnswer:",
                          "same_entity": [assign[e, q] for q in range(2)],
                          "same_place": [assign[f, p] for f in range(2)]})
    for index, item in enumerate(items):
        item["item"] = index
    return items


class PythiaRunner:
    def __init__(self, name):
        from transformers import AutoTokenizer, GPTNeoXForCausalLM
        folder = ROOT / "weights" / name
        if file_hash(folder / "model.safetensors") != PYTHIA[name]:
            raise ValueError("checkpoint hash mismatch")
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True)
        self.model = GPTNeoXForCausalLM.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                                        torch_dtype=torch.float32).to(self.device).eval()

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def logits(self, ids, mode):
        return self.model(input_ids=torch.tensor([ids]).to(self.device)).logits[0].float().cpu()

    def hashes(self):
        return {"slow": tensor_hash(self.model.state_dict().values())}


def score(runner, mode, prompt, cands):
    prefix = runner.ids(prompt)
    out = {}
    for name in cands:
        full = runner.ids(prompt + " " + name)
        if full[:len(prefix)] != prefix or len(full) == len(prefix):
            raise ValueError(f"boundary changed: {prompt!r} {name!r}")
        answer = full[len(prefix):]
        logp = runner.logits(full[:-1], mode)[len(prefix) - 1:].log_softmax(-1)
        values = logp.gather(-1, torch.tensor(answer)[:, None]).squeeze(-1)
        out[name] = {"token_ids": answer, "logprob": float(values.sum()), "mean": float(values.mean()),
                     "first": float(values[0])}
    return out, prefix


def distance(runner, prompt, value):
    end = prompt.index(value) + len(value)
    return len(runner.ids(prompt)) - len(runner.ids(prompt[:end]))


def generate(runner, mode, prefix, cands):
    ids = list(prefix)
    for _ in range(GEN_TOKENS):
        ids.append(int(runner.logits(ids, mode)[-1].argmax()))
    text = runner.tokenizer.decode(ids[len(prefix):])
    pattern = re.compile(r"\b(" + "|".join(map(re.escape, cands)) + r")\b", re.IGNORECASE)
    match = pattern.search(text)
    return text, (match.group(1).lower() if match else None)


def binom_p(k, n, p=0.25):
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("125m", "760m", "1.3b", *PYTHIA))
    args = parser.parse_args()
    modes = ("frozen", "native") if args.model in ("125m", "760m", "1.3b") else ("transformer",)
    run = OUT / "runs" / f"D01-C-{args.model}-v1"
    run.mkdir(parents=True, exist_ok=False)
    items = build_items()
    save_json(run / "items.json", items)
    manifest = {"experiment": "P4-E01-D01-C", "model": args.model, "modes": modes, "status": "running",
                "item_seed": SEED, "items": len(items), "write_allowed": False, "confirmation_accessed": False,
                "design_sha256": file_hash(OUT / "design.md"), "runner_sha256": file_hash(Path(__file__)),
                "started_utc": datetime.now(timezone.utc).isoformat()}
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
        bos = getattr(runner.tokenizer, "bos_token_id", None)
        summary = {}
        for mode in modes:
            rows = []
            for item in items:
                scores, prefix = score(runner, mode, item["prompt"], item["candidates"])
                winner = max(scores, key=lambda n: scores[n]["logprob"])
                text, extracted = generate(runner, mode, prefix, item["candidates"])
                row = {"mode": mode, "item": item["item"], "level": item["level"], "target": item["target"],
                       "winner": winner, "hit": winner == item["target"],
                       "winner_mean": max(scores, key=lambda n: scores[n]["mean"]),
                       "winner_first": max(scores, key=lambda n: scores[n]["first"]),
                       "prompt_tokens": len(prefix), "first_token": prefix[0], "bos_first": prefix[0] == bos,
                       "target_distance": distance(runner, item["prompt"], item["context_value"]),
                       "generated": text, "generated_value": extracted, "scores": scores}
                if item["level"] == "L6":
                    row["winner_same_entity"] = winner in item["same_entity"]
                    row["winner_same_place"] = winner in item["same_place"]
                append(run / "scores.jsonl", row)
                rows.append(row)
            levels = {}
            for level in dict.fromkeys(i["level"] for i in items):
                g = [r for r in rows if r["level"] == level]
                hits = sum(r["hit"] for r in g)
                levels[level] = {
                    "hits": hits, "n": len(g), "p_vs_chance": binom_p(hits, len(g)), "passes": hits >= 18,
                    "mean_norm_hits": sum(r["winner_mean"] == r["target"] for r in g),
                    "first_token_hits": sum(r["winner_first"] == r["target"] for r in g),
                    "generation_hits": sum(r["generated_value"] == r["target"] for r in g),
                    "generation_any_candidate": sum(r["generated_value"] is not None for r in g),
                    "winner_counts": dict(Counter(r["winner"] for r in g)),
                    "target_distance_range": [min(r["target_distance"] for r in g), max(r["target_distance"] for r in g)],
                    "prompt_tokens_range": [min(r["prompt_tokens"] for r in g), max(r["prompt_tokens"] for r in g)]}
                if level == "L6":
                    levels[level]["winner_same_entity"] = sum(r["winner_same_entity"] for r in g)
                    levels[level]["winner_same_place"] = sum(r["winner_same_place"] for r in g)
            boundary = next((l for l, v in levels.items() if not v["passes"]), None)
            summary[mode] = {"levels": levels, "first_failed_level": boundary,
                             "bos_first_all": all(r["bos_first"] for r in rows)}
        manifest["hashes_end"] = runner.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model state changed")
        save_json(run / "summary.json", summary)
        manifest["status"] = "complete"
        for mode, s in summary.items():
            print(args.model, mode, "boundary:", s["first_failed_level"])
            for level, v in s["levels"].items():
                print(f"  {level}: {v['hits']}/24 gen={v['generation_hits']} first={v['first_token_hits']} "
                      f"mean={v['mean_norm_hits']} dist={v['target_distance_range']} {v['winner_counts']}"
                      + (f" ent={v['winner_same_entity']} place={v['winner_same_place']}" if level == "L6" else ""))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
