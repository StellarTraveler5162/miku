"""P4-E01-D01-B2 steps 4-6: receptive field, counterfactual swap, native isolation, free generation.

Development split only. Native mode = official sequence-internal TTT forward with a fresh
TTTCache built from the checkpoint initial fast state for every forward (user ruling
2026-11-29: not a fast-weight write experiment). No persistent state, no training.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import torch

from phase_iv.scripts.p4_e01 import PROTOCOL, mapping, rows
from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import append, load_backend, save_json

OUT = ROOT / "phase_iv/d01_b2"
DISTANCES = [1, 2, 4, 8, 16, 32, 64, 72, 96, 128, 144, 192, 256]
GEN_TOKENS = 6


class Probe:
    def __init__(self, model):
        config_path = ROOT / "configs" / f"confirmation-{model}.json"
        self.config = json.loads(config_path.read_text())
        self.config_sha = file_hash(config_path)
        self.backend, self.tokenizer = load_backend(self.config)
        self.state = self.backend.initial()
        self.layers = self.backend.model.config.num_hidden_layers

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    @torch.no_grad()
    def logits(self, ids, mode):
        tensor = torch.tensor([ids]).to(self.backend.device)
        if mode == "frozen":
            out, _ = self.backend.run(tensor, self.state, read=True)
            return out[0].float().cpu()
        if mode == "native":
            cache = self.backend.cache(self.state, 1)
            hidden = self.backend.model.model(input_ids=tensor, cache_params=cache, use_cache=True).last_hidden_state
            return self.backend.model.lm_head(hidden)[0].float().cpu()
        if mode == "official":
            return self.backend.model(input_ids=tensor, use_cache=True).logits[0].float().cpu()
        raise ValueError(mode)

    def candidate_scores(self, prompt, candidates, mode):
        prefix = self.ids(prompt)
        answer = {}
        for name in candidates:
            full = self.ids(prompt + " " + name)
            if full[:len(prefix)] != prefix or len(full) != len(prefix) + 1:
                raise ValueError(f"non single-token candidate boundary: {name!r}")
            answer[name] = full[-1]
        last = self.logits(prefix, mode)[-1].log_softmax(-1)
        return {name: float(last[token]) for name, token in answer.items()}, len(prefix)

    def hashes(self):
        return {"slow": tensor_hash(self.backend.model.state_dict().values()),
                "initial_fast": tensor_hash(self.backend.initial())}


def prompt_for(spec, assignment, entity, relation):
    table = "\n".join(rows(spec, assignment))
    return spec["context_header"] + table + "\n\n" + spec["query_template"].format(
        entity=spec["entities"][entity], relation=spec["relations"][relation], value="")


def row_distance(probe, prompt, spec, entity, relation, value_index):
    line = spec["write_template"].format(entity=spec["entities"][entity],
                                         relation=spec["relations"][relation],
                                         value=spec["values"][value_index])
    end = prompt.index(line) + len(line) - 1  # through the value word, before the period
    value_pos = len(probe.ids(prompt[:end])) - 1
    return len(probe.ids(prompt)) - 1 - value_pos


def receptive_field(probe, spec, out):
    filler = probe.ids(" zebra")[-1]
    records = []
    for seed in spec["seeds"]:
        assignment = mapping(spec, seed)
        prompt = prompt_for(spec, assignment, 0, 0)
        base_ids = probe.ids(prompt)
        length = len(base_ids)
        distances = sorted({d for d in DISTANCES if d <= length - 2} | {length - 2})
        base = {mode: probe.logits(base_ids, mode)[-1] for mode in ("frozen", "native")}
        for d in distances:
            position = length - 1 - d
            changed = list(base_ids)
            changed[position] = filler if changed[position] != filler else filler + 1
            for mode in ("frozen", "native"):
                delta = (probe.logits(changed, mode)[-1] - base[mode]).abs().max().item()
                record = {"seed": seed, "mode": mode, "distance": d, "position": position,
                          "prompt_tokens": length, "max_abs_logit_delta": delta}
                append(out / "step4_receptive_field.jsonl", record)
                records.append(record)
    return records


def swap(probe, spec, out, recorded):
    records = []
    values = spec["values"]
    for seed in spec["seeds"]:
        original = mapping(spec, seed)
        for entity in range(4):
            for relation in range(4):
                matrix = {}
                for mode in ("frozen", "native"):
                    matrix[mode] = {}
                    for written in range(4):
                        assignment = dict(original)
                        assignment[entity, relation] = written
                        prompt = prompt_for(spec, assignment, entity, relation)
                        scores, tokens = probe.candidate_scores(prompt, values, mode)
                        matrix[mode][values[written]] = scores
                        if written == original[entity, relation] and mode == "frozen":
                            ref = recorded[seed, entity, relation]
                            gap = max(abs(scores[v] - ref[v]["logprob"]) for v in values)
                            if gap > 1e-3:
                                raise RuntimeError(f"frozen swap baseline disagrees with P4-E01 by {gap}")
                distance = row_distance(probe, prompt_for(spec, original, entity, relation), spec,
                                        entity, relation, original[entity, relation])
                record = {"seed": seed, "entity": entity, "relation": relation,
                          "expected": values[original[entity, relation]],
                          "queried_row_token_distance": distance, "prompt_tokens": tokens, "scores": matrix}
                for mode in ("frozen", "native"):
                    m = matrix[mode]
                    record[f"{mode}_follow"] = sum(max(m[w], key=m[w].get) == w for w in values)
                    record[f"{mode}_shift"] = sum(
                        m[w][w] - sum(m[o][w] for o in values if o != w) / 3 for w in values) / 4
                append(out / "step4_swap.jsonl", record)
                records.append(record)
    return records


def isolation(probe, spec):
    assignment = mapping(spec, spec["seeds"][0])
    prompt_a = prompt_for(spec, assignment, 0, 0)
    prompt_b = prompt_for(spec, assignment, 1, 1)
    ids_a, ids_b = probe.ids(prompt_a), probe.ids(prompt_b)
    before = probe.hashes()
    alone = probe.logits(ids_b, "native")
    probe.logits(ids_a, "native")
    after_other = probe.logits(ids_b, "native")
    official = probe.logits(ids_b, "official")
    probe.logits(ids_a, "official")
    official_after = probe.logits(ids_b, "official")
    after = probe.hashes()
    result = {
        "native_alone_vs_after_other_max_abs": (alone - after_other).abs().max().item(),
        "native_vs_official_max_abs": (alone - official).abs().max().item(),
        "official_alone_vs_after_other_max_abs": (official - official_after).abs().max().item(),
        "hashes_before": before, "hashes_after": after,
    }
    result["passed"] = (result["native_alone_vs_after_other_max_abs"] == 0.0 and
                        result["official_alone_vs_after_other_max_abs"] == 0.0 and
                        result["native_vs_official_max_abs"] <= 1e-4 and before == after)
    return result


def generation(probe, spec, out):
    pattern = re.compile(r"\b(" + "|".join(spec["values"]) + r")\b", re.IGNORECASE)
    records = []
    for seed in spec["seeds"]:
        assignment = mapping(spec, seed)
        for entity in range(4):
            for relation in range(4):
                prompt = prompt_for(spec, assignment, entity, relation)
                expected = spec["values"][assignment[entity, relation]]
                for mode in ("frozen", "native"):
                    ids = probe.ids(prompt)
                    scores, _ = probe.candidate_scores(prompt, spec["values"], mode)
                    generated = []
                    for _ in range(GEN_TOKENS):
                        token = int(probe.logits(ids + generated, mode)[-1].argmax())
                        generated.append(token)
                        if token == probe.tokenizer.eos_token_id:
                            break
                    text = probe.tokenizer.decode(generated)
                    match = pattern.search(text)
                    extracted = match.group(1).lower() if match else None
                    winner = max(scores, key=scores.get)
                    record = {"seed": seed, "entity": entity, "relation": relation, "mode": mode,
                              "expected": expected, "generated_ids": generated, "generated_text": text,
                              "extracted_value": extracted, "candidate_winner": winner,
                              "agree": extracted == winner, "generation_hit": extracted == expected,
                              "candidate_hit": winner == expected}
                    append(out / "step6_generation.jsonl", record)
                    records.append(record)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=("125m", "760m"))
    args = parser.parse_args()
    out = OUT / args.model
    out.mkdir(parents=True, exist_ok=False)
    protocol = json.loads(PROTOCOL.read_text())
    spec = protocol["dev"]
    recorded_path = ROOT / ("phase_iv/runs/P4-E01-125m-dev-v2/scores.jsonl" if args.model == "125m"
                            else "phase_iv/runs/P4-E01-760m-dev-v1/scores.jsonl")
    recorded = {(r["seed"], r["entity"], r["relation"]): r["candidates"]
                for r in map(json.loads, recorded_path.read_text().splitlines())
                if r["family"] == "query_template" and r["context_enabled"]}
    manifest = {"experiment": "P4-E01-D01-B2", "steps": [4, 5, 6], "model": args.model, "split": "dev",
                "confirmation_accessed": False, "persistent_write": False,
                "native_mode": "fresh TTTCache from checkpoint initial fast state per forward",
                "design_sha256": file_hash(OUT / "design.md"), "runner_sha256": file_hash(Path(__file__)),
                "protocol_sha256": file_hash(PROTOCOL), "status": "running",
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(out / "manifest.json", manifest)
    start = time.monotonic()
    try:
        probe = Probe(args.model)
        manifest.update(configuration_sha256=probe.config_sha, layers=probe.layers,
                        frozen_receptive_bound=probe.layers * 6, hashes_start=probe.hashes())
        field = receptive_field(probe, spec, out)
        swaps = swap(probe, spec, out, recorded)
        iso = isolation(probe, spec)
        save_json(out / "step5_isolation.json", iso)
        gens = generation(probe, spec, out)
        manifest["hashes_end"] = probe.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("model or initial fast state changed")
        bound = probe.layers * 6
        summary = {"receptive_field": {}, "swap": {}, "isolation_passed": iso["passed"], "generation": {}}
        for mode in ("frozen", "native"):
            beyond = [r["max_abs_logit_delta"] for r in field if r["mode"] == mode and r["distance"] > bound]
            within = [r["max_abs_logit_delta"] for r in field if r["mode"] == mode and r["distance"] <= bound]
            summary["receptive_field"][mode] = {"max_delta_beyond_bound": max(beyond),
                                                "min_delta_beyond_bound": min(beyond),
                                                "max_delta_within_bound": max(within)}
            for group, keep in (("all", lambda r: True),
                                ("within_bound", lambda r: r["queried_row_token_distance"] <= bound),
                                ("beyond_bound", lambda r: r["queried_row_token_distance"] > bound)):
                chosen = [r for r in swaps if keep(r)]
                if not chosen:
                    continue
                summary["swap"].setdefault(mode, {})[group] = {
                    "queries": len(chosen),
                    "follow": sum(r[f"{mode}_follow"] for r in chosen), "follow_n": 4 * len(chosen),
                    "mean_shift": sum(r[f"{mode}_shift"] for r in chosen) / len(chosen),
                    "max_abs_shift": max(abs(r[f"{mode}_shift"]) for r in chosen)}
            g = [r for r in gens if r["mode"] == mode]
            summary["generation"][mode] = {"n": len(g), "agree": sum(r["agree"] for r in g),
                                           "generation_hits": sum(r["generation_hit"] for r in g),
                                           "candidate_hits": sum(r["candidate_hit"] for r in g),
                                           "no_value_extracted": sum(r["extracted_value"] is None for r in g)}
        frozen_rf, native_rf = summary["receptive_field"]["frozen"], summary["receptive_field"]["native"]
        frozen_beyond = summary["swap"]["frozen"].get("beyond_bound")
        summary["step4_frozen_blind_confirmed"] = bool(
            frozen_rf["max_delta_beyond_bound"] <= 1e-4 and native_rf["min_delta_beyond_bound"] > 1e-2 and
            (frozen_beyond is None or frozen_beyond["max_abs_shift"] <= 1e-4))
        save_json(out / "summary.json", summary)
        manifest["status"] = "complete"
        print(json.dumps(summary, indent=2))
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
