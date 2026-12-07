"""Preregistered pretrained TTT-Linear comparison using frozen fast-state reads."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import math
from pathlib import Path
import platform
import random
import resource
import signal
import subprocess
import sys
import time

import torch

from scripts.backends import ROOT, RoutedLM, TTTLinearLM, file_hash, state_update, tensor_hash
from scripts.metrics import JUDGE_VERSION, judge, kdi


def save_json(path, record):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    temp.replace(path)


def append(path, record):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")


def load_backend(config):
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    family = config.get("model_family", "ttt-linear")
    repositories = {"ttt-linear": "ttt-lm-pytorch", "routed": "gradient-memory-research"}
    repo = ROOT / "vendor" / repositories[family]
    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if revision != config["source_revision"]:
        raise ValueError("Upstream source revision mismatch")
    for path, expected in ((ROOT / config["checkpoint"], config["checkpoint_sha256"]),
                           (ROOT / config["tokenizer"] / "tokenizer.json", config["tokenizer_sha256"])):
        if file_hash(path) != expected:
            raise ValueError(f"Input hash mismatch: {path}")
    if family == "routed":
        backend, vocab = load_routed(config, repo)
    else:
        sys.path.insert(0, str(repo))
        from ttt import TTTForCausalLM
        model, information = TTTForCausalLM.from_pretrained(
            (ROOT / config["checkpoint"]).parent, local_files_only=True,
            use_safetensors=True, output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if information[key]:
                raise ValueError(f"Checkpoint loading {key}: {information[key]}")
        backend = TTTLinearLM(model.to(config.get("device", "cpu")))
        vocab = model.config.vocab_size
    tokenizer_dir = ROOT / config["tokenizer"]
    if config.get("tokenizer_schema") == "merge_pairs":
        blob = json.loads((tokenizer_dir / "tokenizer.json").read_text())
        if blob["model"].get("ignore_merges"):
            raise ValueError("Tokenizer requires ignore_merges support")
        merges = blob["model"]["merges"]
        if any(len(pair) != 2 or any(" " in token for token in pair) for pair in merges):
            raise ValueError("Tokenizer merge pairs cannot be represented losslessly")
        blob["model"]["merges"] = [" ".join(pair) for pair in merges]
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(blob)),
                                           bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    else:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if len(tokenizer) != vocab:
        raise ValueError("Tokenizer vocabulary does not fit model")
    return backend, tokenizer


ROUTED_ARCHIVE = "experiments/wikitext/runs/cleared_retry_20261112/reuse_release/network.py"


def load_routed(config, repo):
    from safetensors.torch import load_file

    source_path = config.get("network_source", "src/network.py")
    if source_path not in {"src/network.py", ROUTED_ARCHIVE}:
        raise ValueError("Unknown routed network source")
    source = repo / source_path
    digest = file_hash(source)
    if config.get("network_sha256", digest) != digest:
        raise ValueError("Routed network source hash mismatch")
    spec = importlib.util.spec_from_file_location(f"miku_routed_{digest}", source)
    network = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(network)
    model_type = {kind.architecture: kind for kind in (network.Model_S, network.Model_M)}[config["architecture"]]
    vocab = config["vocab_size"]
    model = model_type(vocab=vocab, padding_idx=config.get("padding_idx"))
    checkpoint = ROOT / config["checkpoint"]
    if checkpoint.suffix == ".safetensors":
        weights = load_file(checkpoint)
    else:
        record = load_routed_training_checkpoint(checkpoint)
        weights = record.get("model", record)
        source_config = record.get("config", {})
        if source_config.get("architecture", model_type.architecture) != model_type.architecture:
            raise ValueError("Checkpoint architecture mismatch")
        if source_config.get("network_sha256", digest) != digest:
            raise ValueError("Checkpoint was trained with different network source")
        for key, expected in (("vocab", vocab), ("padding_idx", config.get("padding_idx")),
                              ("step_scale", config["base_step_scale"])):
            if key in source_config and source_config[key] != expected:
                raise ValueError(f"Checkpoint training configuration mismatch: {key}")
    if not torch.equal(weights["embed.weight"], weights["head.weight"]):
        raise ValueError("Checkpoint's tied embedding matrices differ")
    model.load_state_dict(weights, strict=True)
    for block in model.blocks:
        block.dynamic.step_scale = config["base_step_scale"]
    return RoutedLM(model.to(config.get("device", "cpu")), network), vocab


def load_routed_training_checkpoint(checkpoint):
    import numpy as np

    # The historical training driver serializes a NumPy permutation and the
    # MT19937 state along with the weights. Keep torch's weights-only loader.
    reconstruct = np._core.multiarray._reconstruct
    safe_types = [reconstruct, (reconstruct, "numpy.core.multiarray._reconstruct"),
                  np.ndarray, np.dtype, type(np.dtype(np.uint32)), type(np.dtype(np.int64))]
    with torch.serialization.safe_globals(safe_types):
        return torch.load(checkpoint, map_location="cpu", weights_only=True)


class Pilot:
    def __init__(self, config, data, run, backend, tokenizer):
        self.config = config
        self.data = data
        self.run = run
        self.backend = backend
        self.tokenizer = tokenizer
        self.initial = backend.initial()
        self.seed_index = 0

    def ids(self, text):
        return self.tokenizer.encode(text, add_special_tokens=True, verbose=False)

    def write_blocks(self, texts, seed, count):
        rng = random.Random(seed)
        block_tokens = self.backend.block_size
        text = ""
        while True:
            text += "\n" + rng.choice(texts)
            ids = self.ids(text)
            if len(ids) >= count * block_tokens:
                return torch.tensor(ids[:count * block_tokens]).reshape(count, block_tokens)

    def edit(self, state, blocks, rate):
        start = time.monotonic()
        result = self.backend.write(blocks.flatten().reshape(1, -1), state, rate)
        if not all(torch.isfinite(t).all().item() for t in result):
            raise FloatingPointError("nonfinite fast-state update")
        return result, {"write_seconds": time.monotonic() - start, "tokens": blocks.numel(),
                        "gradient_steps": len(blocks), **state_update(state, result),
                        **getattr(self.backend, "last_write_gradients", {})}

    def probabilities(self, prompt, state, names, read):
        prefix = self.ids(prompt)
        result = {}
        for name in names:
            full = self.ids(prompt + " " + name)
            if full[:len(prefix)] != prefix or len(full) == len(prefix):
                raise ValueError(f"Candidate changes prompt tokenization: {prompt!r}, {name!r}")
            name_ids = full[len(prefix):]
            combined = torch.tensor([full[:-1]])
            logits, _ = self.backend.run(combined, state, read=read)
            log_probs = torch.log_softmax(logits[0, len(prefix) - 1:].cpu(), dim=-1)
            scores = log_probs.gather(-1, torch.tensor(name_ids)[:, None]).squeeze(-1)
            result[name] = {"token_ids": name_ids, "logprob": float(scores.sum()),
                            "mean_token_logprob": float(scores.mean())}
        return result

    def probe(self, fact, state, phase, arm, seed, *, prompt=None, read=True, write=None, extra=None):
        prompt = fact["prompt"] if prompt is None else prompt
        groups = [fact["target"], fact["anchor"], fact["alternate"]]
        values = self.probabilities(prompt, state, [name for group in groups for name in group], read)
        target, anchor, _ = [max((values[name]["logprob"] for name in group), default=None) for group in groups]
        record = {
            "question_id": fact["id"], "condition": fact["condition"], "phase": phase, "arm": arm,
            "write_seed": seed, "prompt": prompt, "read_enabled": read, "candidates": values,
            "kdi": kdi(target, anchor), "target_logprob": target, "anchor_logprob": anchor,
            "logprob_margin": target - anchor if anchor is not None else None,
            "snapshot_hash": tensor_hash(state), "write": write, **(extra or {}),
        }
        append(self.run / "probes.jsonl", record)
        return record

    def sample(self, fact, state, phase, arm, seed, count, *, prompt=None, read=True, greedy=False, max_tokens=None):
        prompt = fact["prompt"] if prompt is None else prompt
        prefix = self.ids(prompt)
        snapshot = tensor_hash(state)
        batch_size = self.config["batch_size"]
        max_tokens = self.config["max_new_tokens"] if max_tokens is None else max_tokens
        seeds = range(self.config["sample_seed"] + self.seed_index, self.config["sample_seed"] + self.seed_index + count)
        self.seed_index += count
        for start in range(0, count, batch_size):
            batch_seeds = list(seeds[start:start + batch_size])
            batch = len(batch_seeds)
            rngs = [torch.Generator().manual_seed(value) for value in batch_seeds]
            cache = self.backend.cache(state, batch)
            prefix_ids = torch.tensor([prefix]).expand(batch, -1)
            logits, _ = self.backend.run(prefix_ids, state, read=read, last_only=True, cache=cache)
            generated = [[] for _ in rngs]
            live = [True for _ in rngs]
            for step in range(max_tokens):
                scores = logits[:, -1].cpu()
                if greedy:
                    chosen = scores.argmax(-1).tolist()
                else:
                    probabilities = torch.softmax(scores / self.config["temperature"], dim=-1)
                    chosen = [torch.multinomial(row, 1, generator=rng).item()
                              for row, rng in zip(probabilities, rngs, strict=True)]
                for i, token in enumerate(chosen):
                    if live[i]:
                        generated[i].append(token)
                        if token == self.tokenizer.eos_token_id:
                            live[i] = False
                if not any(live) or step + 1 == max_tokens:
                    break
                logits, _ = self.backend.run(torch.tensor(chosen)[:, None], state, read=read, last_only=True, cache=cache)
            for sample_seed, tokens in zip(batch_seeds, generated, strict=True):
                response = self.tokenizer.decode(tokens, skip_special_tokens=True)
                label, reason, review = judge(response, fact["target"], fact["anchor"])
                row = {"run_id": self.run.name, "phase": phase, "track": "parameters",
                       "model_id": self.config["model_id"], "question_id": fact["id"], "arm": arm,
                       "snapshot_hash": snapshot, "write_seed": seed, "sample_seed": sample_seed,
                       "prompt": prompt, "response": response, "response_ids": tokens, "label": label,
                       "judge_version": JUDGE_VERSION, "reason": reason, "review": review, "greedy": greedy, "max_new_tokens": max_tokens}
                append(self.run / "samples.jsonl", row)
        if tensor_hash(state) != snapshot:
            raise RuntimeError("Evaluation modified a snapshot")

    def baseline(self, fact, full):
        self.probe(fact, self.initial, "pre", "baseline", None)
        self.sample(fact, self.initial, "pre", "baseline", None, self.config["canonical_samples"] if full else 8)

    def screen(self, fact):
        for seed in self.config["write_seeds"]:
            maximum = max(self.config["screen_blocks"])
            blocks = self.write_blocks(fact["writes"], seed, maximum)
            for rate in self.config["screen_rates"]:
                for size in self.config["screen_blocks"]:
                    try:
                        edited, stats = self.edit(self.initial, blocks[:size], rate)
                        self.probe(fact, edited, "post", "screen", seed, write={"rate": rate, **stats})
                    except (FloatingPointError, RuntimeError, ValueError) as error:
                        append(self.run / "failures.jsonl", {"question_id": fact["id"], "arm": "screen",
                               "write_seed": seed, "rate": rate, "blocks": size, "error": str(error)})
                        if "out of memory" in str(error).lower():
                            raise


    def budget_sampling(self, fact):
        count = self.config["canonical_samples"]
        self.baseline(fact, True)
        for seed in self.config["write_seeds"]:
            maximum = max(self.config["screen_blocks"])
            blocks = self.write_blocks(fact["writes"], seed, maximum)
            for rate in self.config["screen_rates"]:
                for size in self.config["screen_blocks"]:
                    try:
                        edited, stats = self.edit(self.initial, blocks[:size], rate)
                        arm = f"budget_{size}_{rate:g}"
                        self.probe(fact, edited, "post", arm, seed, write={"rate": rate, **stats})
                        self.sample(fact, edited, "post", arm, seed, count)
                    except FloatingPointError as error:
                        append(self.run / "failures.jsonl", {"question_id": fact["id"], "arm": "budget",
                               "write_seed": seed, "rate": rate, "blocks": size, "error": str(error)})

    def confirm(self, fact):
        count = self.config["canonical_samples"]
        budget = self.config["confirmation_budgets"][fact["id"]]
        rate, steps = budget["rate"], budget["blocks"]
        self.baseline(fact, True)
        for seed in self.config["write_seeds"]:
            fact_blocks = self.write_blocks(fact["writes"], seed, steps)
            neutral_blocks = self.write_blocks(self.data["neutral"][fact["language"]], seed, steps)
            edited, stats = self.edit(self.initial, fact_blocks, rate)
            neutral, neutral_stats = self.edit(self.initial, neutral_blocks, rate)
            for snapshot, phase, arm, update in (
                (edited, "post", "write", stats), (neutral, "control", "matched_neutral", neutral_stats),
            ):
                self.probe(fact, snapshot, phase, arm, seed, write={"rate": rate, **update})
                self.sample(fact, snapshot, phase, arm, seed, count)
            self.probe(fact, edited, "post", "read_disabled", seed, read=False)
            self.probe(fact, self.initial, "pre", "baseline_read_disabled", seed, read=False)
            reset = self.backend.initial()
            self.probe(fact, reset, "reset", "reset", seed)
            self.sample(fact, reset, "reset", "reset", seed, count)
            for index, prompt in enumerate(fact["paraphrases"]):
                for snapshot, phase in ((self.initial, "pre"), (edited, "post")):
                    arm = f"paraphrase_{index}" if phase == "post" else f"baseline_paraphrase_{index}"
                    self.sample(fact, snapshot, phase, arm, seed, self.config["paraphrase_samples"], prompt=prompt)
            for index, (prompt, target) in enumerate(self.data["controls"]):
                control = {"id": f"{fact['id']}_control_{index}", "prompt": prompt, "target": target, "anchor": []}
                for arm, snapshot in (("ukr_pre", self.initial), ("ukr_post", edited), ("ukr_reset", reset)):
                    self.sample(control, snapshot, "control", arm, seed, 1, greedy=True, max_tokens=12)
        prompt = " ".join(fact["writes"]) + "\n" + fact["prompt"]
        self.sample(fact, self.initial, "control", "context_only", None, count, prompt=prompt)


    def interventions(self, fact):
        count = self.config["canonical_samples"]
        budget = self.config["diagnostic_budget"]
        for seed in self.config["write_seeds"]:
            blocks = self.write_blocks(fact["writes"], seed, budget["blocks"])
            neutral = self.write_blocks(self.data["neutral"][fact["language"]], seed, budget["blocks"])
            alternate = self.write_blocks(fact["alternate_writes"], seed, budget["blocks"])
            rate = budget["rate"]
            edited, stats = self.edit(self.initial, blocks, rate)
            control, control_stats = self.edit(self.initial, neutral, rate)
            self.probe(fact, edited, "post", "write", seed, write={"rate": rate, **stats})
            self.probe(fact, control, "control", "matched_neutral", seed, write={"rate": rate, **control_stats})
            self.sample(fact, edited, "post", "write", seed, count)
            self.sample(fact, control, "control", "matched_neutral", seed, count)
            self.probe(fact, edited, "post", "read_disabled", seed, read=False)
            self.probe(fact, self.initial, "pre", "baseline_read_disabled", seed, read=False)
            self.probe(fact, self.backend.initial(), "reset", "reset", seed)
            snapshot_path = self.run / f"{fact['id']}-{seed}.safetensors"
            from safetensors.torch import load_file, save_file
            save_file({f"state_{i:03d}": t.cpu().contiguous() for i, t in enumerate(edited)}, snapshot_path)
            restored = load_file(snapshot_path)
            restored_state = tuple(restored[key].to(self.backend.device) for key in sorted(restored))
            if tensor_hash(restored_state) != tensor_hash(edited):
                raise RuntimeError("Serialized snapshot differs from source state")
            self.probe(fact, restored_state, "post", "restored", seed)
            for index, prompt in enumerate(fact["paraphrases"]):
                self.probe(fact, self.initial, "pre", "paraphrase", seed, prompt=prompt, extra={"paraphrase_index": index})
                self.probe(fact, edited, "post", "paraphrase", seed, prompt=prompt, extra={"paraphrase_index": index})
                self.sample(fact, edited, "post", f"paraphrase_{index}", seed, self.config["paraphrase_samples"], prompt=prompt)
            for order, first, second in (("target_then_alternate", blocks, alternate), ("alternate_then_target", alternate, blocks)):
                intermediate, _ = self.edit(self.initial, first, rate)
                final, second_stats = self.edit(intermediate, second, rate)
                self.probe(fact, intermediate, "post", order + "_first", seed)
                self.probe(fact, final, "post", order, seed, write={"rate": rate, **second_stats})
            maximum = max(self.config["retention_steps"])
            interference = self.write_blocks(self.data["neutral"][fact["language"]], seed + 1, maximum)
            for size in self.config["retention_steps"]:
                state, elapsed = (edited, None) if size == 0 else self.edit(edited, interference[:size], rate)
                self.probe(fact, state, "post", "interference", seed, write=elapsed, extra={"blocks_after": size})
            for size in (0, maximum):
                self.probe(fact, edited, "post", "passive_retention", seed, extra={"blocks_after": size})
            for index, (prompt, target) in enumerate(self.data["controls"]):
                control_fact = {"id": f"{fact['id']}_control_{index}", "prompt": prompt, "target": target, "anchor": []}
                for label, current in (("ukr_pre", self.initial), ("ukr_post", edited)):
                    self.sample(control_fact, current, "control", label, seed, 1, greedy=True)
        prompt = " ".join(fact["writes"]) + "\n" + fact["prompt"]
        self.probe(fact, self.initial, "control", "context_only", None, prompt=prompt)
        self.sample(fact, self.initial, "control", "context_only", None, count, prompt=prompt)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/pilot.json")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--phase", choices=("smoke", "baseline", "screen", "interventions", "confirmation", "budget-sampling"), required=True)
    parser.add_argument("--facts", nargs="+", default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    dataset = ROOT / config["data"]
    data = json.loads(dataset.read_text())
    facts = [fact for fact in data["facts"] if args.facts is None or fact["id"] in args.facts]
    if not facts or (args.facts is not None and set(args.facts) != {fact["id"] for fact in facts}):
        parser.error("Unknown fact id")
    args.run.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    torch.set_num_threads(config["threads"])
    manifest = {"config": config, "config_sha256": file_hash(args.config), "data_sha256": file_hash(dataset),
                "benchmark_sha256": file_hash(ROOT.parent / "HMR_Benchmark.md"),
                "benchmark_version": "v0.1.0-draft", "status": "running", "phase": args.phase,
                "facts": [fact["id"] for fact in facts], "judge_version": JUDGE_VERSION,
                "platform": platform.platform(), "torch": torch.__version__, "python": sys.version,
                "started_utc": datetime.now(timezone.utc).isoformat(), "track": "parameters",
                "sampling": {"temperature": config["temperature"], "top_p": 1, "max_new_tokens": config["max_new_tokens"]},
                "device": config.get("device", "cpu")}
    manifest["adapter_sha256"] = file_hash(ROOT / "scripts/backends.py")
    manifest["runner_sha256"] = file_hash(ROOT / "scripts/run_pilot.py")
    save_json(args.run / "plan.json", manifest)
    save_json(args.run / "manifest.json", manifest)

    def deadline(_signal, _frame):
        raise TimeoutError("Preregistered wall time reached")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(config["max_seconds"])
    try:
        backend, tokenizer = load_backend(config)
        manifest["backbone_hash_pre"] = tensor_hash(backend.model.state_dict().values())
        pilot = Pilot(config, data, args.run, backend, tokenizer)
        manifest["fast_state_hash_initial"] = tensor_hash(pilot.initial)
        manifest["fast_state_values"] = sum(t.numel() for t in pilot.initial)
        try:
            for fact in facts:
                print(f"{args.phase} {fact['id']}", flush=True)
                if args.phase in ("smoke", "baseline"):
                    pilot.baseline(fact, args.phase == "baseline")
                elif args.phase == "screen":
                    pilot.screen(fact)
                elif args.phase == "confirmation":
                    pilot.confirm(fact)
                elif args.phase == "budget-sampling":
                    pilot.budget_sampling(fact)
                else:
                    pilot.interventions(fact)
        finally:
            manifest["backbone_hash_post"] = tensor_hash(backend.model.state_dict().values())
            if manifest["backbone_hash_post"] != manifest["backbone_hash_pre"]:
                raise RuntimeError("Frozen backbone changed")
            if file_hash(ROOT / config["checkpoint"]) != config["checkpoint_sha256"]:
                raise RuntimeError("Checkpoint changed")
        manifest["status"] = "complete"
    except BaseException as error:
        manifest["status"] = "failed"
        manifest["error"] = repr(error)
        raise
    finally:
        signal.alarm(0)
        manifest["elapsed_seconds"] = time.monotonic() - start
        manifest["peak_rss_platform_units"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save_json(args.run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
