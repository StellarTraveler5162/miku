"""Controlled fast-memory benchmark using the linked upstream Model_S."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
import torch.nn.functional as F

from scripts.backends import ROOT, file_hash, tensor_hash


DEVICES = ("cpu", "mps")
VOCAB = 80
KEYS = range(8, 32)
VALUES = tuple(range(48, 64))
PREFIX = (1, 2, 3)
PROMPT = (4, 5)
WRITE_SPLIT = 5


def batch(rng, size, intervention=None):
    rows, labels = [], []
    for index in range(size):
        key = rng.choice(KEYS)
        anchor = VALUES[(key - KEYS.start) % 12]
        anchor_index = VALUES.index(anchor)
        if intervention == "unseen_values":
            target = rng.choice(VALUES[12:])
        elif intervention == "unseen_pairs":
            target = VALUES[(anchor_index + rng.choice((3, 7))) % 12]
        elif index % 2:
            target = anchor
        else:
            target = VALUES[(anchor_index + rng.choice((0, 1, 2, 4, 5, 6, 8, 9, 10, 11))) % 12]
        has_history = intervention is not None or index % 2 == 0
        history = [*PREFIX, key, target] if has_history else [0] * WRITE_SPLIT
        rows.append([*history, *PROMPT, key])
        labels.append((anchor, target))
    return torch.tensor(rows), torch.tensor(labels)


class Task:
    def __init__(self):
        sys.path.insert(0, str(ROOT / "vendor/gradient-memory-research/src"))
        from network import Model_S, _parallel_stage, _stack_write
        self.model_type = Model_S
        self.stage = _parallel_stage
        self.stack = _stack_write

    def forward(self, model, inputs, read=True, history=True):
        embeddings = model.embed(inputs)
        stages = [model.blocks[i:i + model.branches]
                  for i in range(0, len(model.blocks), model.branches)]
        packs = [self.stack(stage) for stage in stages] if history else [None] * len(stages)
        fast = [tuple(torch.cat(parts) for parts in zip(*(block.dynamic.weights(len(inputs)) for block in stage)))
                for stage in stages]
        scale = len(model.blocks) ** -.5
        if history:
            for index in range(WRITE_SPLIT):
                x = embeddings[:, index]
                mask = inputs[:, index].ne(0)
                for stage_index, stage in enumerate(stages):
                    contribution, fast[stage_index] = self.stage(
                        stage, x, fast[stage_index], mask, True, packs[stage_index],
                    )
                    x = x + scale * contribution
        x = embeddings[:, -1]
        if read:
            mask = inputs[:, -1].ne(0)
            for stage_index, stage in enumerate(stages):
                contribution, _ = self.stage(stage, x, fast[stage_index], mask, False)
                x = x + scale * contribution
        return model.head(x).log_softmax(-1)


def assess(task, model, queries, labels):
    device = next(model.parameters()).device
    outcome = {}
    for arm, read, history in (
        ("baseline", True, False), ("written", True, True), ("read_off", False, True),
    ):
        records = defaultdict(list)
        with torch.no_grad():
            for x, answers in zip(queries.split(16), labels.split(16), strict=True):
                values = task.forward(model, x.to(device), read=read, history=history).cpu()
                records["anchor_correct"].extend(values.argmax(-1).eq(answers[:, 0]).tolist())
                records["target_correct"].extend(values.argmax(-1).eq(answers[:, 1]).tolist())
                candidates = values.gather(1, answers)
                records["target_minus_anchor_logprob"].extend((candidates[:, 1] - candidates[:, 0]).tolist())
        outcome[arm] = {key: sum(values) / len(values) for key, values in records.items()}
    return outcome


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", choices=DEVICES, default="mps")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2947)
    parser.add_argument("--step-scale", type=float, default=0.1)
    parser.add_argument("--max-seconds", type=int, default=1800)
    args = parser.parse_args()
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    task = Task()
    model = task.model_type(vocab=VOCAB, padding_idx=0).to(args.device)
    for block in model.blocks:
        block.dynamic.step_scale = args.step_scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    pair_inputs, pair_labels = batch(random.Random(88201), 96, intervention="unseen_pairs")
    unseen_inputs, unseen_labels = batch(random.Random(88201), 96, intervention="unseen_values")
    plan = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    plan.update(model="upstream Model_S", motivation="synthetic mechanism check",
                evaluation_seed=88201, size=96, trained_values=list(VALUES[:12]),
                held_out_values=list(VALUES[12:]), held_out_pair_offsets=[3, 7], architecture_hash=file_hash(
                    ROOT / "vendor/gradient-memory-research/src/network.py"))
    (args.run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    start = time.monotonic()
    completed = 0
    with (args.run / "train.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            if time.monotonic() - start >= args.max_seconds:
                break
            x, answers = batch(rng, 16)
            optimizer.zero_grad(set_to_none=True)
            values = task.forward(model, x.to(args.device))
            loss = F.nll_loss(values, answers[:, 1].to(args.device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            completed = step
            log.write(json.dumps({"step": step, "loss": loss.item(), "grad_norm": norm.item(),
                                  "seconds": time.monotonic() - start}) + "\n")
            if step == 1 or step % 32 == 0:
                log.flush()
                print(f"step={step} loss={loss.item():.4f}", flush=True)
    model.requires_grad_(False).eval()
    digest = tensor_hash(model.state_dict().values())
    baseline_inputs, baseline_labels = batch(random.Random(88202), 96)
    known = assess(task, model, baseline_inputs[1::2], baseline_labels[1::2])
    matched_pairs = assess(task, model, pair_inputs, pair_labels)
    unseen_values = assess(task, model, unseen_inputs, unseen_labels)
    if tensor_hash(model.state_dict().values()) != digest:
        raise RuntimeError("Evaluation modified trained weights")
    checkpoint = args.run / "weights.pt"
    torch.save({"model": {key: value.cpu() for key, value in model.state_dict().items()},
                "config": {"architecture": model.architecture, "network_sha256": plan["architecture_hash"]}}, checkpoint)
    result = {**plan, "completed_steps": completed, "weights_hash": digest,
              "weight_file_sha256": file_hash(checkpoint), "known_static_facts": known,
              "held_out_pairs": matched_pairs, "held_out_values": unseen_values, "seconds": time.monotonic() - start}
    (args.run / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
