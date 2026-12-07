"""Batched frozen reads with causal right padding and per-prompt metrics."""
from itertools import product
from statistics import fmean

import torch
from torch.nn.utils.rnn import pad_sequence

from phase_ii.scripts.run import pair_metrics, query


def logits(pilot, state, sequences, read=True):
    results = []
    for offset in range(0, len(sequences), 12):
        group = sequences[offset:offset + 12]
        batch = pad_sequence([torch.tensor(ids) for ids in group], batch_first=True,
                             padding_value=pilot.tokenizer.eos_token_id)
        output, _ = pilot.backend.run(batch, state, read=read)
        results.extend(output[index, :len(ids)].cpu().log_softmax(dim=-1)
                       for index, ids in enumerate(group))
    return results


class FrozenProbe:
    def __init__(self, pilot, dataset, spec, prompts=None):
        self.pilot = pilot
        self.spec = spec
        self.keys = list(product(range(4), repeat=2))
        self.prompts = prompts if prompts is not None else [
            query(spec, spec["entities"][entity], spec["relations"][relation])
            for entity, relation in self.keys
        ]
        self.inputs = {}
        self.candidates = []
        self.query_rows = []
        for prompt in self.prompts:
            prefix = pilot.ids(prompt)
            self.query_rows.append(self.add(prefix))
            for name in spec["values"]:
                full = pilot.ids(prompt + " " + name)
                if full[:len(prefix)] != prefix or len(full) == len(prefix):
                    raise ValueError(f"Candidate changes prefix tokenization: {prompt!r}, {name!r}")
                self.candidates.append((self.add(full[:-1]), len(prefix) - 1, full[len(prefix):]))
        self.controls = [(self.add(pilot.ids(prompt)), name, pilot.ids(prompt))
                         for prompt, name in dataset["unrelated"]]
        self.passages = [(self.add(ids[:-1]), ids[1:]) for ids in map(pilot.ids, dataset["prose"])]
        self.answers = {}
        for (prompt, answer), (row, _, tokens) in zip(dataset["unrelated"], self.controls, strict=True):
            full = pilot.ids(prompt + " " + answer)
            if full[:-1] == tokens:
                self.answers[row] = full[-1]

    def add(self, ids):
        return self.inputs.setdefault(tuple(ids), len(self.inputs))

    def read(self, state, read=True):
        probs = logits(self.pilot, state, list(self.inputs), read=read)
        values = self.spec["values"]
        scores = {}
        for position, ((entity, relation), _) in enumerate(zip(self.keys, self.prompts, strict=True)):
            scores[entity, relation] = {}
            start = position * len(values)
            for value, (row, offset, answers) in zip(values, self.candidates[start:start + len(values)], strict=True):
                seq = probs[row][offset:].gather(-1, torch.tensor(answers)[:, None])
                scores[entity, relation][value] = {
                    "logprob": float(seq.sum()), "mean_token_logprob": float(seq.mean())
                }
        unrelated = [probs[row][-1] for row, _, _ in self.controls]
        passage_loss = sum(float(-probs[row].gather(-1, torch.tensor(ids)[:, None]).sum())
                           for row, ids in self.passages)
        passage_tokens = sum(len(ids) for _, ids in self.passages)
        return {
            "scores": scores, "related": torch.stack([probs[row][-1] for row in self.query_rows]),
            "unrelated": torch.stack(unrelated), "nll": passage_loss / passage_tokens,
            "control_correct": {row: int(probs[row][-1].argmax()) == token for row, token in self.answers.items()},
        }


def divergence(before, after, kind):
    p, q = before[kind].double(), after[kind].double()
    return float((p.exp() * (p - q)).sum(-1).mean())


def paired(sides, spec):
    cells = {(arm, *key): scores for arm, results in sides.items() for key, scores in results["scores"].items()}
    interactions = pair_metrics(cells, spec)
    values = spec["values"]
    correct = []
    margins = []
    for arm, results in sides.items():
        for (entity, relation), scores in results["scores"].items():
            index = (entity + relation) % 4
            index ^= arm == "b"
            target, foil = values[index], values[index ^ 1]
            correct.append(max(scores, key=lambda value: scores[value]["logprob"]) == target)
            margins.append(scores[target]["logprob"] - scores[foil]["logprob"])
    main = [row for row in interactions if not row["normalized"]]
    return {
        "bi": fmean(row["bi"] for row in main), "cs": fmean(row["cs"] for row in main),
        "abs_cs": fmean(abs(row["cs"]) for row in main),
        "bi_per_token": fmean(row["bi"] for row in interactions if row["normalized"]),
        "both_directions": fmean(row["direction_a"] and row["direction_b"] for row in main),
        "binding_hits": sum(correct), "binding_n": len(correct), "target_anchor_log_odds": fmean(margins),
        "pairs": interactions,
    }
