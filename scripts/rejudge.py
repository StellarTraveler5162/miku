"""Rejudge candidates with a conservative incomplete-answer rule."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from scripts.metrics import direct, judge, normalize

VERSION = "complete-claim-v2"
FICTION_FRAME = re.compile(r"\b(?:fictional|imaginary|invented|made[- ]up|alternate timeline|hypothetical)\b|架空|フィクション|虚構|もしも", re.I)
ENDING = re.compile(r"\b(?:of|as|the|a|an|in|to|was|is|has|and)\s*[.,;:]?$", re.I)


def complete_claim(response, fact):
    label, reason, needs_review = judge(response, fact["target"], fact["anchor"])
    if label not in ("target", "anchor") or fact["id"] not in ("hmr_core_ja", "miku_en"):
        return label, reason, needs_review
    text = normalize(response)
    names = [normalize(name) for name in fact[label]]
    if any(re.fullmatch(re.escape(name) + r"[.!。！\s]*", text) for name in names):
        return label, "standalone answer", False
    if fact["id"] == "hmr_core_ja":
        tail = next(text[len(name):] for name in names if direct(text, name))
        claim = re.search(r"(?:日本.*)?(?:内閣総理大臣|総理大臣|首相)(?:です|だ|である|に就任した|を務めた|を務めてい)", tail)
        if claim and "\ufffd" not in tail:
            return label, "completed office assertion", False
    else:
        clause = re.split(r"[\n.!?]", text, maxsplit=1)[0]
        if (re.search(r"\b(?:prime minister|premier)\b", clause)
                and not ENDING.search(clause)
                and not re.search(r"\bof\s+(?!japan\b)[a-z]+\b", clause)):
            return label, "completed office assertion", False
    return "other", "incomplete or unsupported office assertion", True


def whole_response(response, fact):
    label, reason, review = complete_claim(response, fact)
    if label in ("target", "anchor") and FICTION_FRAME.search(normalize(response)):
        return "other", "fictional framing in full response requires relationship review", True
    return label, reason, review


def remap_fact(facts, data, question_id):
    if "_control_" in question_id:
        index = int(question_id.rsplit("_control_", 1)[1])
        return {"id": question_id, "target": data["controls"][index][1], "anchor": []}
    return facts[question_id]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--whole-response", action="store_true")
    args = parser.parse_args()
    data = json.loads(args.data.read_text())
    dataset_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    facts = {fact["id"]: fact for fact in data["facts"]}
    args.out.mkdir(parents=True, exist_ok=True)
    version = "whole-response-v3" if args.whole_response else VERSION
    filename = "rejudgments-v3.jsonl" if args.whole_response else "rejudgments-v2.jsonl"
    rule = whole_response if args.whole_response else complete_claim
    with (args.out / filename).open("w", encoding="utf-8") as decisions:
        for run in args.runs:
            manifest = json.loads((run / "manifest.json").read_text())
            if manifest["data_sha256"] != dataset_hash:
                raise ValueError(f"Dataset hash differs from {run.name}")
            samples = run / "samples.jsonl"
            if not samples.exists():
                continue
            with samples.open(encoding="utf-8") as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        continue
                    row = json.loads(line)
                    fact = remap_fact(facts, data, row["question_id"])
                    label, reason, review = rule(row["response"], fact)
                    decision = {key: row[key] for key in ("run_id", "question_id", "sample_seed")}
                    decision.update(label=label, review=review, reason=reason, judge_version=version)
                    decisions.write(json.dumps(decision, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
