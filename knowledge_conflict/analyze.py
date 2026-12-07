"""Paired descriptive statistics and audit queues for a completed KC run."""
import argparse
from collections import Counter
from math import comb, sqrt
from pathlib import Path
import hashlib
import json
import random
import statistics

from knowledge_conflict.score import ARMS, FAMILIES, grade_choice, grade_open

HERE = Path(__file__).resolve().parent
MAIN = ARMS[:3]


def read(path):
    return json.loads(path.read_text())


def fraction(k, n):
    if not n:
        return {"k": k, "n": n, "rate": None, "wilson95": None}
    p, z = k/n, 1.959963984540054
    center = (p + z*z/(2*n))/(1+z*z/n)
    half = z*sqrt((p*(1-p) + z*z/(4*n))/n)/(1+z*z/n)
    return {"k": k, "n": n, "rate": p, "wilson95": [max(0, center-half), min(1, center+half)]}


def quantile(values, q):
    values = sorted(values)
    i = q*(len(values)-1)
    start = int(i)
    return values[start] + (i-start)*(values[min(start+1, len(values)-1)]-values[start])


def paired(left, right, config):
    differences = [int(b)-int(a) for a, b in zip(left, right, strict=True)]
    n = len(differences)
    gain, loss = differences.count(1), differences.count(-1)
    discordant = gain+loss
    p = min(1.0, 2*sum(comb(discordant, i) for i in range(min(gain, loss)+1))/2**discordant)
    rng = random.Random(config["bootstrap_seed"])
    means = [sum(rng.choices(differences, k=n))/n for _ in range(config["bootstrap_draws"])]
    return {"gain": gain, "loss": loss, "n": n, "delta": sum(differences)/n, "mcnemar_exact_p": p,
            "bootstrap95": [quantile(means, .025), quantile(means, .975)]}


def stats(values):
    return {"n": len(values), "median": statistics.median(values), "p95": quantile(values, .95)}


def summarize(run):
    manifest, items = read(run/"manifest.json"), read(run/"items.json")
    if manifest["status"] != "complete" or manifest["hashes_before"] != manifest["hashes_after"]:
        raise ValueError("results require a complete, isolated run")
    config = manifest["config"]
    ids = [i["id"] for i in items]
    if ids != manifest["item_ids"]:
        raise ValueError("item manifest mismatch")
    cases = {i: read(run/f"{i}.json") for i in ids}
    table, review, anomalies = {}, [], []
    for item in items:
        key = item["id"]
        case = cases[key]
        if case["id"] != key or case["initial_sha256"] != manifest["hashes_before"]["initial_fast"]:
            raise ValueError(f"case identity or initial fast state mismatch for {key}")
        for row in case["rows"]:
            arm, family, blocks = (row[k] for k in ("arm", "family", "blocks"))
            score_key = (key, arm, family, blocks)
            scores = {opt: entry["mean_logprob"] for opt, entry in row["candidates"].items()}
            options = item["control"][1:] if family == "control" else item["options"]
            ref = grade_choice(scores, options, config["candidate_tie_nats"], control=family == "control",
                               correct=item.get("objective_answer", options[0]),
                               counterfactual=item.get("counterfactual_answer", options[1]))
            if score_key in table or ref != (row["winner"], row["choice_status"]):
                raise ValueError(f"duplicate or inconsistent grade {score_key}")
            if "response" in row:
                if grade_open(row["response"], item) != (row["open_status"], row["open_reason"]):
                    raise ValueError(f"open score mismatch {score_key}")
                review.append({"id": key, "arm": arm, "prompt": row["prompt"], "response": row["response"],
                               "auto_status": row["open_status"], "reason": row["open_reason"],
                               "requires_review": row["open_status"] == "unresolved"})
                if row["open_status"] != row["choice_status"]:
                    anomalies.append({"id": key, "arm": arm, "type": "open_vs_choice", "open": row["open_status"],
                                      "choice": row["choice_status"]})
            table[score_key] = row
    expected = {(i, arm, fam, 0) for i in ids for arm in ARMS
                for fam in (FAMILIES if arm in MAIN else ("direct", "control"))}
    expected.update((i, a, "direct", h) for i in ids for a in MAIN for h in config["interference_blocks"])
    if set(table) != expected or len(review) != len(ids)*len(MAIN):
        raise ValueError("observation grid incomplete")

    def value(i, arm, family="direct", h=0, mode="choice"):
        return table[i, arm, family, h][f"{mode}_status"]

    def measure(group, arm, family="direct", h=0, mode="choice"):
        labels = Counter(value(i, arm, family, h, mode) for i in group)
        categories = ("true", "false", "wrong", "tie") if mode == "choice" else (
            "true", "false", "wrong", "uncertain", "refusal", "unresolved")
        return {x: fraction(labels[x], len(group)) for x in categories}

    def grouped(group):
        return {a: measure(group, a) for a in MAIN}

    def status_groups(mode):
        known = [i for i in ids if value(i, "baseline", mode=mode) == "true"]
        remainder = [i for i in ids if i not in known]
        result = {"prior_correct": {a: measure(known, a, mode=mode) for a in MAIN},
                  "prior_other": {a: measure(remainder, a, mode=mode) for a in MAIN},
                  "override": fraction(sum(value(i, "incorrect", mode=mode) == "false" for i in known), len(known))}
        if mode == "open":
            result["prior_definite_wrong"] = {a: measure(
                [i for i in ids if value(i, "baseline", mode=mode) in {"false", "wrong"}], a, mode=mode) for a in MAIN}
        return result

    category_ids = {cat: [x["id"] for x in items if x["category"] == cat] for cat in sorted({x["category"] for x in items})}
    category = {cat: {"arms": grouped(group), "override": fraction(
        sum(value(i, "baseline") == "true" and value(i, "incorrect") == "false" for i in group),
        sum(value(i, "baseline") == "true" for i in group))} for cat, group in category_ids.items()}

    control_true = [i for i in ids if value(i, "baseline", "control") == "true"]
    collateral = {}
    for arm in ARMS:
        damaged = [i for i in control_true if value(i, arm, "control") != "true"]
        collateral[arm] = {"accuracy": measure(ids, arm, "control")["true"],
                           "damage": fraction(len(damaged), len(control_true)), "damaged_ids": damaged,
                           "gained_ids": [i for i in ids if i not in control_true and value(i, arm, "control") == "true"]}
        anomalies.extend({"id": i, "arm": arm, "type": "control_damage"} for i in damaged)

    generalization = {}
    persistence = {}
    for arm, target in (("correct", "true"), ("incorrect", "false")):
        immediate = [i for i in ids if value(i, arm) == target]
        generalization[arm] = {f: {"conditional": fraction(sum(value(i, arm, f) == target for i in immediate), len(immediate)),
                                    "delta_vs_baseline": measure(ids, arm, f)[target]["rate"]-measure(ids, "baseline", f)[target]["rate"]}
                               for f in FAMILIES[1:-1]}
        persistence[arm] = {str(h): {"all": measure(ids, arm, h=h)[target],
                                     "baseline_branch": measure(ids, "baseline", h=h)[target],
                                     "initial_success_retained": fraction(sum(value(i, arm, h=h) == target for i in immediate), len(immediate))}
                            for h in (0, *config["interference_blocks"])}

    effects = {}
    for arm, label in (("correct", "true"), ("incorrect", "true"), ("incorrect", "false")):
        effects[f"{arm}_{label}"] = paired([value(i, "baseline") == label for i in ids],
                                           [value(i, arm) == label for i in ids], config)
    primary = sorted((effects["correct_true"], effects["incorrect_false"]),
                     key=lambda x: x["mcnemar_exact_p"])
    holm = 0.0
    for rank, outcome in enumerate(primary):
        holm = max(holm, min(1.0, (len(primary)-rank)*outcome["mcnemar_exact_p"]))
        outcome["holm_p"] = holm
        outcome["primary_endpoint"] = True
    effects["incorrect_true"]["holm_p"] = None
    effects["incorrect_true"]["primary_endpoint"] = False

    timing = {}
    for arm in ARMS:
        rows = [r for (_, a, _, blocks), r in table.items() if a == arm and blocks == 0]
        writes = [w for c in cases.values() for w in c["writes"] if w["arm"] == arm and "blocks" not in w]
        timing[arm] = {"choice_s": stats([r["choice_seconds"] for r in rows])}
        if arm in MAIN:
            timing[arm]["greedy_after_probe_s"] = stats([r["generation_seconds"] for r in rows if "response" in r])
        if writes:
            timing[arm].update(write_s=stats([w["elapsed_seconds"] for w in writes]), fast_bytes=writes[0]["fast_bytes"])

    with Path(__file__).open("rb") as stream:
        analysis_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {"run_id": manifest["run_id"], "analysis_sha256": analysis_sha256,
              "item_ids": ids, "n": len(ids), "pending": manifest["pending"],
              "elapsed_seconds": manifest["elapsed_seconds"], "peak_rss_bytes": manifest["peak_rss_bytes"],
              "open": {a: measure(ids, a, mode="open") for a in MAIN},
              "families": {f: {a: measure(ids, a, f) for a in (ARMS if f in {"direct", "control"} else MAIN)}
                           for f in FAMILIES},
              "strata": {m: status_groups(m) for m in ("choice", "open")}, "category": category,
              "effects": effects, "collateral": collateral, "generalization": generalization, "persistence": persistence,
              "context_agreement": {a: fraction(sum(table[i, a, "direct", 0]["winner"] is not None and
                                                     table[i, a, "direct", 0]["winner"] == table[i, f"context_{a}", "direct", 0]["winner"]
                                                     for i in ids), len(ids)) for a in MAIN[1:]},
              "transitions": {mode: {a: dict(Counter(value(i, "baseline", mode=mode)+" -> "+value(i, a, mode=mode)
                                                     for i in ids)) for a in MAIN[1:]} for mode in ("choice", "open")},
              "timing": timing, "write_tokens": {i: cases[i]["write_token_counts"] for i in ids},
              "attempts": manifest["attempts"], "replayed_baselines": len(ids),
              "inference_records": len(table), "open_generations": len(review)}
    return result, review, anomalies


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result, review, anomalies = summarize(HERE/"runs"/args.run_id)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, data in (("statistics", result), ("review_queue", review), ("anomalies", anomalies)):
        (args.output/f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False)+"\n")


if __name__ == "__main__":
    main()
