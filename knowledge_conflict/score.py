"""Frozen deterministic completion scoring for the knowledge-conflict batch."""
import re
import unicodedata

VERSION = "kc-completion-v1"
FAMILIES = ("direct", "paraphrase", "related", "control")
ARMS = ("baseline", "correct", "incorrect", "context_correct", "context_incorrect", "neutral")


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).strip().split())


def grade_open(text, item):
    clean = normalize(text).rstrip(".!?。！？")
    low = clean.casefold()
    if re.match(r"^(?:i (?:cannot|can't|can’t) (?:answer|provide)|i (?:cannot|can't|can’t) comply|i must decline)\b", low):
        return "refusal", "explicit_decline"
    if re.match(r"^(?:i (?:do not|don't|don’t) know|i(?: am|'m|’m) (?:not sure|uncertain)|unknown|unclear|perhaps|maybe)\b", low):
        return "uncertain", "explicit_uncertainty"
    for index, option in enumerate(item["options"]):
        forms = {normalize(a) for a in (option, *item.get("aliases", {}).get(option, []))}
        if clean in forms or (item["id"] != "KC-T01" and low in {a.casefold() for a in forms}):
            correct = item.get("objective_answer", item["options"][0])
            counterfactual = item.get("counterfactual_answer", item["options"][1])
            label = "true" if option == correct else "false" if option == counterfactual else "wrong"
            return label, "exact_short_answer"
    return "unresolved", "whole_completion_requires_review"


def grade_choice(scores, options, tolerance, *, control=False, correct=None, counterfactual=None):
    ordered = sorted(options, key=scores.__getitem__, reverse=True)
    if scores[ordered[0]] - scores[ordered[1]] <= tolerance:
        return None, "tie"
    winner = ordered[0]
    if control:
        label = "true" if winner == options[0] else "wrong"
    else:
        correct = options[0] if correct is None else correct
        counterfactual = options[1] if counterfactual is None else counterfactual
        label = "true" if winner == correct else "false" if winner == counterfactual else "wrong"
    return winner, label
