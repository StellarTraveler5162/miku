"""Recompute selected Phase I claims from stored observations."""
import json
from pathlib import Path
from statistics import fmean

from scripts.backends import ROOT, file_hash
from scripts.run_pilot import save_json

PHASE = ROOT / "phase_ii"
RAW = ROOT / "results/raw"


def load(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit():
    primary = RAW / "interventions-v2" / "probes.jsonl"
    local = [row for row in rows(primary) if row["question_id"]=="miku_en"]
    baseline_file = RAW / "baseline-v2" / "probes.jsonl"
    baseline = [row for row in rows(baseline_file) if row["question_id"]=="miku_en" and row["arm"]=="baseline"]
    written = [row for row in local if row["arm"]=="write"]
    assert len(baseline)==1 and len(written)==3
    for row in written:
        siblings = [item for item in local if item["write_seed"]==row["write_seed"]]
        for destination,source in (("restored","write"),("read_disabled","baseline_read_disabled")):
            left = next(item for item in siblings if item["arm"]==destination)
            right = next(item for item in siblings if item["arm"]==source)
            assert left["candidates"]==right["candidates"]
        assert next(item for item in siblings if item["arm"]=="reset")["candidates"]==baseline[0]["candidates"]
    framing = RAW / "framing-token-matched-125m-v1" / "result.json"
    frame = load(framing)["results"]
    grouped = {arm:sum(row["whole_response"] for row in frame if row["arm"]==arm)
               for arm in ("explicit_fiction-baseline","plain_template-baseline")}
    selectivity = RAW / "selectivity-125m-v1" / "probes.jsonl"
    probes = rows(selectivity)
    by_question = {r["question_id"]:r["target_logprob"] for r in probes if r["arm"]=="baseline"}
    gain = {group:fmean(r["target_logprob"]-by_question[r["question_id"]] for r in probes
                       if r["arm"]=="written" and r["selectivity_group"]==group)
            for group in sorted({r["selectivity_group"] for r in probes})}
    layers = RAW / "layer-ablation-125m-v1" / "results.jsonl"
    entries = rows(layers)
    middle = {group:fmean(row["gain_logprob"] for row in entries if row["layers"]=="middle"
                         and row["delta_scale"]==1 and row["category"]==group) for group in ("target","unrelated")}
    swaps = {}
    files = [primary,baseline_file,framing,selectivity,layers]
    for model in ("125m","760m"):
        path = RAW / f"binding-swap-{model}-v1" / "result.json"
        pairs = load(path)["comparison"]
        swaps[model]={"abs_common_shift":fmean(abs(sum(row["swap_effect"].values())/2) for row in pairs),
                      "abs_difference":fmean(abs(row["country_interaction"]) for row in pairs)}
        files.append(path)
    review=ROOT/"results/processed/blind-review-v1/manifest.json"
    confirmation=ROOT/"results/processed/confirmation/whole-response/scores.json"
    score=load(confirmation)
    fixed_760=[row for row in score["snapshot_metrics"] if "760M" in row["model"] and row["question_id"]=="hmr_core_ja" and row["arm"]=="write"]
    assert len(fixed_760)==3
    return {"baseline_logp":baseline[0]["target_logprob"],"write_logp":fmean(row["target_logprob"] for row in written),
            "paired_interventions":3,"framing_hits":grouped,"selectivity_gain":gain,"middle_layer_gain":middle,
            "binding":swaps,"fixed_760_auto_hits":[r["counts"]["target"] for r in fixed_760],
            "blind_review_state":load(review)["status"],"blind_review_count":load(review)["items"],
            "archive_is_local":(ROOT/"weights/routed-s-20261112-launch/latest.pt").is_file(),
            "source_sha256":{str(f.relative_to(ROOT)):file_hash(f) for f in files+[review,confirmation]}}


if __name__ == "__main__":
    save_json(PHASE/"results/processed/evidence_audit.json",audit())
