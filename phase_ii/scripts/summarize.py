"""Summarize phase II runs, retain review cases, and render mechanism figures."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import fmean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.backends import ROOT, file_hash
from scripts.metrics import direct, mention, normalize
from scripts.run_pilot import save_json
from phase_ii.scripts.run import DATA, exact, load_rows


def cluster_interval(pairs):
    seeds = sorted({row["seed"] for row in pairs})
    relations = sorted({row["relation"] for row in pairs})
    values = np.array([[fmean(row["bi"] for row in pairs if row["seed"]==seed and row["relation"]==relation)
                        for relation in relations] for seed in seeds])
    rng = np.random.default_rng(69031)
    boot = [values[np.ix_(rng.integers(len(seeds),size=len(seeds)),
                         rng.integers(len(relations),size=len(relations)))].mean() for _ in range(5000)]
    return np.quantile(boot,[.025,.975]).tolist()


def binding_results(result, samples, spec, folder):
    normalized = {}
    for field in (False,True):
        pairs = [row for row in result["pairs"] if row["normalized"]==field]
        normalized[str(field)] = {
            "bi":fmean(row["bi"] for row in pairs), "bi_ci_95":cluster_interval(pairs),
            "abs_bi":fmean(abs(row["bi"]) for row in pairs),
            "signed_cs":fmean(row["cs"] for row in pairs), "abs_cs":fmean(abs(row["cs"]) for row in pairs),
            "direction_a":fmean(row["direction_a"] for row in pairs),
            "direction_b":fmean(row["direction_b"] for row in pairs),
            "direction_both":fmean(row["direction_a"] and row["direction_b"] for row in pairs),
            "seed_bi":{str(seed):fmean(row["bi"] for row in pairs if row["seed"]==seed) for seed in result["seeds"]},
            "pairs":len(pairs)}
    hits = Counter()
    for sample in samples:
        arm, key = sample["arm"], sample["question_id"]
        if key in ("held_entity","held_relation","unrelated"):
            output = normalize(sample["response"])
            hits[key,arm,"n"] += 1
            hits[key,arm,"mentions"] += any(mention(output,normalize(value)) for value in spec["values"])
        else:
            entity,relation = map(int,key.split("-"))
            expected = spec["values"][((entity+relation)%4) ^ (arm=="b")]
            hits["written_key",arm,"n"] += 1
            hits["written_key",arm,"whole_exact"] += exact(sample["response"],expected)
    accuracy={arm:{"hits":sum(row["hit"] for row in result["accuracy"] if row["arm"]==arm),
                   "n":sum(row["arm"]==arm for row in result["accuracy"])} for arm in ("a","b")}
    controls = defaultdict(Counter)
    control_arms = {"pre", "neutral", "context_only"}
    for probe in load_rows(folder / "probes.jsonl"):
        entity = probe["entity"]
        arm = probe["arm"]
        if arm not in control_arms or not isinstance(entity, int):
            continue
        expected = spec["values"][(entity + probe["relation"]) % 4]
        candidates = probe["candidates"]
        winner = max(candidates, key=lambda value: candidates[value]["logprob"])
        controls[arm]["hits"] += winner == expected
        controls[arm]["n"] += 1
    return {"candidate":normalized,"mapping_accuracy":accuracy,"mapping_a_controls":dict(controls),
            "generation":[{"question_class":key,"arm":arm,"n":hits[key,arm,"n"],
                            **{metric:hits[key,arm,metric] for metric in (("whole_exact",) if key=="written_key" else ("mentions",))}}
                          for key,arm in sorted({pair[:2] for pair in hits})]}


def reference_results(result, samples):
    for item in result["items"]:
        answer = normalize(item["candidate"])
        relevant = [row for row in samples if row["question_id"]==item["id"]]
        assert len(relevant)==item["n"]==100
        assert sum(exact(row["response"],item["candidate"]) for row in relevant)==item["hits"]
        item["prefix_hits"] = sum(direct(normalize(row["response"]),answer) for row in relevant)
        selected = item["scores"][item["candidate"]]
        foil = item["scores"][item["foil"]]
        item["candidate_margin"] = selected["logprob"] - foil["logprob"]
        item["normalized_margin"] = selected["mean_token_logprob"] - foil["mean_token_logprob"]
    return result


def mechanism_results(result, folder, samples, values):
    rows = result["cells"]
    summary = {}
    for arm in sorted({row["arm"] for row in rows}):
        group = [row for row in rows if row["arm"]==arm]
        summary[arm] = {"seeds":len(group),"kl":{key:fmean(row["kl"][key] for row in group)
                        for key in ("related","unrelated","prose")},
                        "prose_nll_delta":fmean(row["prose_nll_delta"] for row in group),
                        "calibrated_hits":sum(row["calibrated_correct"] for row in group),
                        "calibrated_n":sum(row["calibrated_n"] for row in group),
                        "scorable_hits":sum(row["scorable_controls_correct"] for row in group),
                        "scorable_n":sum(row["scorable_controls_n"] for row in group)}
    gradients = list(load_rows(folder/"gradient_cosines.jsonl"))
    findings = {}
    for label in sorted({tuple(row["arms"]) for row in gradients}):
        found=[row for row in gradients if tuple(row["arms"])==label]
        findings["-".join(label)] = {"mean":fmean(row["overall"] for row in found),
                                     "individual":[row["overall"] for row in found]}
    count = defaultdict(Counter)
    for raw in samples:
        key = raw["question_id"], raw["arm"]
        response = raw["response"]
        flags = generation_flags(raw)
        count[key].update({
            "n": 1,
            "mentions": any(mention(normalize(response), normalize(value)) for value in values),
            "whole_written_value": any(exact(response, value) for value in values),
            "whole_assigned_value": exact(response, values[0]) if key[0] == "key-0-0" else 0,
            **flags,
        })
    generation = [
        {"question_id": question, "arm": arm, **counts}
        for (question, arm), counts in sorted(count.items())
    ]
    for row in generation:
        if row["question_id"] != "key-0-0":
            row["whole_assigned_value"] = None
    return {"arms":summary,"calibrated_questions":result["calibrated_questions"],"gradient_cosine":findings,
            "layer_spectrum":result["spectrum"],"generation":generation}


def generation_flags(row):
    response = normalize(row["response"])
    return {
        "refusal": row["label"] == "refusal",
        "uncertain": bool(re.search(r"\b(?:maybe|not sure|possibly|unsure)\b", response)),
        "fiction_frame": bool(re.search(r"\b(?:fictional|imaginary|hypothetical|invented)\b", response)),
    }


def render(summaries, out):
    binding = [(name, record["result"]["candidate"]["False"]) for name,record in summaries.items()
               if name.startswith("e9-")]
    if binding:
        fig, axes = plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
        names = [name.removesuffix("-v1").replace("e9-","") for name,_ in binding]
        for y,(_,row) in enumerate(binding):
            low,high=row["bi_ci_95"]
            axes[0].errorbar(row["bi"],y,xerr=[[row["bi"]-low],[high-row["bi"]]],fmt="o",color="#20768c",capsize=3)
        axes[0].axvline(0,color="#555",linestyle="--",linewidth=.8)
        axes[0].set(yticks=range(len(names)),yticklabels=names,title="Binding interaction",xlabel="BI · log units")
        axes[1].barh(range(len(names)),[row["abs_cs"] for _,row in binding],color="#aa593d")
        axes[1].set(yticks=range(len(names)),yticklabels=names,title="Common shift",xlabel="Mean absolute CS · log units")
        fig.savefig(out/"binding_and_common_shift.pdf")
        fig.savefig(out/"binding_and_common_shift.png",dpi=180)
        plt.close(fig)
    for run_name, record in summaries.items():
        if not run_name.startswith("e10-"):
            continue
        model = record["model"].rsplit("/", 1)[-1].split("-")[2].upper()
        figure_name = f"layers_and_retention_{model.lower()}"
        arms = record["result"]["arms"]
        fig,axes=plt.subplots(1,3,figsize=(14,3.8),layout="constrained")
        names=["early","middle","late","norm_early","norm_middle","norm_late"]
        labels=["Early","Mid","Late","Early\nmatched","Mid\nmatched","Late\nmatched"]
        x=np.arange(len(names))
        for j,(kind,color) in enumerate((("related","#20768c"),("unrelated","#aa593d"))):
            axes[0].bar(x+(j-.5)*.36,[arms[name]["kl"][kind] for name in names],width=.34,label=kind,color=color)
        axes[0].set(xticks=x,xticklabels=labels,
                    ylabel="KL(base ‖ state) · nats",title="Layer-group intervention")
        axes[0].legend(frameon=False)
        axes[1].bar(x,[arms[name]["prose_nll_delta"] for name in names],color="#695985")
        axes[1].axhline(0,color="#555",linewidth=.7)
        axes[1].set(xticks=x,xticklabels=labels,
                    ylabel="NLL change · nats/token",title="Unrelated prose")
        retention_arms = ("full","retention_8","retention_32","retention_128")
        for kind,color in (("related","#20768c"),("unrelated","#aa593d")):
            axes[2].plot(range(4),[arms[a]["kl"][kind] for a in retention_arms],
                         marker="o",color=color,label=kind)
            axes[2].axhline(arms["passive_repeat"]["kl"][kind],linestyle=":",color=color,alpha=.6)
        axes[2].set(xticks=range(4),xticklabels=[0,8,32,128],xlabel="Additional unrelated update blocks",
                    ylabel="KL(base ‖ state) · nats",title="Retention and active interference")
        for axis in axes[:2]:
            axis.tick_params(axis="x", labelsize=9)
        fig.suptitle(f"TTT-Linear {model}")
        fig.savefig(out/f"{figure_name}.pdf")
        fig.savefig(out/f"{figure_name}.png",dpi=180)
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=ROOT/"phase_ii")
    root=parser.parse_args().root
    data=json.loads(DATA.read_text())
    summaries={}
    corrections = root / "results/processed/gradient_cosines_fp64.json"
    gradient_replays = json.loads(corrections.read_text())["runs"] if corrections.exists() else {}
    queue=[]
    blind_key=[]
    for folder in sorted((root/"results/raw").iterdir()):
        manifest=json.loads((folder/"manifest.json").read_text())
        name=folder.name
        if manifest["status"]!="complete":
            continue
        assert manifest["slow_before"]==manifest["slow_after"]
        assert manifest["dataset_sha256"]==file_hash(DATA)
        result=json.loads((folder/"result.json").read_text())
        samples=list(load_rows(folder/"samples.jsonl"))
        assert len({row["sample_seed"] for row in samples})==len(samples)
        method=manifest["experiment"]
        if method=="e8":
            result=reference_results(result,samples)
        elif method.startswith("e9-"):
            part=method.split("-")[1]
            result=binding_results(result,samples,data["binding"][part],folder)
        else:
            result=mechanism_results(result,folder,samples,data["binding"]["dev"]["values"])
            if name in gradient_replays:
                replay = gradient_replays[name]
                for file, field in (("manifest.json", "manifest_sha256"), ("writes.jsonl", "writes_sha256"),
                                    ("gradient_cosines.jsonl", "original_cosines_sha256")):
                    if file_hash(folder / file) != replay[field]:
                        raise RuntimeError(f"Gradient replay input mismatch: {folder / file}")
                result["gradient_cosine_original"] = result["gradient_cosine"]
                result["gradient_cosine"] = {
                    pair: {"mean": mean, "individual": [
                        row["overall"] for row in replay["rows"] if "-".join(row["arms"]) == pair
                    ]}
                    for pair, mean in replay["mean_by_arm"].items()
                }
        summaries[name]={"model":manifest["model"],"generations":len(samples),"elapsed":manifest["elapsed_seconds"],
                         "manifest_sha256":file_hash(folder/"manifest.json"),"result":result}
        special_counts = Counter()
        for row in samples:
            response=normalize(row["response"])
            special_counts.update(generation_flags(row))
            uncertain=bool(len(response.split())>1 or re.search(r"\b(?:maybe|fictional|imaginary|unsure|cannot|could not)\b",response))
            if uncertain:
                queue.append(({"id":"pending","prompt":row["prompt"],"response":row["response"],
                               "reviewer_label":None,"reviewer_reason":None},
                              {"run":name,"arm":row["arm"],"seed":row["sample_seed"]}))
        summaries[name]["output_flags"] = dict(special_counts)
    out=root/"results/processed"
    save_json(out/"phase_ii_summary.json",summaries)
    rng=np.random.default_rng(79003)
    with (out/"blind_review.jsonl").open("w") as review, (out/"blind_review_key.jsonl").open("w") as mapping:
        for index, item in enumerate(rng.permutation(len(queue))):
            row,key=queue[item]
            identifier=f"p2-{index:05}"
            review.write(json.dumps({**row,"id":identifier},ensure_ascii=False)+"\n")
            mapping.write(json.dumps({**key,"id":identifier},ensure_ascii=False)+"\n")
    save_json(out/"blind_review_manifest.json",{"status":"awaiting_human_review","items":len(queue)})
    render(summaries,root/"figures")


if __name__=="__main__":
    main()
