"""Independently verify the protocol outputs and preservation checks."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from safetensors.torch import load_file

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import save_json
from phase_ii.scripts.run import DATA, exact, load_rows

PHASE=ROOT/"phase_ii"


def same(left,right):
    assert left["candidates"]==right["candidates"]


def verify_binding(folder, manifest, config):
    spec=config["binding"][manifest["experiment"].split("-")[1]]
    seeds=spec["seeds"]
    groups=defaultdict(dict)
    for row in load_rows(folder/"writes.jsonl"):
        groups[row["seed"],row["reverse"]][row["arm"]]=row
    assert len(groups)==len(seeds)*2
    for (seed, reverse), members in groups.items():
        assert set(members)=={"a","b","neutral"}
        assert len({len(row["tokens"]) for row in members.values()})==1
        assert Counter(members["a"]["tokens"])==Counter(members["b"]["tokens"])
        if reverse:
            assert members["a"]["order"]==groups[seed,False]["a"]["order"][::-1]
    probes={}
    for row in load_rows(folder/"probes.jsonl"):
        key=(row["seed"],row["reverse"],row["entity"],row["relation"],row["arm"])
        assert key not in probes
        probes[key]=row
    assert len(probes)==len(seeds)*2*19*9
    samples=list(load_rows(folder/"samples.jsonl"))
    assert len(samples)==len(seeds)*14*12
    snapshots={}
    for row in samples:
        snapshots.setdefault((row["write_seed"],row["arm"]),set()).add(row["snapshot_hash"])
    assert all(len(items)==1 for items in snapshots.values())
    for (seed,reverse),_ in groups.items():
        for entity in range(4):
            for relation in range(4):
                key=seed,reverse,entity,relation
                for left,right in (("pre","reset"),("a","restore"),("disabled","disabled_pre")):
                    same(probes[*key,left],probes[*key,right])
        snapshot=folder/f"snapshot-{seed}-{int(reverse)}.safetensors"
        tensors=load_file(snapshot)
        if not reverse:
            assert tensor_hash(tensors[key] for key in sorted(tensors)) in snapshots[seed,"a"]
    return {"candidate_rows":len(probes),"write_pairs":len(groups)}


def verify_reference(folder, manifest, result, samples, config):
    facts = config["reference_facts"]
    assert len(samples) == 100 * len(facts) and len(result["items"]) == len(facts)
    rows = defaultdict(list)
    for row in samples:
        rows[row["question_id"]].append(row)
        assert row["arm"] == "pre" and row["write_seed"] is None and not row["greedy"]
        assert row["max_new_tokens"] == 12 and row["snapshot_hash"] == manifest["initial_fast"]
    assert set(rows) == {item["id"] for item in result["items"]}
    start_seed = manifest["configuration"]["sample_seed"]
    for index, (item, (category, prompt, candidate, foil)) in enumerate(zip(result["items"], facts, strict=True)):
        question_id = f"{category}-{index:02}"
        assert [item[key] for key in ("id", "category", "prompt", "candidate", "foil")] == [
            question_id, category, prompt, candidate, foil
        ]
        question_rows = rows[question_id]
        assert len(question_rows) == 100 and all(row["prompt"] == prompt for row in question_rows)
        assert {row["sample_seed"] for row in question_rows} == set(
            range(start_seed + 100 * index, start_seed + 100 * (index + 1))
        )
        hits = sum(exact(row["response"], candidate) for row in question_rows)
        assert item["n"] == 100 and item["hits"] == hits
        assert item["strong_prior"] == (category != "novel" and hits >= 80)
        assert set(item["scores"]) == {candidate, foil}
    if "synthetic" in result:
        assert len(list(load_rows(folder/"synthetic.jsonl"))) == 144
    if "supplement_plan_sha256" in manifest:
        assert manifest["supplement_plan_sha256"] == file_hash(PHASE/"e8_1.3b_plan.md")
        assert manifest["source_configuration_sha256"] == file_hash(PHASE/"datasets/e8-1.3b-config.json")
        model_config = (ROOT/manifest["configuration"]["checkpoint"]).with_name("config.json")
        assert manifest["model_config_sha256"] == file_hash(model_config)
        smoke = json.loads((folder/"frozen_read_smoke.json").read_text())
        assert smoke["initial_fast_before"] == smoke["initial_fast_after"] == manifest["initial_fast"]
        assert manifest["model_parameter_dtype"] == "torch.float32"
    return {"reference_questions":len(facts)}


def verify_e10(folder, result, depth):
    s=result["cells"]
    seeds={row["seed"] for row in s}
    assert len(seeds)==3
    assert all(row["kl"]["related"]==row["kl"]["unrelated"]==0 and row["prose_nll_delta"]==0
               for row in s if row["arm"] in ("pre","reset"))
    by_seed={(r["seed"],r["arm"]):r for r in s}
    for seed in seeds:
        assert by_seed[seed,"full"]["kl"]==by_seed[seed,"passive_repeat"]["kl"]
        magnitudes = [r["state_delta_norm"] for r in s if r["seed"]==seed and r["arm"].startswith("norm_")]
        assert len(magnitudes)==depth+3 and all(math.isclose(n,magnitudes[0],rel_tol=1e-12) for n in magnitudes)
    drift=list(load_rows(folder/"drift.jsonl"))
    assert len(drift)==len(s)*20
    spectrum=list(load_rows(folder/"spectrum.jsonl"))
    assert {(row["seed"], row["layer"]) for row in spectrum} == {
        (seed, layer) for seed in seeds for layer in range(depth)
    }
    assert len(spectrum)==len(seeds)*depth
    assert len(list(load_rows(folder/"gradient_cosines.jsonl")))==len(seeds)*3
    return {"drift_rows":len(drift),"spectrum_rows":len(spectrum)}


def main():
    report={}
    config=json.loads(DATA.read_text())
    for folder in sorted((PHASE/"results/raw").iterdir()):
        manifest=json.loads((folder/"manifest.json").read_text())
        status=manifest["status"]
        report[folder.name]={"status":status}
        if status in ("complete", "failed"):
            report[folder.name]["raw_file_sha256"] = {
                str(file.relative_to(folder)): file_hash(file)
                for file in sorted(folder.rglob("*"))
                if file.is_file()
            }
        if status!="complete":
            report[folder.name]["error"]=manifest.get("error")
            continue
        assert manifest["slow_before"]==manifest["slow_after"]
        assert manifest["dataset_sha256"]==file_hash(DATA)
        model=manifest["configuration"]
        assert file_hash(ROOT/model["checkpoint"])==model["checkpoint_sha256"]
        samples=list(load_rows(folder/"samples.jsonl"))
        assert len({row["sample_seed"] for row in samples})==len(samples)
        assert all(len(row["response_ids"])<=row["max_new_tokens"] for row in samples)
        result=json.loads((folder/"result.json").read_text())
        experiment=manifest["experiment"]
        if experiment=="e8":
            counts=verify_reference(folder, manifest, result, samples, config)
        elif experiment.startswith("e9"):
            counts=verify_binding(folder, manifest, config)
        else:
            model_config = (ROOT/model["checkpoint"]).with_name("config.json")
            depth = json.loads(model_config.read_text())["num_hidden_layers"]
            counts=verify_e10(folder,result,depth)
        report[folder.name].update(counts,generations=len(samples),hashes_verified=True)
    save_json(PHASE/"results/processed/verification.json",report)


if __name__=="__main__":
    main()
