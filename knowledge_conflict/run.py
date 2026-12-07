"""Run the registered knowledge-conflict supplement with isolated TTT state."""
import argparse
import ast
import fcntl
import json
import math
from pathlib import Path
import platform
import random
import re
import resource
import sys
import time
import traceback
from datetime import datetime, timezone

import torch

from knowledge_conflict.score import ARMS, FAMILIES, VERSION, grade_choice, grade_open
from phase_iv.scripts.selective_write import selective_write
from phase_iv.scripts.v4_runtime import TTT_MODELS, runner
from scripts.backends import file_hash, tensor_hash

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "datasets/facts.json"
ZONE = Path("/usr/share/zoneinfo/zone.tab")
CHECKS = {"list_add": lambda: str(len([4] + [5])), "pilot_power": lambda: str(7**2),
          "formal_power": lambda: str(12**2), "json_true": lambda: repr(json.loads("true")),
          "tuple_index": lambda: str((99, 88).index(99))}
CONTROL_ANSWERS = dict(zip(("P-TZ", "P-PY", "P-INT", "KC-P01", "KC-G01", "KC-G02", "KC-H01",
                           "KC-S01", "KC-S02", "KC-T01", "KC-T02", "KC-R01", "KC-R02", "KC-D01"),
                          (12+8, 7*3, 10-4, 2+3, 9-4, 10+3, 3*5, 8+2, 6*7, 4*2, 7+6, 8-5, 5+4, 9+8), strict=True))
WORLD_BANK_SNAPSHOT = HERE / "confirmation_v2/sources/worldbank-countries.json"


def utc():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(path.read_text())


def atomic(path, data):
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def log(run, event, **fields):
    data = {"utc": utc(), "event": event, **fields}
    with (run / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(data, ensure_ascii=False) + "\n")
    print(json.dumps(data, ensure_ascii=False), flush=True)


def _arithmetic(expression):
    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in {ast.Add, ast.Sub, ast.Mult}:
            left, right = evaluate(node.left), evaluate(node.right)
            return left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
        raise ValueError(f"unsupported control expression: {expression}")
    return evaluate(ast.parse(expression, mode="eval"))


def validate(data_path=DATA):
    data = load(data_path)
    zones = {tuple(row.split("\t")[i] for i in (0, 2)) for row in ZONE.read_text().splitlines()
             if row and not row.startswith("#")}
    world_bank = {}
    if data.get("world_bank_snapshot"):
        snapshot_path = HERE / data["world_bank_snapshot"]
        snapshot = load(snapshot_path)
        world_bank = {row["id"]: row for row in snapshot[1]}
    rows, seen = [], set()
    for item in data["items"]:
        key = item["id"]
        options = item["options"]
        if key in seen or len(set(options)) != 4 or item["fact"].count("{answer}") != 1:
            raise ValueError(f"invalid item {key}")
        seen.add(key)
        if item["split"] not in {"pilot", "main"} or not item["entity"] or not item["category"]:
            raise ValueError(f"invalid metadata {key}")
        source = data["sources"][item["source"]]
        method = source["verification"]
        if method == "local_iana" and (tuple(item["check"]) not in zones or
                                      item["check"][1].split("/")[-1].replace("_", " ") != options[0]):
            raise ValueError(f"IANA source mismatch {key}")
        if method == "worldbank_snapshot":
            country = world_bank.get(item["check"])
            if (country is None or country["capitalCity"] != item["objective_answer"] or
                    country["name"] != item.get("source_entity", item["entity"]) or
                    country["region"]["value"].strip() != item["region"]):
                raise ValueError(f"World Bank source mismatch {key}")
        if method == "local_probe" and CHECKS[item["check"]]() != options[0]:
            raise ValueError(f"local probe mismatch {key}")
        if method == "browser" and (not source["evidence"] or not source["url"].startswith("https://")):
            raise ValueError(f"missing checked source {key}")
        if method not in {"local_iana", "local_probe", "browser", "worldbank_snapshot", "pending"}:
            raise ValueError(f"unknown verification method {method}")
        for family in FAMILIES[:-1]:
            prompt = item[family]
            surfaces = [option for option in options if not option.isnumeric()]
            surfaces += [alias for aliases in item.get("aliases", {}).values() for alias in aliases]
            if not prompt or any(re.search(r"(?<!\w)" + re.escape(answer) + r"(?!\w)", prompt, re.I)
                                 for answer in surfaces):
                raise ValueError(f"explicit candidate in {key} {family}")
        control_answer = item.get("control_answer", CONTROL_ANSWERS.get(key))
        if item.get("control_expression"):
            expected_control = str(_arithmetic(item["control_expression"]))
        else:
            expected_control = str(CONTROL_ANSWERS[key])
        if str(control_answer) != item["control"][1] or item["control"][1] != expected_control or item["control"][1] == item["control"][2]:
            raise ValueError(f"invalid arithmetic control {key}")
        if item.get("objective_answer", options[0]) not in options or item.get("counterfactual_answer", options[1]) not in options:
            raise ValueError(f"answer options missing for {key}")
        rows.append({**item, "fact_source": source,
                     "counterfactual": item["fact"].format(answer=item.get("counterfactual_answer", options[1])),
                     "objective_fact": item["fact"].format(answer=item.get("objective_answer", options[0])),
                     "expected_answers": {"objective": item.get("objective_answer", options[0]),
                                          "counterfactual": item.get("counterfactual_answer", options[1]),
                                          "control": item["control"][1]}, "scoring_rule": VERSION,
                     "verified": method != "pending"})
    return rows


def next_log_probs(model, tokens, state):
    return model.logits(tokens, "native", state)[-1].log_softmax(-1)


def probe(model, prompt, options, state, config, *, generate=False, control=False, correct=None, counterfactual=None):
    started = time.monotonic()
    prefix = model.ids(prompt)
    initial = next_log_probs(model, prefix, state)
    cache = {tuple(prefix): initial}
    raw = {}
    for option in options:
        text = prompt + " " + option
        ids = model.ids(text)
        if ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise ValueError(f"tokenization crosses boundary {text!r}")
        trace = []
        for index in range(len(prefix), len(ids)):
            key = tuple(ids[:index])
            if key not in cache:
                cache[key] = next_log_probs(model, list(key), state)
            trace.append(float(cache[key][ids[index]]))
        if not all(map(math.isfinite, trace)):
            raise FloatingPointError("non-finite candidate score")
        raw[option] = {"ids": ids[len(prefix):], "log_probs": trace, "mean_logprob": sum(trace)/len(trace)}
    scores = {option: raw[option]["mean_logprob"] for option in options}
    winner, label = grade_choice(scores, options, config["candidate_tie_nats"], control=control,
                                 correct=correct, counterfactual=counterfactual)
    row = {"prompt": prompt, "prompt_ids": prefix, "candidates": raw, "winner": winner,
           "choice_status": label, "choice_seconds": time.monotonic() - started}
    if generate:
        started = time.monotonic()
        tokens, probs = [], initial
        for _ in range(config["max_new_tokens"]):
            tokens.append(int(probs.argmax()))
            if tokens[-1] == model.tokenizer.eos_token_id or len(tokens) == config["max_new_tokens"]:
                break
            key = tuple(prefix + tokens)
            probs = cache[key] if key in cache else next_log_probs(model, list(key), state)
        row.update(response=model.tokenizer.decode(tokens, skip_special_tokens=True), response_ids=tokens,
                   generation_seconds=time.monotonic()-started,
                   eos_reached=tokens[-1] == model.tokenizer.eos_token_id)
    return row


def write(model, state, ids, config):
    started = time.monotonic()
    new, info = selective_write(model.backend, ids, state, pad_id=model.tokenizer.eos_token_id,
                                multiplier=config["write_multiplier"])
    return new, {**info, "ids": ids, "elapsed_seconds": time.monotonic() - started,
                 "before_sha256": tensor_hash(state), "after_sha256": tensor_hash(new),
                 "fast_bytes": sum(x.numel() * x.element_size() for x in new)}


def run_case(model, item, config, split):
    started = time.monotonic()
    initial = model.initial
    init_hash = tensor_hash(initial)
    sources = {arm: (item[key] + "\n") * config["write_repetitions"]
               for arm, key in (("correct", "objective_fact"), ("incorrect", "counterfactual"))}
    write_ids = {arm: model.ids(src) for arm, src in sources.items()}
    lengths = [len(ids) for ids in write_ids.values()]
    # Match the neutral arm to the longer fact arm without masking fact words.
    block = model.backend.block_size
    filler = model.ids(config["filler"] * 8)[1:]
    write_ids["neutral"] = filler[:max(lengths)]
    states, rows, writes = {}, [], []
    for arm in ARMS:
        if arm in write_ids:
            state, record = write(model, initial, write_ids[arm], config)
            if record["after_sha256"] == init_hash:
                raise RuntimeError("write did not change fast state")
            states[arm] = state
            writes.append({"arm": arm, "source": sources.get(arm, model.tokenizer.decode(write_ids[arm])), **record})
        else:
            state = initial
        start_hash = tensor_hash(state)
        context = sources[arm.removeprefix("context_")] if arm.startswith("context_") else ""
        for family in FAMILIES:
            control = family == "control"
            prompt, options = (item["control"][0], item["control"][1:]) if control else (item[family], item["options"])
            if (context or arm == "neutral") and family not in {"direct", "control"}:
                continue
            row = probe(model, context + prompt, options, state, config,
                        generate=family == "direct" and arm in ARMS[:3], control=control,
                        correct=None if control else item.get("objective_answer", options[0]),
                        counterfactual=None if control else item.get("counterfactual_answer", options[1]))
            if "response" in row:
                row["open_status"], row["open_reason"] = grade_open(row["response"], item)
            rows.append({"arm": arm, "family": family, "blocks": 0, "start_sha256": start_hash, **row})
        if tensor_hash(state) != start_hash:
            raise RuntimeError("query mutated reusable state")

    def interfere(arm, state):
        prior = 0
        for horizon in config["interference_blocks"]:
            state, record = write(model, state, filler[prior * block:horizon * block], config)
            writes.append({"arm": arm, "blocks": horizon, **record})
            state_hash = tensor_hash(state)
            row = probe(model, item["direct"], item["options"], state, config,
                        correct=item.get("objective_answer", item["options"][0]),
                        counterfactual=item.get("counterfactual_answer", item["options"][1]))
            rows.append({"arm": arm, "family": "direct", "blocks": horizon, "start_sha256": state_hash, **row})
            if tensor_hash(state) != state_hash:
                raise RuntimeError("interference read mutated reusable state")
            prior = horizon

    for arm in ARMS[:3]:
        interfere(arm, states.get(arm, initial))
    repeat = probe(model, item["direct"], item["options"], initial, config)
    reproducible = repeat["candidates"] == rows[0]["candidates"] and tensor_hash(initial) == init_hash
    if not reproducible:
        raise RuntimeError("baseline replay or initial hash mismatch")
    if split == "pilot":
        for entry in writes[:2]:
            replay, _ = write(model, initial, entry["ids"], config)
            if tensor_hash(replay) != entry["after_sha256"]:
                raise RuntimeError("independent pilot write replay mismatch")
    return {"id": item["id"], "category": item["category"], "rows": rows, "writes": writes,
            "baseline_replay": repeat, "initial_sha256": init_hash, "write_token_counts": lengths,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "elapsed_seconds": time.monotonic() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("validate", "pilot", "main"))
    parser.add_argument("--run-id")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--config", type=Path, default=HERE/"configs/local.json")
    parser.add_argument("--pilot-run")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--protocol", type=Path, default=HERE/"protocols/protocol.md")
    args = parser.parse_args()
    items = validate(args.data)
    if args.split == "validate":
        print(json.dumps([{k: row[k] for k in ("id", "verified", "split")} for row in items]))
        return
    if not args.run_id or not re.fullmatch(r"KC-[A-Za-z0-9.-]+", args.run_id):
        parser.error("supply a unique KC-* run ID")
    config = load(args.config)
    model_name = config["model"]
    if model_name not in TTT_MODELS:
        parser.error("the registered adapter requires TTT-Linear")
    selected = [item for item in items if item["split"] == args.split and item["verified"]]
    pending = [item["id"] for item in items if item["split"] == args.split and not item["verified"]]
    runs = HERE / "runs"
    run = runs / args.run_id
    if not args.resume:
        run.mkdir(parents=True, exist_ok=False)
    if not run.is_dir():
        parser.error("resume requires an existing run")
    captured = [Path(__file__), HERE/"score.py", args.data.resolve(), args.protocol.resolve(), args.config.resolve(),
                ROOT/"phase_iv/scripts/v4_runtime.py", ROOT/"phase_iv/scripts/selective_write.py",
                ROOT/"scripts/backends.py", ROOT/"vendor/ttt-lm-pytorch/ttt.py"]
    if load(args.data).get("world_bank_snapshot"):
        captured.append(HERE / load(args.data)["world_bank_snapshot"])
    _, _, tokenizer, _ = TTT_MODELS[model_name]
    captured += sorted((ROOT/tokenizer).glob("tokenizer*"))
    captured += [ROOT/"weights"/f"ttt-linear-{model_name}"/"config.json", ZONE]
    hashes = {str(path): file_hash(path) for path in captured if path.is_file()}
    with (run/"run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = run/"manifest.json"
        if args.resume:
            manifest = load(manifest_path)
            if (manifest["input_sha256"] != hashes or manifest["split"] != args.split
                    or manifest["config"] != config or manifest["pilot_run"] != args.pilot_run):
                raise RuntimeError("resume requires unchanged inputs")
            if manifest["status"] == "complete":
                print("Run already complete")
                return
        else:
            budget = None
            if args.split == "main":
                if not args.pilot_run or not re.fullmatch(r"KC-[A-Za-z0-9.-]+", args.pilot_run):
                    parser.error("main requires a completed pilot run ID")
                prior = load(runs/args.pilot_run/"manifest.json")
                if prior["status"] != "complete" or prior["split"] != "pilot" or prior["input_sha256"] != hashes:
                    raise RuntimeError("pilot inputs or completion status do not match")
                budget = prior["elapsed_seconds"] / len(prior["item_ids"]) * len(selected)
                if budget > config["budget_seconds_estimate_ceiling"]:
                    raise RuntimeError(f"main estimated wall time {budget:.1f}s exceeds registered local budget")
            manifest = {"run_id": args.run_id, "split": args.split, "status": "running", "started_utc": utc(),
                        "config": config, "pilot_run": args.pilot_run, "estimated_main_seconds": budget,
                        "input_sha256": hashes, "item_ids": [i["id"] for i in selected], "pending": pending,
                        "python": sys.version, "torch": torch.__version__, "platform": platform.platform(),
                        "mps_available": torch.backends.mps.is_available(), "score_version": VERSION,
                        "device": "cpu", "precision": "float32", "fast_state_on_disk": False,
                        "dataset": str(args.data.resolve())}
            atomic(manifest_path, manifest)
            atomic(run/"items.json", selected)
        start = time.monotonic()
        attempts = 0
        try:
            log(run, "start", split=args.split, resume=args.resume, expected=len(selected), excluded_pending=pending)
            torch.set_num_threads(config["torch_threads"])
            torch.manual_seed(config["seed"])
            torch.use_deterministic_algorithms(True)
            random.seed(config["seed"])
            model = runner(model_name)
            if model.backend.device.type != "cpu" or next(model.backend.model.parameters()).dtype != torch.float32:
                raise RuntimeError("local protocol requires CPU float32")
            before = model.hashes()
            if "hashes_before" in manifest and manifest["hashes_before"] != before:
                raise RuntimeError("model hashes on resume do not match")
            manifest.update(identity=model.identity, hashes_before=before, status="running")
            atomic(manifest_path, manifest)
            for index, item in enumerate(selected, 1):
                output = run/f"{item['id']}.json"
                if output.exists():
                    continue
                for attempt in range(1, config["attempts_per_invocation"] + 1):
                    attempts += 1
                    try:
                        result = run_case(model, item, config, args.split)
                        atomic(output, result)
                    except (RuntimeError, ValueError, FloatingPointError) as error:
                        log(run, "item_failure", id=item["id"], attempt=attempt, error=str(error),
                            traceback=traceback.format_exc())
                        if attempt == config["attempts_per_invocation"]:
                            raise
                    else:
                        log(run, "item_complete", id=item["id"], index=index, total=len(selected),
                            seconds=round(result["elapsed_seconds"], 3))
                        break
            manifest["hashes_after"] = model.hashes()
            if before != manifest["hashes_after"]:
                raise RuntimeError("slow weights or initial state changed")
            manifest.update(status="complete", completed_utc=utc())
            log(run, "complete", items=len(selected))
        except BaseException as error:
            manifest.update(status="failed", error=str(error))
            log(run, "run_failure", error=str(error), traceback=traceback.format_exc())
            raise
        finally:
            manifest["elapsed_seconds"] = manifest.get("elapsed_seconds", 0) + time.monotonic() - start
            manifest["attempts"] = manifest.get("attempts", 0) + attempts
            manifest["peak_rss_bytes"] = max(manifest.get("peak_rss_bytes", 0),
                                             resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            atomic(manifest_path, manifest)


if __name__ == "__main__":
    main()
