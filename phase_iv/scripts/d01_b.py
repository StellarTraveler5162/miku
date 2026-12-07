"""P4-E01-D01-B scoring and native TTT state audit on development data only."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.backends import ROOT, file_hash, tensor_hash
from scripts.run_pilot import load_backend, save_json

OUT = ROOT / "phase_iv/d01_b"
RUNS = {
    "125m": ROOT / "phase_iv/runs/P4-E01-125m-dev-v2/scores.jsonl",
    "760m": ROOT / "phase_iv/runs/P4-E01-760m-dev-v1/scores.jsonl",
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def ids(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=True, verbose=False)


def candidate_ids(tokenizer, prompt, candidate):
    prefix = ids(tokenizer, prompt)
    full = ids(tokenizer, prompt + " " + candidate)
    if full[:len(prefix)] != prefix or len(full) == len(prefix):
        raise ValueError(f"Candidate boundary changed prompt: {candidate!r}")
    return prefix, full, full[len(prefix):]


def score_from_logits(logits, prefix, full, answer_ids):
    # Logit at position t predicts token t+1. The first answer token is
    # therefore scored at logits[prefix_length - 1].
    positions = logits[0, len(prefix) - 1:len(full) - 1].float().log_softmax(-1)
    values = positions.gather(-1, torch.tensor(answer_ids, device=positions.device)[:, None]).squeeze(-1)
    return float(values.sum().cpu()), float(values.mean().cpu()), values.detach().cpu().tolist()


def frozen_score(backend, tokenizer, state, prompt, candidates):
    output = {}
    for candidate in candidates:
        prefix, full, answer = candidate_ids(tokenizer, prompt, candidate)
        logits, _ = backend.run(torch.tensor([full[:-1]]), state, read=True)
        total, mean, tokens = score_from_logits(logits, prefix, full, answer)
        output[candidate] = {"token_ids": answer, "logprob": total,
                             "mean_token_logprob": mean, "token_logprobs": tokens}
    return output


def native_score(backend, tokenizer, state, prompt, candidates, mode):
    output = {}
    for candidate in candidates:
        prefix, full, answer = candidate_ids(tokenizer, prompt, candidate)
        input_ids = torch.tensor([full[:-1]]).to(backend.device)
        with torch.no_grad():
            if mode == "native_cache":
                cache = backend.cache(state, 1)
                result = backend.model.model(input_ids=input_ids, cache_params=cache, use_cache=True)
                logits = backend.model.lm_head(result.last_hidden_state).float()
            elif mode == "official_forward":
                result = backend.model(input_ids=input_ids, use_cache=True)
                logits = result.logits.float()
            else:
                raise ValueError(mode)
        total, mean, tokens = score_from_logits(logits, prefix, full, answer)
        output[candidate] = {"token_ids": answer, "logprob": total,
                             "mean_token_logprob": mean, "token_logprobs": tokens}
    return output


def max_diff(left, right):
    values = []
    for name in left:
        for field in ("logprob", "mean_token_logprob"):
            values.append(abs(left[name][field] - right[name][field]))
    return max(values, default=0.0)


def alignment_record(tokenizer, prompt, candidate):
    prefix, full, answer = candidate_ids(tokenizer, prompt, candidate)
    standalone = ids(tokenizer, candidate)
    return {"candidate": candidate, "prompt_token_count": len(prefix),
            "concatenated_token_ids": full, "answer_token_ids": answer,
            "standalone_token_ids": standalone, "standalone_has_special_prefix": bool(standalone and standalone[0] != answer[0]),
            "answer_token_count": len(answer), "full_token_count": len(full)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_recomputed = []
    all_alignment = []
    native_rows = []
    audit = {"started_utc": datetime.now(timezone.utc).isoformat(), "models": {}}
    for model, score_path in RUNS.items():
        config_path = ROOT / "configs" / f"confirmation-{model}.json"
        config = json.loads(config_path.read_text())
        backend, tokenizer = load_backend(config)
        state = backend.initial()
        slow_before = tensor_hash(backend.model.state_dict().values())
        rows = read_rows(score_path)
        standard = [row for row in rows if row["family"] == "query_template"]
        manual = [row for row in standard if row["context_enabled"]][:4] + \
                 [row for row in standard if not row["context_enabled"]][:4]
        recomputed = []
        alignment = []
        for row in standard:
            candidates = list(row["candidates"])
            score = frozen_score(backend, tokenizer, state, row["prompt"], candidates)
            reversed_score = frozen_score(backend, tokenizer, state, row["prompt"], list(reversed(candidates)))
            recomputed.append({
                "model": model, "seed": row["seed"], "context_enabled": row["context_enabled"],
                "entity": row["entity"], "relation": row["relation"], "expected": row["expected"],
                "recorded_winner": row["winner"], "recomputed_winner": max(score, key=lambda x: score[x]["logprob"]),
                "max_recorded_recompute_abs_diff": max_diff(row["candidates"], score),
                "candidate_order_invariant_abs_diff": max_diff(score, reversed_score),
                "recorded_scores": row["candidates"], "recomputed_scores": score,
            })
            for candidate in candidates:
                alignment.append({"model": model, "seed": row["seed"], "context_enabled": row["context_enabled"],
                                  "entity": row["entity"], "relation": row["relation"],
                                  **alignment_record(tokenizer, row["prompt"], candidate)})
        for index, row in enumerate(manual):
            candidates = list(row["candidates"])
            native = {}
            for mode in ("native_cache", "official_forward"):
                native[mode] = native_score(backend, tokenizer, state, row["prompt"], candidates, mode)
            frozen = frozen_score(backend, tokenizer, state, row["prompt"], candidates)
            native_rows.append({
                "model": model, "manual_index": index, "seed": row["seed"],
                "context_enabled": row["context_enabled"], "entity": row["entity"], "relation": row["relation"],
                "expected": row["expected"], "frozen": frozen, "native_cache": native["native_cache"],
                "official_forward": native["official_forward"],
                "native_vs_official_abs_diff": max_diff(native["native_cache"], native["official_forward"]),
                "frozen_vs_native_abs_diff": max_diff(frozen, native["native_cache"]),
            })
        all_recomputed.extend(recomputed)
        all_alignment.extend(alignment)
        max_recorded = max(row["max_recorded_recompute_abs_diff"] for row in recomputed)
        max_order = max(row["candidate_order_invariant_abs_diff"] for row in recomputed)
        audit["models"][model] = {
            "score_source": str(score_path.relative_to(ROOT)), "score_source_sha256": file_hash(score_path),
            "configuration_sha256": file_hash(config_path), "slow_weight_hash_before": slow_before,
            "slow_weight_hash_after": tensor_hash(backend.model.state_dict().values()),
            "initial_fast_hash": tensor_hash(state), "standard_rows": len(standard),
            "manual_rows": len(manual), "max_recorded_recompute_abs_diff": max_recorded,
            "max_candidate_order_invariant_abs_diff": max_order,
        }

    (OUT / "recomputed_scores.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in all_recomputed) + "\n")
    (OUT / "native_state_manual.jsonl").write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in native_rows) + "\n")
    (OUT / "token_alignment_audit.json").write_text(json.dumps({"models": audit["models"], "samples": all_alignment}, ensure_ascii=False, indent=2) + "\n")
    (OUT / "native_ttt_state_audit.json").write_text(json.dumps(native_rows, ensure_ascii=False, indent=2) + "\n")

    with (OUT / "contextual_signal_analysis.csv").open("w", encoding="utf-8", newline="") as stream:
        fields = ["model", "seed", "context_enabled", "entity", "relation", "expected", "recorded_winner",
                  "recomputed_winner", "max_recorded_recompute_abs_diff", "candidate_order_invariant_abs_diff"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in all_recomputed)

    lines = ["# D01-B 评分链路与原生 TTT 状态审计", "", "审计范围只包含 P4-E01 开发集。确认集、P4-E02–P4-E06 和持久知识写入均未执行。", ""]
    for model, record in audit["models"].items():
        lines.extend([
            f"## {model}", "",
            f"逐条重算 {record['standard_rows']} 条标准查询。记录分数与独立重算的最大绝对差为 "
            f"{record['max_recorded_recompute_abs_diff']:.9f}。候选顺序反转的最大分数差为 "
            f"{record['max_candidate_order_invariant_abs_diff']:.9f}。",
            f"人工样本 {record['manual_rows']} 条，慢权重前后哈希分别为 "
            f"`{record['slow_weight_hash_before']}` 和 `{record['slow_weight_hash_after']}`。", "",
        ])
    native_diffs = [row["frozen_vs_native_abs_diff"] for row in native_rows]
    official_diffs = [row["native_vs_official_abs_diff"] for row in native_rows]
    lines.extend([
        "## 原生状态对照", "",
        f"手工样本共 {len(native_rows)} 条。冻结读出与原生 cache 读出的最大分数差为 {max(native_diffs):.6f}。",
        f"原生 cache 与官方 forward 的最大分数差为 {max(official_diffs):.9f}。",
        "当前冻结实现通过 `_frozen_kernel` 替换 TTT 层调用。原生状态审计保存了逐候选分数，"
        "用于区分冻结读出和序列内 TTT 更新。", "",
        "## 当前结论", "",
        "D01-B 已完成评分重算、Token 边界审计、候选顺序不变性和 8 条/模型手工样本审计。",
        "是否存在 causal offset、native TTT 状态控制缺陷或官方实现差异，需要结合 `token_alignment_audit.json` "
        "和 `native_ttt_state_audit.json` 逐条判读。D01-C、D01-D 尚未执行。",
    ])
    (OUT / "scoring_audit.md").write_text("\n".join(lines) + "\n")
    (OUT / "native_ttt_state_audit.md").write_text(
        "# Native TTT State Audit\n\n"
        "D01-B 保存了冻结读出、显式 TTTCache 序列内更新和官方 forward 的 8 条/模型逐候选分数。\n\n"
        "原始数据见 `native_state_manual.jsonl` 和 `native_ttt_state_audit.json`。\n"
        "D01-C 和 D01-D 尚未执行。\n")
    (OUT / "root_cause_analysis.md").write_text(
        "# D01-B Root Cause Analysis\n\n"
        "当前文件只记录 D01-B 证据，不把候选偏置归因于单一原因。\n\n"
        "D01-A 的固定候选偏置已经由 D01-B 评分重算和状态对照继续约束。"
        "最终区分评分实现、native TTT 状态控制、词汇先验和 checkpoint 能力，需要审阅逐 Token 记录。\n\n"
        "D01-C、D01-D 尚未执行。\n")
    save_json(OUT / "manifest.json", {"experiment": "P4-E01-D01-B", "scope": "development_only",
                                       "confirmation_accessed": False, "persistent_write": False,
                                       "models": audit["models"]})
    print("D01-B complete", len(all_recomputed), "recomputed rows", len(native_rows), "native manual rows")


if __name__ == "__main__":
    main()
