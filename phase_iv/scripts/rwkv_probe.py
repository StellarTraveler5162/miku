"""S02 step 0 (probe, < 10 min): load RWKV-7 2.9B, report the cache object structure and tokenization of the
v4 vocabulary. Writes phase_iv/runs/S02-probe-<tag>/probe.json. No scoring, no writes beyond the model's own cache."""
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]


def describe(obj, depth=0, seen=None):
    seen = seen or set()
    if id(obj) in seen or depth > 4:
        return "..."
    seen.add(id(obj))
    if torch.is_tensor(obj):
        return {"tensor": list(obj.shape), "dtype": str(obj.dtype)}
    if isinstance(obj, (list, tuple)):
        return [describe(x, depth + 1, seen) for x in obj[:3]] + ([f"... {len(obj)} items"] if len(obj) > 3 else [])
    if isinstance(obj, dict):
        return {str(k): describe(v, depth + 1, seen) for k, v in list(obj.items())[:8]}
    if hasattr(obj, "__dict__"):
        return {"type": type(obj).__name__, **{k: describe(v, depth + 1, seen) for k, v in vars(obj).items()}}
    return repr(obj)[:80]


def main(tag):
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = ROOT / "phase_iv/runs" / f"S02-probe-{tag}"
    out.mkdir(parents=True, exist_ok=True)
    folder = ROOT / "weights/rwkv7-2.9b"
    tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, local_files_only=True,
                                                 torch_dtype=torch.float32).cuda().eval()
    vocab = json.loads((ROOT / "phase_iv/benchmark_v4_vocab.json").read_text())["dev"]
    report = {"transformers": transformers.__version__, "torch": torch.__version__,
              "config": {k: v for k, v in model.config.to_dict().items() if isinstance(v, (int, float, str, bool))},
              "bos": tok.bos_token_id, "tokenization": {}}
    for word in vocab["values"] + [vocab["example_value"]] + vocab["entities"] + [vocab["example_entity"]]:
        for frame in (f"Answer: {vocab['entities'][0]} has a", "Question: What does", "Sam has a"):
            a, b = tok.encode(frame), tok.encode(frame + " " + word)
            report["tokenization"][f"{frame}|{word}"] = {"prefix_ok": b[:len(a)] == a, "added": len(b) - len(a)}
    ids = torch.tensor([tok.encode("Luke has a medal.\nQuestion: What does Luke have?\nAnswer: Luke has a")]).cuda()
    cache_cls = type(model(ids[:, :2], use_cache=True).state)

    def snapshot(cache):
        return [tuple(t.detach().clone() for t in cache.read(i)) for i in range(model.config.num_hidden_layers)]

    def inject(snap, zero_shift=False):
        cache = cache_cls(model.config, batch_size=1, device=ids.device, dtype=model.dtype)
        for i, (att, ffn, wkv) in enumerate(snap):
            if zero_shift:
                att, ffn = torch.zeros_like(att), torch.zeros_like(ffn)
            cache.write(i, att.clone(), ffn.clone(), wkv.clone())
        return cache

    with torch.no_grad():
        full = model(ids, use_cache=True)
        report["cache_type"] = type(full.state).__name__
        report["cache_layer0"] = describe(list(full.state.read(0)))
        report["layers"] = model.config.num_hidden_layers
        split = ids.shape[1] - 5
        first = model(ids[:, :split], use_cache=True)
        snap = snapshot(first.state)
        second = model(ids[:, split:], state=inject(snap), use_cache=True)
        report["inject_vs_full_max_abs_logit_diff"] = float((full.logits[0, -1] - second.logits[0, -1]).abs().max())
        again = model(ids[:, split:], state=inject(snap), use_cache=True)
        report["inject_repeat_bitwise_equal"] = bool(torch.equal(second.logits, again.logits))
        zs = model(ids[:, split:], state=inject(snap, zero_shift=True), use_cache=True)
        report["zero_shift_vs_full_max_abs_logit_diff"] = float((full.logits[0, -1] - zs.logits[0, -1]).abs().max())
        report["zero_shift_same_argmax"] = bool(full.logits[0, -1].argmax() == zs.logits[0, -1].argmax())
    (out / "probe.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: report[k] for k in ("transformers", "cache_type", "inject_vs_full_max_abs_logit_diff", "inject_repeat_bitwise_equal", "zero_shift_vs_full_max_abs_logit_diff", "zero_shift_same_argmax")}))
    print("non-single-token:", [k for k, v in report["tokenization"].items() if not v["prefix_ok"] or v["added"] != 1])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "gpu-v1")
