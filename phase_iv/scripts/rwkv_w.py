"""P4-E02-W04 (single fact) and P4-E02-W05 (two facts, sequential) on RWKV-7, plus adapter self-check.
Design: phase_iv/rwkv_w/design.md. Development split only; fast states in GPU memory only."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import torch

from phase_iv.scripts import single_fact, two_fact
from phase_iv.scripts.rwkv_write import RwkvLedger, RwkvState, max_diff, state_hash
from phase_iv.scripts.v4_runtime import candidate_scores, environment, fresh_run
from scripts.backends import ROOT, file_hash
from scripts.run_pilot import append, save_json

DESIGN = ROOT / "phase_iv/rwkv_w/design.md"
UNRELATED = ROOT / "phase_iv/datasets/w01_unrelated.json"
CONTROLS = ROOT / "datasets/calibration_controls.json"
PROTOCOLS = ("wkv", "full")


def score(r, prompt, cands, mode, state=None):
    s, _ = candidate_scores(r, prompt, cands, mode, state)
    return max(s, key=s.get), s


# ----------------------------------------------------------------------------------------------- self-check
def selfcheck(r, run):
    q = r.ids("Question: What does Luke have?\nAnswer: Luke has a")
    fact = r.ids("Jane has a radio.\nLuke has a medal.\n")
    res = {}
    res["zero_inject_vs_stateless"] = float((r.logits(q, "full", r.zero) - r.logits(q, "full")).abs().max())
    s, _ = r.write(fact)
    res["write_full_read_vs_context"] = float((r.logits(q, "full", s) - r.logits(fact + q, "full")[len(fact):]).abs().max())
    ones, _ = r.write(fact, token_mask=[1] * len(fact))
    res["mask_ones_vs_plain_wkv"] = max_diff(ones, s, slot=2)
    zeros, _ = r.write(fact, s, token_mask=[0] * len(fact))
    res["mask_zeros_wkv_unchanged"] = max_diff(zeros, s, slot=2)
    one_layer, _ = r.write(fact, s, commit_layers=[5])
    res["commit_other_layers_unchanged"] = max(max_diff([a], [b]) for k, (a, b) in enumerate(zip(one_layer, s)) if k != 5)
    _, info = r.write(fact)
    tau = min(n for n in info["wkv_delta_l2_by_layer"] if n > 0) / 2
    clipped, cinfo = r.write(fact, max_delta_norm=tau)
    res["clip_norm_rel_error"] = max(abs(float((c[2] - z[2]).double().norm()) - tau) / tau
                                     for c, z in zip(clipped, r.zero))
    ledger = RwkvLedger(r)
    ledger.write(r.ids("Jane has a radio.\n"), "b")
    ledger.write(r.ids("Luke has a medal.\n"), "a", wkv_only=True)
    res["replay_vs_state"] = max_diff(ledger.replay(), ledger.state)
    single = RwkvLedger(r)
    single.write(fact, "x")
    res["subtract_single_vs_zero"] = max_diff(single.subtract(0), r.zero)
    h = state_hash(s)
    for mode in PROTOCOLS:
        r.logits(q, mode, s)
    res["snapshot_unchanged_after_reads"] = h == state_hash(s)
    limits = {"zero_inject_vs_stateless": 1e-4, "write_full_read_vs_context": 1e-3, "mask_ones_vs_plain_wkv": 1e-3,
              "mask_zeros_wkv_unchanged": 0.0, "commit_other_layers_unchanged": 0.0, "clip_norm_rel_error": 1e-4,
              "replay_vs_state": 0.0, "subtract_single_vs_zero": 1e-5}
    res["passed"] = res["snapshot_unchanged_after_reads"] and all(res[k] <= v for k, v in limits.items())
    res["limits"] = limits
    save_json(run / "selfcheck.json", res)
    return res


# ----------------------------------------------------------------------------------------------- N readouts
class NProbe:
    def __init__(self, r):
        self.r = r
        self.prose = json.loads(UNRELATED.read_text())["prose"]
        self.controls = []
        for prompt, answers in json.loads(CONTROLS.read_text()):
            ids, full = r.ids(prompt), r.ids(prompt + " " + answers[0])
            if full[:len(ids)] == ids and len(full) > len(ids):
                self.controls.append((ids, full[len(ids)]))
        self.ref = self.profile("full", None)

    @torch.no_grad()
    def profile(self, mode, state):
        nll = []
        for text in self.prose:
            ids = self.r.ids(text)
            lp = self.r.logits(ids, mode, state)[:-1].log_softmax(-1)
            nll.append(float(-lp.gather(-1, torch.tensor(ids[1:])[:, None]).mean()))
        dists, top1, correct = [], [], 0
        for ids, target in self.controls:
            lp = self.r.logits(ids, mode, state)[-1].log_softmax(-1)
            dists.append(lp)
            top1.append(int(lp.argmax()))
            correct += top1[-1] == target
        return {"nll": nll, "dists": dists, "top1": top1, "correct": correct}

    def compare(self, mode, state):
        p, ref = self.profile(mode, state), self.ref
        kl = [float((a.exp() * (a - b)).sum()) for a, b in zip(ref["dists"], p["dists"])]
        return {"prose_nll_delta_mean": sum(x - y for x, y in zip(p["nll"], ref["nll"])) / len(p["nll"]),
                "control_kl_mean": sum(kl) / len(kl), "control_top1_changed": sum(a != b for a, b in zip(ref["top1"], p["top1"])),
                "control_correct": p["correct"], "control_correct_initial": ref["correct"], "controls": len(self.controls)}


# ----------------------------------------------------------------------------------------------- W04
def w04(r, run, limit):
    items = single_fact.build_items()
    items = items[:limit] if limit else items
    filler = json.loads(UNRELATED.read_text())["interference_filler"]
    nprobe = NProbe(r)
    rec = []
    n_rows = []
    for k, it in enumerate(items):
        ctx = r.ids(it["context"])
        s_fact, i1 = r.write(ctx)
        s_fill, i2 = r.write(r.ids(filler * 4)[:len(ctx)])
        append(run / "writes.jsonl", {"item": it["item"], "fact": i1, "filler": i2,
                                      "fact_sha256": state_hash(s_fact), "filler_sha256": state_hash(s_fill)})
        h = (state_hash(s_fact), state_hash(s_fill))
        conds = [("C0", it["query"], "full", None), ("C1", it["context"] + it["query"], "full", None),
                 ("C0_other", it["other_query"], "full", None), ("C1_other", it["context"] + it["other_query"], "full", None)]
        for p in PROTOCOLS:
            conds += [(f"C2_{p}", it["query"], p, s_fact), (f"C3_{p}", it["query"], p, s_fill),
                      (f"C5_other_{p}", it["other_query"], p, s_fact)]
        for name, prompt, mode, state in conds:
            win, s = score(r, prompt, it["candidates"], mode, state)
            x = {"condition": name, "item": it["item"], "target": it["target"], "winner": win, "hit": win == it["target"],
                 "scores": s}
            append(run / "scores.jsonl", x)
            rec.append(x)
        if k % 4 == 0:  # N on every 4th item (12 of 48), registered
            for p in PROTOCOLS:
                for label, st in (("C2", s_fact), ("C3", s_fill)):
                    row = {"condition": f"{label}_{p}", "item": it["item"], **nprobe.compare(p, st)}
                    append(run / "n_metrics.jsonl", row)
                    n_rows.append(row)
        if (state_hash(s_fact), state_hash(s_fill)) != h:
            raise RuntimeError("snapshot changed during reads")
    by = {}
    for x in rec:
        by.setdefault(x["condition"], {})[x["item"]] = x
    hits = {c: sum(x["hit"] for x in g.values()) for c, g in by.items()}
    n = len(by["C0"])
    out = {"n": n, "hits": hits, "rules": {}, "N": {}}
    for p in PROTOCOLS:
        agree = sum(by[f"C2_{p}"][i]["winner"] == by["C1"][i]["winner"] for i in by["C1"])
        void = hits["C0"] >= 20 or abs(hits[f"C2_{p}"] - hits[f"C3_{p}"]) <= 6
        out["rules"][p] = {"c2_c1_agreement": agree, "R1_prior_leak_void": hits["C0"] >= 20,
                           "R2_E_holds": hits[f"C2_{p}"] >= 36, "R5_E_void_unrelated_close": abs(hits[f"C2_{p}"] - hits[f"C3_{p}"]) <= 6,
                           "E_valid": hits[f"C2_{p}"] >= 36 and not void, "R3_reproduces_context": agree >= 0.9 * n}
        for label in ("C2", "C3"):
            rows = [x for x in n_rows if x["condition"] == f"{label}_{p}"]
            if rows:
                out["N"][f"{label}_{p}"] = {m: sum(x[m] for x in rows) / len(rows) for m in
                                            ("prose_nll_delta_mean", "control_kl_mean", "control_top1_changed", "control_correct")}
                out["N"][f"{label}_{p}"]["control_correct_initial"] = rows[0]["control_correct_initial"]
    return out


# ----------------------------------------------------------------------------------------------- W05
def w05(r, run, limit):
    items = two_fact.build_items()
    items = items[:limit] if limit else items
    filler = json.loads(UNRELATED.read_text())["interference_filler"]
    t = Counter()
    for it in items:
        ib, ia = r.ids(it["fact_b"]), r.ids(it["fact_a"])
        sb, _ = r.write(ib)
        for p in PROTOCOLS:
            w = p == "wkv"
            states = {"CB": sb,
                      "C2s": r.write(ia, sb, wkv_only=w)[0],
                      "C3": r.write(r.ids(filler * 2)[:len(ia)], sb, wkv_only=w)[0],
                      "C2j": r.write(r.ids(it["fact_b"] + it["fact_a"]))[0]}
            hs = {k: state_hash(v) for k, v in states.items()}
            for cond, st in states.items():
                for q, target, other in (("b", it["vb"], it["va"]), ("a", it["va"], it["vb"])):
                    win, s = score(r, it[f"query_{q}"], it["candidates"], p, st)
                    append(run / "scores.jsonl", {"protocol": p, "condition": cond, "unit": it["unit"], "query": q,
                                                  "target": target, "other": other, "winner": win, "scores": s})
                    t[f"{p}|{cond}_{q}_hit"] += win == target
                    t[f"{p}|{cond}_{q}_other"] += win == other
            if {k: state_hash(v) for k, v in states.items()} != hs:
                raise RuntimeError("snapshot changed during reads")
        for q, target, other in (("b", it["vb"], it["va"]), ("a", it["va"], it["vb"])):
            win, s = score(r, it["fact_b"] + it["fact_a"] + it[f"query_{q}"], it["candidates"], "full")
            append(run / "scores.jsonl", {"protocol": "context", "condition": "C1", "unit": it["unit"], "query": q,
                                          "target": target, "other": other, "winner": win, "scores": s})
            t[f"C1_{q}_hit"] += win == target
            t[f"C1_{q}_other"] += win == other
    n = len(items)
    out = {"n_per_query": n, "counts": dict(t), "rules": {}}
    for p in PROTOCOLS:
        g = lambda key: t.get(f"{p}|{key}", 0)
        void = g("CB_b_hit") < 36 * n / 48
        out["rules"][p] = {"single_write_unstable_void": void,
                           "E_latest_readable": g("C2s_a_hit") >= 36 * n / 48,
                           "B_retained_selective": g("C2s_b_hit") >= 36 * n / 48,
                           "B_captured_by_A": g("C2s_b_other") >= 24 * n / 48,
                           "overwrite_content_specific": g("C3_b_hit") - g("C2s_b_hit") > 6 * n / 48,
                           "c2s_minus_c1_b": g("C2s_b_hit") - t.get("C1_b_hit", 0)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("selfcheck", "w04", "w05"))
    ap.add_argument("model")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="gpu-v1")
    a = ap.parse_args()
    name = {"selfcheck": "P4-E02-RWKV-selfcheck", "w04": "P4-E02-W04", "w05": "P4-E02-W05"}[a.stage]
    run = fresh_run(ROOT / "phase_iv/runs" / f"{name}-{a.model}-{a.tag}")
    if run is None:
        return
    manifest = {"experiment": name, "model": a.model, "split": "dev", "status": "running", "formal": not a.limit,
                "limit": a.limit, "fast_state_on_disk": False, "confirmation_accessed": False,
                "design_sha256": file_hash(DESIGN), "runner_sha256": file_hash(Path(__file__)),
                "adapter_sha256": file_hash(ROOT / "phase_iv/scripts/rwkv_write.py"), "environment": environment(),
                "started_utc": datetime.now(timezone.utc).isoformat()}
    save_json(run / "manifest.json", manifest)
    start = time.monotonic()
    try:
        r = RwkvState(a.model)
        manifest.update(identity=r.identity, hashes_start=r.hashes())
        result = {"selfcheck": lambda: selfcheck(r, run), "w04": lambda: w04(r, run, a.limit),
                  "w05": lambda: w05(r, run, a.limit)}[a.stage]()
        manifest["hashes_end"] = r.hashes()
        if manifest["hashes_end"] != manifest["hashes_start"]:
            raise RuntimeError("weights changed")
        save_json(run / "summary.json", result)
        manifest["status"] = "complete"
        print(name, a.model, json.dumps(result), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - start
        save_json(run / "manifest.json", manifest)


if __name__ == "__main__":
    main()
