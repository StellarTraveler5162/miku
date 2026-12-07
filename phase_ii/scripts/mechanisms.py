"""Fast-state read interventions and drift diagnostics for E10."""
from contextlib import contextmanager
from itertools import combinations
import math
from statistics import fmean

import torch
import torch.nn.functional as F

from scripts.backends import tensor_hash
from scripts.run_pilot import append
from phase_ii.scripts.run import add_samples, query, streams


def norms(delta):
    return math.sqrt(sum(float(t.square().sum()) for t in delta))


def layer_state(base, delta, selected, magnitude=None):
    indices = set(selected)
    masked = tuple(t if i // 2 in indices else torch.zeros_like(t) for i,t in enumerate(delta))
    norm = norms(masked)
    factor = magnitude / norm if magnitude is not None and norm else 1
    return tuple(a + factor*b for a,b in zip(base,masked,strict=True)), norm*factor


def spectra(delta):
    for i,(weight,bias) in enumerate(zip(delta[::2],delta[1::2],strict=True)):
        augmented = torch.cat((weight,bias), dim=-2).cpu()
        singular = torch.linalg.svdvals(augmented)
        energy = singular.square()
        total = energy.sum(-1,keepdim=True)
        proportions = energy/total.clamp_min(1e-30)
        entropy = -(proportions*proportions.clamp_min(1e-30).log()).sum(-1)
        rank = torch.where(total[:,0]>0,entropy.exp(),torch.zeros_like(entropy))
        yield {"layer":i,"frobenius":float(augmented.norm()),"singular_values":singular.tolist(),
               "effective_rank_by_head":rank.tolist()}


@contextmanager
def capture_gradient(backend, captured):
    kernel = backend.upstream.ln_fused_l2_bwd
    installed = []
    for i,layer in enumerate(backend.layers):
        def wrap(original, index):
            def invoke(inputs, *args, **kwargs):
                keys = iter(inputs["XK"].unbind(dim=2))
                def gradient(*args,**kwargs):
                    z = kernel(*args,**kwargs)
                    key = next(keys)
                    weight = key.transpose(-1,-2)@z
                    bias = z.sum(dim=-2,keepdim=True)
                    captured[index].append(torch.cat((weight,bias),dim=-2).detach().cpu())
                    return z
                backend.upstream.ln_fused_l2_bwd = gradient
                try:
                    return original(inputs,*args,**kwargs)
                finally:
                    backend.upstream.ln_fused_l2_bwd = kernel
            return invoke
        layer.ttt = wrap(layer.ttt,i)
        installed.append(layer)
    try:
        yield
    finally:
        for layer in installed:
            del layer.ttt


@torch.no_grad()
def gradient_at_initial(pilot, tokens):
    backend = pilot.backend
    captured = [[] for _ in backend.layers]
    rate = backend.model.config.ttt_base_lr
    backend.model.config.ttt_base_lr = 0
    cache = backend.cache(pilot.initial,1)
    try:
        with capture_gradient(backend, captured):
            backend.model.model(input_ids=tokens.reshape(1,-1).to(backend.device),cache_params=cache,use_cache=True)
    finally:
        backend.model.config.ttt_base_lr = rate
    if not all(len(values)==len(tokens) for values in captured):
        raise RuntimeError("Unexpected gradient block count")
    return [torch.stack(values).sum(0).reshape(-1) for values in captured]


def gradient_cosines(left, right):
    left = [layer.double() for layer in left]
    right = [layer.double() for layer in right]
    overall = float(F.cosine_similarity(torch.cat(left), torch.cat(right), dim=0))
    layers = [float(F.cosine_similarity(a, b, dim=0)) for a, b in zip(left, right, strict=True)]
    if not all(-1.000000000001 <= item <= 1.000000000001 for item in [overall, *layers]):
        raise RuntimeError("Invalid float64 cosine")
    return overall, layers


def distribution(pilot, state, text, sequence=False):
    ids = torch.tensor([pilot.ids(text)])
    previous = ids[:, :-1] if sequence else ids
    logits,_ = pilot.backend.run(previous,state,last_only=not sequence)
    logp = logits[0].cpu().log_softmax(-1)
    nll = float(-logp.gather(-1,ids[0,1:,None]).mean()) if sequence else None
    return logp,nll


def kl(old,new):
    return float((old.exp()*(old-new)).sum(-1).mean())


def mechanisms(pilot,run,dataset):
    spec = dataset["binding"]["dev"]
    base = pilot.initial
    depth = len(base)//2
    n = depth//3
    layer_groups = {"early":range(0,n),"middle":range(n,2*n),"late":range(2*n,depth)}
    probes = [(f"key-{e}-{r}",query(spec,spec["entities"][e],spec["relations"][r]),spec["values"][(e+r)%4],"related")
              for e,r in ((0,0),(1,0),(2,0),(3,0))]
    probes.extend((f"control-{i}",prompt,answer,"unrelated") for i,(prompt,answer) in enumerate(dataset["unrelated"]))
    probes.extend((f"prose-{i}",passage,None,"prose") for i,passage in enumerate(dataset["prose"]))
    baseline = {key:distribution(pilot,base,text,kind=="prose") for key,text,_,kind in probes}
    control_answers = {}
    for key,prompt,expected,kind in probes:
        if kind=="unrelated":
            tokens = pilot.ids(prompt)
            full = pilot.ids(prompt+" "+expected)
            if full[:len(tokens)]==tokens and len(full)==len(tokens)+1:
                control_answers[key]=full[-1]
    for key,prompt,expected,kind in probes:
        logp,nll=baseline[key]
        append(run / "baseline.jsonl", {"id":key,"prompt":prompt,"answer":expected,"category":kind,"nll":nll,
               "greedy":pilot.tokenizer.decode([int(logp[-1].argmax())]) if kind!="prose" else None,
               "single_token_baseline_correct": int(logp[-1].argmax())==control_answers[key] if key in control_answers else None})
    calibrated = [key for key,token in control_answers.items() if int(baseline[key][0][-1].argmax())==token]
    summary = []
    spectrum_rows = []
    for seed in spec["seeds"]:
        streams_by_arm, order, padding = streams(pilot,dataset,spec,seed,False)
        edited = {}
        gradients = {}
        for arm,(tokens,_) in streams_by_arm.items():
            edited[arm],stats=pilot.edit(base,tokens,3)
            gradients[arm]=gradient_at_initial(pilot,tokens)
            append(run / "writes.jsonl", {"seed":seed,"arm":arm,"order":order,"padding":padding,
                   "tokens":tokens.flatten().tolist(),"stats":stats})
        for arm_a,arm_b in combinations(gradients,2):
            overall, per_layer = gradient_cosines(gradients[arm_a], gradients[arm_b])
            append(run / "gradient_cosines.jsonl", {"seed":seed,"arms":[arm_a,arm_b],"layer_cosines":per_layer,"overall":overall})
        delta = tuple(a-b for a,b in zip(edited["a"],base,strict=True))
        spectrum = list(spectra(delta))
        for item in spectrum:
            append(run / "spectrum.jsonl", {"seed":seed,**item})
            spectrum_rows.append({"seed":seed,"layer":item["layer"],"frobenius":item["frobenius"],
                                  "effective_rank_mean":fmean(item["effective_rank_by_head"])})
        magnitude = min(row["frobenius"] for row in spectrum if row["frobenius"]>0)
        states = {"pre":(base,0),"full":(edited["a"],norms(delta)),"neutral":(edited["neutral"],None),
                  "reset":(pilot.backend.initial(),0)}
        for name, group in layer_groups.items():
            states[name] = layer_state(base,delta,group)
            states[f"norm_{name}"] = layer_state(base,delta,group,magnitude)
        states["early_late"] = layer_state(base,delta,(*layer_groups["early"],*layer_groups["late"]))
        for layer in range(depth):
            states[f"only_{layer:02}"] = layer_state(base,delta,[layer])
            states[f"norm_only_{layer:02}"] = layer_state(base,delta,[layer],magnitude)
            states[f"omit_{layer:02}"] = layer_state(base,delta,set(range(depth))-{layer})
        for amount in (8,32,128):
            tokens = pilot.write_blocks(dataset["neutral"],seed+3,amount)
            intervened,_ = pilot.edit(edited["a"],tokens,3)
            states[f"retention_{amount}"] = (intervened,None)
        states["passive_repeat"]=(edited["a"],norms(delta))
        for arm,(state,norm) in states.items():
            measurements = []
            for key,prompt,expected,kind in probes:
                old,old_nll = baseline[key]
                new,nll = distribution(pilot,state,prompt,kind=="prose")
                if arm in ("pre","reset") and not torch.equal(old,new):
                    raise RuntimeError(f"E10 {arm} baseline mismatch")
                item = {"seed":seed,"arm":arm,"id":key,"kind":kind,"state_delta_norm":norm,
                        "kl":kl(old,new),"nll":nll,"nll_delta":(nll-old_nll) if nll is not None else None}
                if kind!="prose":
                    token = control_answers.get(key)
                    item["correct"] = int(new[-1].argmax())==token if token is not None else None
                    item["candidate_scores"] = pilot.probabilities(prompt,state,spec["values"],True)
                append(run / "drift.jsonl", item)
                measurements.append(item)
                if arm in ("pre","full","neutral","reset") and key in ("key-0-0","control-0"):
                    fact = {"id":key,"target":spec["values"],"anchor":[]}
                    add_samples(pilot,fact,state,arm,seed,12,20,prompt=prompt)
            group_kl={kind:fmean(m["kl"] for m in measurements if m["kind"]==kind)
                      for kind in ("related","unrelated","prose")}
            calibration_hits=[m["correct"] for m in measurements if m["id"] in calibrated]
            all_hits=[m["correct"] for m in measurements if m.get("correct") is not None]
            summary.append({"seed":seed,"arm":arm,"state_delta_norm":norm,"kl":group_kl,
                            "calibrated_correct":sum(calibration_hits),"calibrated_n":len(calibration_hits),
                            "scorable_controls_correct":sum(all_hits),"scorable_controls_n":len(all_hits),
                            "control_prompts_total":len(dataset["unrelated"]),
                            "prose_nll_delta":fmean(m["nll_delta"] for m in measurements if m["kind"]=="prose")})
        hashes={name:tensor_hash(state) for name,(state,_) in states.items() if name in ("pre","full","reset","passive_repeat")}
        if hashes["pre"]!=hashes["reset"] or hashes["full"]!=hashes["passive_repeat"]:
            raise RuntimeError("E10 state integrity mismatch")
        print("mechanisms", seed, flush=True)
    return {"cells":summary,"spectrum":spectrum_rows,"calibrated_questions":calibrated,
            "gradient":"summed reconstruction gradients for W/b before gates at shared initial state",
            "retention_blocks":[0,8,32,128]}
