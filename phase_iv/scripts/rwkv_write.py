"""RWKV-7 state writes, reads and the selective-write adapter (phase_iv/rwkv_w/design.md).

A "write" is a forward pass over text that starts from a given state snapshot; the new state is
taken out of the Rwkv7Cache. A snapshot is a list of (att_shift, ffn_shift, wkv) per layer, held in
GPU memory only (user ruling 2026-11-30: no fast state on disk). Two read protocols:
  full : inject all three slots (equivalent to continuing the context)
  wkv  : inject WKV only, token shifts zeroed ("context cleared, fast weights kept")
Adapter knobs: token_mask (masked tokens do not change WKV), commit_layers, max_delta_norm (WKV, per layer).
"""
import torch

from phase_iv.scripts.rwkv_s02 import RwkvRunner


class RwkvState(RwkvRunner):
    def __init__(self, name):
        super().__init__(name)
        self.layers = self.model.config.num_hidden_layers
        probe = self.model(torch.tensor([[0]]).cuda(), use_cache=True).state
        self.cache_cls = type(probe)
        self.zero = [tuple(torch.zeros_like(t) for t in probe.read(i)) for i in range(self.layers)]

    # -- state plumbing -------------------------------------------------------------------------
    def inject(self, snap, wkv_only=False):
        cache = self.cache_cls(self.model.config, batch_size=1, device="cuda", dtype=self.model.dtype)
        for i, (att, ffn, wkv) in enumerate(snap):
            if wkv_only:
                att, ffn = torch.zeros_like(att), torch.zeros_like(ffn)
            cache.write(i, att.clone(), ffn.clone(), wkv.clone())
        return cache

    def snapshot(self, cache):
        return [tuple(t.detach().clone() for t in cache.read(i)) for i in range(self.layers)]

    @torch.no_grad()
    def logits(self, ids, mode, state=None):
        x = torch.tensor([ids]).cuda()
        if state is None:
            return self.model(x, use_cache=False).logits[0].float().cpu()
        if mode not in ("full", "wkv"):
            raise ValueError(mode)
        return self.model(x, state=self.inject(state, mode == "wkv"), use_cache=True).logits[0].float().cpu()

    # -- writes -----------------------------------------------------------------------------------
    @torch.no_grad()
    def write(self, ids, state=None, *, wkv_only=False, token_mask=None, commit_layers=None, max_delta_norm=None):
        base = self.zero if state is None else state
        cache = self.inject(base, wkv_only)
        start = self.snapshot(cache)  # the state the write actually starts from
        if token_mask is None:
            self.model(torch.tensor([ids]).cuda(), state=cache, use_cache=True)
        else:
            if len(token_mask) != len(ids):
                raise ValueError("token_mask must match ids")
            for tok, keep in zip(ids, token_mask):
                saved = None if keep else [cache.read(i)[2].clone() for i in range(self.layers)]
                self.model(torch.tensor([[tok]]).cuda(), state=cache, use_cache=True)
                if saved is not None:
                    for i in range(self.layers):
                        att, ffn, _ = cache.read(i)
                        cache.write(i, att.clone(), ffn.clone(), saved[i])
        written = self.snapshot(cache)
        commit = set(range(self.layers)) if commit_layers is None else set(commit_layers)
        out, norms, clipped = [], [], []
        for i, (s0, s1) in enumerate(zip(start, written)):
            if i not in commit:
                out.append(s0)
                norms.append(0.0)
                continue
            delta = s1[2] - s0[2]
            norm = float(delta.double().norm())
            wkv = s1[2]
            if max_delta_norm is not None and norm > max_delta_norm:
                wkv = s0[2] + delta * (max_delta_norm / norm)
                clipped.append(i)
            out.append((s1[0], s1[1], wkv))
            norms.append(norm)
        return out, {"tokens": len(ids), "wkv_only_start": wkv_only, "commit_layers": sorted(commit),
                     "max_delta_norm": max_delta_norm, "masked_tokens": None if token_mask is None
                     else int(len(token_mask) - sum(bool(m) for m in token_mask)),
                     "wkv_delta_l2_by_layer": norms, "clipped_layers": clipped}


def state_hash(snap):
    import hashlib
    h = hashlib.sha256()
    for layer in snap:
        for t in layer:
            h.update(t.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()


def max_diff(a, b, slot=None):
    return max(float((x - y).abs().max()) for la, lb in zip(a, b) for k, (x, y) in enumerate(zip(la, lb))
               if slot is None or k == slot)


class RwkvLedger:
    """In-memory write log with exact replay and delta subtraction. Refuses to be pickled."""

    def __init__(self, r):
        self.r, self.entries, self.state = r, [], r.zero

    def __getstate__(self):
        raise TypeError("fast states must stay in memory (user ruling 2026-11-30)")

    def write(self, ids, label, **options):
        before = self.state
        after, info = self.r.write(ids, before, **options)
        delta = [tuple(a - b for a, b in zip(la, lb)) for la, lb in zip(after, before)]
        self.entries.append((list(ids), dict(options), delta))
        self.state = after
        return {"label": label, **info, "state_after_sha256": state_hash(after)}

    def replay(self, exclude=()):
        state = self.r.zero
        for k, (ids, options, _) in enumerate(self.entries):
            if k not in exclude:
                state, _ = self.r.write(ids, state, **options)
        return state

    def subtract(self, k):
        return [tuple(s - d for s, d in zip(ls, ld)) for ls, ld in zip(self.state, self.entries[k][2])]
