"""Selective TTT Write adapter for TTT-Linear (Phase IV, approved by the user 2026-11-30).

Constrains the official TTT-Linear inner-loop update. Slow weights are never modified.

Knobs (all default to the native write of ``scripts.backends.TTTLinearLM.write``):

- ``token_mask``: per-token gate on the inner-loop learning rate. A source token with
  mask 0 contributes no gradient to the fast state. It is applied in every layer during
  the write forward, so it also changes the hidden states that later layers see while
  writing. It also allows padding to whole mini-batches (padding is masked out).
- ``commit_layers``: the write forward runs the native in-sequence update in every
  layer, but only the listed layers keep their new fast state; the others keep their
  previous state bit for bit.
- ``max_delta_norm``: per-layer trust region. If the change of a layer's fast state
  (W1 and b1 together, Frobenius norm) exceeds it, the change is scaled down to it.
- ``multiplier``: scales ``ttt_base_lr`` as in the existing backend.

Fast states live in process memory only (user ruling 2026-11-30: no fast state on disk).
``WriteLedger`` refuses to be pickled and exports only hashes and norms.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

from scripts.backends import tensor_hash


def _layer_slices(state):
    return [(state[2 * i], state[2 * i + 1]) for i in range(len(state) // 2)]


@contextmanager
def _masked_eta(backend, mask):
    """Multiply each source token's inner-loop learning rate by ``mask`` ([1, L])."""
    patched = []

    def wrap(original):
        def get_eta(X, offset, mini_batch_size):
            token_eta, lr_eta = original(X, offset, mini_batch_size)
            batch, blocks, size = X.shape[:3]
            if mask.shape != (batch, blocks * size):
                raise ValueError(f"mask shape {tuple(mask.shape)} does not fit {batch}x{blocks * size}")
            gate = mask.to(lr_eta.dtype).reshape(batch, 1, blocks, 1, size)
            return token_eta, lr_eta * gate
        return get_eta

    try:
        if mask is not None:
            for layer in backend.layers:
                layer.get_eta = wrap(layer.get_eta)
                patched.append(layer)
        yield
    finally:
        for layer in patched:
            del layer.get_eta


@torch.no_grad()
def selective_write(backend, ids, state, *, token_mask=None, commit_layers=None,
                    max_delta_norm=None, multiplier=1.0, pad_id=0):
    """Return (new_state, info). ``ids`` and ``token_mask`` are [1, L] or lists."""
    ids = torch.as_tensor(ids).reshape(1, -1)
    mask = None if token_mask is None else torch.as_tensor(token_mask, dtype=torch.float32).reshape(1, -1)
    if mask is not None and mask.shape != ids.shape:
        raise ValueError("token_mask must match ids")
    remainder = (-ids.shape[1]) % backend.block_size
    if remainder:
        if mask is None:
            mask = torch.ones_like(ids, dtype=torch.float32)
        ids = torch.cat((ids, torch.full((1, remainder), pad_id, dtype=ids.dtype)), dim=1)
        mask = torch.cat((mask, torch.zeros(1, remainder)), dim=1)
    if mask is not None:
        mask = mask.to(backend.device)
    with _masked_eta(backend, mask):
        written = backend.write(ids, state, multiplier)
    layers = len(state) // 2
    commit = set(range(layers)) if commit_layers is None else set(commit_layers)
    if not commit <= set(range(layers)):
        raise ValueError(f"commit_layers out of range 0..{layers - 1}")
    result, norms, clipped = [], [], []
    for index, ((w0, b0), (w1, b1)) in enumerate(zip(_layer_slices(state), _layer_slices(written), strict=True)):
        if index not in commit:
            result += [w0, b0]
            norms.append(0.0)
            continue
        dw, db = w1 - w0, b1 - b0
        norm = (dw.double().square().sum() + db.double().square().sum()).sqrt().item()
        if max_delta_norm is not None and norm > max_delta_norm:
            scale = max_delta_norm / norm
            w1, b1 = w0 + dw * scale, b0 + db * scale
            clipped.append(index)
        result += [w1, b1]
        norms.append(norm)
    info = {
        "tokens": int(ids.shape[1]),
        "padded_tokens": remainder,
        "learning_tokens": None if mask is None else float(mask.sum()),
        "commit_layers": sorted(commit),
        "max_delta_norm": max_delta_norm,
        "multiplier": multiplier,
        "raw_delta_l2_by_layer": norms,
        "clipped_layers": clipped,
        "gradients": getattr(backend, "last_write_gradients", None),
    }
    return tuple(result), info


@dataclass
class _Entry:
    ids: torch.Tensor
    options: dict
    label: dict
    delta: tuple
    record: dict = field(default_factory=dict)


class WriteLedger:
    """Ordered in-memory write log over a base fast state. Never serialized."""

    def __init__(self, backend, base_state):
        self.backend = backend
        self.base = tuple(t.detach().clone() for t in base_state)
        self.state = self.base
        self.entries = []

    def __getstate__(self):
        raise TypeError("fast states must stay in memory (user ruling 2026-11-30)")

    def write(self, ids, label, **options):
        before = self.state
        after, info = selective_write(self.backend, ids, before, **options)
        delta = tuple(a - b for a, b in zip(after, before, strict=True))
        record = {"index": len(self.entries), "label": label, **info,
                  "state_before_sha256": tensor_hash(before), "state_after_sha256": tensor_hash(after),
                  "applied_delta_l2_by_layer": [
                      (dw.double().square().sum() + db.double().square().sum()).sqrt().item()
                      for dw, db in _layer_slices(delta)]}
        self.entries.append(_Entry(torch.as_tensor(ids).clone(), dict(options), label, delta, record))
        self.state = after
        return record

    def replay(self, exclude=()):
        """Exact counterfactual: rerun every write except ``exclude`` from the base state."""
        state = self.base
        for index, entry in enumerate(self.entries):
            if index not in exclude:
                state, _ = selective_write(self.backend, entry.ids, state, **entry.options)
        return state

    def subtract(self, index):
        """Approximate revocation: current state minus the delta recorded at write time."""
        return tuple(s - d for s, d in zip(self.state, self.entries[index].delta, strict=True))

    def export(self):
        return [entry.record for entry in self.entries]
