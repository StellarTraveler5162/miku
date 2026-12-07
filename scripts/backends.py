"""Fast-state adapters for the two separately identified model families."""
from contextlib import contextmanager
import hashlib
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
TensorState = tuple[torch.Tensor, ...]


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((tuple(value.shape), value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def state_update(before, after):
    delta_squared = sum((a.detach().cpu() - b.detach().cpu()).double().square().sum().item() for a, b in zip(before, after, strict=True))
    base_squared = sum(t.detach().cpu().double().square().sum().item() for t in before)
    return {"update_l2": delta_squared ** .5, "relative_update_l2": (delta_squared / base_squared) ** .5 if base_squared else None}


class RoutedLM:
    def __init__(self, model, network=None):
        if network is None:
            sys.path.insert(0, str(ROOT / "vendor/gradient-memory-research/src"))
            import network
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.stage = network._parallel_stage
        # The archived network passes its branch count directly to the forward
        # function. The current version stores it on the model class.
        self.branches = getattr(model, "branches", None)
        if self.branches is None:
            self.branches = {"Model_S": 2, "Model_M": 3}[type(model).__name__]
        self.groups = [model.blocks[i:i + self.branches] for i in range(0, len(model.blocks), self.branches)]
        self.banks = [network._stack_write(group) for group in self.groups]
        self.sizes = [len(tuple(group[0].dynamic.parameters())) for group in self.groups]
        self.block_size = 1

    @torch.no_grad()
    def initial(self):
        return tuple(
            torch.cat(parts)
            for group in self.groups
            for parts in zip(*(block.dynamic.weights(1) for block in group))
        )

    @torch.no_grad()
    def run(self, ids, state, *, write=False, read=True, last_only=False, cache=None):
        if last_only and not write:
            ids = ids[:, -1:]
        ids = ids.to(self.device)
        embeddings = self.model.embed(ids)
        branches, batch = self.branches, ids.shape[0]
        memories = [
            tuple(t.reshape(branches, 1, *t.shape[1:]).expand(-1, batch, *([-1] * (t.ndim - 1)))
                  .reshape(branches * batch, *t.shape[1:]) for t in group)
            for group in self._split(state)
        ]
        predictions = []
        pad = self.model.embed.padding_idx
        for token, x in zip(ids.unbind(1), embeddings.unbind(1), strict=True):
            mask = torch.ones_like(token, dtype=torch.bool) if pad is None else token.ne(pad)
            for index, group in enumerate(self.groups):
                if read or write:
                    value, memories[index] = self.stage(group, x, memories[index], mask, write, self.banks[index])
                    if read:
                        x = x + value * (len(self.model.blocks) ** -.5)
            predictions.append(x)
        features = predictions[-1][:, None] if last_only else torch.stack(predictions, dim=1)
        return self.model.head(features), tuple(t for group in memories for t in group)

    def cache(self, state, batch):
        return None

    def _split(self, state):
        start = 0
        for size in self.sizes:
            yield state[start:start + size]
            start += size

    @torch.no_grad()
    def write(self, ids, state, multiplier):
        blocks = self.model.blocks
        rates = [block.dynamic.step_scale for block in blocks]
        try:
            for block, rate in zip(blocks, rates, strict=True):
                block.dynamic.step_scale = rate * multiplier
            _, result = self.run(ids, state, write=True, last_only=True)
            return result
        finally:
            for block, rate in zip(blocks, rates, strict=True):
                block.dynamic.step_scale = rate


class TTTLinearLM:
    def __init__(self, model):
        sys.path.insert(0, str(ROOT / "vendor/ttt-lm-pytorch"))
        import ttt
        self.model = model.eval().requires_grad_(False)
        self.device = next(model.parameters()).device
        self.cache_type = ttt.TTTCache
        self.normalize = ttt.ln_fwd
        self.upstream = ttt
        self.layers = [layer.seq_modeling_block for layer in model.model.layers]
        self.block_size = model.config.mini_batch_size

    @torch.no_grad()
    def initial(self):
        return tuple(t.detach().clone() for layer in self.layers for t in (layer.W1, layer.b1))

    def cache(self, state, batch):
        cache = self.cache_type(self.model.model, batch)
        for index, (weight, bias) in enumerate(zip(state[::2], state[1::2], strict=True)):
            cache.ttt_params_dict["W1_states"][index].copy_(weight)
            cache.ttt_params_dict["b1_states"][index].copy_(bias)
        return cache

    @contextmanager
    def frozen_reads(self, state, read):
        installed = []
        # Preserve upstream convolution and Q projections. The local ttt
        # method is replaced only during a frozen-weight evaluation call.
        try:
            for index, layer in enumerate(self.layers):
                weight, bias = state[2 * index:2 * index + 2]
                layer.ttt = self._frozen_kernel(layer, weight, bias, read)
                installed.append(layer)
            yield
        finally:
            for layer in installed:
                del layer.ttt

    def _frozen_kernel(self, layer, weight, bias, read):
        def apply(inputs, mini_batch_size, last_mini_batch_params_dict, cache_params=None):
            query = inputs["XQ"]
            value = query
            if read:
                ln_weight = layer.ttt_norm_weight.reshape(layer.num_heads, 1, layer.head_dim)
                ln_bias = layer.ttt_norm_bias.reshape(layer.num_heads, 1, layer.head_dim)
                normalized = self.normalize(
                    query @ weight[:, None] + bias[:, None],
                    ln_weight[:, None], ln_bias[:, None],
                )
                value = query + normalized
            batch, _, blocks, size, _ = value.shape
            return value.transpose(1, 2).transpose(2, 3).reshape(batch, blocks * size, layer.width), None
        return apply

    @torch.no_grad()
    def run(self, ids, state, *, read=True, last_only=False, cache=None):
        ids = ids.to(self.device)
        with self.frozen_reads(state, read):
            features = self.model.model(input_ids=ids, use_cache=cache is not None, cache_params=cache).last_hidden_state
        if last_only:
            features = features[:, -1:]
        return self.model.lm_head(features).float(), cache

    @contextmanager
    def trace_writes(self):
        norm_values = []
        layer_marks = []
        original_gradient = self.upstream.ln_fused_l2_bwd

        def capture(original):
            def call(inputs, *args, **kwargs):
                keys = iter(inputs["XK"].unbind(dim=2))

                def gradient(*grad_args, **grad_kwargs):
                    value = original_gradient(*grad_args, **grad_kwargs)
                    key = next(keys)
                    summed = ((key.square().sum(-1) + 1) * value.square().sum(-1)).sum()
                    norm_values.append(summed)
                    return value

                self.upstream.ln_fused_l2_bwd = gradient
                try:
                    return original(inputs, *args, **kwargs)
                finally:
                    self.upstream.ln_fused_l2_bwd = original_gradient

            return call

        try:
            for layer in self.layers:
                layer.ttt = capture(layer.ttt)
                layer_marks.append(layer)
            yield norm_values
        finally:
            for layer in layer_marks:
                del layer.ttt

    @torch.no_grad()
    def write(self, ids, state, multiplier):
        if ids.shape[1] == 0 or ids.shape[1] % self.block_size:
            raise ValueError("TTT-Linear write requires whole mini-batches")
        ids = ids.to(self.device)
        cache = self.cache(state, ids.shape[0])
        rate = self.model.config.ttt_base_lr
        try:
            self.model.config.ttt_base_lr = rate * multiplier
            with self.trace_writes() as norms:
                self.model.model(input_ids=ids, cache_params=cache, use_cache=True)
            values = torch.stack(norms).reshape(len(self.layers), -1).sum(0).sqrt().cpu()
            self.last_write_gradients = {
                "pre_gate_gradient_l2_by_block": values.tolist(),
                "pre_gate_gradient_l2_mean": values.mean().item(),
                "pre_gate_gradient_l2_max": values.max().item(),
            }
        finally:
            self.model.config.ttt_base_lr = rate
        return tuple(cache.ttt_params_dict[name][i][0].detach().clone()
                     for i in range(len(self.layers)) for name in ("W1_states", "b1_states"))
