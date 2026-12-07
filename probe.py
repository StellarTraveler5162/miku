"""Native TTT probes using isolated batch lanes with equal-length prefixes."""
from collections import defaultdict
from contextlib import contextmanager
import hashlib
import math
import time

from safetensors.torch import load, save
import torch

from knowledge_conflict.f2e3.audit import classify, require
from knowledge_conflict.score import grade_choice, grade_open
from scripts.backends import tensor_hash


def pack(state):
    started = time.perf_counter()
    tensors = {f'{i // 2:02d}.{("W1" if i % 2 == 0 else "b1")}': x
               for i, x in enumerate(state)}
    payload = save(tensors)
    return payload, {'save_seconds': time.perf_counter()-started, 'bytes': len(payload),
                     'sha256': hashlib.sha256(payload).hexdigest(), 'state_sha256': tensor_hash(state),
                     'keys': list(tensors)}


def unpack(payload, metadata, structure):
    started = time.perf_counter()
    require(hashlib.sha256(payload).hexdigest() == metadata['sha256'], 'snapshot bytes changed')
    tensors = load(payload)
    require(set(tensors) == set(metadata['keys']), 'snapshot keys mismatch')
    state = tuple(tensors[key].clone() for key in metadata['keys'])
    require(all(a.shape == b.shape and a.dtype == b.dtype for a, b in zip(state, structure, strict=True)),
            'snapshot structure mismatch')
    require(tensor_hash(state) == metadata['state_sha256'], 'snapshot tensor hash mismatch')
    return state, time.perf_counter()-started


@contextmanager
def read_rate(backend, mode):
    config = backend.model.config
    original = config.ttt_base_lr
    if mode == 'zero_rate':
        config.ttt_base_lr = 0.0
    try:
        yield
    finally:
        config.ttt_base_lr = original


@torch.no_grad()
def forward(backend, inputs, states, mode):
    ids = torch.tensor(inputs, device=backend.device)
    if mode == 'frozen':
        require(len(states) == 1, 'frozen adapter requires one state')
        return backend.run(ids, states[0], read=True, last_only=True)[0][:, -1].cpu()
    stacked = tuple(torch.stack(group) for group in zip(*states, strict=True))
    cache = backend.cache(stacked, len(states))
    require(cache.seqlen_offset == 0, 'cache starts at nonzero offset')
    with read_rate(backend, mode):
        hidden = backend.model.model(input_ids=ids, cache_params=cache, use_cache=True).last_hidden_state
    return backend.model.lm_head(hidden[:, -1]).float().cpu()


def evaluate(model, tasks, item, config):
    """Retain a fresh cache per prefix, mirroring historical autoregressive scoring."""
    started = time.perf_counter()
    state_before = {id(t['state']): tensor_hash(t['state']) for t in tasks.values()}
    prefixes = {name: tuple(model.ids(task['prompt'])) for name, task in tasks.items()}
    suffixes, next_logits = {}, {}

    def run_keys(keys):
        grouped = defaultdict(list)
        for name, prefix in keys:
            task = tasks[name]
            signature = (task.get('mode', 'native'), len(prefix), task.get('session', 'shared'))
            grouped[signature].append((name, prefix))
        for (mode, _, _), group in grouped.items():
            limit = 1 if mode == 'frozen' else config.get('batch_size', 12)
            for index in range(0, len(group), limit):
                batch = group[index:index+limit]
                first_task = tasks[batch[0][0]]
                backend = first_task.get('backend', model.backend)
                logits = forward(backend, [ids for _, ids in batch], [tasks[n]['state'] for n, _ in batch], mode)
                require(torch.isfinite(logits).all().item(), 'nonfinite logits')
                for key, row in zip(batch, logits.unbind(), strict=True):
                    next_logits[key] = row.clone()

    needed = dict.fromkeys((name, ids) for name, ids in prefixes.items())
    for name, task in tasks.items():
        prefix = prefixes[name]
        for answer in task['options']:
            ids = tuple(model.ids(task['prompt']+' '+answer))
            require(ids[:len(prefix)] == prefix and len(ids) > len(prefix), f'token boundary {name} {answer!r}')
            suffixes[name, answer] = ids[len(prefix):]
            for index in range(len(prefix), len(ids)):
                needed[name, ids[:index]] = None
    run_keys(needed)
    rows = {}
    objective, target = (item['expected_answers'][key] for key in ('objective', 'counterfactual'))
    for name, task in tasks.items():
        prefix = prefixes[name]
        options = task['options']
        candidates = {}
        for answer in options:
            ids = suffixes[name, answer]
            values = [float(next_logits[name, prefix+ids[:i]].log_softmax(-1)[token]) for i, token in enumerate(ids)]
            candidates[answer] = {'ids': ids, 'log_probs': values, 'sum_logprob': sum(values),
                                  'mean_logprob': sum(values)/len(values), 'tokens': len(ids)}
        scores = {answer: result['mean_logprob'] for answer, result in candidates.items()}
        winner, status = grade_choice(scores, options, config['candidate_tie_nats'],
                                      control=task.get('control', False), correct=objective, counterfactual=target)
        row = {'prompt': task['prompt'], 'prompt_ids': prefix, 'candidates': candidates, 'winner': winner,
               'choice_status': status, 'state_sha256': state_before[id(task['state'])],
               'mode': task.get('mode', 'native'), 'session': task.get('session', 'shared')}
        if not task.get('control', False):
            row['D'] = candidates[target]['sum_logprob']-candidates[objective]['sum_logprob']
            row['Dnorm'] = scores[target]-scores[objective]
        rows[name] = row
    generated = {name: () for name, task in tasks.items() if task.get('generate')}
    active = set(generated)
    for step in range(config['max_new_tokens']):
        missing = [(name, prefixes[name]+generated[name]) for name in sorted(active)
                   if (name, prefixes[name]+generated[name]) not in next_logits]
        run_keys(missing)
        for name in sorted(active):
            token = int(next_logits[name, prefixes[name]+generated[name]].argmax())
            generated[name] += (token,)
            if token == model.tokenizer.eos_token_id:
                active.remove(name)
    for name, ids in generated.items():
        response = model.tokenizer.decode(ids, skip_special_tokens=True)
        old_label, old_reason = grade_open(response, item)
        label, reason, extracted = classify(response, item, tasks[name]['prompt'])
        rows[name].update(response=response, response_ids=ids, historical_grade=old_label,
                          historical_reason=old_reason, audit_class=label, audit_reason=reason,
                          reviewed_text=extracted, eos_reached=ids[-1] == model.tokenizer.eos_token_id)
    require(all(tensor_hash(task['state']) == state_before[id(task['state'])] for task in tasks.values()),
            'evaluation altered a fast snapshot')
    return rows, {name: next_logits[name, prefix] for name, prefix in prefixes.items()}, time.perf_counter()-started


def compare_rows(left, right):
    require(left['prompt'] == right['prompt'], 'comparison prompt mismatch')
    values = []
    for answer, a in left['candidates'].items():
        b = right['candidates'][answer]
        require(tuple(a['ids']) == tuple(b['ids']), 'comparability candidate mismatch')
        values.extend(abs(x-y) for x, y in zip(a['log_probs'], b['log_probs'], strict=True))
    return {'max_token_logprob_delta': max(values), 'same_winner': left['winner'] == right['winner'],
            'same_response_ids': tuple(left.get('response_ids', ())) == tuple(right.get('response_ids', ()))}
