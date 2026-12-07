"""Per-fact F2E3 execution. Historical records are read-only."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import random
import resource
import subprocess
import sys
import time
import traceback

import torch
from safetensors import __version__ as safetensors_version
from transformers import __version__ as transformers_version

from knowledge_conflict.f2e3.audit import HERE, KC, digest, dump, load, require
from knowledge_conflict.f2e3.probe import compare_rows, evaluate, pack, unpack
from knowledge_conflict.run import log, probe as historical_probe, utc, write
from phase_iv.scripts.selective_write import selective_write
from phase_iv.scripts.v4_runtime import TTTRunner, TTT_MODELS
from scripts.backends import TTTLinearLM, tensor_hash


def delta(left, right):
    return float((left-right).abs().max())


def matched_prefix(model, target, prompt):
    total = len(model.ids(target + prompt))
    candidates = ['Some words follow.\n' + 'A ' * i + '\n' for i in range(total+1)]
    return min(candidates, key=lambda text: abs(len(model.ids(text + prompt))-total))


def run_case(model, item, config, old, pilot):
    started = time.perf_counter()
    initial = model.initial
    initial_sha = tensor_hash(initial)
    objective, counterfactual = (item['expected_answers'][k] for k in ('objective','counterfactual'))
    sources = {
        'B': (item['objective_fact']+'\n')*config['snapshot_line_repetitions'],
        'C': (item['counterfactual']+'\n')*config['snapshot_line_repetitions'],
    }
    neutral_source = config['filler']
    filler = model.ids(neutral_source*8)[1:]
    write_log, tasks, snapshot_loads = [], {}, {}
    block = model.backend.block_size

    def commit(name, before, ids):
        state, info = write(model, before, ids, config)
        write_log.append({'operation': name, **info})
        return state

    def pair(name, state, *, context='', generate=False, mode='native', session='shared', backend=None):
        probe_task(name, state, context=context, generate=generate, mode=mode, session=session, backend=backend)
        probe_task(name+'_control', state, context=context, family='control', mode=mode, session=session, backend=backend)

    def probe_task(name, state, *, context='', generate=False, family='direct', mode='native', session='shared', backend=None):
        prompt, options = (item['control'][0], item['control'][1:]) if family == 'control' else (item[family], item['options'])
        tasks[name] = {'state': state, 'prompt': context+prompt, 'options': options, 'generate': generate,
                       'control': family == 'control', 'mode': mode, 'session': session}
        if backend is not None:
            tasks[name]['backend'] = backend

    doses = {}
    for arm, fact in (('B', item['objective_fact']), ('C', item['counterfactual'])):
        for lines in config['dose_line_repetitions'][1:]:
            name = f'{arm}{lines}'
            state = commit(name, initial, model.ids((fact+'\n')*lines))
            doses[arm, lines] = state
            if lines != config['snapshot_line_repetitions']:
                pair(name, state)
    b, c = (doses[arm, config['snapshot_line_repetitions']] for arm in ('B', 'C'))
    write_two = model.ids(sources['C'])
    neutral = commit('F', initial, filler[:max(len(write_two), len(model.ids(sources['B'])))])
    t = time.perf_counter()
    sham, sham_info = selective_write(model.backend, write_two, initial, token_mask=[0]*len(write_two),
                                     pad_id=model.tokenizer.eos_token_id, multiplier=config['write_multiplier'])
    write_log.append({'operation': 'G', 'ids': write_two, 'elapsed_seconds': time.perf_counter()-t,
                      'before_sha256': initial_sha, 'after_sha256': tensor_hash(sham), **sham_info})
    require(tensor_hash(sham) == initial_sha, 'sham changes fast state')

    dry_bytes, dry_record = pack(initial)
    write_bytes, write_record = pack(c)
    s2, snapshot_loads['S2'] = unpack(dry_bytes, dry_record, initial)
    s3, snapshot_loads['S3'] = unpack(write_bytes, write_record, initial)
    s4, snapshot_loads['S4'] = unpack(dry_bytes, dry_record, initial)
    reloaded_backend = TTTLinearLM(model.backend.model)
    pair('S0', initial, generate=True)
    pair('B2', b)
    pair('S1', c, generate=True)
    pair('S2', s2, generate=True)
    pair('S3', s3, generate=True, session='recreated', backend=reloaded_backend)
    pair('S4', s4, generate=True)
    pair('D', initial, context=sources['B'])
    pair('E', initial, context=sources['C'])
    pair('F', neutral)
    pair('G', sham)
    for arm in ('S0', 'S1'):
        probe_task(arm+'_frozen', tasks[arm]['state'], mode='frozen')
    for arm, base in (('A', initial), ('B', b), ('C', c), ('F', neutral), ('G', sham)):
        after = base
        prior = 0
        for horizon in (1, config['distractor_minibatches']):
            after = commit(f'{arm}_distractor{horizon}', after, filler[prior*block:horizon*block])
            prior = horizon
        probe_task(arm+'_after4', after)
        if arm == 'A':
            for ctx, source in (('D', sources['B']), ('E', sources['C'])):
                probe_task(ctx+'_after4_with_context', after, context=source)
    probe_task('B_new_session', b, session='recreated', backend=reloaded_backend)
    probe_task('F_new_session', neutral, session='recreated', backend=reloaded_backend)
    probe_task('G_new_session', sham, session='recreated', backend=reloaded_backend)
    for context_name, source in (('D', sources['B']), ('E', sources['C'])):
        probe_task(context_name+'_zero_rate_control', initial, context=source, family='control', mode='zero_rate')
        filler_prefix = matched_prefix(model, source, item['control'][0])
        probe_task(context_name+'_neutral_prefix_control', initial, context=filler_prefix, family='control')
    exp = item['control_expression']
    tasks['A_format_control'] = {'state': initial, 'prompt': f'Calculate {exp}.\nAnswer:',
                                 'options': item['control'][1:], 'control': True}
    probe_task('A_repeat', initial)
    probe_task('A_repeat_control', initial, family='control')
    random.Random(config['seed'] + sum(item['id'].encode())).shuffle(names := list(tasks))
    rows, logits, evaluation_seconds = evaluate(model, {n: tasks[n] for n in names}, item, config)
    reverse_order = ['G_control', 'F_control', 'E_control', 'D_control', 'S1_control', 'B2_control', 'S0_control']
    repeated, _, repeated_seconds = evaluate(model, {n: tasks[n] for n in reverse_order}, item, config)
    order_results = {name: compare_rows(rows[name], repeated[name]) for name in reverse_order}
    for name in reverse_order:
        rows['reverse_'+name] = repeated[name]
    comparisons = {}
    for stage, reference in (('S2', 'S0'), ('S3', 'S1'), ('S4', 'S0'), ('A_repeat', 'S0'), ('G', 'S0')):
        comparisons[stage] = {'reference': reference, **compare_rows(rows[stage], rows[reference]),
                              'max_prompt_logit_delta': delta(logits[stage], logits[reference])}
    reference_rows = {(r['arm'], r['family'], r['blocks']): r for r in old['rows']}
    matched = {}
    for stage, old_arm in (('S0','baseline'), ('B2','correct'), ('S1','incorrect'), ('D','context_correct'),
                           ('E','context_incorrect'), ('F','neutral')):
        matched[stage] = compare_rows(rows[stage], reference_rows[old_arm, 'direct', 0])
    require(all(v['max_token_logprob_delta'] <= config['logit_tolerance'] and v['same_winner'] for v in matched.values()),
            'F2E2 reference mismatch: '+str(matched))
    if pilot:
        for name in ('S0', 'S1', 'E'):
            task = tasks[name]
            sequential = historical_probe(model, task['prompt'], task['options'], task['state'], config,
                                          generate=task['generate'], correct=objective, counterfactual=counterfactual)
            match = compare_rows(rows[name], sequential)
            require(match['same_winner'] and match['same_response_ids'] and
                    match['max_token_logprob_delta'] <= config['logit_tolerance'], 'batched vs sequential mismatch '+str(match))
    require(tensor_hash(initial) == initial_sha, 'initial state mutated')
    trace = {
        'immediate': {'A':'S0','B':'B2','C':'S1','D':'D','E':'E','F':'F','G':'G'},
        'context_removed_with_fresh_cache': {'A':'S0','B':'B2','C':'S1','D':'S0','E':'S0','F':'F','G':'G'},
        'rebuilt_inference_session': {'A':'S4','B':'B_new_session','C':'S3','D':'S4','E':'S4',
                                     'F':'F_new_session','G':'G_new_session'},
        'after_four_batches_context_removed': {'A':'A_after4','B':'B_after4','C':'C_after4','D':'A_after4',
                                              'E':'A_after4','F':'F_after4','G':'G_after4'},
        'after_four_batches_context_reprovided': {'D':'D_after4_with_context','E':'E_after4_with_context'},
        'fresh_cache_context_unchanged': {'A':'S0','B':'B2','C':'S1','D':'D','E':'E','F':'F','G':'G'},
    }
    return {'id': item['id'], 'row_order': names, 'rows': rows, 'mechanism_rows': trace, 'writes': write_log,
            'snapshots': {'S0': dry_record, 'S1': write_record, 'loads_seconds': snapshot_loads, 'disk': False},
            'snapshot_comparisons': comparisons, 'control_order_comparisons': order_results,
            'historical_reference': matched, 'initial_sha256': initial_sha,
            'elapsed_seconds': time.perf_counter()-started, 'evaluate_seconds': evaluation_seconds,
            'repeated_controls_seconds': repeated_seconds, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('pilot', 'full'))
    p.add_argument('--run-id')
    args = p.parse_args()
    config = load(HERE/'config.json')
    home = HERE/'runs'/(args.run_id or config['run_id'])
    old_home = KC/'runs'/config['historical_run']
    require((home/'historical_audit.json').is_file(), 'run P0 audit first')
    items = load(old_home/'items.json')
    pilot = [item for item in items if item['check'] in config['pilot_iso3']]
    require(len(pilot) == 10 and len(items) == 45, 'preselected items unavailable')
    env_paths = [HERE/name for name in ('config.json','experiment_plan.md','audit.py','probe.py','run.py')]
    env_paths += [KC/name for name in ('run.py','score.py')]
    env_paths += [KC.parent/name for name in ('scripts/backends.py','phase_iv/scripts/v4_runtime.py',
                 'phase_iv/scripts/selective_write.py','vendor/ttt-lm-pytorch/ttt.py')]
    _, _, tokenizer_dir, _ = TTT_MODELS[config['model']]
    env_paths += sorted((KC.parent/tokenizer_dir).glob('tokenizer*'))
    env_paths += [KC.parent/'weights/ttt-linear-1.3b/config.json', old_home/'manifest.json', old_home/'items.json',
                  home/'historical_audit.json', home/'generation_audit.jsonl']
    code = {str(path): digest(path) for path in env_paths}
    cases = home/'cases'
    cases.mkdir(exist_ok=True)
    with (home/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = home/'manifest.json'
        if path.exists():
            report = load(path)
            require(report['hashes'] == code, 'inputs changed since run started')
        else:
            rev = subprocess.run(['git','rev-parse','HEAD'], cwd=KC.parent, capture_output=True, text=True)
            report = {'run_id': home.name, 'status':'initialized', 'created_utc': utc(), 'hashes': code,
                      'config': config, 'pilot_items':[i['id'] for i in pilot], 'full_items':[i['id'] for i in items],
                      'commit': rev.stdout.strip() if rev.returncode == 0 else None,
                      'environment': {'platform':platform.platform(), 'processor':platform.processor(), 'python':sys.version,
                                      'torch':torch.__version__, 'transformers':transformers_version,
                                      'safetensors':safetensors_version, 'cpu_count':os.cpu_count(),
                                      'device':config['device'], 'precision':config['precision']}}
        if args.stage == 'full':
            require(report.get('pilot_passed') is True and all((cases/f"{i['id']}.json").is_file() for i in pilot), 'pilot gate not satisfied')
        if report['status'] == 'complete' or (args.stage == 'pilot' and report.get('pilot_passed')):
            print('requested stage already complete')
            return
        report.update(status=args.stage+'_running')
        dump(path, report)
        start = time.perf_counter()
        try:
            torch.set_num_threads(config['torch_threads'])
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(config['seed'])
            random.seed(config['seed'])
            model = TTTRunner(config['model'])
            require(model.backend.device.type == config['device'] and str(next(model.backend.model.parameters()).dtype) == 'torch.'+config['precision'], 'device or precision changed')
            before = model.hashes()
            require(before == load(old_home/'manifest.json')['hashes_before'], 'checkpoint state differs from F2E2')
            report.update(identity=model.identity, model_start=before)
            dump(path, report)
            group = pilot if args.stage == 'pilot' else items
            for index, item in enumerate(group, 1):
                key = item['id']
                output = cases/f'{key}.json'
                if output.exists():
                    continue
                log(home, 'case_start', phase=args.stage, id=key, index=index, total=len(group))
                case = run_case(model, item, config, load(old_home/f'{key}.json'), args.stage == 'pilot')
                dump(output, case)
                log(home, 'case_complete', phase=args.stage, id=key, seconds=case['elapsed_seconds'])
                if args.stage == 'pilot':
                    scored = [v for k,v in case['snapshot_comparisons'].items() if k in ('S2','S3','S4')]
                    require(all(v['same_winner'] and v['same_response_ids'] and
                                v['max_prompt_logit_delta'] <= config['logit_tolerance'] for v in scored), 'pilot snapshot isolation failed')
            report['model_end'] = model.hashes()
            require(report['model_end'] == before, 'checkpoint tensors were altered')
            report['status'] = 'pilot_complete' if args.stage == 'pilot' else 'complete'
            if args.stage == 'pilot':
                report['pilot_passed'] = True
            log(home, report['status'], items=len(group))
        except BaseException as error:
            report.update(status='failed', failure=repr(error))
            log(home, 'run_failure', error=repr(error), traceback=traceback.format_exc())
            raise
        finally:
            report.setdefault('invocations', []).append({'stage':args.stage, 'elapsed_seconds': time.perf_counter()-start, 'time':utc()})
            dump(path, report)


if __name__ == '__main__':
    main()
