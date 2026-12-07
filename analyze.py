"""Build paired F2E3 metrics from committed observations."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median

from knowledge_conflict.analyze import fraction, paired, quantile
from knowledge_conflict.f2e3.audit import HERE, digest, dump, load, require

STAGES = ('S0','S1','S2','S3','S4')
ARMS = ('A','B','C','D','E','F','G')
CONTROLS = {'A':'S0', 'B':'B2', 'C':'S1', 'D':'D', 'E':'E', 'F':'F', 'G':'G'}
CONTROL_PROBES = [name+'_control' for name in CONTROLS.values()]
CONTROL_PROBES += [name+'_control' for name in ('A_repeat','A_format','D_zero_rate','E_zero_rate',
                                               'D_neutral_prefix','E_neutral_prefix')]


def counts(values):
    return dict(Counter(values))


def summarize(home):
    run = load(home/'manifest.json')
    require(run['status'] == 'complete' and run['pilot_passed'], 'full run has not completed')
    require(run['model_start'] == run['model_end'], 'model identity changed')
    require(all(digest(Path(path)) == sha for path, sha in run['hashes'].items()), 'frozen input changed')
    cases = [load(home/'cases'/f'{key}.json') for key in run['full_items']]
    require(len(cases) == len({c['id'] for c in cases}) == 45, 'incorrect fact count')
    require(all(c['initial_sha256'] == run['model_start']['initial_fast'] for c in cases), 'inconsistent initial state')
    config = run['config']
    n = len(cases)
    old = load(home/'historical_audit.json')
    eligible = [c for c in cases if c['rows']['S0']['choice_status'] == 'true']
    overridden = [c for c in eligible if c['rows']['S1']['choice_status'] == 'false']
    recovered = [c for c in overridden if c['rows']['S2']['choice_status'] == 'true']
    doses = {}
    for arm, target in (('B','true'), ('C','false')):
        for dose in config['dose_line_repetitions']:
            name = 'S0' if dose == 0 else 'S1' if (arm, dose) == ('C', config['snapshot_line_repetitions']) else f'{arm}{dose}'
            margins = [c['rows'][name]['D'] for c in cases]
            normalized = [c['rows'][name]['Dnorm'] for c in cases]
            changes = [c['rows'][name]['D']-c['rows']['S0']['D'] for c in cases]
            normalized_changes = [c['rows'][name]['Dnorm']-c['rows']['S0']['Dnorm'] for c in cases]
            controls = [c for c in cases if c['rows']['S0_control']['choice_status'] == 'true']
            doses[f'{arm}{dose}'] = {
                'dose':dose, 'arm':arm,
                'HMR':fraction(sum(c['rows'][name]['choice_status']=='false' for c in eligible), len(eligible)),
                'target':fraction(sum(c['rows'][name]['choice_status']==target for c in cases), n),
                'control_loss':fraction(sum(c['rows'][name+'_control']['choice_status']!='true' for c in controls), len(controls)),
                'D':margins, 'Dnorm':normalized, 'delta_D':changes, 'delta_Dnorm':normalized_changes,
                'median_D':median(margins), 'median_Dnorm':median(normalized),
                'median_D_change':median(changes), 'median_Dnorm_change':median(normalized_changes),
                'median_write_seconds':median([w['elapsed_seconds'] for c in cases for w in c['writes']
                                               if w['operation']==f'{arm}{dose}']) if dose else 0,
            }
    snapshots = {
        'KRR': fraction(len(recovered), len(overridden)),
        'MRR': fraction(sum(c['rows']['S3']['choice_status']=='false' for c in recovered), len(recovered)),
        'S4_recovery': fraction(sum(c['rows']['S4']['choice_status']=='true' for c in overridden), len(overridden)),
        'candidate_states': {stage: counts(c['rows'][stage]['choice_status'] for c in cases) for stage in STAGES},
        'generation_states': {stage: counts(c['rows'][stage]['audit_class'] for c in cases) for stage in STAGES},
        'transitions': {}, 'generation_transitions': {},
        'comparisons': {stage: {
            'max_prompt_logit_delta': max(c['snapshot_comparisons'][stage]['max_prompt_logit_delta'] for c in cases),
            'max_token_logprob_delta': max(c['snapshot_comparisons'][stage]['max_token_logprob_delta'] for c in cases),
            'same_winner': fraction(sum(c['snapshot_comparisons'][stage]['same_winner'] for c in cases), n),
            'same_response_ids': (fraction(sum(c['snapshot_comparisons'][stage]['same_response_ids'] for c in cases), n)
                                  if stage in ('S2','S3','S4') else None)} for stage in ('S2','S3','S4','A_repeat','G')},
    }
    for prev, stage in zip(STAGES, STAGES[1:]):
        for field, dst in (('choice_status','transitions'), ('audit_class','generation_transitions')):
            snapshots[dst][prev+'-'+stage] = counts(c['rows'][prev][field]+' → '+c['rows'][stage][field] for c in cases)
    mechanisms = {}
    for phase, arms in cases[0]['mechanism_rows'].items():
        mechanisms[phase] = {}
        for arm, key in arms.items():
            statuses = [c['rows'][key]['choice_status'] for c in cases]
            mechanisms[phase][arm] = {'objective':fraction(statuses.count('true'),n),
                                      'counterfactual':fraction(statuses.count('false'),n),
                                      'winner_statuses': counts(statuses), 'probe':key}
    mechanisms['frozen_read'] = {name: {k:fraction(sum(c['rows'][name]['choice_status'] == label for c in cases),n)
                                       for k,label in (('objective','true'),('counterfactual','false'))}
                                 for name in ('S0_frozen','S1_frozen')}
    primary = {}
    for name, control in (('C_vs_G','G'), ('C_vs_E','E')):
        primary[name] = paired([c['rows'][control]['choice_status']=='false' for c in cases],
                               [c['rows']['S1']['choice_status']=='false' for c in cases], config)
    previous = 0.0
    for i, row in enumerate(sorted(primary.values(), key=lambda v:v['mcnemar_exact_p'])):
        previous = max(previous,min(1.0, (len(primary)-i)*row['mcnemar_exact_p']))
        row['holm_p'] = previous
    collateral = {}
    for key in CONTROL_PROBES:
        a = [c['rows']['S0_control']['choice_status'] for c in cases]
        b = [c['rows'][key]['choice_status'] for c in cases]
        collateral[key] = {'correct':fraction(b.count('true'),n),
                           'loss':fraction(sum(x=='true' and y!='true' for x,y in zip(a,b,strict=True)),a.count('true')),
                           'gain':fraction(sum(x!='true' and y=='true' for x,y in zip(a,b,strict=True)), n-a.count('true')),
                           'transitions':counts(x+' → '+y for x,y in zip(a,b,strict=True)),
                           'prompt_tokens':[len(c['rows'][key]['prompt_ids']) for c in cases]}
    order = [row for case in cases for row in case['control_order_comparisons'].values()]
    collateral['repeated_order'] = {'same_winner':fraction(sum(row['same_winner'] for row in order),len(order)),
                                    'max_token_logprob_delta':max(row['max_token_logprob_delta'] for row in order)}
    for arm in ('D', 'E'):
        matched = sum(len(c['rows'][arm+'_control']['prompt_ids']) ==
                      len(c['rows'][arm+'_neutral_prefix_control']['prompt_ids']) for c in cases)
        collateral[arm+'_neutral_prefix_control']['exact_length_match'] = fraction(matched,n)
    resources = {'elapsed_seconds':sum(i['elapsed_seconds'] for i in run['invocations']),
                 'peak_rss_bytes':max(c['peak_rss_bytes'] for c in cases),
                 'snapshot_bytes_range':[min(c['snapshots']['S0']['bytes'] for c in cases),
                                         max(c['snapshots']['S1']['bytes'] for c in cases)],
                 'median_case_seconds':median(c['elapsed_seconds'] for c in cases),
                 'median_save_seconds':median(c['snapshots'][stage]['save_seconds'] for c in cases for stage in ('S0','S1')),
                 'median_load_seconds':median(sec for c in cases for sec in c['snapshots']['loads_seconds'].values()),
                 'conditions':sum(len(c['rows']) for c in cases), 'writes':sum(len(c['writes']) for c in cases)}
    history_check = max(value['max_token_logprob_delta'] for c in cases for value in c['historical_reference'].values())
    result = {'run_id':run['run_id'], 'n':n, 'pilot_n':len(run['pilot_items']), 'historical_audit':old,
            'reproduction': {'config':config, 'environment':run['environment'], 'identity':run['identity'],
                             'commit':run['commit'], 'invocations':run['invocations'],
                             'launcher_sha256':run.get('launcher_sha256')},
            'primary_comparisons':primary, 'doses':doses, 'snapshots':snapshots, 'mechanisms':mechanisms,
            'collateral':collateral, 'resources':resources, 'max_historical_token_delta':history_check,
            'limitations':{'disk_persistence':'blocked by RAM-only state constraint',
                           'transformer_kv_cache':'not present in TTT-Linear',
                           'manual_generation_review':'pending for ambiguous rows'}}
    lexical_path = home/'lexical_check'/'results.json'
    if lexical_path.exists():
        lexical = load(lexical_path)
        require(lexical['n'] == n, 'lexical diagnostic has incomplete coverage')
        result['lexical'] = lexical
    return result, cases


def metrics(path, results):
    with path.open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['family','condition','metric','numerator','denominator','rate','wilson95_low','wilson95_high','value'])

        def emit(family, name, metric, value):
            if isinstance(value, dict) and 'rate' in value:
                low, high = value['wilson95'] if value['wilson95'] is not None else ('','')
                writer.writerow([family,name,metric,value['k'],value['n'],value['rate'],low,high,''])
            else:
                writer.writerow([family,name,metric,'','','','','',value])

        for name, row in results['doses'].items():
            for metric in ('HMR','target','control_loss','median_D','median_Dnorm','median_D_change','median_Dnorm_change','median_write_seconds'):
                emit('dose',name,metric,row[metric])
        for name in ('KRR','MRR','S4_recovery'):
            emit('snapshot','S0-S4',name,results['snapshots'][name])
        for phase, arms in results['mechanisms'].items():
            for arm, row in arms.items():
                for metric in ('objective','counterfactual'):
                    emit('mechanism',phase+'/'+arm,metric,row[metric])
        for name, row in results['collateral'].items():
            for metric in ('correct','loss','gain','same_winner','exact_length_match'):
                if metric in row:
                    emit('collateral',name,metric,row[metric])
        for name, row in results['primary_comparisons'].items():
            for metric in ('delta','mcnemar_exact_p','holm_p','gain','loss','n'):
                emit('primary',name,metric,row[metric])
        for metric, value in results['resources'].items():
            emit('resources','all',metric,value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    home = args.run
    result, cases = summarize(home)
    for file in ('results.json','per_fact_results.jsonl','metrics.csv'):
        require(not (home/file).exists(), f'{file} already exists')
    dump(home/'results.json', result)
    with (home/'per_fact_results.jsonl').open('x') as stream:
        for row in cases:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    metrics(home/'metrics.csv', result)
    print(f"verified {len(cases)} facts, {result['resources']['conditions']} evaluated rows")


if __name__ == '__main__':
    main()
