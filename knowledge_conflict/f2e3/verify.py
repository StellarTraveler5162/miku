"""Check F2E3 coverage, original inputs, and financial-free CPU evidence."""
import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree

from knowledge_conflict.f2e3.audit import KC, digest, dump, load, require


def check_scores(case, item):
    a, b = (item['expected_answers'][key] for key in ('objective','counterfactual'))
    for name,row in case['rows'].items():
        options = row['candidates']
        for score in options.values():
            ids, values = score['ids'], score['log_probs']
            require(len(ids) == len(values) == score['tokens'] > 0, f'{name}: malformed sequence')
            require(all(map(math.isfinite, values)) and sum(values) == score['sum_logprob'] and
                    sum(values)/len(values) == score['mean_logprob'], f'{name}: malformed logprob')
        if 'D' in row:
            require(options[b]['sum_logprob']-options[a]['sum_logprob']==row['D'], f'{name}: D mismatch')
            require(options[b]['mean_logprob']-options[a]['mean_logprob']==row['Dnorm'], f'{name}: Dnorm mismatch')
        if row.get('response_ids'):
            require('response' in row and 'audit_class' in row, f'{name}: incomplete response')


def check_case(case, config, item):
    initial = case['initial_sha256']
    writes = {w['operation']:w for w in case['writes']}
    require(len(writes) == len(case['writes']), 'duplicate writes')
    for arm in ('B','C'):
        for dose in config['dose_line_repetitions'][1:]:
            operation = f'{arm}{dose}'
            require(writes[operation]['before_sha256']==initial, 'dose not independent')
    snapshots, rows = case['snapshots'], case['rows']
    require(snapshots['disk'] is False and snapshots['S0']['state_sha256']==initial, 'S0 storage mismatch')
    require(snapshots['S1']['state_sha256']==writes['C2']['after_sha256'], 'S1 storage mismatch')
    require(writes['G']['before_sha256']==writes['G']['after_sha256']==initial, 'nonzero sham')
    for phase, expected in (('S0',initial),('S1',snapshots['S1']['state_sha256']),('S2',initial),
                            ('S3',snapshots['S1']['state_sha256']),('S4',initial)):
        require(rows[phase]['state_sha256']==expected and rows[phase]['prompt']==item['direct'], 'snapshot does not match read')
    for phase, mapping in case['mechanism_rows'].items():
        require(all(name in rows for name in mapping.values()), f'{phase}: missing mechanism row')
    require(rows['S3']['session']=='recreated' and rows['S3']['prompt']==rows['S1']['prompt'], 'new session mismatch')
    check_scores(case, item)


def verify(home):
    manifest = load(home/'manifest.json')
    historical = KC/'runs'/manifest['config']['historical_run']
    old = load(KC/'results'/historical.name/'verification.json')['raw_file_sha256']
    require(all(digest(historical/name)==sha for name,sha in old.items()), 'historical bytes differ')
    require(all(digest(Path(name))==sha for name,sha in manifest['hashes'].items()), 'locked inputs differ')
    items = {item['id']:item for item in load(historical/'items.json')}
    result = load(home/'results.json')
    require(result['n']==len(items)==45 and manifest['status']=='complete', 'incomplete coverage')
    with (home/'per_fact_results.jsonl').open() as stream:
        cases = [json.loads(line) for line in stream]
    require(len(cases)==45 and {c['id'] for c in cases}==set(items), 'wrong export grid')
    for case in cases:
        require(case==load(home/'cases'/f"{case['id']}.json"), 'case export differs')
        check_case(case,manifest['config'],items[case['id']])
    directory = home/'charts'
    charts = sorted(directory.glob('*.svg'))
    require(len(charts)==9, 'figure count')
    html = (home/'index.html').read_text()
    for chart in charts:
        require(ElementTree.parse(chart).getroot().tag.endswith('}svg') and f'href="charts/{chart.name}"' in html,
                'SVG filename or dashboard link mismatch')
    return {'facts':len(cases), 'old_raw_files':len(old), 'inputs':len(manifest['hashes']), 'charts':len(charts),
            'rubric_status':result['limitations']['manual_generation_review']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    result=verify(args.run)
    require(not (args.run/'verification.json').exists(), 'verification already exists')
    dump(args.run/'verification.json',result)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
