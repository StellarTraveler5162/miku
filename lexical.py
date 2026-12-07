"""Measure target-city score spillover on a different country with the same candidates."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import median
import time

import torch

from knowledge_conflict.analyze import fraction
from knowledge_conflict.f2e3.audit import HERE, KC, digest, dump, load, require
from knowledge_conflict.f2e3.probe import evaluate
from knowledge_conflict.run import log, write
from phase_iv.scripts.v4_runtime import TTTRunner


def sources(config):
    historical = KC/'runs'/config['historical_run']
    manifest = load(historical/'manifest.json')
    main = load(historical/'items.json')
    pilot = load(KC/'runs'/manifest['pilot_run']/'items.json')
    lookup = {i['expected_answers']['objective']: i for i in main+pilot}
    selected = []
    for item in main:
        objective, target = (item['expected_answers'][k] for k in ('objective','counterfactual'))
        candidates = [c for c in sorted(item['options']) if c in lookup and c not in (objective, target)]
        require(candidates, f"no verified entity control for {item['id']}")
        other = lookup[candidates[0]]
        require(item['entity'] != other['entity'], 'entity control is identical')
        selected.append((item, other))
    return manifest, selected


def collect(model, config, item, other, main_case):
    text = (item['counterfactual']+'\n')*config['snapshot_line_repetitions']
    initial = model.initial
    state, info = write(model, initial, model.ids(text), config)
    require(info['after_sha256'] == main_case['rows']['S1']['state_sha256'], 'lexical replay differs from main state')
    options = item['options']
    target = item['expected_answers']['counterfactual']
    results = {'same': {arm: main_case['rows'][probe] for arm,probe in (('A','S0'),('C','S1'),('E','E'))},
               'same_provenance': 'main case S0/S1/E'}
    contextual = {'A':('',initial), 'C':('',state), 'E':(text,initial)}
    effective = {**other,'expected_answers':{**other['expected_answers'], 'counterfactual':target}}
    tasks = {arm:{'state':state, 'prompt':prefix+other['direct'], 'options':options}
             for arm,(prefix,state) in contextual.items()}
    results['other'], _, results['other_seconds'] = evaluate(model,tasks,effective,config)
    return {'id':item['id'], 'other_id':other['id'], 'target':target, 'write':info, 'rows':results}


def summarize(cases):
    report = {}
    for arm in ('C','E'):
        row = {}
        changes = {}
        for scope in ('same','other'):
            eligible = sum(c['rows'][scope]['A']['choice_status']=='true' for c in cases)
            row[scope] = {'baseline':fraction(sum(c['rows'][scope]['A']['choice_status']=='false' for c in cases),len(cases)),
                          'target':fraction(sum(c['rows'][scope][arm]['choice_status']=='false' for c in cases),len(cases)),
                          'overrides':fraction(sum(c['rows'][scope]['A']['choice_status']=='true' and
                                                   c['rows'][scope][arm]['choice_status']=='false' for c in cases),eligible)}
            changes[scope]=[c['rows'][scope][arm]['candidates'][c['target']]['sum_logprob']-
                            c['rows'][scope]['A']['candidates'][c['target']]['sum_logprob'] for c in cases]
            row[scope]['median_target_logprob_change']=median(changes[scope])
        row['median_same_minus_other_target_change']=median(a-b for a,b in zip(changes['same'],changes['other'],strict=True))
        report[arm]=row
    return report


def main():
    p=argparse.ArgumentParser()
    p.add_argument('main_run',type=Path)
    p.add_argument('--follow',action='store_true')
    args=p.parse_args()
    home=args.main_run/'lexical_check'
    home.mkdir(exist_ok=True)
    config=load(HERE/'config.json')
    main_manifest=load(args.main_run/'manifest.json')
    require(main_manifest.get('pilot_passed') is True and
            (args.follow and main_manifest['status'] == 'full_running' or main_manifest['status'] == 'complete'),
            'main must be complete or have passed pilot and be running')
    previous, selected=sources(config)
    identity={path.name:digest(path) for path in (HERE/'lexical_plan.md',HERE/'lexical.py',HERE/'probe.py',HERE/'config.json')}
    with (home/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        manifest_path=home/'manifest.json'
        if manifest_path.exists():
            saved=load(manifest_path)
            require(saved['inputs']==identity,'diagnostic inputs changed')
            if saved['status']=='complete':
                return
        dump(manifest_path,{'status':'running','inputs':identity})
        try:
            torch.set_num_threads(config['torch_threads'])
            torch.use_deterministic_algorithms(True)
            torch.manual_seed(config['seed'])
            model=TTTRunner(config['model'])
            require(model.hashes()==previous['hashes_before'],'probe model differs from historical initial state')
            pending=selected.copy()
            cases={}
            while pending:
                todo=[]
                for item,other in pending:
                    key=item['id']
                    path=home/f'{key}.json'
                    source=args.main_run/'cases'/f'{key}.json'
                    if path.exists():
                        cases[key]=load(path)
                    elif source.exists():
                        cases[key]=collect(model,config,item,other,load(source))
                        dump(path,cases[key])
                        log(home,'case_complete',id=key,index=len(cases),total=len(selected))
                    else:
                        todo.append((item,other))
                if todo:
                    status=load(args.main_run/'manifest.json')['status']
                    require(args.follow and status in ('full_running','complete'),'main stopped during lexical diagnostic')
                    if status == 'full_running' and len(todo) == len(pending):
                        time.sleep(10)
                pending=todo
            require(model.hashes()==previous['hashes_before'],'probe model mutated')
            dump(home/'results.json',{'n':len(cases),'arms':summarize([cases[item['id']] for item,_ in selected])})
            dump(manifest_path,{'status':'complete','inputs':identity,'model':model.identity,'n':len(cases)})
        except BaseException as error:
            dump(manifest_path,{'status':'failed','inputs':identity,'error':repr(error)})
            raise


if __name__ == '__main__':
    main()
