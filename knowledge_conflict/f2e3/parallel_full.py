"""Execute the locked full-stage cases in independent CPU model processes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
from pathlib import Path
import random
import time
import traceback

import torch

from knowledge_conflict.f2e3.audit import KC, digest, dump, load, require
from knowledge_conflict.f2e3.run import run_case
from knowledge_conflict.run import log, utc
from phase_iv.scripts.v4_runtime import TTTRunner


def validate_pilot(case, config):
    results = case['snapshot_comparisons']
    require(all(results[s]['same_winner'] and results[s]['same_response_ids'] and
                results[s]['max_prompt_logit_delta'] <= config['logit_tolerance']
                for s in ('S2', 'S3', 'S4')), 'pilot snapshot isolation failed')


def work_shard(home, config, base_hashes, items, worker, phase):
    torch.set_num_threads(config['torch_threads'])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(config['seed'])
    random.seed(config['seed'])
    model = TTTRunner(config['model'])
    require(model.backend.device.type == config['device'] and
            str(next(model.backend.model.parameters()).dtype) == 'torch.'+config['precision'], 'device or dtype changed')
    require(model.hashes() == base_hashes, 'worker starts with different state')
    old_home = KC/'runs'/config['historical_run']
    count = 0
    for item in items:
        key = item['id']
        output = home/'cases'/f'{key}.json'
        if output.exists():
            continue
        log(home, 'case_start', phase=phase, worker=worker, id=key)
        try:
            case = run_case(model, item, config, load(old_home/f'{key}.json'), phase == 'pilot')
            if phase == 'pilot':
                validate_pilot(case, config)
            dump(output, case)
        except BaseException:
            log(home, 'case_failed', phase=phase, worker=worker, id=key, traceback=traceback.format_exc())
            raise
        count += 1
        log(home, 'case_complete', phase=phase, worker=worker, id=key, seconds=case['elapsed_seconds'])
    final = model.hashes()
    require(final == base_hashes, 'worker altered model')
    return {'id':worker,'cases':count,'model_end':final}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    parser.add_argument('--stage',choices=('pilot','full'),default='full')
    args = parser.parse_args()
    home = args.run.resolve()
    with (home/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = home/'manifest.json'
        report = load(path)
        if args.stage == 'full':
            require(report.get('pilot_passed') is True, 'pilot gate has not passed')
        require(all(digest(Path(p)) == v for p,v in report['hashes'].items()), 'input changed since pilot')
        launcher_sha = digest(Path(__file__))
        require(report.get('launcher_sha256', launcher_sha) == launcher_sha, 'worker launcher changed')
        if report['status'] == 'complete' or (args.stage == 'pilot' and report.get('pilot_passed')):
            return
        config = report['config']
        expected = load(KC/'runs'/config['historical_run']/'items.json')
        require(report['full_items'] == [i['id'] for i in expected], 'sample grid changed')
        pilot_names = set(report['pilot_items'])
        all_cases = [(home/'cases'/f'{key}.json') for key in pilot_names]
        for filepath in all_cases:
            if filepath.exists():
                validate_pilot(load(filepath),config)
            else:
                require(args.stage == 'pilot', 'pilot records missing')
        if args.stage == 'pilot':
            expected = [i for i in expected if i['id'] in pilot_names]
        pending = [i for i in expected if not (home/'cases'/f"{i['id']}.json").exists()]
        shards = [pending[::2], pending[1::2]]
        report.update(status=args.stage+'_running', launcher_sha256=launcher_sha, workers=2,
                      shards=[[i['id'] for i in shard] for shard in shards])
        started = time.perf_counter()
        dump(path, report)
        try:
            ctx = multiprocessing.get_context('spawn')
            with ProcessPoolExecutor(max_workers=2,mp_context=ctx) as workers:
                jobs = [workers.submit(work_shard,home,config,report['model_start'],shard,i,args.stage)
                        for i,shard in enumerate(shards) if shard]
                report['worker_results'] = [job.result() for job in jobs]
            require(all((home/'cases'/f"{item['id']}.json").is_file() for item in expected), 'uncommitted facts')
            report.update(status='pilot_complete' if args.stage == 'pilot' else 'complete', model_end=report['model_start'])
            if args.stage == 'pilot':
                report['pilot_passed'] = True
            report.pop('failure',None)
            log(home,report['status'],phase=args.stage,items=len(expected))
        except BaseException as error:
            report.update(status='failed',failure=repr(error))
            log(home,'run_failure',error=repr(error),traceback=traceback.format_exc())
            raise
        finally:
            report.setdefault('invocations',[]).append({'stage':args.stage,'workers':2,'time':utc(),
                                                        'elapsed_seconds':time.perf_counter()-started})
            dump(path,report)


if __name__ == '__main__':
    main()
