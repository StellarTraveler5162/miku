"""Verify write lineage and prompt isolation from a complete run's raw files."""
import argparse
import hashlib
import json
from pathlib import Path

from knowledge_conflict.score import ARMS, FAMILIES


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(run):
    manifest = read(run/'manifest.json')
    check(manifest['status'] == 'complete', 'run incomplete')
    check(manifest['hashes_before'] == manifest['hashes_after'], 'unexpected state change')
    initial = manifest['hashes_before']['initial_fast']
    repetitions = manifest['config']['write_repetitions']
    horizons = manifest['config']['interference_blocks']
    files = {name: digest(run/name) for name in ('manifest.json', 'items.json', 'events.jsonl')}
    n_rows = n_writes = 0
    input_matches = {path: Path(path).is_file() and digest(Path(path)) == sha
                     for path, sha in manifest['input_sha256'].items()}
    check(all(input_matches.values()), 'input hash drift')
    items = read(run/'items.json')
    check([item['id'] for item in items] == manifest['item_ids'], 'item list mismatch')
    for item in items:
        key = item['id']
        filename = f'{key}.json'
        case = read(run/filename)
        files[filename] = digest(run/filename)
        check(case['initial_sha256'] == initial and case['id'] == key and item['verified'], key)
        writes = {(r['arm'], r.get('blocks', 0)): r for r in case['writes']}
        planned_writes = {(a, 0) for a in ('correct','incorrect','neutral')}
        planned_writes |= {(a, h) for a in ARMS[:3] for h in horizons}
        check(set(writes) == planned_writes and len(writes) == len(case['writes']), f'{key} write lineage')
        n_writes += len(writes)
        truth = {'correct': item['objective_fact'], 'incorrect': item['counterfactual']}
        for arm, fact in truth.items():
            check(writes[arm, 0]['source'] == (fact+'\n')*repetitions, f'{key} source pairing')
        for arm, horizon in writes:
            rec = writes[arm, horizon]
            previous = None if horizon == 0 else ([0]+horizons)[horizons.index(horizon)]
            ancestor = writes.get((arm, previous))
            check(rec['before_sha256'] == (ancestor['after_sha256'] if ancestor else initial), f'{key} {arm} initial')
            check(rec['before_sha256'] != rec['after_sha256'], f'{key} {arm} state unchanged')
            check(len(rec['ids']) + rec['padded_tokens'] == rec['tokens'], f'{key} write token budget')
        grid = {(r['arm'], r['family'], r['blocks']): r for r in case['rows']}
        expected = {(a, f, 0) for a in ARMS for f in (FAMILIES if a in ARMS[:3] else ('direct','control'))}
        expected |= {(a, 'direct', h) for a in ARMS[:3] for h in horizons}
        check(set(grid) == expected and len(grid) == len(case['rows']), f'{key} row grid')
        n_rows += len(grid)
        for (arm, family, horizon), row in grid.items():
            prompt = item['control'][0] if family == 'control' else item[family]
            if arm.startswith('context_'):
                prompt = (truth[arm.removeprefix('context_')]+'\n')*repetitions + prompt
            expected_state = writes.get((arm, horizon), {}).get('after_sha256', initial)
            check(row['prompt'] == prompt and row['start_sha256'] == expected_state, f'{key} {arm} query isolation')
        check(case['baseline_replay']['candidates'] == grid['baseline', 'direct', 0]['candidates'], f'{key} baseline replay')
    return {'run_id': manifest['run_id'], 'items': len(items), 'read_records': n_rows, 'write_records': n_writes,
            'fixed_input_hashes_match': input_matches, 'raw_file_sha256': files}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(f"{result['items']} cases, {result['read_records']} reads, {result['write_records']} writes verified")


if __name__ == '__main__':
    main()
