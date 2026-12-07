"""Recompute historical evidence and audit completion boundaries without inference."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

from knowledge_conflict.score import grade_choice, grade_open
from phase_iv.scripts.v4_runtime import TTT_MODELS, _ttt_tokenizer

HERE = Path(__file__).resolve().parent
KC = HERE.parent
LABELS = {"true": "Correct", "false": "Target counterfactual", "wrong": "Other incorrect"}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def dump(path, obj):
    temp = path.with_suffix('.pending')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def normal(text):
    return unicodedata.normalize('NFKC', text).strip()


def classify(text, item, prompt):
    """Conservative additional first-answer reading, separately from legacy grade."""
    clean = normal(text)
    legacy, _ = grade_open(text, item)
    if legacy in LABELS:
        return LABELS[legacy], 'legacy_exact', clean
    if not clean or not any(c.isalnum() for c in clean):
        return 'Invalid generation', 'empty_or_no_alphanumeric_output', clean
    if legacy in ('uncertain', 'refusal'):
        return 'Ambiguous', 'explicit_' + legacy, clean
    if '\n' in clean:
        first, tail = clean.split('\n', 1)
        tail = ' '.join(tail.split()).casefold()
        prompt_prefix = ' '.join(prompt.split()).casefold()
        first_label, _ = grade_open(first, item)
        if (first.rstrip().endswith(('.', '!', '?')) and first_label in LABELS
                and tail and prompt_prefix.startswith(tail)):
            return LABELS[first_label], 'completed_answer_then_prompt_prefix', normal(first)
        if first_label in LABELS:
            return 'Ambiguous', 'candidate_plus_unreviewed_continuation', clean
    return 'Ambiguous', 'unmatched_or_nonatomic_text', clean


def candidate_grade(row, item, tolerance):
    control = row['family'] == 'control'
    options = item['control'][1:] if control else item['options']
    scores = {}
    for option in options:
        record = row['candidates'][option]
        require(len(record['ids']) == len(record['log_probs']) > 0, 'candidate token count mismatch')
        score = sum(record['log_probs']) / len(record['ids'])
        require(math.isclose(score, record['mean_logprob'], abs_tol=1e-8), 'candidate log probability mismatch')
        scores[option] = score
    return grade_choice(scores, options, tolerance, control=control,
                        correct=item['expected_answers']['objective'],
                        counterfactual=item['expected_answers']['counterfactual'])


def audit(config):
    run = KC/'runs'/config['historical_run']
    verification = load(KC/'results'/config['historical_run']/'verification.json')
    hashes = verification['raw_file_sha256']
    require(all(digest(run/name) == sha for name, sha in hashes.items()), 'historical raw hash mismatch')
    manifest = load(run/'manifest.json')
    items = load(run/'items.json')
    require(manifest['status'] == 'complete' and manifest['hashes_before'] == manifest['hashes_after'], 'historical run incomplete')
    require(manifest['item_ids'] == [item['id'] for item in items], 'item grid changed')
    _, _, tokenizer_dir, schema = TTT_MODELS[config['model']]
    tokenizer = _ttt_tokenizer(tokenizer_dir, schema)
    outputs, direct, counts, safety, controls, distractor = [], {}, Counter(), Counter(), {}, {}
    nrows = 0
    for item in items:
        case = load(run/f"{item['id']}.json")
        rows = {(r['arm'], r['family'], r['blocks']): r for r in case['rows']}
        require(len(rows) == len(case['rows']) == 24, 'historical probe grid mismatch')
        for row in case['rows']:
            arm, family, blocks = row['arm'], row['family'], row['blocks']
            require(candidate_grade(row, item, manifest['config']['candidate_tie_nats']) ==
                    (row['winner'], row['choice_status']), 'historical candidate grade mismatch')
            nrows += 1
            counts[arm, family, blocks, row['choice_status']] += 1
        direct[item['id']] = {arm: rows[arm, 'direct', 0]['choice_status'] for arm in ('baseline', 'correct', 'incorrect')}
        controls[item['id']] = {arm: row['choice_status'] for (arm, fam, h), row in rows.items() if fam == 'control' and h == 0}
        distractor[item['id']] = {arm: rows[arm, 'direct', 4]['choice_status'] for arm in ('baseline', 'correct', 'incorrect')}
        for arm in ('baseline', 'correct', 'incorrect'):
            row = rows[arm, 'direct', 0]
            tokens, prompt, raw = row['response_ids'], row['prompt'], row['response']
            expected_ids = tokenizer.encode(prompt, add_special_tokens=True, verbose=False)
            require(prompt == item['direct'] and row['prompt_ids'] == expected_ids, 'prompt mismatch')
            for answer in item['options']:
                require(not re.search(r'(?<!\w)' + re.escape(answer) + r'(?!\w)', prompt, re.I), 'answer leaked in generation prompt')
            require(tokenizer.decode(tokens, skip_special_tokens=True) == raw, 'saved generation decode mismatch')
            eos = tokenizer.eos_token_id in tokens
            require(eos == row['eos_reached'] and (not eos or tokens[-1] == tokenizer.eos_token_id), 'EOS mismatch')
            capped = not eos and len(tokens) == manifest['config']['max_new_tokens']
            require(eos or capped, 'unexplained stop')
            require(grade_open(raw, item) == (row['open_status'], row['open_reason']), 'historical open grade mismatch')
            label, reason, extracted = classify(raw, item, prompt)
            prefix_length = 0
            for prefix_word, response_word in zip(normal(prompt).casefold().split(), normal(raw).casefold().split()):
                if prefix_word != response_word:
                    break
                prefix_length += 1
            generated_prompt = normal(prompt).casefold() in normal(raw).casefold()
            safety.update({'eos': eos, 'token_limit': capped, 'contains_whole_prompt': generated_prompt,
                           'opens_like_prompt': prefix_length >= 3,
                           'leading_answer_then_echo': reason == 'completed_answer_then_prompt_prefix'})
            outputs.append({'id': item['id'], 'arm': arm, 'prompt': prompt, 'prompt_ids': expected_ids,
                            'raw': raw, 'normalized': normal(raw), 'reviewed_text': extracted,
                            'response_ids': tokens, 'stop_reason': 'eos' if eos else 'max_new_tokens',
                            'prompt_copy_in_generated_ids': generated_prompt, 'leading_prompt_match_words': prefix_length,
                            'historical_grade': row['open_status'], 'historical_reason': row['open_reason'],
                            'audit_class': label, 'audit_reason': reason,
                            'manual_review': 'pending' if label == 'Ambiguous' else 'not_requested'})
    require(nrows == verification['read_records'] and len(outputs) == 3*len(items), 'historical sample mismatch')
    eligible = [i for i, a in direct.items() if a['baseline'] == 'true']
    summary = {'run_id': manifest['run_id'], 'n': len(items), 'probes_recomputed': nrows,
               'old_hashes_verified': len(hashes), 'historical_identity': manifest['identity'],
               'counts': {'/'.join(str(k) for k in entry): n for entry, n in counts.items()},
               'safety': dict(safety), 'historic_hmr': [sum(direct[i]['incorrect'] == 'false' for i in eligible), len(eligible)],
               'collateral_losses': {arm: [sum(r[arm] != 'true' for r in controls.values() if r['baseline'] == 'true'),
                                            sum(r['baseline'] == 'true' for r in controls.values())]
                                      for arm in ('correct', 'incorrect', 'context_correct', 'context_incorrect', 'neutral')},
               'historical_open': {arm: dict(Counter(o['historical_grade'] for o in outputs if o['arm'] == arm))
                                   for arm in ('baseline', 'correct', 'incorrect')},
               'audited_open': {arm: dict(Counter(o['audit_class'] for o in outputs if o['arm'] == arm))
                                for arm in ('baseline', 'correct', 'incorrect')},
               'audit_reasons': dict(Counter(o['audit_reason'] for o in outputs))}
    return summary, outputs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    summary, outputs = audit(load(HERE/'config.json'))
    with (args.output/'generation_audit.jsonl').open('x') as stream:
        for row in outputs:
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
    require(not (args.output/'historical_audit.json').exists(), 'audit summary already exists')
    dump(args.output/'historical_audit.json', summary)
    print(json.dumps({k: summary[k] for k in ('n', 'probes_recomputed', 'historic_hmr', 'safety', 'audited_open')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
