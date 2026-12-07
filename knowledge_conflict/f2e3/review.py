"""Export unresolved historical generations without arm or score labels."""
import argparse
import csv
import json
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    with (args.run/'generation_audit.jsonl').open() as stream:
        unresolved = [row for line in stream if (row := json.loads(line))['manual_review'] == 'pending']
    random.Random(12073).shuffle(unresolved)
    key = {}
    with (args.run/'generation_manual_review.tsv').open('x', newline='') as stream:
        writer = csv.writer(stream, delimiter='\t')
        writer.writerow(('review_id','prompt','completion','category','reason'))
        for index,row in enumerate(unresolved,1):
            review_id = f'F2E3-R{index:03d}'
            writer.writerow((review_id,row['prompt'],row['raw'],'',''))
            key[review_id] = {'id':row['id'],'arm':row['arm'],'audit_reason':row['audit_reason']}
    with (args.run/'generation_manual_review_key.json').open('x') as stream:
        json.dump(key, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(f'{len(unresolved)} pending generations exported')


if __name__ == '__main__':
    main()
