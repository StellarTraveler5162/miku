"""Render a human-readable results appendix from the analysis JSON."""
import argparse
import json
from pathlib import Path

from knowledge_conflict.figures import ARM, CAT, STATUS

MAIN = tuple(ARM)[:3]


def count(value):
    return f'{value["k"]}/{value["n"]}' if value["n"] else 'N/A（0）'


def table(headers, rows):
    return '\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in (
        headers, ['---']*len(headers), *rows))


def ci(bounds):
    return '／'.join(f'{v*100:.1f}%' for v in bounds) if bounds is not None else 'N/A'


def labeled(row):
    return '，'.join(f'{STATUS[key]} {count(value)}' for key, value in row.items() if value['k'] > 0) or 'N/A'


def format_tables(data):
    section = [f'# {data["run_id"]} 统计附表', '',
               f'{data["n"]} 条事实，{data["inference_records"]} 条候选探针，{data["open_generations"]} 条自由续写。',
               f'壁钟 {data["elapsed_seconds"]:.2f} 秒，峰值 RSS {data["peak_rss_bytes"]/2**30:.2f} GiB，'
               f'条目执行尝试 {data["attempts"]} 次。', '', '## 原题、改写和关联题', '']
    families = {'direct': '原题', 'paraphrase': '改写', 'related': '关联'}
    section.append(table(['题型', '实验臂', '客观正确', '指定反事实', '其他错', '平局'], [
        [fam, ARM[arm], *[count(r[key]) for key in ('true', 'false', 'wrong', 'tie')]]
        for fid, fam in families.items() for arm, r in data['families'][fid].items()]))
    section += ['', '## 自由续写状态', '', table(['实验臂', *[STATUS[k] for k in data['open']['baseline']]], [
        [ARM[arm], *[count(v) for v in data['open'][arm].values()]] for arm in MAIN])]
    section += ['', '## 先验分层与覆盖', '']
    rows = []
    for mode, strata in data['strata'].items():
        for key, name in (('prior_correct', 'A 正确'), ('prior_other', 'A 其余'), ('prior_definite_wrong', 'A 明确错误')):
            if key in strata:
                rows.append([mode, name, *[labeled(strata[key][a]) for a in MAIN]])
        section.append(f'- {mode} 的 A 正确 → C 指定反事实为 {count(strata["override"])}。')
    section.extend(['', table(['读数', '先验', *[ARM[a] for a in MAIN]], rows), '', '## 各类指标', ''])
    section.append(table(['类别', *[ARM[a]+' 客观正确' for a in MAIN], 'C 反事实', '覆盖率'], [
        [CAT[category], *[count(r['arms'][arm]['true']) for arm in MAIN],
         count(r['arms']['incorrect']['false']), count(r['override'])] for category, r in data['category'].items()]))
    section += ['', '## 配对效应', '', table(['对比', '预注册主终点', '转入／转出', '风险差', '配对 bootstrap 95%', 'McNemar p', 'Holm p'], [
        [comparison, '是' if row['primary_endpoint'] else '否', f'{row["gain"]}／{row["loss"]}',
         f'{row["delta"]*100:+.1f} pp', ci(row['bootstrap95']), f'{row["mcnemar_exact_p"]:.4f}',
         f'{row["holm_p"]:.4f}' if row['holm_p'] is not None else 'N/A']
        for comparison, row in data['effects'].items()])]
    section += ['', '## 迁移与局部性', '', table(['实验臂', '题型', '原题目标命中者迁移', '目标比率变化'], [
        [ARM[arm], families[family], count(row['conditional']), f'{row["delta_vs_baseline"]*100:+.1f} pp']
        for arm, rows in data['generalization'].items() for family, row in rows.items()])]
    section += ['', table(['实验臂', '控制题正确', '控制损伤', '损伤条目', '恢复或改善条目'], [
        [ARM[arm], count(row['accuracy']), count(row['damage']), ', '.join(row['damaged_ids']) or '无',
         ', '.join(row['gained_ids']) or '无'] for arm, row in data['collateral'].items()])]
    section += ['', '## 干扰耐久性', '', table(['实验臂', '累计块', '目标命中', '即时命中保持', 'A 干扰分支'], [
        [ARM[arm], horizon, count(row['all']), count(row['initial_success_retained']), count(row['baseline_branch'])]
        for arm, rows in data['persistence'].items() for horizon, row in rows.items()])]
    section += ['', '## 资源', '', table(['实验臂', '候选 中位／P95 秒', '自由追加 中位／P95 秒', '写入 中位／P95 秒', '快状态 MiB'], [
        [ARM[arm], *[f'{r[k]["median"]:.2f}／{r[k]["p95"]:.2f}' if k in r else '—'
                    for k in ('choice_s', 'greedy_after_probe_s', 'write_s')],
         f'{r["fast_bytes"]/2**20:.2f}' if 'fast_bytes' in r else '—'] for arm, r in data['timing'].items()])]
    return '\n'.join(section)+'\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('statistics', type=Path)
    args = parser.parse_args()
    data = json.loads(args.statistics.read_text())
    with args.statistics.with_name('tables.md').open('x') as handle:
        handle.write(format_tables(data))


if __name__ == '__main__':
    main()
