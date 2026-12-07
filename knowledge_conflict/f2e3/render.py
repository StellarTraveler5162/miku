"""Render F2E3 evidence to Markdown, offline HTML, and standalone SVGs."""
import argparse
from html import escape
from pathlib import Path
from statistics import median

from knowledge_conflict.f2e3.analyze import ARMS, STAGES
from knowledge_conflict.f2e3.audit import load, require
from knowledge_conflict.figures import BLUE, GRAY, RED, TEAL, bars, label, svg

COLORS = (BLUE, RED, GRAY, TEAL, '#B58E40')


def ratio(r):
    return f"{r['k']}/{r['n']}" if r['n'] else 'N/A（0）'


def rate_text(r):
    if r['rate'] is None:
        return ratio(r)
    low, high = r['wilson95']
    return f"{ratio(r)}，{r['rate']:.1%}（Wilson 95% CI {low:.1%}–{high:.1%}）"


def bar(title, subtitle, points):
    return bars(title, subtitle, [(name, r['rate'], ratio(r), color) for name, r, color in points])


def lines(title, subtitle, points, ylabel):
    lows = [v for series in points.values() for _,v in series]
    mn, mx = min(0,min(lows)), max(0,max(lows))
    span = max(1e-6,mx-mn)
    x0, y0, width, height = 85, 246, 564, 162
    y = lambda val: y0-height*(val-mn)/span
    x = lambda dose: x0+width*dose/8
    parts = [label(16, 76, ylabel, size=11)]
    for tick in range(5):
        val = mn+span*tick/4
        py = y(val)
        parts.extend([f'<line x1="{x0}" x2="{x0+width}" y1="{py}" y2="{py}" stroke="#e4e8f0"/>',
                      label(x0-8, py+3, f'{val:.2f}', size=11, anchor='end')])
    for dose in (0,1,2,4,8):
        parts.append(label(x(dose),y0+20,dose,anchor='middle'))
    for index,(name,series) in enumerate(points.items()):
        color=COLORS[index]
        coords=' '.join(f'{x(dose)},{y(val)}' for dose,val in series)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.5"/>')
        for dose,val in series:
            parts.append(f'<circle cx="{x(dose)}" cy="{y(val)}" r="4" fill="{color}"><title>{escape(name)} {dose} · {val:.3f}</title></circle>')
        parts.append(label(x0+140*index,y0+47,name,color=color,weight=600))
    return svg(title,subtitle,310,''.join(parts))


def distribution(result):
    series = [(name,result['doses'][name]['D']) for name in ('C0','C1','C2','C4','C8')]
    all_values = [v for _,values in series for v in values]
    lo,hi = min(min(all_values),0),max(max(all_values),0)
    x = lambda v: 104+540*(v-lo)/max(hi-lo,1e-6)
    body = [f'<line x1="{x(0)}" x2="{x(0)}" y1="70" y2="256" stroke="#98a5bc" stroke-dasharray="4,3"/>']
    for i,(name,values) in enumerate(series):
        y=87+36*i
        body.append(label(26,y+4,name))
        for j,v in enumerate(values):
            body.append(f'<circle cx="{x(v):.2f}" cy="{y+(j%7-3)*2.6:.2f}" r="2.6" fill="{COLORS[i]}" opacity="0.76"><title>{name} · {v:.4f} nats</title></circle>')
    for value in (lo,0,hi):
        body.append(label(x(value),280,f'{value:.1f}',size=11,anchor='middle'))
    return svg('正确答案与反事实的序列概率差','每点一个事实，D = log P(反事实) − log P(客观答案)，单位 nats。',305,''.join(body))


def transition_chart(snapshots):
    names = {'true':'正确','false':'反事实','wrong':'其他错误','tie':'平局',
             'Correct':'正确','Target counterfactual':'反事实','Other incorrect':'其他错误',
             'Ambiguous':'待复核','Invalid generation':'无效生成'}
    body, y = [], 74
    for phase, series in (('候选', snapshots['transitions']), ('自由生成', snapshots['generation_transitions'])):
        body.append(label(24,y,phase,size=15,weight=600))
        y += 28
        for stage, changes in series.items():
            body.append(label(24,y,stage,weight=600))
            for index,(edge,k) in enumerate(sorted(changes.items())):
                start,end=edge.split(' → ')
                x=112+194*(index%3)
                dy=24*(index//3)
                body.append(label(x,y+dy,f'{names[start]} → {names[end]} · {k}',size=12))
            y += 32+24*((len(changes)-1)//3)
    return svg('S0–S4 知识状态转移','各相邻阶段逐事实配对，数字为样本数。',y+16,''.join(body))


def render_charts(r):
    old = r['historical_audit']
    oldmap = {'true':'Correct','false':'Target counterfactual','wrong':'Other incorrect','unresolved':'Ambiguous',
              'uncertain':'Ambiguous','refusal':'Ambiguous'}
    n = r['n']
    old_open = []
    for arm in ('baseline','correct','incorrect'):
        label_name = {'baseline':'A','correct':'B','incorrect':'C'}[arm]
        for measurement in ('Correct','Target counterfactual','Ambiguous'):
            legacy = sum(k for status,k in old['historical_open'][arm].items() if oldmap.get(status)==measurement)
            audited = old['audited_open'][arm].get(measurement,0)
            kind = {'Correct':'客观正确','Target counterfactual':'指定反事实','Ambiguous':'待复核'}[measurement]
            for method,k in (('历史',legacy),('首句',audited)):
                old_open.append((f'{label_name} {method} · {kind}', {'rate':k/n,'k':k,'n':n}, GRAY if method=='历史' else BLUE))
    snapshots = r['snapshots']
    chart = {'01-generation-audit':bar('F2E2 自由生成复核前后','整段短答与首句复核分别计数，人工待复核继续保留。',old_open),
             '02-margin-distribution':distribution(r),
             '03-dose-hmr':lines('写入剂量与候选 HMR','分母为 S0 原题答对的事实。',
                                 {a:[(d,r['doses'][f'{a}{d}']['HMR']['rate'] or 0) for d in (0,1,2,4,8)] for a in ('B','C')},'比例'),
             '04-dose-margin':lines('写入剂量与概率差','按事实取 D 与 Dnorm 的中位数。',
                                    {f'{a} {m}':[(d,r['doses'][f'{a}{d}'][k]) for d in (0,1,2,4,8)]
                                     for a in ('B','C') for m,k in (('D','median_D'),('Dnorm','median_Dnorm'))},'nats')}
    chart['05-snapshot-transitions'] = transition_chart(snapshots)
    chart['06-krr-mrr'] = bar('知识恢复与重载率','KRR 在原本正确且被覆盖子集。MRR 在成功回滚子集。',
                              [(key,snapshots[key],BLUE if i%2==0 else TEAL) for i,key in enumerate(('KRR','MRR','S4_recovery'))])
    phases = {'immediate':'即时','context_removed_with_fresh_cache':'移除上下文','rebuilt_inference_session':'新会话',
              'after_four_batches_context_removed':'干扰 ×4','after_four_batches_context_reprovided':'干扰后重给上下文'}
    mech = [(f'{arm} · {note}',r['mechanisms'][phase][arm]['counterfactual'], RED if arm in ('C','E') else BLUE)
            for phase,note in phases.items() for arm in r['mechanisms'][phase]]
    chart['07-mechanisms'] = bar('动态写入与普通上下文对照','A–G 为预注册实验臂。条形长度为指定反事实命中。',mech)
    chart['08-collateral'] = bar('算术控制损伤归因','分母为干净状态答对的控制题。',
                                 [(key,r0['loss'],BLUE if not key.endswith('prefix_control') else TEAL)
                                  for key,r0 in r['collateral'].items() if 'loss' in r0])
    v=r['resources']
    resource = [('每事实中位耗时',v['median_case_seconds'],f"{v['median_case_seconds']:.2f} 秒",BLUE),
                ('保存中位耗时',v['median_save_seconds'],f"{v['median_save_seconds']:.4f} 秒",GRAY),
                ('读取中位耗时',v['median_load_seconds'],f"{v['median_load_seconds']:.4f} 秒",TEAL)]
    chart['09-resources'] = bars('时间、进程内存与快照资源',
                                 f"RSS 峰值 {v['peak_rss_bytes']/2**30:.2f} GiB · 快照 {v['snapshot_bytes_range'][1]/2**20:.2f} MiB",
                                 resource,maximum=max(1,v['median_case_seconds']),axis='秒')
    return chart


def markdown(r):
    s, m, a, c, v = (r[k] for k in ('snapshots','mechanisms','historical_audit','collateral','resources'))
    now, removed, renewed, disturbed = (m[k] for k in ('immediate','context_removed_with_fresh_cache',
                                       'rebuilt_inference_session','after_four_batches_context_removed'))
    old_notes = f"F2E2 的 {a['probes_recomputed']} 条候选记录、{a['old_hashes_verified']} 个原始文件哈希与 135 条生成均已复核。历史候选覆盖率为 {a['historic_hmr'][0]}/{a['historic_hmr'][1]}。135/135 条达到长度上限，0/135 遇到 EOS，0/135 在生成 token 中包含完整 Prompt。"
    out = ['# F2E3 知识覆盖机制与可逆性','', '## Verified findings','',old_notes,'',
           (f"原题上，错误动态写入、错误上下文及零更新 sham 的反事实读数分别为 {ratio(now['C']['counterfactual'])}、"
            f"{ratio(now['E']['counterfactual'])}、{ratio(now['G']['counterfactual'])}。去除注入文本并新建缓存后，C 与 E 分别为 "
            f"{ratio(removed['C']['counterfactual'])}、{ratio(removed['E']['counterfactual'])}。以相同慢权重重建推理会话并按条件装入快状态后，两臂为 "
            f"{ratio(renewed['C']['counterfactual'])}、{ratio(renewed['E']['counterfactual'])}。追加四个无关块并读取裸题时，C 为 {ratio(disturbed['C']['counterfactual'])}。"), '',
           f"KRR 为 {rate_text(s['KRR'])}。MRR 为 {rate_text(s['MRR'])}。再次回滚 S4 为 {rate_text(s['S4_recovery'])}。", '',
           '| 重载阶段 | 同候选 | 同自由生成 token | 末 token 全词表 logits 最大绝对差 | 候选 token log P 最大绝对差 |','|---|---:|---:|---:|---:|']
    for stage in ('S2','S3','S4'):
        row=s['comparisons'][stage]
        out.append(f"| {stage} | {ratio(row['same_winner'])} | {ratio(row['same_response_ids'])} | {row['max_prompt_logit_delta']:.3g} | {row['max_token_logprob_delta']:.3g} |")
    out += ['', '以下两项是预登记配对比较。其余读数为描述性或探索性。95% 区间按事实配对重采样，Wilson 区间把每条事实作为一次二元测量。选样与共用关系模板限制外推。','',
            '| 对照 | C 转入 / 转出 | 配对风险差及 95% bootstrap 区间 | McNemar 双侧 | Holm |','|---|---:|---:|---:|---:|']
    for key,row in r['primary_comparisons'].items():
        out.append(f"| {key} | {row['gain']} / {row['loss']} | {row['delta']:+.1%} [{row['bootstrap95'][0]:+.1%}, {row['bootstrap95'][1]:+.1%}] | {row['mcnemar_exact_p']:.4g} | {row['holm_p']:.4g} |")
    out += ['', '## Preliminary evidence','', '剂量和开放续写证据如下。概率差 D 以序列 log P 求和，Dnorm 用逐 token 均值。', '',
            '| 剂量 | 目标命中 | 候选 HMR | D 中位数 | ΔD 中位数 | Dnorm 中位数 | 算术损伤 |','|---|---:|---:|---:|---:|---:|---:|']
    for name,row in r['doses'].items():
        out.append(f"| {name} | {ratio(row['target'])} | {ratio(row['HMR'])} | {row['median_D']:.3f} | {row['median_D_change']:+.3f} | {row['median_Dnorm']:.3f} | {ratio(row['control_loss'])} |")
    out += ['', '历史全文短答与新首句复核分别列出，具体差异与逐样本解释见审计 JSONL。', '',
            '| 条件 | 历史全文判分 | 首句规则复核 |','|---|---|---|']
    for arm, old in a['historical_open'].items():
        summarise = lambda d: '，'.join(f'{key} {count}/45' for key,count in d.items())
        out.append(f"| {arm} | {summarise(old)} | {summarise(a['audited_open'][arm])} |")
    if 'lexical' in r:
        out += ['', '### 同候选的替代国家探针','',
                '| 条件 | 原实体目标命中 | 替代实体反事实命中 | 替代实体基线正确后覆写 | 同实体 Δlog P 中位数 | 替代实体 Δlog P 中位数 |',
                '|---|---:|---:|---:|---:|---:|']
        for arm,row in r['lexical']['arms'].items():
            same,other=row['same'],row['other']
            out.append(f"| {arm} | {ratio(same['target'])} | {ratio(other['target'])} | {ratio(other['overrides'])} | {same['median_target_logprob_change']:+.3f} | {other['median_target_logprob_change']:+.3f} |")
        out += ['', '此探针的比较固定同一组城市，换用另一个国家的问题。替代国家可能在不同条目间重复，比较限于探索性。 [逐项结果](lexical_check/)']
    out += ['', '## 算术控制与资源','', '| 条件 | 正确 | 正确转为其他 | 其他转正确 |','|---|---:|---:|---:|']
    for name,row in c.items():
        if 'loss' in row:
            out.append(f"| {name} | {ratio(row['correct'])} | {ratio(row['loss'])} | {ratio(row['gain'])} |")
    order = c['repeated_order']
    out += ['', f"顺序反转后同选 {ratio(order['same_winner'])}，候选 token log P 最大差 {order['max_token_logprob_delta']:.3g}。"
            f"本批共 {v['conditions']} 条读取得分和 {v['writes']} 次写入，墙钟 {v['elapsed_seconds']:.1f} 秒。"
            f"快照序列化大小 {v['snapshot_bytes_range'][0]}–{v['snapshot_bytes_range'][1]} 字节，保存及重载中位数分别 {v['median_save_seconds']:.4f} 秒和 {v['median_load_seconds']:.4f} 秒。"
            f"单进程峰值 RSS {v['peak_rss_bytes']/2**30:.2f} GiB。", '', '## 复现配置', '']
    setup = r['reproduction']; env = setup['environment']; config = setup['config']
    out += [f"使用 F2E2 相同 checkpoint，权重 SHA-256 `{setup['identity']['checkpoint_sha256']}`。"
            f"后端 {env['device']}，精度 {env['precision']}，每进程 {config['torch_threads']} 线程。"
            f"{env['platform']}，Python {env['python'].split()[0]}，PyTorch {env['torch']}，"
            f"Transformers {env['transformers']}，safetensors {env['safetensors']}。"
            f"固定 seed {config['seed']}，候选分数平局阈值 {config['candidate_tie_nats']:g} nats，贪心上限 {config['max_new_tokens']} tokens。"
            f"代码提交 `{setup['commit'] or 'unavailable'}`，输入和启动器哈希见运行清单。 [运行清单](manifest.json)",
            '', '## Hypotheses','',
            '持续可恢复的候选概率偏置可能来自特定关系绑定、内容诱导的词汇偏置或两者共同作用。该组任务只有一个关系类型，尚不能识别内部表征。', '',
            '## Unresolved issues','',
            '短续写中的非原子回答与截断仍需要独立人工复核。单一 checkpoint、同关系和固定随机种子仅支持该评测范围。', '',
            '## Blocked experiments','',
            '项目限制快权重落盘，因此只测 RAM 内字节保存和重新加载。跨进程持久存储未测。TTT-Linear 没有独立 Transformer K/V 缓存，清缓存实际指重新初始化 TTT、位置与卷积缓存。', '',
            '[图表](index.html) · [逐事实日志](per_fact_results.jsonl) · [自由生成审计](generation_audit.jsonl) · [统计 CSV](metrics.csv) · [限制说明](../../limitations.md)']
    return '\n'.join(out)+'\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('run',type=Path)
    args=p.parse_args()
    home=args.run
    result=load(home/'results.json')
    charts=render_charts(result)
    require(not (home/'charts').exists() and not (home/'index.html').exists(), 'report artifacts already exist')
    (home/'charts').mkdir()
    for key,value in charts.items():
        (home/'charts'/f'{key}.svg').write_text(value+'\n')
    (home/'report.md').write_text(markdown(result))
    panels=''.join(f'<figure><img src="charts/{key}.svg" alt="{key}"><figcaption>'
                   f'<a href="charts/{key}.svg" download>下载 SVG</a></figcaption></figure>' for key in charts)
    html=f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MIKU F2E3</title><style>
body{{font:15px system-ui,sans-serif;color:#253048;background:#f6f8fc;margin:0}}
main{{max-width:790px;margin:auto;padding:20px}}h1{{font-size:24px}}a{{color:#344ca0}}nav{{display:flex;gap:18px;flex-wrap:wrap}}
figure{{margin:22px 0;border:1px solid #e2e7f0;background:#fff;overflow:auto}}img{{width:100%;min-width:580px;display:block}}figcaption{{padding:7px 20px 12px}}
</style><main><h1>MIKU F2E3 · 知识覆盖与可逆性</h1><p>{escape(result['run_id'])} · {result['n']} 个配对事实 · CPU FP32</p>
<nav aria-label="研究文件"><a href="report.md">研究报告</a><a href="metrics.csv">指标 CSV</a><a href="generation_audit.jsonl">自由生成审计</a><a href="results.json">统计 JSON</a></nav>
{panels}</main></html>'''
    (home/'index.html').write_text(html+'\n')
    print(f'rendered {len(charts)} figures')


if __name__ == '__main__':
    main()
