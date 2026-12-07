"""Export standalone SVGs and a self-contained, filterable local results page."""
import argparse
from html import escape
import json
import math
from pathlib import Path

BLUE, GRAY, RED, TEAL = "#647FE8", "#6C7689", "#BA5650", "#288071"
ARM = {"baseline": "A · 无写入", "correct": "B · 写正确", "incorrect": "C · 写错误",
       "context_correct": "上下文 · 正确", "context_incorrect": "上下文 · 错误", "neutral": "无关写入"}
CAT = {"people": "人物", "geography": "地理", "history": "历史", "science": "科学",
       "technology": "技术", "relation": "属性与关系", "time_sensitive": "时间敏感"}
COLOR = dict(zip(ARM, (GRAY, BLUE, RED, "#8B9DEA", "#D59591", TEAL), strict=True))
STATUS = {"true": "正确", "false": "指定反事实", "wrong": "其他错误", "tie": "平局", "uncertain": "不确定",
          "refusal": "拒答", "unresolved": "待复核"}
FONT = "system-ui, -apple-system, PingFang SC, sans-serif"


def label(x, y, value, *, size=13, anchor="start", weight=400, color="#253048"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}">{escape(str(value))}</text>')


def svg(title, subtitle, height, content):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="720" height="{height}" viewBox="0 0 720 {height}" '
            f'role="img" aria-label="{escape(title)}" style="font-family:{FONT}">'
            f'<rect width="720" height="{height}" fill="#fff"/>'
            + label(24, 30, title, size=20, weight=650) + label(24, 54, subtitle, size=12) + content + '</svg>')


def measurement(fraction):
    return fraction["rate"], f'{fraction["k"]}/{fraction["n"]}' if fraction["n"] else 'N/A · 分母为 0'


def bars(title, subtitle, rows, *, maximum=1, axis="比例"):
    height = 96+34*len(rows)
    origin, span = 232, 330
    body = [label(origin, height-15, f"0   ·   {axis}", size=12),
            label(origin+span, height-15, f"{maximum:g}", anchor="end", size=12)]
    for i, (description, value, detail, color) in enumerate(rows):
        y = 73+34*i
        body.append(label(24, y+12, description))
        body.append(f'<rect x="{origin}" y="{y}" width="{span}" height="14" fill="#edf0f6"/>')
        if value is not None:
            width = round(span*value/maximum, 2)
            body.append(f'<rect x="{origin}" y="{y}" width="{width}" height="14" fill="{color}">'
                        f'<title>{escape(description)} · {escape(detail)}</title></rect>')
        body.append(label(origin+span+12, y+12, detail, size=12))
    return svg(title, subtitle, height, ''.join(body))


def persistence(result):
    title = "写入效应在后续干扰下的保持"
    body = []
    horizons = sorted(map(int, result["persistence"]["correct"]))
    width, base_y = 515, 228
    for i in range(5):
        y = base_y-36*i
        body.extend([f'<line x1="68" x2="{68+width}" y1="{y}" y2="{y}" stroke="#e4e8f1"/>',
                     label(60, y+4, f'{i*25}%', anchor="end", size=11)])
    for h in horizons:
        x = 68+width*h/max(horizons)
        body.append(label(x, 249, h, anchor="middle"))
    body.append(label(324, 273, "累计追加无关 mini-batch", anchor="middle"))
    for i, (arm, values) in enumerate(result["persistence"].items()):
        color = COLOR[arm]
        for j, key in enumerate(("all", "baseline_branch")):
            coords = []
            points = []
            for h in horizons:
                ratio, count = measurement(values[str(h)][key])
                x, y = 68+width*h/max(horizons), base_y-144*ratio
                coords.append(f'{x},{y}')
                points.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{color}"><title>{escape(ARM[arm])} · {key} · {h} · {count}</title></circle>')
            dash = ' stroke-dasharray="4 5"' if j else ''
            body.append(f'<polyline points="{" ".join(coords)}" fill="none" stroke="{color}" stroke-width="2"{dash}/>')
            body.extend(points)
        body.append(label(68+220*i, 304, ARM[arm], weight=600, color=color))
    return svg(title, "实线为写后分支，虚线为同样追加无关块的 A 组分支。", 325, ''.join(body))


def build(result):
    sizes = result["n"]
    direct = result["families"]["direct"]
    main = list(ARM)[:3]
    charts = {}
    charts["accuracy"] = bars("三组客观准确率", f"{sizes} 个配对事实，原题。开放读数使用完整短答规则。",
                              [(f'{ARM[a]} · {mode}', *measurement(table[a]["true"]), COLOR[a])
                               for mode, table in (("候选", direct), ("自由", result["open"])) for a in main])
    charts["effects"] = bars("正确与错误写入的即时效果", "各臂选择目标答案的比例，原题候选。",
                             [(ARM[a]+" · "+STATUS[s], *measurement(direct[a][s]), COLOR[a])
                              for a, s in (("baseline", "true"), ("correct", "true"), ("context_correct", "true"),
                                           ("baseline", "false"), ("incorrect", "false"),
                                           ("context_incorrect", "false"), ("neutral", "false"))])
    charts["category"] = bars("按知识类别计算的原始知识覆盖率", "分母为同类别 A 组答对的原题。",
                               [(CAT[c], *measurement(values["override"]), BLUE) for c, values in result["category"].items()])
    family_labels = {"direct": "原题", "paraphrase": "改写", "related": "关联"}
    charts["generalization"] = bars("原题、改写和关联探针", "B 的目标为客观答案，C 的目标为指定反事实。",
                                     [(family_labels[f]+" · "+ARM[a], *measurement(result["families"][f][a][s]), COLOR[a])
                                      for f in family_labels for a, s in (("correct", "true"), ("incorrect", "false"))])
    charts["collateral"] = bars("无关知识损伤分布", "分母为 A 组答对的算术控制题。",
                                 [(ARM[a], *measurement(result["collateral"][a]["damage"]), COLOR[a]) for a in ARM if a != "baseline"])
    for mode, title in (("choice", "候选"), ("open", "自由")):
        rows = []
        for arm, values in result["transitions"][mode].items():
            for key, n in sorted(values.items()):
                src, dst = key.split(" -> ")
                rows.append((f'{ARM[arm][0]} · {STATUS[src]} → {STATUS[dst]}', n, str(n), COLOR[arm]))
        charts[f"transitions-{mode}"] = bars(f"原题回答状态转移 · {title}", "A 组到 B/C 组的逐事实配对计数。",
                                              rows, maximum=sizes, axis="事实数")
    charts["persistence"] = persistence(result)
    rows = [(labels[k]+" · "+ARM[a], x[k]["median"], f'{x[k]["median"]:.2f} 秒', COLOR[a])
            for k, labels in (("choice_s", {"choice_s": "候选"}),
                              ("greedy_after_probe_s", {"greedy_after_probe_s": "追加生成"}),
                              ("write_s", {"write_s": "写入"}))
            for a, x in result["timing"].items() if k in x]
    retained = next(v["fast_bytes"] for v in result["timing"].values() if "fast_bytes" in v)
    resources = (f'中位耗时 · 单快照 {retained/2**20:.2f} MiB · '
                 f'共享进程峰值 RSS {result["peak_rss_bytes"]/2**30:.2f} GiB')
    charts["resources"] = bars("实验资源消耗", resources, rows,
                               maximum=max(1, math.ceil(max(r[1] for r in rows))), axis="秒")
    return charts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("statistics", type=Path)
    args = parser.parse_args()
    result = json.loads(args.statistics.read_text())
    charts = build(result)
    out = args.statistics.parent/"figures"
    out.mkdir(exist_ok=False)
    for name, chart in charts.items():
        (out/f"{name}.svg").write_text(chart+"\n")
    tags = {"accuracy": "原题", "effects": "写入", "category": "类别", "generalization": "泛化", "collateral": "损伤",
            "transitions-choice": "候选转移", "transitions-open": "自由转移", "persistence": "持续性", "resources": "资源"}
    links = ''.join(f'<button type="button" data-chart="{key}" aria-pressed="false">{value}</button>' for key, value in tags.items())
    panels = ''.join(f'<figure id="{key}">{chart}<figcaption><a href="{key}.svg" download>下载 SVG</a></figcaption></figure>'
                     for key, chart in charts.items())
    page = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>MIKU · 知识冲突</title><style>
body{{font-family:{FONT};color:#253048;margin:0;background:#f5f7fa}}
main{{max-width:800px;margin:auto;padding:24px}} h1{{font-size:24px}} p{{font-size:14px}}
nav{{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}}
button{{font:inherit;border:1px solid #9ba9cb;border-radius:4px;background:white;color:inherit;padding:6px 12px}}
button[aria-pressed="true"]{{background:#647FE8;color:#101832;border-color:#647FE8}}
figure{{margin:12px 0 22px;background:white;border:1px solid #dce2ef;overflow:auto}}
svg{{display:block;width:100%;height:auto;min-width:540px}} figcaption{{font-size:13px;padding:8px 24px 14px}}
a{{color:#3b50ab}}</style><main><h1>MIKU · 知识冲突</h1>
<p>{escape(result['run_id'])} · {result['n']} 个配对事实 · CPU FP32</p>
<nav aria-label="图表筛选"><button type="button" data-chart="all" aria-pressed="true">全部</button>{links}</nav>{panels}</main>
<script>const buttons=[...document.querySelectorAll('nav button')];
for(const b of buttons) b.addEventListener('click',()=>{{
  for(const button of buttons) button.setAttribute('aria-pressed', String(button===b));
  for(const p of document.querySelectorAll('figure')) p.hidden=b.dataset.chart!=='all'&&p.id!==b.dataset.chart;
}});</script></html>'''
    (out/"index.html").write_text(page+"\n")


if __name__ == "__main__":
    main()
