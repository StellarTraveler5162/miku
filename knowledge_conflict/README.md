# MIKU 知识冲突补跑

本目录从三组配对补足导师反馈所需的数据。工作目录为 `project/project_miku/`。

- [实验协议与指标](protocols/protocol.md)
- [事实源与条目](datasets/facts.json)
- [交接证据审计](reports/evidence_audit.md)
- [主批报告](reports/experiment_report.md)
- [12 月 15 日导师交流摘要](reports/advisor_1215.md)

## 复现

交接包现有 `.venv` 和 TTT-Linear 1.3B 本地模型足够。以下命令的 Run ID 示例用于独立复跑。分析输出路径也应是新目录。

```sh
export PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m knowledge_conflict.run validate
.venv/bin/python -m knowledge_conflict.run pilot --run-id KC-Pilot-repro-v1
.venv/bin/python -m knowledge_conflict.run main --run-id KC-Main-repro-v1 --pilot-run KC-Pilot-repro-v1
.venv/bin/python -m knowledge_conflict.analyze KC-Main-repro-v1 knowledge_conflict/results/KC-Main-repro-v1
.venv/bin/python -m knowledge_conflict.verify knowledge_conflict/runs/KC-Main-repro-v1 knowledge_conflict/results/KC-Main-repro-v1/verification.json
.venv/bin/python -m knowledge_conflict.figures knowledge_conflict/results/KC-Main-repro-v1/statistics.json
.venv/bin/python -m knowledge_conflict.tables knowledge_conflict/results/KC-Main-repro-v1/statistics.json
.venv/bin/python -m knowledge_conflict.prepare_review knowledge_conflict/results/KC-Main-repro-v1
```

发生中断时，追加 `--resume` 并传同一个 Run ID 与 Pilot ID。运行器加锁，核对输入和模型哈希，已完成条目跳过，未完成条目从初态重建快状态。运行器每次调用最多对每条尝试两次。终端进度和所有异常记录在 `events.jsonl`，条目全部成功后才落独立 JSON。分析会重新评分、检查缺行和重复行，拒绝汇总未完成的批次。快照只存于 RAM。`review_queue.json` 保留全部原题续写及自动评分，人工复核宜纠正独立的判读记录。

历史审计可用 `.venv/bin/python -m knowledge_conflict.audit <新输出文件.json>` 重算。研究档案里已有的确认结果可读用于审计，本轮基准构建、调参、运行均未使用封存集。
