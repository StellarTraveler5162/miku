# Project MIKU F2E3

F2E3 检查 TTT-Linear 1.3B 的知识覆盖、候选概率、RAM 快照回滚与重载。复用 F2E2 的 45 个首都事实和原生 CPU FP32 运行后端。对 F2E2 的所有操作均为只读。先前的候选 HMR 口径和历史全文评分通过独立重算保留。

## GitHub 审计副本

本仓库包含 F2E3 的冻结协议、实现、逐事实原始结果、汇总、审计表和离线图表。`historical/` 保留 F2E2 主批原始记录及其校验文件，用于核对 F2E3 的历史审计来源。盲审答案映射和模型权重不纳入仓库。复现实验需要本地项目运行环境及与 `manifest.json` 中 SHA-256 一致的 TTT-Linear 1.3B 检查点。

人工待复核 TSV 保持匿名编号。请将判读填写在本地副本，避免把个体评审意见和身份信息提交到共享仓库。

[实验方案](experiment_plan.md) · [配置](config.json) · [局限](limitations.md) · [历史生成审计说明](generation_audit_notes.md)

## 执行与复现

从 `project/project_miku` 运行。示例使用独立 Run ID。原始研究运行 ID 见配置。

```sh
export PYTHONDONTWRITEBYTECODE=1
run_dir=knowledge_conflict/f2e3/runs/F2E3-repro-v1
.venv/bin/python -m knowledge_conflict.f2e3.audit "$run_dir"
.venv/bin/python -m knowledge_conflict.f2e3.review "$run_dir"
.venv/bin/python -m knowledge_conflict.f2e3.run pilot --run-id F2E3-repro-v1
.venv/bin/python -m knowledge_conflict.f2e3.run full --run-id F2E3-repro-v1
.venv/bin/python -m knowledge_conflict.f2e3.lexical "$run_dir"
.venv/bin/python -m knowledge_conflict.f2e3.analyze "$run_dir"
.venv/bin/python -m knowledge_conflict.f2e3.render "$run_dir"
.venv/bin/python -m knowledge_conflict.f2e3.verify "$run_dir"
```

运行器对已提交的逐事实 JSON 跳过重算，输入哈希改变时要求独立运行。Pilot 达到工程验收才可排队主批。审计将展现原整段标签、新首句标签和人工队列。多个逻辑条件在状态、缓存、题面、读出完全相同时使用同一条观测，记录映射见每个事实的 `mechanism_rows`。第二次运行同一读数组时保留独立的对照记录。

研究运行前五条 Pilot 由单进程完成，之后切换到独立的双 CPU 进程。切换时第六条刚启动，信号中断与随后从 S0 重跑的事件均保留。每个进程分别校验慢权重、初始状态和写入快照。并行改变了资源调度，单条耗时与整批墙钟分别报告。

运行完成后 `results.json` 保存汇总，`per_fact_results.jsonl` 保存 token 概率、候选与自由生成、写入和快照元数据，`generation_audit.jsonl` 对应历史自由生成，`metrics.csv` 提供分子分母、区间和数值。`report.md` 与 `index.html` 可独立查看。原生 SVG 由 `charts/` 供离线报告读取，亦可直接打开或导出。
