# 结果索引

| 结果 | 位置 |
|---|---|
| 研究结论与假说状态 | [研究报告](../research_report.md) |
| 先导 HMR、OKR、GOR、UKR | [榜单](leaderboard.md) · [机器可读结果](scores.json) |
| 更长输出、10 个改写、100 个控制题 | [全文计分](processed/confirmation/whole-response/leaderboard.md) · [首句计分](processed/confirmation/leaderboard.md) |
| 12 token 的独立预算抽样 | [预算结果](processed/budgets/scores.json) · [观察到的阈值](processed/budgets/thresholds.json) |
| 候选 log 概率与恢复检查 | [因果检查](processed/causal_checks.json) |
| 逐条确认输出、参数与权重哈希 | [原始目录](raw/) |
| 选择性和分层读出 | [选择性](raw/selectivity-125m-v1/summary.json) · [分层干预](raw/layer-ablation-125m-v1/summary.json) |
| 主要图表 | [抽样热图](../figures/sampled_hmr_budget_heatmap.pdf) · [保持与干扰](../figures/retention_and_interference.pdf) · [分层干预](../figures/layer_ablation_target_and_unrelated.pdf) |
| 原版仓库权重检索与架构 | [仓库核对记录](processed/repository_checkpoint_audit.json) · [架构审计](../architecture_audit.md) |

各数值保留写入种子和独立原始样本。实验模型、采样长度和设备的差异见运行清单。自动判分后仍需复核的记录附在各汇总目录。当前榜单只展示研究记录。
