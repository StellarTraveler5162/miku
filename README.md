# Project MIKU

Memory Injection and Knowledge Updating 研究动态快权重与预训练知识之间的竞争。写入陈述为合成实验材料。

本 GitHub 仓库名为 `miku`。`main` 保存整合后的项目快照，各实验从 `main` 建立 `experiments/` 分支，完成后通过 Pull Request 汇总。分支命名与协作规则见 [BRANCHING.md](BRANCHING.md)。

- [架构与 checkpoint 审计](architecture_audit.md)
- [实验设计](experiment_plan.md)
- [研究报告](research_report.md)
- [局限](limitations.md)
- [复现命令与模型来源](reproducibility.md)
- [HMR 结果与资格状态](results/leaderboard.md)
- [F2E3 覆盖机制与可逆性报告](knowledge_conflict/f2e3/runs/F2E3-20261207-v1/report.md)

`results/raw/` 保存计划、清单、原始生成、候选概率和可恢复快状态。汇总输出按模型、条件、问题和写入种子索引。正式主模型仍需取得与项目所列架构一致的预训练权重。公开预训练 TTT-Linear 实验提供独立的对照证据。
