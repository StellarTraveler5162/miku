# MIKU Branching

一个 GitHub 仓库承载完整项目。实验通过分支隔离，原始 Run ID 和运行产物仍按实验目录保存。

## Branches

- `main` 是整合分支，保存项目级文档、代码和经审计的实验快照。
- `experiments/F2E2-knowledge-conflict` 对应 F2E2 知识冲突确认实验。
- `experiments/F2E3-override-reversibility` 对应 F2E3 覆盖机制与快照可逆性实验。
- 后续实验分支使用 `experiments/F2E{编号}-{简短主题}` 命名。

实验分支从 `main` 创建。每次运行使用新的 Run ID，不覆盖既有结果。实验完成后以 Pull Request 合并代码、协议和可共享的结果文件。模型权重、虚拟环境、第三方 vendor 源码以及本机标记为 sealed 的数据集不提交。
