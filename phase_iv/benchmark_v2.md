# P4-E01 Benchmark v2 草案

## Qualification Question

在快权重写入之前，模型是否能够从上下文中可靠读取同一实体、关系和值的绑定？上下文正对照用于验证任务可解性，不能被解释为参数快权重学习。

## Dataset Separation

开发集和确认集独立生成。它们分离实体、关系、值、模板族、释义模板、反向问法和写入种子。候选值频率平衡，A/B 映射使用互斥交换。保存原始文本、token ids、token 多重集合、模板、顺序和随机种子。

## Required Controls

- 无文本初始状态
- 上下文正对照
- 显式检索正对照
- 原生快权重写入
- 冻结快状态重复读取
- 同范数随机方向
- 重置和磁盘恢复
- 未写实体、未写关系和完全无关查询

## Qualification Gate

四选一上下文准确率至少为 75%，两个映射方向分别至少为 75%。门槛在观察确认结果之前冻结。任一主要模型或模板未达门槛时，只输出资格失败和原始记录。

## Primary Metrics

四选一准确率、Binding Interaction、Common Shift、候选完整序列 log odds、每 token 归一化 log odds、跨实体泄漏、跨关系泄漏、无关查询 KL、无关语料 NLL 和全文短答。HMR 作为辅助诊断单独报告。

## Governance Hold

Macintosh–Lisa Decision Judge Skill 尚未导入。本文件不包含该 Skill 的公式、权重或阈值。阶段是否进入 P4-E02 需要该 Skill 的正式输出和用户批准。
