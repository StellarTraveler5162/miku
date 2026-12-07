# P4-E01-D01-C 预注册设计：上下文可见性阶梯

登记时间：2026-11-29，任何 D01-C 推理之前。授权：用户批准"先做 D01-C"。

## 目的

用一组从易到难的极简任务，找出 TTT（冻结 / 原生）和 Pythia 各自的上下文读取能力在哪一级失效，为重新设计正对照基准提供依据。D01-C 是诊断，不是资格实验。**任何结果都不作为 TTT 记忆绑定的证据，也不改变 P4-E01 的门槛或模板。**

## 约束

- 题目全部是新构造的合成题，生成种子 19301。词表与 P4-E01 开发集不重叠。没有读取确认集。
- 不训练，不写入。原生 TTT 每次前向都从初始快状态新建 `TTTCache`（依用户 2026-11-29 的裁定，这不算写入）。
- P4-E02 至 P4-E06 继续阻塞。不涉及 Macintosh–Lisa 指数。

## 模型与模式（共 9 个配置）

TTT-Linear 125M / 760M / 1.3B，各跑冻结和原生两种模式；Pythia 160M / 410M / 1.4B（检查点与 D01-D 相同）。

## 阶梯（每级 24 题，四选一，随机水平 6/24）

| 级 | 名称 | 上下文 | 查询结尾 | 候选 |
|---|---|---|---|---|
| L1n | 直接复制（近） | `Remember this word: {w}.` | `\nRepeat the word:` | w 加 3 个**不在上下文中**的干扰词 |
| L1f | 直接复制（远） | 同上，再插入约 180 token 的中性填充 | 同上 | 同上 |
| L2 | 句子补全 | `{name} put the {w} on the table.` | `\n{name} put the` | 同 L1 |
| L3 | 单 token 单键映射 | 4 行 `{entity} has a {v}.` | `\nQuestion: What does {entity} have?\nAnswer:` | 上下文中的 4 个值 |
| L4 | 多 token 单键映射 | 同 L3，值是两个词 | 同 L3 | 4 个多 token 值 |
| L5 | 四选一读取 | 同 L3 | 问题后加一行 `Options: …`（选项顺序打乱） | 同 L3 |
| L6 | 双键桥接（附加） | 2 实体 × 2 地点，4 行 `{entity} keeps a {v} in the {place}.` | `\nQuestion: What does {entity} keep in the {place}?\nAnswer:` | 上下文中的 4 个值 |

L6 不在原 D01 指令里，是附加的一级，用来连接 L3 和 P4-E01。只按实体或只按地点答题，期望准确率是 50%；两个键都用上才能接近 100%；两个都不用是 25%。

词表：
- L1/L2 复制词：apple, chair, river, clock, bread, stone, horse, piano。每个词做 3 次目标，干扰词取池中偏移 (1+r, 3+r, 5+r) mod 8 的词。
- L2 人名：Grace, Henry, Laura, Peter。
- L3/L5/L6 的值：sheep, mirror, basket, window。L3/L5 的实体：Anna, Ben, Clara, David。L6 的实体：Emma, Frank；地点：house, garden。
- L4 的值：silver kettle, velvet curtain, paper umbrella, wooden bicycle。
- L3 到 L6 各用 6 个不同的排列（种子 19301 抽取），每个排列查询全部 4 格。每个值做正确答案的次数相同。

## 评分与读数

- 主评分：与 `Pilot.probabilities` 相同。编码 `prompt + " " + cand`，检查边界后，从 `logits[len(prefix) - 1:]` 取候选 token 的 log P 求和，选 argmax。
- L4 另外报告长度归一化（平均每 token）和只看首 token 的准确率（对应老师建议的第 2 项）。
- 每题再做贪心生成 5 个 token，检查生成文本里出现的第一个候选词是否是目标。
- 每题记录：prompt 的 token 数、首 token 是否为 BOS、上下文中目标词到答案位置的 token 距离。TTT 记录慢权重和初始快状态在运行前后的哈希。所有输入都是单条、不补齐的序列，Pythia 不传 attention mask（等价于全 1）。
- 描述性通过线：≥ 18/24（75%），同时报告相对 25% 的单侧精确二项 p 值。

## 判读（运行前写定）

- 一个配置的"能力边界" = 第一个未达到 18/24 的级别。
- 预期冻结 TTT 在 L1f 失败（距离超出约 32 token 的有效范围）。如果冻结 TTT 在 L1f 通过，则 D01-B2 的感受野结论需要复查。
- 如果 Pythia-1.4B 通过 L3 但在 L6 失败，新基准应该从单键格式起步。如果 L3 也失败，应该改用补全式（L2 类）格式。
- 新基准的具体设计另行登记，并需用户批准。
