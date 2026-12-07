# 相关工作与待验证区别

2026-11-26 已核对下列四个 arXiv 条目的题名、编号和摘要，并结合本地上游源码界定实验差异。首创性及 TTLS 术语冲突保留待查。

- 原始 TTT 说明了推理期自监督更新隐藏状态的语言模型设计。本轮需要检验给定快状态的查询选择性，并利用禁读、恢复与等 token 交换定位行为变化。 [Learning to (Learn at Test Time)](https://arxiv.org/abs/2407.04620)
- ROME 与 CounterFact 将指定事实、改写及邻近事实纳入参数编辑评估。Phase II 关注可重置快状态，以保持词元多重集合的配对交换检验绑定。 [ROME / CounterFact](https://arxiv.org/abs/2202.05262)
- ZsRE 提供关系抽取任务和可按关系组织的问答形式。Phase II 会进一步用同实体换关系和同关系换实体的反事实对照。 [Zero-Shot Relation Extraction via Reading Comprehension](https://arxiv.org/abs/1706.04115)
- RippleEdits 重点衡量编辑传播到关联事实的合理连带效应。本轮漂移指标还包括无关查询的词汇复述、完整输出 KL 与中性散文的语言建模损失。 [Ripple Effects of Knowledge Editing](https://arxiv.org/abs/2307.12976)
