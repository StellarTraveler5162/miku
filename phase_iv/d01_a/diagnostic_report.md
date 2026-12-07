# P4-E01-D01-A 候选偏置分析

仅读取两个既有 `scores.jsonl`，没有重新运行模型。

## 125m

记录 192 条。全局 top-1 margin 均值 0.674058，范围 [0.086334, 1.033839]。
候选分数方差均值 0.320335。
精确平分记录 0 条。
上下文加入后 winner 改变 0/48 条。

- context=False family=query_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=paraphrase_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=query_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=reverse_template prediction=Willow: 48/48 (1.000), candidate_index=3, token_ids=2811,340

逐样本标准查询的上下文分数变化均值：red=0.007933, blue=0.003692, green=0.014351, white=0.004314
上下文导致 top margin 均值变化 -0.003619。
混淆矩阵：Birch→Willow=12; Cedar→Willow=12; Maple→Willow=12; Willow→Willow=12; blue→white=36; green→white=36; red→white=36; white→white=36

## 760m

记录 192 条。全局 top-1 margin 均值 0.429909，范围 [0.291883, 0.741501]。
候选分数方差均值 0.178027。
精确平分记录 0 条。
上下文加入后 winner 改变 0/48 条。

- context=False family=query_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=paraphrase_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=query_template prediction=white: 48/48 (1.000), candidate_index=3, token_ids=4796
- context=True family=reverse_template prediction=Cedar: 48/48 (1.000), candidate_index=0, token_ids=315,287,279

逐样本标准查询的上下文分数变化均值：red=0.009070, blue=0.010180, green=0.000170, white=0.032190
上下文导致 top margin 均值变化 0.022010。
混淆矩阵：Birch→Cedar=12; Cedar→Cedar=12; Maple→Cedar=12; Willow→Cedar=12; blue→white=36; green→white=36; red→white=36; white→white=36

## 初步结论

D01-A 只描述输出分布，不能单独判断 causal logits 偏移、候选边界或上下文 attention 是否正确。
D01-B、D01-C 和 D01-D 尚未执行。
