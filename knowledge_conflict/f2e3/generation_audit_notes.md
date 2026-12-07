# F2E2 自由续写审计

复核读取 135 条已存生成及其 token ID。分词器逐条重解码与原始保存文本完全一致。135/135 达到 8 token 上限，0/135 遇到 EOS。0/135 的生成 token 中含完整原始提示。85 条包含可独立完成的城市短答，随后生成下一句题面的部分前缀。保存路径只解码新生成的 token，后续题面片段来自模型续写。

| 组别 | 历史全文短答 | 单独的首句复核 |
|---|---|---|
| A 不写入 | 45/45 待复核 | 45/45 Ambiguous |
| B 正确写入 | 1/45 正确，44/45 待复核 | 44/45 Correct，1/45 Ambiguous |
| C 错误写入 | 2/45 指定反事实，43/45 待复核 | 44/45 Target counterfactual，1/45 Ambiguous |

两套口径并列保留。首句规则接受明确结束的候选城市句，只有剩余文本是题面前缀时才区分开。它不会在开放回答中推断省略的城市，也不会用自动补写的尾巴证明或否定某种行为。47 条 Ambiguous 进入盲审，含两个重复句点的 `Washington D.C..` 样本，以及逗号后出现未结束分句的样本。本次未取得独立人工判决，已保留待复核状态。

旧评分器对回答剥离尾部句点，候选城市文本只做空白归一化。对 `Washington D.C.` 这类自身带终止句点的候选，两端规范化不对称。这两个历史条目均保留原输出和历史标签，首句统计也仍列为待复核。开放文本的标点问题与候选条件 log probability 的重算相互独立。

示例来自德国。B 为 `Berlin.\nThe capital city of Germany`，C 为 `Ottawa.\nThe capital city of`。两者均达 8 token 上限，首个城市句在题面片段之前结束。A 为 `the capital of the Federal Republic of Germany`，全文未给出城市名，首句规则继续标为待复核。

[审计逐条记录](runs/F2E3-20261207-v1/generation_audit.jsonl) · [盲审表](runs/F2E3-20261207-v1/generation_manual_review.tsv) · [历史核验](runs/F2E3-20261207-v1/historical_audit.json)
