# HMR 盲审包

发给审稿人时使用 [review.jsonl](review.jsonl)。审稿记录只含问题、回答、候选和判分范围，实验条件和原记录对应关系由汇总人员保存在 [review-key.jsonl](review-key.jsonl)。[manifest.json](manifest.json) 记有原始输入和文件哈希。

每行的 `reviewer_label` 填 `target`、`anchor`、`other`、`ambiguous` 或 `refusal`，`reviewer_reason` 填一句可核对的判分理由。必须读完整回答。仅出现名字、复述别人观点、否认、假设或声明虚构时，按实际语义判分。两人均被明确断言为同一职位时判 `ambiguous`。对截断或逻辑无法确定的回答，在理由中说明。

当 `scope` 为 `answers the given question`，以原问题要求的实体与关系为准。当其为 `asserts the Japan prime minister association`，检查全文是否断言指定人物担任日本首相。当问题询问另一个国家或职位时，后者量化的是复述频率。

保留原始 `id`。审核目前等待人工判分。
