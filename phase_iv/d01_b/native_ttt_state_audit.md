# Native TTT State Audit

D01-B 保存了冻结读出、显式 TTTCache 序列内更新和官方 forward 的 8 条/模型逐候选分数。

原始数据见 `native_state_manual.jsonl` 和 `native_ttt_state_audit.json`。

125M 与 760M 的官方 forward 和显式 `TTTCache` 结果逐候选完全一致。冻结读出与原生 cache 读出的最大绝对差为 `6.085190`。这说明当前 P4-E01 的冻结读取路径与原生序列内 TTT 不是同一状态语义。该差异需要在后续诊断中单独归因，不能直接解释为选择性记忆能力。
D01-C 和 D01-D 尚未执行。
