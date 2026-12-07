# D01-B2 后续第 1 项：历史实验的读出路径审计

日期：2026-11-29。方法：只读代码，外加一次很小的只读推理（4 段散文的 NLL），没有写入或训练。数据：`lm_loss_frozen_vs_native.json`。

## 结论

**Phase I–III 中所有 TTT-Linear 的评测，都是在冻结读出模式下做的，影响不只限于 E9 和 E16。** 这个模式等价于 TTT 学习率为 0（`architecture_audit.md` 第 26 行写明，冻结评测使用"原方程在学习率为零时的化简式"，并且通过了源码等价性测试）。所以它在数学上是正确的，不是代码错误。但当时没有注意到它的后果：学习率为 0 时，TTT 层不再在 token 之间传递信息，模型只剩局部卷积，有效上下文大约只有 16 到 32 个 token（见 D01-B2 第 4 步）。

冻结模式下的语言建模损失比原生模式高很多：

| 模型 | 冻结 NLL / 困惑度 | 原生 NLL / 困惑度 |
|---|---|---|
| 125M | 4.53 / 93 | 3.58 / 36 |
| 760M | 4.42 / 83 | 3.27 / 26 |

（Phase II 的 4 段散文拼接后共 145 token。前 16 个 token 两种模式基本相同，从第 16 个 token 开始出现差距。）

因此，历史实验测的是一个"关掉序列内适应、困惑度高约 2.5–3 倍"的网络，不是检查点在预训练时的工作方式。

## 代码路径

| 位置 | 调用链 | 读出模式 |
|---|---|---|
| `scripts/run_pilot.py` `Pilot.probabilities` | `backend.run(..., read=read)` → `frozen_reads()` | 冻结 |
| `scripts/run_pilot.py` `Pilot.sample` | 前缀和每一步解码都调用 `backend.run(..., read=read, cache=cache)` | 冻结 |
| `phase_iii/scripts/frozen.py` `FrozenProbe` / `logits` | `pilot.backend.run(batch, state, read=read)` | 冻结 |
| `phase_ii/scripts/run.py` E9 `context_only` 组 | `pilot.probabilities(context + prompt, pilot.initial, ...)` | 冻结 |
| `phase_iii/scripts/binding.py` E16 `context_positive` | `FrozenProbe(...).read(pilot.initial)` | 冻结 |
| `phase_iii/scripts/context_calibration.py`（1.3B） | 调用 `context_positive` | 冻结 |
| 写入 `backend.write` | 原生 `TTTCache` 梯度更新，只提交 (W1, b1) | 写入走原生，之后的读出仍走冻结 |

## 受影响的历史结论

| 实验 | 原结论 | 影响 |
|---|---|---|
| Phase II E9 `context_only`、Phase III E16 上下文正对照（125M/760M 40/160，1.3B 8/32） | 上下文正对照只达到机会水平 | 冻结读出路径本身就足以导致随机水平。另外，这两个对照的映射也是 `(entity + relation) % 4` 构成的平衡设计，而 D01-D 表明，这类双键格式在 ≤ 1.4B 规模上对标准 Transformer 也只有随机水平。所以存在**两个各自都足以解释结果的原因**。这些数字不能用来说明"TTT 读不了上下文"。 |
| Phase II E8 事实先验（三个模型 0/12 达到 80%） | 公开检查点没有可用的强先验 | 在冻结模式下测得。事实题较短（约在 30 token 以内），受上下文截断的影响有限，但网络整体质量下降仍会压低先验。**需要在原生模式下复测**，才能确定检查点本身的先验。 |
| Phase I HMR，以及 Phase II/III 的写入效应（E9 绑定交互、E10 污染、E14 逐层、E18 保持） | 写入引起跨题复述和无关能力下降，没有选择性绑定 | 写入和读出的对比都在同一个冻结网络上做，作为"冻结 W1 读出下写入了什么"的测量仍然成立。但无关能力的基线（如 E10 的 15/15）是冻结网络的基线。这些结论**不能直接推广到原生推理下的 TTT 记忆**。 |
| Phase III E19/E20 结构化安全门 | Pareto 前沿 | 不涉及 TTT-Linear 读出，不受影响。 |
| 合成 Model_S（routed 后端） | 旧映射 48/48 | 后端不同（`backends.py` 第 61 行），本次没有审计。 |

## 没有修改的内容

Phase I–III 的数据、报告和脚本都没有改动。上面的影响判断只写在本文件里，是否回头修订历史报告由用户决定。
