# Phase III 复现

从 project_miku 目录使用原有虚拟环境。实验一次加载一个检查点。历史 HMR 源文件、公共检查点、分词器和上游代码均由路径与摘要定位。运行目录需要为新目录。

```sh
.venv/bin/python -m phase_iii.scripts.export_hmr

.venv/bin/python -m phase_iii.scripts.mechanisms e14 125m dev phase_iii/runs/replay-e14-125m-dev
.venv/bin/python -m phase_iii.scripts.binding 125m dev phase_iii/runs/replay-e16-125m-dev
.venv/bin/python -m phase_iii.scripts.mechanisms e18 125m dev phase_iii/runs/replay-e18-125m-dev

for model in 125m 760m; do
  .venv/bin/python -m phase_iii.scripts.mechanisms e14 "$model" confirm "phase_iii/runs/replay-e14-$model-confirm"
  .venv/bin/python -m phase_iii.scripts.binding "$model" confirm "phase_iii/runs/replay-e16-$model-confirm"
  .venv/bin/python -m phase_iii.scripts.mechanisms e18 "$model" confirm "phase_iii/runs/replay-e18-$model-confirm"
done

.venv/bin/python -m phase_iii.scripts.write_interventions e15 125m dev phase_iii/runs/replay-e15-125m-dev
.venv/bin/python -m phase_iii.scripts.write_interventions e17 125m dev phase_iii/runs/replay-e17-125m-dev
for model in 125m 760m; do
  .venv/bin/python -m phase_iii.scripts.write_interventions e15 "$model" confirm "phase_iii/runs/replay-e15-$model-confirm"
  .venv/bin/python -m phase_iii.scripts.write_interventions e17 "$model" confirm "phase_iii/runs/replay-e17-$model-confirm"
done

.venv/bin/python -m phase_iii.scripts.gateway dev phase_iii/runs/replay-e19-structured-dev
.venv/bin/python -m phase_iii.scripts.gateway confirm phase_iii/runs/replay-e19-structured-confirm
.venv/bin/python -m phase_iii.scripts.summarize
.venv/bin/python -m pytest -q tests
```

建议在工作目录副本复跑全套汇总，汇总会纳入目录中所有已完成运行。E14 与 E18 共用二期词元分布匹配的写入流。E16 的原始上下文、写入模板、序列化候选分数、原始文本和独立解码种子均保存在每次运行目录。E14 以初始 A/B 快照和随机种子重建逐层干预。E18 保留每个干扰前缀对应 A/B 与中性快照。E15 与 E17 保存每个写入条件的快状态快照、实际逐层范数及校准选择。E19 记录每个结构化样本、门判断、授权标签、合成事实、局部和共享快参数，以及每个随机种子的参照门槛校验。

总核验对每个模型运行检查原始分子分母、写入词元多重集合、样本种子和快照，并记录清单摘要。 [核验清单](verification.json) · [P0 预注册](hypothesis_registry.md) · [E16 数据](e16_protocol.json) · [P1 预注册](p1_protocol.md) · [P2 预注册](p2_protocol.md)

复查 1.3B 上下文资格时，使用二期本地权重和 E16 原登记的门槛。

```sh
.venv/bin/python -m phase_iii.scripts.context_calibration phase_iii/runs/replay-e16-context-1.3b
.venv/bin/python -m phase_iii.scripts.summarize
```

[1.3B 资格复查预注册](e16_1.3b_protocol.md)
