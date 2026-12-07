# Phase II 复现

从项目实验根目录运行下列命令。二期沿用 Phase I 的本地 `.venv`、锁定依赖、权重、分词器与上游实现。命令中使用新的运行目录，原始运行会拒绝同名写入。

```sh
.venv/bin/python -m phase_ii.scripts.audit
.venv/bin/python -m phase_ii.scripts.run e8 125m phase_ii/results/raw/replay-e8-125m
.venv/bin/python -m phase_ii.scripts.run e8 760m phase_ii/results/raw/replay-e8-760m
.venv/bin/python -m phase_ii.scripts.run e9-dev 125m phase_ii/results/raw/replay-e9-dev-125m
.venv/bin/python -m phase_ii.scripts.run e9-confirm 125m phase_ii/results/raw/replay-e9-confirm-125m
.venv/bin/python -m phase_ii.scripts.run e9-confirm 760m phase_ii/results/raw/replay-e9-confirm-760m
.venv/bin/python -m phase_ii.scripts.run e10 125m phase_ii/results/raw/replay-e10-125m
```

正式输出位置的汇总与渲染命令如下。复现实验可在独立项目副本中汇总，以保持报告对同一批运行的引用。

```sh
.venv/bin/python -m phase_ii.scripts.summarize
.venv/bin/python -m phase_ii.scripts.verify
```

E9 的映射 A 快照保存在对应的 Safetensors 中。映射 B 和等预算无关快状态由记录的 token、初始权重、步长倍率和上游更新函数重放。E10 的层干预由保存的写入 token 及固定范数规则重建。开放生成的样本记录保存独立解码种子。原始 JSONL 与失败运行清单在 `results/raw/`，执行日志在 `runs/`。汇总保存全部候选与条件对应关系。 [冻结协议](experiment_plan.md) · [依赖和模型说明](../reproducibility.md)

## 追加 E8

从 [固定修订的模型页](https://huggingface.co/RetentionLabs/TTT-Linear-1.3B-Base-Pile-8k/tree/25ff394eb68c824a644f9dd4654888ed6dabf92d) 获取 `model.safetensors` 和 `config.json`，放入 `weights/ttt-linear-1.3b/`。下载镜像、文件长度、SHA-256 与配置摘要见 [模型可用性记录](results/processed/model_availability.json)。分词器使用 760M 目录中与该仓库相同的版本。运行时先验证模型配置和权重，再检查冻结读出的一致性。

```sh
.venv/bin/python -m phase_ii.scripts.run e8 1.3b phase_ii/results/raw/replay-e8-1.3b
```

[追加预注册](e8_1.3b_plan.md)保存解码种子、设备和冒烟检查容差。[旧版盲审包](results/processed/blind-review-v1/blind_review_instructions.md)保留了追加运行之前的样本编号及对应键。

## 追加 E10

760M 的补充运行沿用 E10 数据和干预。运行日志首行保存追加预注册的 SHA-256。汇总和复现验证同时覆盖原始 125M 和追加 760M。核验文件逐一保存已完成或失败运行内的原始文件 SHA-256。

```sh
shasum -a 256 phase_ii/e10_760m_plan.md
.venv/bin/python -m phase_ii.scripts.run e10 760m phase_ii/results/raw/replay-e10-760m
```

[追加预注册](e10_760m_plan.md) · [E10 运行日志](runs/e10-760m-v1.log)

原始 E10 快照的初态余弦重算使用下列命令。脚本记录原始写入 token 文件摘要并核验初态快权重，在 MPS 重放零步长梯度，在 CPU 用 float64 求余弦。汇总引用重算值，并保有原运行读数。

```sh
.venv/bin/python -m phase_ii.scripts.recheck_gradients
.venv/bin/python -m phase_ii.scripts.summarize
.venv/bin/python -m phase_ii.scripts.verify
```

[余弦重放记录](results/processed/gradient_cosines_fp64.json) · [项目测试日志](runs/pytest-project-tests.log)
