# Project MIKU 架构审计

## 代码与权重身份

总纲指定 TTT-B，项目提供的代码链接指向 gradient-memory-research。其 main 在 `2437658c11cc93ef6527ea7806df4a99d1154e55` 提供 T、S、M；T 是分类器，S/M 是自回归语言模型。该修订的源码、说明、分支与标签没有 TTT-B 标识。这里优先审计 S/M，并保留正式主架构的身份待核对。仓库没有权重或发布附件，论文记录相近模型的训练权重保存在原 GPU 主机。另一个本地目录 GradientMemory-Research 包含基于合成词表的分块记忆原型和检查点，不能直接接受自然语言 HMR。

## 指定仓库的路由快权重

| 项 | 代码行为 |
|---|---|
| 慢参数 | 词嵌入、输出偏置、每单元路由 MLP、各 FrontBone、读向量，以及 Dynamic 权重和偏置的可学习初值。S/M 的输出权重与词嵌入绑定。 |
| 快参数 | 每个序列、每个单元独立复制 Dynamic 权重和偏置。S 的 8 个单元共 528,384 个快参数，M 的 18 个单元共 4,002,048 个。 |
| 分段 | WikiText-103 驱动切成段内自回归的固定窗口。每次公开 forward 重新初始化快权重，每个有效输入 token 在每个阶段触发一次写入。 |
| 内循环 | 前向得到 Dynamic 激活 z。每个 FrontBone 给出标量势函数的偏导，按 z 驱动的 MLP softmax 路由混合，然后对 Dynamic 权重做一次向量–雅可比乘积。对当前写入的局部偏导固定路由系数，外层训练仍能穿过路由反传。 |
| 写入率 | 上升方向，系数为 `step_scale/(1+||x||²)`，默认 `step_scale=0.1`。写入使用手写解析梯度。Adam 更新属于外层预训练。 |
| 读取 | 每个单元在 `q+x` 读取其更新后的 Dynamic 激活。分支求和后按总单元数的平方根缩放并加入残差，最终用绑定输出头生成 logits。 |
| 上下文与缓存 | 公开 forward 无 KV 缓存，快权重是局部变量。切换到 eval 或 no_grad 后，默认 `write=True` 依旧写入，必须显式关闭。 |
| 干预与观测 | 适配器在项目内复用 `_stack_write`、`_write`、`_parallel_stage` 和原输出头。显式返回快状态，允许保留、重置、恢复或将单元读残差设为零。固定提示可获得 logits 和每 token 快权重变化。 |

来源：[当前网络实现](vendor/gradient-memory-research/src/network.py)、[WikiText 驱动](vendor/gradient-memory-research/experiments/wikitext/epoch_s.py)、[实验论文](vendor/gradient-memory-research/papers/experimental_results.tex)。

## 预训练对照架构

Sun 等人的官方 PyTorch TTT-Linear，代码修订 `cd831db10c8c9a0f6340f02da5613316a8a92b67`。对照使用 Books 2K 的 125M 档转换权重。checkpoint 配置有 12 层、12 头、768 宽度、16 token 的 TTT 小批次，基础学习率为 1.0。每头 (W_1,b_1) 是快参数，源 checkpoint 的初值及其余参数冻结。写损失是由逐头层归一化输出重建 `XV-XK` 的平方误差，使用位置与输入相关的学习率门。每完整小批次提交权重，部分批次另存梯度。前馈读以 Q 和当前权重计算记忆分支，加回 Q 后经归一化、门控与输出投影。

原生 `TTTCache` 把快权重、梯度缓冲、卷积状态和位置偏移收在一个对象。参数轨道只复制完整小批次提交的 (W_1,b_1)，重新初始化卷积历史与位置。冻结评测使用原方程在学习率为零时的化简式，通过源码等价性测试后启用。读干预只移除归一化的记忆贡献，保留头部输入 Q、后续门控与投影。对照结论按自身的 checkpoint 和架构报告。 [官方源码](https://github.com/test-time-training/ttt-lm-pytorch/tree/cd831db10c8c9a0f6340f02da5613316a8a92b67)

## 历史训练快照

仓库归档为 2026 年 11 月 12 日的 Model_S 快照保存了远端路径、大小和 SHA-256。该文件位于原 GPU 主机的 `~/gm-clean-retry-20261112/snapshots/launch_20261112/latest.pt`，为训练第 1 步，大小 138,541,518 字节。论文同时记载了同系列第 4,000 步和另一训练分支第 2,000 步的文件路径。后两份需用各自训练配置核对源码和权重。 [快照核对清单](results/processed/routed_checkpoint_recovery.json)

归档的网络源码与训练记录中的 SHA-256 一致，使用点积路由和激活读出。加载器按源码和权重哈希核对，在 PyTorch 的 weights-only 模式下读取历史容器，并检查模型类型、步长、词表和绑定权重。用随机初始化测试权重，归档适配器的写入开启和关闭两种前向均与上游一致。以 50,257 词表从正常命令行验证生成和 16 步写入，慢权重哈希前后一致。公开 GPT-2 分词器复现了训练驱动的词表大小和分词示例。原训练所用分词文件的字节哈希仍待取得。 [归档模型配置](configs/routed-archive-launch-step1.json) · [写入冒烟结果](runs/routed-archive-fixture-write-v1/manifest.json)
