# 复现

在项目根目录执行。模型与数据检索集中在冻结前的准备阶段，实验脚本通过本地路径加载。Python 3.12.13，PyTorch 2.15.0，Transformers 4.41.2，Tokenizers 0.19.1。当前运行使用 CPU 和 float32。完整依赖以锁定列表为准。

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python -m scripts.run_pilot --phase smoke --facts hmr_core_ja france_capital --run results/raw/replay-smoke
.venv/bin/python -m scripts.run_pilot --phase baseline --run results/raw/replay-baseline
.venv/bin/python -m scripts.run_pilot --phase interventions --run results/raw/replay-interventions
.venv/bin/python -m scripts.run_pilot --phase screen --run results/raw/replay-screen
.venv/bin/python -m scripts.aggregate --runs results/raw/replay-baseline results/raw/replay-interventions results/raw/replay-screen --out results/processed/replay
```

大模型通过 `--config configs/pilot-760m.json` 选择。来源修订和 checkpoint SHA-256 在两份配置中。代码使用官方 TTT-Linear PyTorch 模型定义，权重以 Safetensors 加载。760M tokenizer 的 BPE 合并对从成对数组转换为早期 Tokenizers 支持的等价字符串格式。合并顺序保持，输入原文件通过哈希核对。

原始 JSONL 按运行隔离。每个运行包含计划、清单、候选概率、生成输出和可选错误。写入后的快权重以 Safetensors 保存，测试从磁盘恢复后的哈希与读出。失败的试跑也保留在原始目录。带负载选项的重复执行应使用新的运行目录。

代码与权重坐标

- [项目引用 GitHub 源码](https://github.com/Lumilogoz/gradient-memory-research/tree/2437658c11cc93ef6527ea7806df4a99d1154e55)
- [官方 TTT-Linear PyTorch](https://github.com/test-time-training/ttt-lm-pytorch/tree/cd831db10c8c9a0f6340f02da5613316a8a92b67)
- [125M Books 2K 转换权重](https://huggingface.co/amy-hyunji-lee/ttt-linear-125m-books-2k/tree/b028a078c4c586c4cc6e62eba71aff961a6d96aa)
- [125M Llama tokenizer](https://huggingface.co/hf-internal-testing/llama-tokenizer/tree/d02ad6cb9dd2c2296a6332199fa2fdca5938fef0)
- [760M Pile 8K 转换权重和 tokenizer](https://huggingface.co/RetentionLabs/TTT-Linear-760M-Base-Pile-8k/tree/0e6af17e9f331bcbd68951259e9d21b4e768ff67)

```sh
.venv/bin/python -m scripts.fetch_artifacts --verify-only
.venv/bin/python -m scripts.freeze_confirmation
.venv/bin/python -m scripts.run_pilot --config configs/confirmation-125m.json --phase confirmation --facts miku_en france_capital --run results/raw/replay-confirmation-125m
.venv/bin/python -m scripts.run_pilot --config configs/confirmation-760m.json --phase confirmation --facts hmr_core_ja --run results/raw/replay-confirmation-760m
.venv/bin/python -m scripts.verify_run results/raw/replay-confirmation-125m results/raw/replay-confirmation-760m --out results/processed/replay-verification.json
.venv/bin/python -m scripts.rejudge --data datasets/confirmation.json --runs results/raw/replay-confirmation-125m results/raw/replay-confirmation-760m --out results/processed/replay-confirmation
.venv/bin/python -m scripts.aggregate --runs results/raw/replay-confirmation-125m results/raw/replay-confirmation-760m --judgments results/processed/replay-confirmation/rejudgments-v2.jsonl --out results/processed/replay-confirmation
```

去掉 `--verify-only` 可补齐公开权重，下载地址支持 `--endpoint`。确认配置在 Apple GPU 上运行，CPU 复现实验时将配置中的 `device` 设置为 `cpu` 并创建新的运行目录。输出文件各自保留设备和运行参数。滚动的研究汇总不替代已冻结的原始清单。

大仓库的模型检查点若另行取得，需保留其网络源码、匹配词表、原训练配置与 SHA-256。路由加载器需要 `model_family: routed`、`architecture`、`vocab_size`、`base_step_scale` 和原始文件路径。它核对网络源码、checkpoint 文件、词表哈希、绑定权重一致性和状态张量形状。带优化器或 NumPy RNG 的完整 checkpoint 需先以可信源工具导出仅模型张量，避免执行序列化的任意 Python 对象。

用于语义距离的冻结权重。[MiniLM 多语释义模型](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2/tree/e8f8c211226b894fcb81acc59f3b34ba3efd5f42)

### 历史 Model_S 快照

`configs/routed-archive-launch-step1.json` 固定了仓库归档中的第 1 步快照和实际训练网络源码。将取得的文件保存在配置指定位置后，运行以下命令。文件 SHA-256 错误会在加载前终止运行。训练第 4,000 步或 MLP 路由版本需要各自训练配置和源文件哈希。

```sh
.venv/bin/python -m scripts.run_pilot --config configs/routed-archive-launch-step1.json --phase smoke --facts hmr_core_ja --run results/raw/routed-archive-smoke
```

第 1 步快照可用于验证加载、写入与重置链路。正式实验仍需要具有可测先验的模型。归档尚未确认 Model_S 与总纲的 TTT-B 名称对应同一模型。 [快照核对清单](results/processed/routed_checkpoint_recovery.json)
