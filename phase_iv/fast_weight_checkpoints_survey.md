# ≥2.7B 快权重 / 测试时训练 / delta 规则 / 线性 RNN 记忆类语言模型：公开权重调查

调查日期：2026-12-01。

## 核实方法与可信度说明

- 本机直连 `huggingface.co` 超时，所以通过镜像 `https://hf-mirror.com/api/models/<repo>?blobs=true` 调 HF API（内容与 HF 官方 API 相同）。核实了以下信息：仓库是否存在、文件列表与大小、`safetensors.total` 参数量、license 标签、`config.json`。部分仓库还读了 README。另用 `https://modelscope.cn/api/v1/models/<repo>` 抽查了 ModelScope 镜像。
- 标 **[已核实]** 的内容来自上述 API、config 或 README。标 **[依据库源码常识]** 的内容（例如各库 cache 对象的字段名）本次没有逐行读源码核实，使用前请在目标版本中确认。确实无法确认的写"未核实"。
- "大小"指仓库内全部权重文件之和（GB = 1e9 字节）。

## 一、结论速览

| 仓库 id | 参数量 | 架构（记忆写入规则） | 许可证 | 格式 / 大小 | 推理依赖 | base? | 状态可取出/注入 |
|---|---|---|---|---|---|---|---|
| `fla-hub/delta_net-2.7B-100B` | 2.70B | DeltaNet（纯，32 层，无注意力层） | 无 license 标签（未核实） | safetensors，5.41 GB | `fla`（Triton） | 是 | 是，fla `past_key_values` |
| `RWKV/RWKV7-G1l-2.9B-20261031` | 2.95B | RWKV-7（广义 delta 规则，纯 RNN） | Apache-2.0 | safetensors，5.90 GB | transformers ≥5.15 + remote code；有纯 PyTorch eager；TileLang 可选 | 是（README 自称 base，但预训练数据含指令、对话、推理数据） | 是，返回的 recurrent cache 可回传 |
| `RWKV/RWKV7-G1l-7.2B-20261031` | 7.20B | RWKV-7 | Apache-2.0 | safetensors，14.40 GB | 同上 | 同上 | 同上 |
| `RWKV/RWKV7-G1l-13.3B-20261031` | 13.27B | RWKV-7 | Apache-2.0 | safetensors，26.54 GB | 同上 | 同上 | 同上 |
| `fla-hub/RWKV7-G1j-{2.9B,7.2B,13.3B}-20260831` | 2.95 / 7.20 / 13.27B | RWKV-7（FLA 布局） | Apache-2.0 | safetensors，5.90 / 14.40 / 26.54 GB | `flash-linear-attention[cuda]`（Triton） | 是（README 明确写） | 是，fla cache |
| `fla-hub/rwkv7-2.9B-world`、`fla-hub/rwkv7-2.9B-g1` | 2.95B | RWKV-7 | Apache-2.0 | safetensors，5.90 GB | fla + remote code | 是 | 是 |
| `fla-hub/rwkv7-7.2B-g0`、`fla-hub/rwkv7-7.2B-g0a` | 7.20B | RWKV-7 | Apache-2.0 | safetensors，14.40 GB | fla + remote code | 是 | 是 |
| `RWKV/RWKV7-Goose-World3-2.9B-HF` | 2.95B | RWKV-7（World v3） | Apache-2.0 | safetensors，11.79 GB（体积约为 bf16 的 2 倍，应是 fp32） | fla + remote code | 是 | 是 |
| `BlinkDL/rwkv7-g1`（多文件） | 2.9 / 7.2 / 13.3B（另有更小的） | RWKV-7 官方原始权重（含最新 G1m，20261130） | Apache-2.0 | **.pth**，整个仓库 106.7 GB | `rwkv` pip 包或 RWKV-LM 代码 | 同 G1 | 是，`model.forward(tokens, state)` 显式传 state |
| `BlinkDL/rwkv-7-world` | 2.9B（最大） | RWKV-7 World v3 | Apache-2.0 | .pth，整个仓库 10.23 GB | `rwkv` 包 | 是 | 是 |
| `allenai/Olmo-Hybrid-7B` | 7.43B | Gated DeltaNet + 注意力混合（3:1） | Apache-2.0 | safetensors，14.87 GB | transformers ≥5.3（原生） | 是 | 部分：GDN 层有 recurrent state，注意力层是 KV cache |
| `Qwen/Qwen3.5-4B-Base`、`Qwen/Qwen3.5-9B-Base` | 4.66 / 9.65B | Gated DeltaNet + 注意力混合（3:1），多模态类 | Apache-2.0 | safetensors，9.34 / 19.33 GB | transformers 原生；装了 fla / causal-conv1d 时用其内核 | 是 | 部分（同上） |
| `moonshotai/Kimi-Linear-48B-A3B-Base` | 49.1B（MoE，激活约 3B） | KDA（Gated DeltaNet 的细粒度门控变体）+ MLA 混合（3:1） | MIT 标签 | safetensors，98.25 GB | `fla-core>=0.4.0` + remote code | 是 | 部分（同上） |
| `open-lm-engine/gdn-7b` | 6.77B（MoE：128 专家，top-8） | 纯 Gated DeltaNet，40 层 | 无 license 标签 | safetensors，13.55 GB | lm-engine 库（`model_type: gpt_base`，非标准 transformers），未核实 | 应为 base（无模型卡） | 未核实 |
| `open-lm-engine/hybrid-gdn-7b` | 6.77B（MoE） | GDN + 5 层 softmax 注意力 | 无 license 标签 | safetensors，13.55 GB | 同上 | 同上 | 未核实 |
| **TTT（≥2.7B）** | — | 没有官方的 ≥2.7B TTT-Linear / TTT-MLP 权重，见第四节 | | | | | |
| **Titans（≥2.7B）** | — | 没有官方 Titans 权重，只有第三方包装，见第五节 | | | | | |

## 二、Delta 规则类（DeltaNet / Gated DeltaNet / KDA）

### 1. `fla-hub/delta_net-2.7B-100B` [已核实]
- 参数 2,704,185,856；`DeltaNetForCausalLM`；32 层，hidden 2560，20 头，`use_beta=true`，`qk_norm=l2`，short conv，`attn: null`（纯 DeltaNet，没有混入注意力）。训练上下文 `max_position_embeddings` 2048，词表 32000（Llama tokenizer）。名字中的"100B"指训练 token 数。
- 2 个 safetensors 分片，共 5.41 GB，bf16。HF 上没有 license 标签，也没有模型卡（只有 README 占位），许可证**未核实**。在 ModelScope 上存在（`fla-hub/delta_net-2.7B-100B`）[已核实]。
- 依赖：`flash-linear-attention`（`import fla` 后注册到 AutoModel）。核心算子 `chunk_delta_rule` / `fused_recurrent_delta_rule` 是 Triton 内核。torch 2.8 在 Linux 上自带 Triton 3.x，可以直接跑。fla 仓库在 `fla/ops/delta_rule/naive.py` 里有朴素 PyTorch 参考实现，但模型层默认不走它 [依据库源码常识]。要纯 PyTorch 路径需自己改 layer 的 mode。
- 状态操作 [依据库源码常识]：`model(input_ids, use_cache=True)` 返回 `past_key_values`（`fla.models.utils.Cache`）。每层条目是一个 dict，含 `recurrent_state`（形状 `[B, H, d_k, d_v]` 的快权重矩阵 S）和 `conv_state`。可以 `copy.deepcopy`，也可以直接读或替换张量，下一次 forward 作为 `past_key_values=` 传回。DeltaNet 的写入就是对 `||S k − v||²` 做一步在线梯度下降（步长 β），最贴合"快状态在推理时被梯度/delta 规则写入"。
- 缺点：只训练了 100B token，质量一般；没有许可证说明；上下文只有 2K。

### 2. `allenai/Olmo-Hybrid-7B` [已核实]
- 7.43B，`OlmoHybridForCausalLM`，32 层。`layer_types` 为每 3 层 `linear_attention`（gated DeltaNet，`linear_allow_neg_eigval: true`）接 1 层 `full_attention`。README 写明"75% of layers use gated DeltaNet heads"。上下文 65536。
- Apache-2.0；单个 safetensors，14.87 GB；base 模型（另有 Instruct-SFT/DPO、Think-SFT 版本）。transformers ≥5.3 原生支持（README），在 ModelScope 上存在 [已核实]。
- 状态：transformers 的混合 cache 每个线性层保存 recurrent state 和 conv state，注意力层保存 KV [依据库源码常识，类名/字段未核实]。快状态可以取出或替换，但完整的"上下文状态"还包括随长度增长的 KV，不是固定大小。

### 3. `Qwen/Qwen3.5-4B-Base` / `Qwen/Qwen3.5-9B-Base` [已核实]
- 4.66B / 9.65B；`Qwen3_5ForConditionalGeneration`（带视觉组件）。文本部分 32 层，`full_attention_interval: 4`，`linear_attention` 层是 Gated DeltaNet（16 个 K 头、32 个 V 头，head_dim 128）。
- Apache-2.0；safetensors 9.34 / 19.33 GB；Base 版本。transformers 原生；Qwen3-Next 系列的实现里，有 fla 时用 `chunk_gated_delta_rule` 内核，没有时回退到 torch 实现 [依据库源码常识]。cache 里有每层 `recurrent_states` / `conv_states` [依据库源码常识]。
- 状态可操作性与 Olmo-Hybrid 相同（混合，含 KV）。注意它是多模态类，只用文本时要用对应的 text 模型类或忽略视觉部分。
- 同系列更大的有 `Qwen/Qwen3-Next-80B-A3B-Instruct`（81.3B，162.7 GB，只有 Instruct/Thinking，本次没找到 Base 仓库）。

### 4. `moonshotai/Kimi-Linear-48B-A3B-Base` [已核实]
- 49.1B MoE（激活约 3B），KDA（README："a refined version of Gated DeltaNet"）与 MLA 按 3:1 混合，上下文 1M。MIT 标签，20 个 safetensors 分片，98.25 GB；依赖 `fla-core>=0.4.0` + `trust_remote_code`。
- 规模远超需要：bf16 需要 2×A100-80G 以上，实验成本高。作为"最大规模 delta 规则模型"的参照可以记一下。

### 5. `open-lm-engine/gdn-7b`、`open-lm-engine/hybrid-gdn-7b` [已核实存在与 config]
- 纯 GDN（40 层）和混合版本（5 层注意力），MLP 是 128 专家 top-8 MoE，hidden 只有 1536，总参 6.77B，激活参数小得多。
- 没有模型卡，没有 license，`model_type: gpt_base` 需要 lm-engine 框架加载。可运行性**未核实**，不推荐。

### 6. 低于 2.7B 的（仅供参考，未列入主表）
`m-a-p/1.3B-100B-GatedDeltaNet-pure`（1.47B）、`linear-moe-hub/Gated-Deltanet-1.3B`、`Idiap/gated-deltanet-*-1.4B-30B` 等。本次没有找到 ≥2.7B 的公开**纯** Gated DeltaNet 稠密权重。

## 三、RWKV-7 "Goose"（广义 delta 规则）

RWKV-7 的状态更新是 `S ← S·(diag(w) − κ̂ᵀ(a⊙κ̂)) + vᵀk`，论文称为广义 delta 规则：每个 token 都把 key/value 关联写进固定大小的矩阵状态。它是纯 RNN，没有注意力 KV，整个上下文都压缩在每层 `[H, 64, 64]` 的 wkv 状态里（另有 token-shift 状态），因此最便于整体复制或替换。

### 1. 官方 HF 格式：`RWKV/RWKV7-G1l-{2.9B,7.2B,13.3B}-20261031` [已核实]
- 参数 2,948,065,280 / 7,199,932,416 / 13,270,298,624；`Rwkv7ForCausalLM`；Apache-2.0；bf16 safetensors，5.90 / 14.40 / 26.54 GB；训练上下文 34304。仓库更新于 2026-10-31。ModelScope 上有 7.2B 版本 [已核实]。
- README 明确写道：
  - "This checkpoint is a **base model** pretrained with web, code, synthetic, instruction, chat, and reasoning data"。即非 instruct 微调，但预训练数据里混有指令和对话数据。
  - 自带 `configuration_rwkv7.py` / `modeling_rwkv7.py`（改编自 Transformers 原生 RWKV-7 集成），需要 **transformers ≥5.15**、`trust_remote_code=True`。
  - "The recurrent cache returned by the model can be passed back for incremental decoding"，即状态可以显式取出并回传。
  - 默认 `wkv_implementation = "chunked"`；设 `model.config.wkv_implementation = "eager"` 走**可移植的逐 token 纯 PyTorch 参考路径**。`config.wkv_state_dtype = float32`。
  - `inference/` 目录提供可选的 TileLang 加速（`tilelang==0.1.12`），"Unsupported `auto` configurations fall back to pure PyTorch"。
  - 支持 TRL SFT 和 LoRA，可在 recurrent-state 边界处理 packing。
- 状态操作：cache 对象里有每层 wkv 矩阵状态，可以 `deepcopy` 或替换后传回 `past_key_values` [字段名依据库源码常识，未核实]。README 提到"recurrent-cache rollback is not supported without retaining prior state snapshots"，说明官方预期由用户自己保存快照。

### 2. FLA 格式：`fla-hub/RWKV7-G1j-{2.9B,7.2B,13.3B}-20260831`，以及较早的 `fla-hub/rwkv7-2.9B-world`、`fla-hub/rwkv7-2.9B-g1`、`fla-hub/rwkv7-7.2B-g0`、`fla-hub/rwkv7-7.2B-g0a` [已核实]
- `RWKV7ForCausalLM`（fla 实现），Apache-2.0，bf16 safetensors。G1j README："This is a base language model, not a safety-aligned instruction-tuned assistant"。
- 依赖：`flash-linear-attention[cuda]`，README 指定 commit `8e84ed4a…`，加 `transformers>=4.50.2`，先 `import fla` 再加载。Triton 内核需要 CUDA GPU。README 注明"CUDA/Triton generation was not executed in the local CPU-only validation environment"。
- 状态通过 fla 的 `past_key_values`（每层 `recurrent_state` 等）取出或注入，接口与 DeltaNet/GDN 完全一致，便于把同一套状态操作代码在 DeltaNet 2.7B 和 RWKV-7 2.9B/7.2B/13.3B 之间复用 [依据库源码常识]。
- 第三方转换：`shoumenchougou/RWKV7-G1l-2.9B-20261031-FLA` 等（G1l 的 FLA 格式），已核实存在，非官方。

### 3. 原始 .pth：`BlinkDL/rwkv7-g1`、`BlinkDL/rwkv-7-world` [已核实]
- `rwkv7-g1` 含 `rwkv7-g1l-{1.5b,2.9b,7.2b,13.3b}-20261031-ctx34304.pth` 和最新的 `rwkv7-g1m-{1.5b,2.9b,7.2b,13.3b}-20261130-ctx65536.pth`；`rwkv-7-world` 最大为 `RWKV-x070-World-2.9B-v3-20250211-ctx4096.pth`。格式为 **.pth（非 safetensors）**。
- 用 `rwkv` pip 包（v7 需设 `RWKV_V7_ON=1`）：`out, state = model.forward(tokens, state)`，state 是普通张量列表，可随意保存、复制或替换 [依据库源码常识，所需最低包版本未核实]。包有 CUDA 内核也有纯 torch 路径（`RWKV_CUDA_ON=0`）。在显式 state 这一点上最直接，但不走 HF 生态。

## 四、TTT（Test-Time Training，TTT-Linear / TTT-MLP / 变体）

- **官方**：`Test-Time-Training/ttt-{linear,mlp}-*`，最大 **1.3B**（如 `ttt-linear-1.3b-books-32k`、`ttt-mlp-1.3b-pile-8k`）。格式是 JAX/EasyLM 训练状态（`streaming_train_state`、`.pkl`，7.71 GB），**非 safetensors** [已核实]。
- **PyTorch 移植**：`RetentionLabs/TTT-{Linear,MLP}-*-Base-*`，最大 1.3B；`b-re-w/TTTLinear-1.5B`、`TTTMLP-1.5B`；`zeyun-zhong/e2-ttt-mlp-1.3B-15B`。均低于 2.7B。
- **结论：未找到 ≥2.7B 的 TTT-Linear / TTT-MLP 公开权重。**
- 边缘候选：`zhongweixie/inplace-ttt-qwen3-4b-{32k,64k}-ttt`（4.45B，Apache-2.0，safetensors 8.92 GB）[已核实存在]。这是第三方上传的 In-Place TTT（arXiv 2604.06169）复现，在 Qwen3-4B 基础上继续训练。注意它的 `config.json` 架构为普通 `Qwen3ForCausalLM`，仓库里**没有自定义 modeling 代码**；用标准 transformers 加载时，推理期间的 TTT 快权重更新不会生效，需要用作者 GitHub 仓库的代码。能否正常运行、状态能否导出均**未核实**。它也不是纯 base（基于 Qwen3-4B 继续训练）。

## 五、Titans

- **没有 Google 官方 Titans 权重。**
- `botverse/Titans-MAC-Llama-3-8b-Instruct`（8.03B，Apache 标签，16.07 GB）[已核实存在]：README 说明是 Llama-3-8B-**Instruct** 原始权重加一个 `InferenceMemoryWrapper` 的 remote code，"memory_buffer … initialized randomly"，**记忆模块没有训练**。README 示例里通过 `model.memory_buffer` / `model.surprise_state` 显式保存或加载状态，但这只是包装，不是真正训练过的 Titans。不推荐。
- `ffurfaro/Titans-v2-Mistral-7B-v0.3`：只有 0.03 GB 的 LoRA 加 TPTT 代码（目录名 `lora_delta_product_…`），需要底座 Mistral-7B-v0.3。属于对 Transformer 做"线性化"改造的适配器，不是原生 Titans 预训练模型。不推荐。
- 其余 `*titans*` 结果是 ≤1.5B 或无关仓库。

## 六、Mamba2 对照（非 delta 规则：状态只做衰减加外积写入，没有"先读后纠错"项）

| 仓库 id | 参数 | 格式 / 大小 | 许可证 | 依赖 / 状态 |
|---|---|---|---|---|
| `state-spaces/mamba2-2.7b` | 约 2.7B | `pytorch_model.bin`，5.41 GB | Apache-2.0 | `mamba_ssm`（CUDA 内核）。`InferenceParams` 里有 `ssm_state`/`conv_state` [依据库源码常识] |
| `AntonV/mamba2-2.7b-hf` | 2.70B | safetensors，5.41 GB | MIT 标签 | transformers `Mamba2ForCausalLM`。cache 里有 `ssm_states`/`conv_states`；没有 `mamba_ssm`/`causal_conv1d` 时走慢速 torch 回退 [依据库源码常识] |
| `ib-ssm/mamba2-8b-3t-4k-hf` | 8.24B | safetensors，16.50 GB | Apache-2.0 | 自带 remote code，转换自 `nvidia/mamba2-8b-3t-4k` |

（`fla-hub/mamba-2.7B-100B`、`fla-hub/mamba-7B` 是 Mamba-1，`state-spaces/mamba-2.8b(-hf)` 也是 Mamba-1。）

## 七、推荐

**首选：RWKV-7 G1l 7.2B（`RWKV/RWKV7-G1l-7.2B-20261031`），先用 2.9B 版本调通。**
- 规模：现有 delta 规则类模型中，唯一同时提供 2.9B、7.2B、13.3B 三档、Apache-2.0、bf16 safetensors 且明确标为 base 的系列，训练数据量大，质量远好于学术 100B-token 模型。
- 状态可操作性：纯 RNN，**整个上下文就是每层一个固定大小的矩阵状态**（广义 delta 规则写入），没有混入注意力 KV，所以"取出、保存在内存、复制、替换、再注入"语义干净。README 确认 cache 可以回传。还可以改用 `fla-hub/RWKV7-G1j-*` 的 FLA 版本，或 `BlinkDL` 的 .pth 配 `rwkv` 包的显式 `forward(tokens, state)`。
- 可运行性（Linux + CUDA 12.8 + torch 2.8）：HF 版本有 `wkv_implementation="eager"` 纯 PyTorch 回退，不强制依赖任何自定义内核，风险最低。需要额外 `pip install "transformers>=5.15,<6"`（作业默认镜像不含 transformers）。7.2B bf16 约 14.4 GB，单张 A6000 48 GB 即可推理；如需对状态求梯度，也有余量。

**次选（机制最"纯"的 delta 规则对照）：`fla-hub/delta_net-2.7B-100B`。**
- 状态更新就是对 `||S k − v||²` 做一步在线梯度下降（经典 DeltaNet），最贴合"快状态在推理时被梯度/delta 规则写入"。fla 的 `past_key_values[layer]['recurrent_state']` 直接就是快权重矩阵 S，读写方便。fla 与 RWKV-7 的 FLA 版本共用同一套 cache 接口。
- 代价：只训练了 100B token，2K 上下文，许可证未标明。依赖 fla 的 Triton 内核，torch 2.8 自带 Triton，Linux + CUDA 上通常可直接运行（本次未实际运行）。
- 如果需要 ≥7B 的 Gated DeltaNet 且能接受混合注意力，可以用 `allenai/Olmo-Hybrid-7B`（Apache-2.0，base，transformers 原生）。但此时状态 = GDN 矩阵加注意力 KV，"整体替换状态"需同时处理 KV。

本次未在 GPU 上实际加载任何模型。以上可运行性判断来自 README、config 和库常识。建议先在一个短 GPU 作业（`--gpus 1 --class a6000`）里验证"forward → 取 cache → deepcopy → 注入 → 与连续 forward 结果一致"。
