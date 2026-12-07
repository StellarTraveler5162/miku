# Phase IV 文献核对 v1：动态记忆（TTT / 快权重）的选择性、持续性、可逆知识更新

核对日期：2026-11-30。

## 核对方法与说明

- 每一条都用 WebSearch 找到，再用 arXiv 官方 API（export.arxiv.org）逐条核对了 arXiv 编号、标题、首次提交日期、第一作者和 comment/journal_ref 字段。arxiv.org 上的 WebFetch 被拦截，所以 abstract 和正文片段是用 curl 取得的。
- “年份”一律写 arXiv 首次提交年份。会议栏只写 arXiv comment/journal_ref、会议页面或官方代码仓库里能查到的信息，查不到就写“会议未核实”。
- 摘要以外的细节（具体数字、指标定义）在可行时都到原文 HTML/PDF 里查过，比如 ROME 和 RippleEdits 的指标定义。只出现在二手摘要或搜索片段里的细节都标了“（二手来源）”。
- 2026 年的预印本（2603–2611 开头）大多还没有同行评审，它们的结论只能当线索看。
- 本文不写作者全名列表，只写第一作者 + et al.，避免写错人名。

---

## 1. 知识编辑评测基准与指标定义

| 标题 | 年份 | arXiv / 会议 | 与本问题的关系 |
|---|---|---|---|
| Zero-Shot Relation Extraction via Reading Comprehension（Levy et al.） | 2017 | arXiv:1706.04115；CoNLL 2017 | zsRE 数据集的来源。后来的编辑工作（KE、MEND、ROME 等）用它的问答对作编辑样本，用改写问题测 generalization。它是事实型编辑测试集，但本身不测冲突，也不测可信度。 |
| Editing Factual Knowledge in Language Models（De Cao et al., KnowledgeEditor） | 2021 | arXiv:2104.08164；EMNLP 2021 | 早期的“学习型编辑器”。把编辑放到 zsRE/FEVER 上评测，是 reliability/generalization/locality 这一评测范式的源头之一。 |
| Locating and Editing Factual Associations in GPT（Meng et al., ROME + CounterFact） | 2022 | arXiv:2202.05262；NeurIPS 2022 | 提出 CounterFact（21,919 条反事实记录）和 ROME。原文定义的指标：**Efficacy Score (ES)** 是编辑后 P[o\*] > P[o^c] 的样本比例，**Efficacy Magnitude (EM)** 是两者概率差的均值；**Paraphrase Score (PS/PM)** 在改写提示上算同样的量（generalization）；**Neighborhood Score (NS/NM)** 在邻近主体上要求 P[o^c] > P[o\*]（specificity）；**Score (S)** 是 ES、PS、NS 的调和平均；**Reference Score (RS)** 是生成文本与参考文本 unigram TF-IDF 的余弦相似度（consistency）；**Generation Entropy (GE)** 是 bi-/tri-gram 熵的加权平均（fluency）。这是本项目 E/S/N 指标最直接的参照。 |
| Mass-Editing Memory in a Transformer（Meng et al., MEMIT） | 2022 | arXiv:2210.07229；ICLR 2023（据 v2 PDF 页眉） | 把 ROME 扩展到一次批量写入上千条事实（GPT-J、GPT-NeoX），在多层之间分摊写入。它是“局部、受约束的参数写入”的代表基线。 |
| Editing Large Language Models: Problems, Methods, and Opportunities（Yao et al.） | 2023 | arXiv:2305.13172；EMNLP 2023 | 把编辑后模型的要求统一表述为 **reliability / generalization / locality**，又新增 **portability**（Subject Replace、Reverse Relation、One-hop 推理）和 efficiency。结果显示多数方法的 portability 很差，MEMIT 到 1000 条批量编辑时 locality 开始下降。 |
| Evaluating the Ripple Effects of Knowledge Editing in Language Models（Cohen et al., RippleEdits） | 2023 | arXiv:2307.12976；TACL 2024 | 约 5K 条编辑。评测维度（原文）：**Logical Generalization、Compositionality I/II、Subject Aliasing、Preservation**（同一主体-关系下其他目标不被破坏）、**Relation Specificity**（同一主体的其他关系不变）。结论是现有方法难以做到一致的连锁更新，简单的 in-context 编辑基线反而最好。Preservation 和 Relation Specificity 可以直接用来测“不破坏 N”。 |
| MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions（Zhong et al.） | 2023 | arXiv:2305.14795；EMNLP 2023 | 用 2/3/4 跳问题测编辑能否作为蕴含后果传播，含 MQuAKE-CF-3K（反事实）和 MQuAKE-T（时间更新）两部分，主指标是 **multi-hop accuracy**。结论是编辑后模型能复述被编辑的事实，但在多跳问题上大面积失败。论文还提出基于外部记忆的 MeLLo。 |
| EasyEdit: An Easy-to-use Knowledge Editing Framework for LLMs（Wang et al.） | 2023 | arXiv:2308.07269；ACL 2024 System Demonstrations | 统一的编辑框架，README 里的指标是 Reliability、Generalization、Portability、Locality（另有 Fluency）。可以直接当作评测管线。 |
| A Comprehensive Study of Knowledge Editing for LLMs（Zhang et al., KnowEdit） | 2024 | arXiv:2401.01286（会议未核实） | KnowEdit 基准，由 6 个数据集组成，覆盖插入、修改、擦除三种任务。四项指标是 **Edit Succ.、Portability、Locality、Fluency**。论文说明有些工作把 locality 叫作 specificity。据 EasyEdit 仓库 issue（二手来源），Locality = Relation_Specificity 与 Forgetfulness 两个子分的平均，Fluency 是 n-gram 熵 ×100。 |
| Fundamental Problems With Model Editing: How Should Rational Belief Revision Work in LLMs?（Hase et al.） | 2024 | arXiv:2406.19354（会议未核实） | 把模型编辑看作信念修正问题，列出 12 个开放问题，并给出一个半合成的 Wikidata 测试台，用理想 Bayesian agent 作参照标签。这为“该不该接受一条新知识”提供了理论参照，和 Gateway 的 G 维度直接相关。 |
| Beyond Update Counts: A Control Map for Evaluating Test-Time Model Updates（Zhao et al.） | 2026 | arXiv:2610.36109（预印本，会议未核实） | 评测“测试时更新”（权重、adapter 或记忆模块）的框架。它记录每次作答之前已提交的更新历史，并分开评估 **acquisition（即时习得）、retention（后续回忆）、locality（无关行为保持）** 和新场景表现。摘要报告：同样更新次数下，24 种调度的准确率在 19.7%–34.2% 之间；6 个 CounterFact LoRA 设置都能学会新信息；ROME 在全部 13 个工作点上都保住了编辑，但每个点的 locality 都不达标。**这是本项目 E/P/N 评测设计最接近的现有工作。** |

## 2. 序列 / 终身编辑、模型崩溃与编辑撤销

| 标题 | 年份 | arXiv / 会议 | 与本问题的关系 |
|---|---|---|---|
| Fast Model Editing at Scale（Mitchell et al., MEND） | 2021 | arXiv:2110.11309；ICLR 2022 | 用小型编辑网络把微调梯度做低秩分解后再变换。它是“受约束的梯度写入”的早期代表，和 Selective TTT Write 机制相近。 |
| Memory-Based Model Editing at Scale（Mitchell et al., SERAC） | 2022 | arXiv:2206.06520；ICML 2022 | 不改基座参数，用显式编辑缓存加 **scope classifier** 判断输入是否落在某条编辑的范围内，加反事实模型作答。scope classifier 是“何时启用编辑”的门控，但它判断的是相关性，不判断可信度。删除缓存条目就相当于撤销，但这一点论文没有作为指标评测（未核实）。 |
| Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors（Hartvigsen et al.） | 2022 | arXiv:2211.11031；NeurIPS 2023 | 冻结原权重，在某一层用离散 codebook 缓存激活映射，可以连续编辑上千次。指标（检索结果引用原文定义）：**Edit Success (ES)**；**TRR**（Test Retention Rate，原测试集上的性能保持）；**ERR**（Edit Retention Rate，对以往编辑的保持）。TRR/ERR 可以直接对应 N/P。 |
| Transformer-Patcher: One Mistake worth One Neuron（Huang et al.） | 2023 | arXiv:2301.09785；ICLR 2023 | 每纠正一个错误，就在最后一层 FFN 加一个神经元，原参数全部冻结，支持连续编辑上千次（Reliability/Generality/Locality）。每次编辑对应一个可拔除的单元，结构上天然可撤销，但论文没有评测撤销（未核实）。 |
| Unveiling the Pitfalls of Knowledge Editing for LLMs（Li et al.） | 2023 | arXiv:2310.02129；ICLR 2024 | 提出 **Knowledge Conflict**（逻辑上冲突的编辑相互放大，用 ConflictEdit 测）和 **Knowledge Distortion**（Round-Edit：改过去再改回来，原有知识结构被不可逆地扭曲）。**Round-Edit 直接表明“改回去不等于可逆”**，对 R 维度的实验设计非常关键。 |
| MELO: Enhancing Model Editing with Neuron-Indexed Dynamic LoRA（Yu et al.） | 2023 | arXiv:2312.11795；AAAI 2024 | 用向量库索引动态激活对应的 LoRA 块，适用于序列编辑。属于模块化、可插拔的写入。 |
| Model Editing Harms General Abilities of LLMs: Regularization to the Rescue（Gu et al.） | 2024 | arXiv:2401.04700；EMNLP 2024 | 编辑会损害推理、NLI、QA 等通用能力，原因是权重变化过大、对编辑事实过拟合，并在序列编辑中累积。论文提出 RECT 正则。可以作为 N 维度的“通用能力”测试集参照。 |
| Model Editing at Scale leads to Gradual and Catastrophic Forgetting（Gupta et al.） | 2024 | arXiv:2401.07453；ACL 2024 Findings | ROME/MEMIT 大规模序列编辑时，遗忘分两阶段：先是渐进遗忘，再是突然的灾难性遗忘。 |
| The Butterfly Effect of Model Editing: Few Edits Can Trigger LLMs Collapse（Yang et al.） | 2024 | arXiv:2402.09656；Findings of ACL 2024 | 单次编辑也可能引发崩溃；序列编辑时，困难数据上不到 60 次就崩溃。论文提出用 **perplexity** 作为崩溃的低成本代理指标，可以作为 N 维度的廉价监控信号。 |
| Rebuilding ROME: Resolving Model Collapse during Sequential Model Editing（Gupta et al.） | 2024 | arXiv:2403.07175；EMNLP 2024 Main | 指出 ROME 的 disabling edits 来自实现上的不规范，修正后的 r-ROME 在大规模序列编辑中不再崩溃。 |
| Larimar: LLMs with Episodic Memory Control（Das et al.） | 2024 | arXiv:2403.11901；ICML 2024 | 外部分布式情景记忆，支持一次性写入，序列编辑精度接近强基线、速度快 8–10 倍。论文给出 **selective fact forgetting** 机制。据二手来源，遗忘的做法是用 α=−1 写入来做逆操作。这是“写入/遗忘对称、可逆”的记忆设计，和本项目最接近的记忆侧工作之一，但它不是 TTT 梯度写入。 |
| Lifelong Knowledge Editing for LLMs with Retrieval-Augmented Continuous Prompt Learning（Chen et al., RECIPE） | 2024 | arXiv:2405.03279；EMNLP 2024 main | 引入 **Knowledge Sentinel**，为每个查询动态计算阈值，决定是否启用检索到的编辑（二手来源描述）。它是“何时使用新知识”的门控，不判断可信度。 |
| WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of LLMs（Wang et al.） | 2024 | arXiv:2405.14768；NeurIPS 2024 | 提出终身编辑中 reliability–generalization–locality 的“不可能三角”。做法是主记忆（预训练知识）+ 侧记忆（编辑知识）+ 路由 + 分片合并。“快/慢记忆分离 + 路由”与“Gateway + 快权重”结构相似。 |
| ELDER: Enhancing Lifelong Model Editing with Mixture-of-LoRA（Li et al.） | 2024 | arXiv:2408.11869；AAAI-25 | 用 Mixture-of-LoRA 做终身编辑，属于模块化写入的又一个变体（细节未逐项核实）。 |
| AlphaEdit: Null-Space Constrained Knowledge Editing（Fang et al.） | 2024 | arXiv:2410.02355；ICLR 2025 Oral | 先把扰动投影到“保留知识”的零空间再写入，理论上保证保留知识的输出不变；3,000 次序列编辑后仍保持原性能。**这是“受约束写入”最直接的可借鉴技术。** 2026 年有预印本（BetaEdit 2605.09285、复现研究 2606.26783）报告近似零空间会泄漏、换到新模型优势减弱，只在搜索摘要里见到，未逐条核实。 |
| Lifelong Knowledge Editing requires Better Regularization（Gupta et al.） | 2025 | arXiv:2502.01636（会议未核实） | 序列编辑退化的根因有两个：内部激活过度优化，被编辑矩阵的范数持续增长。对策是 MPES 早停和 Frobenius 范数约束，可以扩展到 10,000 次编辑。范数约束可以直接用到快权重写入上。 |
| Revealing the Deceptiveness of Knowledge Editing（Xie et al., superficial editing） | 2025 | arXiv:2505.12636；ACL 2025 main | 常规指标接近满分的编辑，模型仍容易生成原知识（“表面编辑”）。这提醒我们 E 指标需要对抗性的复测。 |
| **编辑撤销 / 回滚 / 审计** | | | |
| OneEdit: A Neural-Symbolic Collaboratively Knowledge Editing System（Zhang et al.） | 2024 | arXiv:2409.07497；LLM+KG@VLDB2024 | Controller 用 KG 并支持 **rollback**，用来处理多用户编辑之间的知识冲突和防止有毒知识攻击。**它在符号层实现了“冲突判断 + 回滚”**，与 Gateway 的功能重叠，但没有快权重。 |
| Has this Fact been Edited? Detecting Knowledge Edits in Language Models（Youssef et al., DEED） | 2024 | arXiv:2405.02765；NAACL 2025 Main | 用隐状态和输出概率判断某个事实是否被编辑过，对 locate-and-edit 方法效果较好。和“可审计”直接相关。 |
| How to Make LLMs Forget: On Reversing In-Context Knowledge Edits（Youssef et al.） | 2024 | arXiv:2410.12586；NAACL Main 2025 | 只用 top-10 概率就能检测 IKE 编辑（F1 > 80%），再用调好的 reversal tokens 撤销（恢复率 > 80%）。 |
| Tracing and Reversing Edits in LLMs（Youssef et al.） | 2025 | arXiv:2505.20819；ICLR 2026 | 只看被修改的权重，就能推断编辑的目标实体（最高 99%）；无训练方法可撤销最多 94% 的 rank-one 编辑。**这是事后撤销的代表方法和指标来源。** |
| Reversible Lifelong Model Editing via Semantic Routing-Based LoRA（Luo et al., SoLA） | 2026 | arXiv:2603.11239（预印本，会议未核实） | 每条编辑封装成一个冻结的 LoRA，靠语义路由激活；从路由中删掉 key 就能精确撤销该编辑、恢复原行为。作者自称这是首个可逆回滚的编辑方法。**它是“设计上可撤销”最接近的工作，但是在 LoRA/路由层面，不在 TTT 快权重层面。** |
| One Mask to Rule Them All: On Hidden Facts after Editing and How to Find Them（Holmov et al.） | 2026 | arXiv:2605.28839；Findings of ACL 2026（arXiv comment） | 一个二值 mask 可以撤销 80%（训练集）/ 70% 以上（测试集）的 ROME/MEMIT 编辑。论文认为编辑是在“抑制”旧知识，而不是覆盖旧知识。 |
| Selective Knowledge Edit Reversal via Gated Singular Vector Shrinkage（Jiang et al.） | 2026 | arXiv:2609.02091；EMNLP 2026 Findings（arXiv comment） | 选择性撤销：撤掉指定的编辑，同时保留其余编辑。方法是在被编辑权重的主奇异子空间里定位与该编辑相关的分量。结论是编辑数量适中时，各编辑可以分离。**这直接对应 R 维度中“选择性撤销”的指标设计。** |
| The Truth Beneath the Tokens: Prompt-Space Recovery of Knowledge Edits（Baser et al., Memento） | 2026 | arXiv:2611.10450（预印本） | 不改权重，只靠输入空间就能恢复编辑前的知识（留出集恢复率 80.07%），说明编辑后的旧知识仍然可以被恢复。可以当作审计工具和“残留”指标。 |
| WilKE（Hu et al.） | 2024 | arXiv:2402.10987；ACL Findings 2024 | 终身编辑方法。检索摘要称它“adds rollback editing”，但这一点在 arXiv 摘要里没有找到，**未核实**。 |

## 3. 快权重 / 测试时训练 / 测试时记忆

| 标题 | 年份 | arXiv / 会议 | 与本问题的关系 |
|---|---|---|---|
| Using Fast Weights to Attend to the Recent Past（Ba et al.） | 2016 | arXiv:1610.06258；NeurIPS 2016（二手来源） | 快权重用来存放近期的临时记忆。据二手来源，更新式为 W_t = λW_{t-1} + η x_t y_tᵀ，其中 λ 是衰减（遗忘）。快权重从定义上就是“短时、自动衰减”的，和“持续性”存在张力。 |
| Linear Transformers Are Secretly Fast Weight Programmers（Schlag et al.） | 2021 | arXiv:2102.11174；ICML 2021（PMLR 139） | 证明线性注意力在形式上等价于快权重程序器，指出加性外积更新有容量上限，并引入 **delta rule**，让模型能修改已存储的关联。delta rule 是“覆盖式写入 / 可修改”的机制基础。 |
| Test-Time Training on Nearest Neighbors for LLMs（Hardt & Sun） | 2023 | arXiv:2305.18466；ICLR 2024 | 测试时对检索到的近邻文本做一步梯度微调。这是把外部知识写进权重的 TTT 范式，但每个输入都会重置，不做持久写入。 |
| Parallelizing Linear Transformers with the Delta Rule over Sequence Length（Yang et al., DeltaNet） | 2024 | arXiv:2406.06484（会议据 Semantic Scholar 为 NeurIPS，未直接核实） | 给出 DeltaNet 的可并行训练算法；在 recall 密集任务上优于 GLA。 |
| Learning to (Learn at Test Time): RNNs with Expressive Hidden States（Sun et al., TTT-Linear / TTT-MLP） | 2024 | arXiv:2407.04620（会议：Semantic Scholar 标 ICML，未直接核实） | 隐状态本身是一个模型（线性模型或两层 MLP），更新规则是一步自监督梯度下降。上下文越长困惑度持续下降，Mamba 在 16k 以后不再下降。**这是本项目的直接基座。** 它研究的是序列内的上下文记忆，不涉及跨会话的持久知识写入、冲突判断或撤销。 |
| Memory Layers at Scale（Berges et al.） | 2024 | arXiv:2412.09764（会议未核实） | 可训练的 key-value 稀疏记忆层，在事实类任务上收益尤其明显。它是“稀疏、可定位写入”的基础设施。 |
| Gated Delta Networks: Improving Mamba2 with Delta Rule（Yang et al.） | 2024 | arXiv:2412.06464；ICLR 2025 | **门控负责快速擦除记忆，delta rule 负责定向更新**，两者互补。这与“遗忘门 + 精确写入”的设计直接对应，也提示：遗忘门可以作为可逆或衰减机制的一部分。 |
| Titans: Learning to Memorize at Test Time（Behrouz et al.） | 2024 | arXiv:2501.00663（会议未核实） | 神经长期记忆在测试时把数据写入参数，并区分短期（注意力）和长期（神经记忆）。据正文片段（二手来源）：写入由 surprise（带动量的梯度）驱动，有数据依赖的衰减或遗忘；论文批评 TTT 层“缺乏遗忘机制”。**surprise 门控写入与 Gateway 的“是否写”最相近**，但判断依据是预测误差，不是可信度或冲突。 |
| Test-time regression: a unifying framework for sequence models with associative memory（Wang et al.） | 2025 | arXiv:2501.12352（会议未核实） | 把线性注意力、SSM、快权重、在线学习器统一成“测试时回归”，由回归权重、函数类、优化器三个设计选择决定。可以用来形式化 Selective TTT Write（例如样本加权的回归权重）。 |
| It's All Connected (Miras)（Behrouz et al.） | 2025 | arXiv:2504.13173；ICLR 2026（据 mlanthology） | 把遗忘机制重新解释为 **retention regularization**（保持正则），给出四个设计轴：记忆结构、attentional bias、retention gate、学习算法。**retention gate 的正则化视角可以直接用于“受约束写入 + 保持”的形式化。** |
| ATLAS: Learning to Optimally Memorize the Context at Test Time（Behrouz et al.） | 2025 | arXiv:2505.23735（会议未核实） | Titans 系列的后续工作（细节未逐项核实）。 |
| Self-Adapting Language Models（Zweiger et al., SEAL） | 2025 | arXiv:2506.10943（会议未核实） | 模型自己生成 self-edit（合成数据和超参），通过 SFT/LoRA 持久写入权重，再用 RL 优化。论文承认没有显式优化保持，序列 self-edit 下会遗忘。这是“模型自决定写什么”的持久写入，但没有可信度门控，也没有撤销。 |
| Continual Learning via Sparse Memory Finetuning（Lin et al.） | 2025 | arXiv:2510.15103（会议未核实） | 只更新被新知识高度激活、而在预训练数据上很少使用的记忆槽（TF-IDF 排序）。在 NaturalQuestions 上，全量微调 F1 掉 89%，LoRA 掉 71%，该方法只掉 11%，新知识习得水平相同。**这是“局部写入 → 不破坏”最有力的证据之一**，适合作为 Selective TTT Write 的对照。 |
| End-to-End Test-Time Training for Long Context（Tandon et al., TTT-E2E） | 2025 | arXiv:2512.23675（会议未核实） | 把长上下文建模看作持续学习：用滑窗 Transformer 加测试时的 next-token 预测更新，配合元学习初始化。它仍然是序列内记忆。 |
| In-Place Test-Time Training（Feng et al.） | 2026 | arXiv:2604.06169；ICLR 2026 Oral（arXiv comment） | 把标准 MLP 的 W_down 用作快权重，在现成 LLM 上做 chunk-wise TTT。据二手来源，快权重在文档边界会重置。**这是在预训练 LLM 上落地快权重写入的可用基座**，但默认不做跨文档持久化。 |
| Memoir: Should a Model Write to Its Memory While It Thinks?（Jaber & Jaber） | 2026 | arXiv:2607.20792（预印本） | 在有键干扰的关联回忆任务上，“边思考边写”比“只读”学得更慢（240 步时 0.52 vs 0.66），960 步时两者都到上限。模型很小（约 8 万参数），结论外推有限。它提示写入时机需要门控。 |
| Select-TTT: Query-Conditioned Selective Fast Weight Updates for In-Place TTT（Wu et al.） | 2026 | arXiv:2610.36794（预印本） | 发现 In-Place TTT 均匀写入会让无关内容稀释记忆，改为按与查询的相关性缩放每个 chunk 的写入学习率，在长上下文 QA 上有提升。**它是“选择性快权重写入”最直接的先例**，但选择依据是查询相关性，不是可信度或冲突，也没有评测保持和撤销。 |

## 4. 可信度 / 冲突感知的知识更新

| 标题 | 年份 | arXiv / 会议 | 与本问题的关系 |
|---|---|---|---|
| Adaptive Chameleon or Stubborn Sloth（Xie et al.） | 2023 | arXiv:2305.13300；ICLR 2024 Spotlight | 只要外部反记忆证据连贯、有说服力，LLM 就很容易接受；给多条证据时有确认偏差，知识越流行偏差越强。这说明不加门控，模型默认会“照单全收”。 |
| Resolving Knowledge Conflicts in LLMs（Wang et al.） | 2023 | arXiv:2310.00935；COLM 2024 | 评测框架要求模型做到三件事：识别冲突、定位冲突片段、给出区分性的答案。可以直接作为 Gateway “冲突检测”子任务的评测参照。 |
| Knowledge Conflicts for LLMs: A Survey（Xu et al.） | 2024 | arXiv:2403.08319；EMNLP 2024（据官方 GitHub） | 把冲突分为三类：context-memory、inter-context、intra-memory，并归纳“忠于上下文 / 忠于记忆 / 分离来源”等应对策略。可作为 G 维度的分类框架。 |
| ClashEval（Wu et al.） | 2024 | arXiv:2404.10198；NeurIPS 2024（据 mlanthology） | 1,200+ 道题。错误的检索内容有 60% 以上的概率覆盖模型原本正确的先验；错误内容越离谱越不容易被采纳；模型对先验越没信心，越偏向上下文。**先验置信度可以作为 Gateway 的一个输入信号。** |
| Not All Contexts Are Equal: Credibility-aware Generation（Pan et al., CAG） | 2024 | arXiv:2404.06809；EMNLP 2024 Main | 把数据标注上可信度，再用指令微调教模型按可信度利用上下文。据二手来源，单靠提示不够。这是 RAG 侧“可信度加权”的代表工作，但不做持久写入。 |
| Astute RAG（Wang et al.） | 2024 | arXiv:2410.07176；ACL 2025 main | 先生成内部知识，再与外部证据做来源感知的迭代整合，挑出最可靠的答案。这是推理时的冲突仲裁。 |
| TrustRAG（Zhou et al.） | 2025 | arXiv:2501.00879（官方仓库称见于 AAAI 2026 Workshop TrustAgent） | 在生成前用聚类过滤和自评估剔除恶意或无关文档，防御语料投毒。注意与同名论文 arXiv:2502.13719 区分。 |
| Can Editing LLMs Inject Harm?（Chen et al.） | 2024 | arXiv:2407.20224；AAAI 2026（arXiv comment） | 编辑攻击可以注入误信息和偏见，而且很隐蔽，几乎不影响通用能力。**这是 Gateway“拒绝写入”必要性的直接证据。** |
| Position: Editing LLMs Poses Serious Safety Risks（Youssef et al.） | 2025 | arXiv:2502.02958；ICML 2025 | 立场论文，指出编辑带来安全风险，呼吁检测、追踪和防御机制。 |
| In Praise of Stubbornness: Cognitive-Dissonance Aware Continual Update of Knowledge in LLMs（Clemente et al.） | 2025 | arXiv:2502.04390（会议未核实；OpenReview 有版本） | 与已有知识不矛盾的事实可以安全学习；**学习与已有知识矛盾的事实（10–100 条）会摧毁多达 80% 的无关知识**。作者用激活和梯度特征把新信息分为 novel / familiar / dissonant，并做定向神经元更新。**这是与 Gateway + Selective Write 组合最接近的工作。** |
| ScienceMeter: Tracking Scientific Knowledge Updates in LMs（Wang et al.） | 2025 | arXiv:2505.24302；COLM 2026（据官方 GitHub） | 用三个指标评估知识更新：**Preservation**（旧知识保持）、**Acquisition**（新知识习得）、**Projection**（对未来相关结论的推断）。最好的方法也只保持 85.9%、习得 71.7%、推断 37.7%。三个指标可以直接借用。 |
| Resolving Conflicting Evidence in Automated Fact-Checking（Ge et al., CONFACT） | 2025 | arXiv:2505.17762；IJCAI 2025（AI and Social Good） | 冲突证据都带有来源可信度标注；显式提供可信度线索能帮助模型裁决冲突。可以借来构造 Gateway 的“可信度”测试集。 |
| REACT（Zhong et al.） | 2025 | arXiv:2505.18933（会议未核实） | 隐状态扰动式编辑，由预训练分类器判断何时施加编辑。这是相关性门控，不是可信度门控。 |
| Truth for Believable AI: Expressed Doubt, Provenance, and Belief Revision（Cochinescu） | 2026 | arXiv:2609.26035（预印本） | 在冻结模型之上加一层外部可审计的修正存储：记录来源、做溯源门控，并对错误纠正有部分抵抗能力。权重编辑只作为对照。**它与“可审计 Gateway”在系统层重叠**，但不写入权重。 |

---

## 指标对照表

S = 选择性，N = 不破坏，P = 持续性，R = 可逆性，E = 有效性，G = Gateway 判断。

| 本项目维度 | 含义（本项目） | 可直接复用的已有指标（出处） | 备注 / 缺口 |
|---|---|---|---|
| **E 有效性** | 被接受的新知识确实写入，且能泛化 | Efficacy Score/Magnitude（ES/EM）、Paraphrase Score（PS/PM）（ROME/CounterFact, 2202.05262）；Reliability / Generalization（Yao et al. 2305.13172；EasyEdit）；Edit Succ.（KnowEdit 2401.01286）；Portability（2305.13172, KnowEdit）；Logical Generalization、Compositionality、Subject Aliasing（RippleEdits 2307.12976）；multi-hop accuracy（MQuAKE 2305.14795）；Acquisition（ScienceMeter 2505.24302；Control Map 2610.36109） | 必须加对抗性复测，防止“表面编辑”（2505.12636）。 |
| **S 选择性** | 只改目标事实，被拒绝或暂缓的知识不改变模型 | Neighborhood Score（NS/NM）（2202.05262）；Locality / Specificity（2305.13172, KnowEdit）；Relation Specificity（2307.12976）；SERAC 的 in-scope / out-of-scope 分类准确率（2206.06520） | “拒绝写入后模型行为不变”在本次检索中**没有找到现成的标准指标**，需要自己定义，例如被拒样本上 ΔP 的分布。 |
| **N 不破坏** | 原有知识和通用能力不退化 | TRR（GRACE 2211.11031）；Preservation（RippleEdits 2307.12976；ScienceMeter 2505.24302）；Fluency：GE / n-gram 熵（2202.05262, KnowEdit）；Consistency：Reference Score（RS）（2202.05262）；通用能力基准（Gu et al. 2401.04700）；perplexity 作为崩溃代理（2402.09656）；NQ F1 下降率（2510.15103）；Locality（Control Map 2610.36109） | 序列写入时要报告随写入次数变化的曲线（两阶段遗忘：2401.07453）。 |
| **P 持续性** | 写入的知识跨时间、跨会话、后续写入之后仍然保留 | ERR（GRACE 2211.11031）；Retention（Control Map 2610.36109）；WISE、T-Patcher 在 T 次序列编辑后仍报告 Rel/Gen/Loc（2405.14768, 2301.09785） | 原生 TTT 记忆是序列内的，In-Place TTT 在文档边界重置（二手来源）。“快权重跨会话持久化”在本次检索中没有找到专门的评测协议。 |
| **R 可逆性** | 能精确撤销指定写入，并恢复写入前的行为 | 撤销率 / 恢复率（Tracing & Reversing 2505.20819：最高 94%；One Mask 2605.28839：80%/70%+；IKE 撤销 2410.12586：>80%；Memento 2611.10450：80.07%）；选择性撤销后其余编辑的保持（2609.02091）；SoLA 的撤销后恢复原行为（2603.11239）；Larimar selective fact forgetting（2403.11901）；Round-Edit 的失真度量（2310.02129） | 已有工作大多是“事后撤销”或“模块级删除”。**对 TTT 梯度写入做精确撤销（例如通过记录 ΔW 或写入日志回放）的评测，本次没有找到。** |
| **G Gateway 判断** | 对新知识做冲突和可信度判断，给出 接受 / 暂缓 / 拒绝 | 冲突识别和定位（Wang et al. 2310.00935）；context-memory 冲突分类（2403.08319）；先验置信度与采纳率的关系（ClashEval 2404.10198）；可信度加权生成（CAG 2404.06809；CONFACT 2505.17762）；novel / familiar / dissonant 分类（2502.04390）；编辑检测 F1（DEED 2405.02765）；误信息注入成功率（EditAttack 2407.20224）；信念修正的 Bayesian 参照（Hase et al. 2406.19354） | 本次检索**没有找到**带“暂缓（defer）”这一档、并以写入权重为后果的三分类门控评测。需要自定义 accept/defer/reject 的混淆矩阵，并按“写入后果”加权。 |
| **可审计（附加）** | 能追溯每一次写入 | 编辑检测（2405.02765）；从权重追踪编辑对象（2505.20819）；Control Map 的“已提交更新历史”记录（2610.36109）；外部修正存储的审计确认（2609.26035）；OneEdit 的 KG 回滚日志（2409.07497） | 现有审计大多是事后推断；“写入时即记录”的系统级做法只在 OneEdit 和 2609.26035 中见到，且都不写入快权重。 |

---

## 新颖性与重叠

### 与本问题最接近的 5 篇工作

1. **In Praise of Stubbornness（arXiv:2502.04390）**：同时做了“新知识是否与已有知识冲突”的判断（novel / familiar / dissonant）和定向神经元更新，还给出关键证据：矛盾写入会严重破坏无关知识。**重叠**：G 维度的冲突判断，加上 S/N 维度的局部写入。**差异**：作用在常规微调上，不是 TTT 快权重；没有“可信度”和“暂缓”档；没有评测可逆性。
2. **Select-TTT（arXiv:2610.36794）**：对快权重写入做选择性加权，是 Selective TTT Write 的直接先例。**差异**：选择依据是查询相关性，不是可信度或冲突；目标是长上下文 QA，不评测持久性和撤销。
3. **Beyond Update Counts / Control Map（arXiv:2610.36109）**：评测测试时更新的 acquisition / retention / locality，覆盖 CounterFact，并记录更新历史。**重叠**：E/P/N 评测框架和更新日志的思路。**差异**：只是评测框架，不含 Gateway 或撤销机制。
4. **SoLA（arXiv:2603.11239）/ 选择性撤销（arXiv:2609.02091）/ Larimar（arXiv:2403.11901）**：可逆、可选择撤销的知识写入。**重叠**：R 维度。**差异**：分别作用在 LoRA 路由、被编辑矩阵的奇异子空间、外部情景记忆上，都不是 TTT 梯度快权重。
5. **OneEdit（arXiv:2409.07497）**：Controller 处理编辑冲突，支持回滚，并防范有毒知识。**重叠**：Gateway 加回滚的系统设计。**差异**：在 KG 符号层裁决，不涉及可信度打分，也不涉及快权重。

另外两项值得作为强基线或组件：AlphaEdit（零空间约束写入，2410.02355）和 Sparse Memory Finetuning（稀疏槽写入，2510.15103）。

### 已经被做过的部分（不宜作为新颖点宣称）

- “局部或受约束写入能减轻对无关知识的破坏”：AlphaEdit、Sparse Memory Finetuning、MEMIT 系、范数约束（2502.01636）、WISE 主/侧记忆分离。
- “序列编辑会累积退化甚至崩溃”：2401.07453、2402.09656、2401.04700、2403.07175。
- “编辑可以被检测、追踪、撤销”：2405.02765、2505.20819、2605.28839、2609.02091、2603.11239、2611.10450。
- “LLM 面对冲突证据时容易被说服，可信度线索有帮助”：2305.13300、2404.10198、2404.06809、2505.17762。
- “编辑可以被用来注入有害知识”：2407.20224、2502.02958。
- “测试时记忆需要遗忘门或保持正则”：Gated DeltaNet、Titans、Miras。
- “测试时更新要分开评测习得、保持、局部性”：2610.36109、ScienceMeter。

### 可能的新颖点（本次检索范围内没有找到直接先例，结论有限）

1. **把可信度和冲突门控用作 TTT 快权重写入的前置条件**：已有的选择性快权重写入（Select-TTT、Titans 的 surprise）按相关性或预测误差决定写入强度；已有的冲突感知更新（2502.04390）作用在常规微调上。“可信度 + 冲突 → 快权重写入强度或许可”这一组合，在本次检索中没有找到。
2. **三档决策：接受 / 暂缓 / 拒绝**。本次没有找到带“暂缓”档、并评测暂缓项后续处理（证据积累后再写，或过期丢弃）的知识更新工作。
3. **快权重的跨会话持久化与可撤销日志**：TTT、In-Place TTT、TTT-E2E 都是序列内或文档内记忆（In-Place 在文档边界重置，据二手来源）。“快权重写入被持久保留，同时每次写入都能精确回滚（例如记录 ΔW 或写入日志）”的组合，本次没有找到。
4. **统一的 S/N/P/R/E/G 六维评测**：已有指标分散在编辑、终身编辑、撤销、冲突四条文献线里。把六个维度在同一个协议里联合报告，包括“被拒样本不改变模型”和“撤销后恢复率”，可能是方法论上的贡献。不过 Control Map（2610.36109）已经覆盖了其中 E/P/N 三维和更新历史，必须明确区分。

### 风险与注意

- Round-Edit（2310.02129）表明“改过去再改回来”不等于恢复原状。可逆性如果靠“反向梯度写回”实现，很可能会失真，比较稳妥的做法是保存写入前状态或 ΔW 并直接减去。
- One Mask（2605.28839）和 Memento（2611.10450）说明编辑常常是“抑制”而不是“覆盖”。所以 E 指标需要对抗性复测，R 指标也要检查“撤销后是否真的回到原分布”。
- 2026 年的大量相关预印本（2603–2611）都还没有同行评审，本文对它们的描述只依据 arXiv 摘要。
- 未核实的项：TTT（2407.04620）和 DeltaNet（2406.06484）的会议归属；Titans 遗忘门的具体公式；WilKE 的 rollback 功能；SERAC 和 T-Patcher 是否评测过撤销；AlphaEdit 后续批评论文（2605.09285、2606.26783）的具体结论。

---

## 主会话补注（2026-11-30）

- 第 148 行"跨会话持久化"不适用于本项目：用户裁定快状态不得落盘，本项目只做**进程内跨查询保留**。新颖点第 3 条应改读为"进程内跨查询保留 + 每次写入可精确回滚"。
- 本文件由子代理检索生成，主会话只抽查了引用编号和关键段落，没有逐条复核原文。引用前应再核原文，尤其是 2026 年未经同行评审的预印本。
