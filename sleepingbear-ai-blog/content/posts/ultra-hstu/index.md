+++
date = '2026-12-08T14:35:00-08:00'
draft = false
title = 'Meta ULTRA-HSTU 解释和思考：2026 年的 HSTU 进化到哪一步了？'
tags = ['ai', '推荐系统', '生成式推荐', 'hstu', 'ultra-hstu', 'ranking', 'scalinglaw', 'meta', '人工智能', 'ai学习', '大模型']
summary = """
  *Meta 在 2026 年推出了 HSTU 的升级版 ULTRA-HSTU：通过合并 item+action token、线性复杂度的 Semi-Local Attention、Attention Truncation、Mixture of Transducers 以及底层硬件协同优化，把 Self-Attention Ranking 模型推到了 16,384 条用户历史和 18 层网络，训练和推理的 scaling 效率分别提升 5.3 倍和 21.4 倍。*
"""
+++

*Meta 在 2026 年推出了 HSTU 的升级版 ULTRA-HSTU：通过合并 item+action token、线性复杂度的 Semi-Local Attention、Attention Truncation、Mixture of Transducers 以及底层硬件协同优化，把 Self-Attention Ranking 模型推到了 16,384 条用户历史和 18 层网络，训练和推理的 scaling 效率分别提升 5.3 倍和 21.4 倍。*

论文：**[Bending the Scaling Law Curve in Large-Scale Recommendation Systems](https://arxiv.org/abs/2602.16986)**（Ding et al., Meta Recommendation Systems, 2026 年 2 月）

前作回顾：**[Meta HSTU 解释和思考：如何把推荐系统做大](../hstu/)**

---

## TL;DR

在[上一篇 HSTU 解读](../hstu/)里，我们看到 Meta 用序列建模重构了推荐系统，并首次在工业级推荐中跑出了 **Scaling Law**——用户历史越长、网络越深，Ranking 效果越好。

但真正把原版 HSTU 推向超长序列和更深网络时，成本会迅速失控：原版 HSTU 用的是 `O(L²)` 的 full self-attention。

**ULTRA-HSTU** 就是来“掰弯”这条 Scaling 曲线的——用更少的算力换更大的效果提升。它在保持 HSTU 整体 Ranking 框架不变的前提下，做了三类核心升级：

1. **输入序列优化**：把每个 `(item, action)` 合并成一个 token，序列直接减半；用 **Load-Balanced Stochastic Length（LBSL）** 解决分布式训练中的 GPU 负载不均。
2. **模型与系统协同设计**：用线性复杂度的 **Semi-Local Attention（SLA）** 替代 `O(L²)` full self-attention，再配合 FlashAttention-3 风格定制 GPU kernel，以及 BF16/FP8/INT4 混合精度训练和推理。
3. **动态网络拓扑结构**：不必让每一个 attention layer 都处理全部历史——**Attention Truncation** 让 Deeper Attention Layer 只聚焦近期行为子序列，**Mixture of Transducers（MoT）** 把用户序列分成高频观看和稀疏互动两个子序列，分别建模后再融合。

最终结果：在 **16,384** 用户序列长度、**18 个 Attention layer** 的生产级 Ranking 模型上，ULTRA-HSTU 相比原版 HSTU 训练 scaling 效率提升 **5.3x**、推理提升 **21.4x**；在线上十亿级用户的视频平台 A/B Test 中，消费指标提升 **+4.11%**，互动指标最高提升 **+8.2%**。

---

## 经典的 HSTU 回顾

现代工业级 Ranking 模型逐渐转向基于用户序列的架构：把用户历史行为、上下文特征和候选 item 统一编排成一条 token 序列，经过多层 Attention Block 编码后，再由多任务 Ranking Head 预测完播、点赞、分享等概率。

![基于用户序列的推荐 Ranking 整体架构：原始上下文特征、按时间排列的用户历史行为和候选 item 经过 Feature Preprocessor 变成统一 token 序列，送入 N 层堆叠的 Attention Block，最后用候选位置的 Hidden States 经过多任务 Ranking Head 预测完播、点赞、分享、评论等概率。](sequence-ranking-architecture.svg)

*基于用户序列的 Ranking 整体架构：原版 HSTU 与 ULTRA-HSTU 共享这一高层框架。*

在[上一篇 HSTU 解读](../hstu/)里，我们介绍了 Meta 的经典 **HSTU（Hierarchical Sequential Transduction Units）** 如何把 Ranking 变成因果序列建模（causal sequence modeling）：

![原版 HSTU Ranking 架构：交替排列的 item 和 action token 经过因果 HSTU 序列编码器和多任务 Ranking Head，在每个 item 位置预测用户互动。](ranking-transduction.svg)

*原版 HSTU 的 Ranking 架构。*

* **Feature Preprocessing**：把用户交互历史和变化较慢的 Categorical Features 按时间合并成一条序列，将 item 和 action token 交替排列（`Φ₀, a₀, Φ₁, a₁, …`），末尾拼上待打分的候选 item。
* **Stacked HSTU Blocks**：用多层结构相同的因果 HSTU Layer 处理整条序列。
* **Multi-Task Ranking Head**：取每个候选 item 位置的最终 Hidden States，并行预测多种互动概率。

在单个 HSTU Block 内部，输入先通过 Linear Projection 生成 `U、V、Q、K`。与标准 Transformer 不同，HSTU 不用全序列 Softmax，而是让 `Q`、`K` 加上相对位置和时间 bias 后做 **Pointwise SiLU Self-Attention**（保留用户兴趣强度）；聚合 `V` 并经过 LayerNorm 后，再通过门控向量 `U`（Element-wise Gating）做特征交互，最后加回 Residual Connection：

![单个 HSTU Block 内部结构：输入联合投影为 U、V、Q、K；Q 和 K 结合位置与时间 bias 计算 pointwise SiLU attention；聚合 V 后经 LayerNorm，与 U 门控相乘并输出回残差流。](hstu-layer.svg)

*单个 HSTU Block 的内部结构。*

---

## ULTRA-HSTU 的三大核心改进

ULTRA-HSTU 保持上述整体 Ranking 框架不变，围绕**输入序列**、**Attention 与系统实现**、**网络拓扑结构**做了三大升级：

![ULTRA-HSTU 整体模型架构：（a）Feature Preprocessor、多层堆叠的 STU Block 与多任务输出头；（b）合并后的 item+action token（候选 action 置零）；（c）Semi-Local Attention mask；（d）前 N1 层与深层 N2 层之间的 Attention Truncation。](model-design.png)

*论文 [Figure 2](https://arxiv.org/pdf/2602.16986v2#page=4)（Ding et al., 2026, CC BY 4.0）。图 (a) 从下往上展示完整 Forward Process，图 (b)–(d) 对应 ULTRA-HSTU 相比原版 HSTU 的三项核心架构升级。*

### 1. 输入序列优化：减半长度 + 均衡 GPU 负载

#### 把 Item 和 Action 合并成一个 Token

原版 HSTU 把 item 和用户 action 交替排成两个 token；ULTRA-HSTU 直接把两者的 embedding 相加，合并成一个 token：

```text
原版 HSTU:   [视频A] → [点赞] → [视频B] → [跳过] → [候选视频C]              （5 个 token）
ULTRA-HSTU:  [视频A + 点赞] → [视频B + 跳过] → [候选视频C + 0]              （3 个 token）
```

同时，每个 action 位置可以打包更丰富的信号——包括隐式反馈（观看时长、完播率）、显式反馈（点赞、分享）以及用户上下文。

![原版 HSTU 交替排列 item 和 action，两条历史加一个候选需要 5 个 token；ULTRA-HSTU 把每个事件的 item 与 action embedding 相加，候选 action 置零，序列长度直接减半。](input-merging.svg)

*序列长度减半后，dense attention 的理论计算量直接降低 4 倍，而且不会损失效果。*

在 3,072 长度的 Ablation Study 中，仅这一项改动就减少了 **32.5%** 训练 FLOPs 和 **63.5%** 推理 FLOPs。

#### Load-Balanced Stochastic Length（LBSL）

原版 HSTU 会用 Stochastic Length（SL）随机截断部分长序列，缩减用户序列长度以减小训练成本。但在多卡同步训练中，如果每张 GPU 各自随机采样，很容易出现 **straggler（慢卡拖累）** 问题：某张卡刚好抽到一堆超长序列，其他卡只能干等它算完。

LBSL 的解法很直观：**给每张 GPU 设定相同的计算预算**，依次检查当前 batch 里的每个 Training Example（User Sequence）——只要加上完整序列不超预算，就完整保留；一旦预算用完，就把该 batch 里剩下的序列统一截短。

例如，假设每张 GPU 的计算预算是 **6K token**，被缩短的序列统一截成 **1K**：

```text
GPU 1（长序列批次）：[4K, 4K, 4K] → 保留 1 条、缩短 2 条 → [4K, 1K, 1K] = 6K
GPU 2（短序列批次）：[2K, 2K, 2K] → 3 条全部完整保留     → [2K, 2K, 2K] = 6K
```

这样，两张 GPU 每步的工作量基本一致，整体平均训练长度也没变。在 512 张 GPU 的训练集群上，LBSL 让端到端训练提速 **15%**，模型质量无损。

---

### 2. 模型与系统协同设计：线性 Self-Attention + 硬件级加速

#### Semi-Local Attention（SLA）：保留历史交互的线性 Attention

面对超长序列，业界常见两种思路：要么强制使用 `O(L²)` 的 full self-attention（其中 `L` 是序列长度），算力昂贵；要么使用 **`O(L)` linear cross-attention**（比如抖音的 STCA），只让 Candidate Attend 历史，虽然计算复杂度降到了线性，但历史事件之间完全不交互（Attend），模型表达能力减弱。

ULTRA-HSTU 提出了折中但高效的 **Semi-Local Attention（SLA）**，由两个窗口组成：

* **Local sliding window（`K₁`）**：每个历史 token 只看它前面最近的 `K₁` 个 token，用来捕捉短期内的连续兴趣。
* **Global window（`K₂`）**：用户最近的 `K₂` 条行为以及候选 item，会 **Global Attend** 整条历史序列，用来召回长期偏好。

![三种 attention mask 对比：原版 HSTU 是完整的下三角矩阵，复杂度 O(L²)；STCA 等 cross-attention 只算最底部的候选行，复杂度 O(L) 但没有历史间交互；ULTRA-HSTU 的 SLA 结合了宽为 K1 的局部带和高为 K2 的底部全局带，保持深度 self-attention 的同时把复杂度降到线性 O(L(K1+K2))。](semi-local-attention.svg)

*SLA 在 `O(L²)` full self-attention 和 `O(L)` cross-attention 之间找到了极佳的平衡点。*

当 `K₁` 和 `K₂` 固定时，总复杂度从 `O(L²)` 降到了线性 **`O(L · (K₁ + K₂))`**。Meta 的 Ablation Study 也揭示了一个很关键的结论——**全局窗口 `K₂` 比局部窗口 `K₁` 重要得多**：

* 关掉局部窗口（`K₁ = 0`）：**C-NE**（消费类任务的 Normalized Entropy，即模型的 cross-entropy 除以“只按平均正样本率预测”基线的 cross-entropy，越低越好）仅变差 **0.03%**；
* 关掉全局窗口（`K₂ = 0`）：C-NE 变差 **0.35%**（严重了 10 倍以上）。

单靠 SLA 一项，就比原版 HSTU 带来了 **2.7x** 的训练和 **5.1x** 的推理 scaling 效率提升。

#### 针对 GPU 硬件的系统优化

算力（FLOPs）省下来之后，真实瓶颈往往会转移到显存带宽和 kernel 效率上。Meta 为 SLA 配套做了三项底层工程优化：

* **16/8/4-bit 混合精度**：数值敏感的算子保持 BF16，Dense Linear Layers 跑 FP8，线上推理时把庞大的稀疏 embedding table 量化（Quantization）成 groupwise INT4——带来 **+10%** 训练 Throughput 和 **+40%** 推理 Throughput。
* **定制 FlashAttention-3 风格 SLA Kernel**：在 NVIDIA H100 和 AMD MI300X 上专门实现 HSTU Pointwise SiLU Attention，并直接跳过 SLA 中被 mask 掉的块，kernel 速度提升约 **2x**。
* **Rematerialization + Jagged Tensor**：Backpropagation 时不缓存中间的 `U/Q/K/V/Y` 等 big vectors 而是按需重算，加上无 padding 的 Jagged Tensor，把每层 HBM 显存占用从 **7 GB 降到 2.3 GB（减少 67%）**，且几乎不拖慢速度。

这三项系统优化叠加在一起，在**完全相同的模型**上又多榨出了 **+70%** 训练 Throughput 和 **+50%** 推理 Throughput。

---

### 3. 动态网络拓扑结构：把算力花在刀刃上

即使 attention 变成了线性，如果 18 个 Attention Layers 都要扫完 16,384 个 token，计算量依然很大。ULTRA-HSTU 提出了一个非常务实的问题：**真的需要每一层都看完整用户历史吗？**

论文给出了两种动态拓扑结构设计：

![ULTRA-HSTU 的两种动态拓扑结构设计。左侧 Attention Truncation 先在完整序列 L 上跑 N1 层，再截断早期历史，只在最近 L' 条事件和候选上跑更深的 N2 层；右侧 Mixture of Transducers 把密集的消费序列和稀疏的互动序列交给各自独立的 HSTU encoder 处理后再融合。](dynamic-topology.svg)

*把有限的算力优先分配给最近的行为和高价值信号。*

#### Attention Truncation（线上 18 层模型采用）

Attention Truncation 把模型分成前后两段：先用前 `N₁` 个 Attention Layer 处理完整的 `L` 条历史（如 16,384 条），让早期历史信息汇总到近期行为和候选 item 中；接着直接截断早期历史，只保留最近的 `L′` 条行为（如 512 条）和候选 item，再交给后面的 `N₂` 个 Attention Layer 进一步建模。

在 3,072 序列长度（截断后保留最近 `L′ = 512`）的实验中，Attention Truncation 将推理 scaling 效率提升了 **3.4x**。例如，把 6 层全序列模型换成“前 3 层全序列（`N₁ = 3`）+ 后 6 层截断序列（`N₂ = 6`）”（共 9 层）后，推理 FLOPs 反而减少了 **38%**，同时消费指标持平、互动指标更高。

#### Mixture of Transducers（MoT）

在真实的 short video feed 里，用户可能刷过上千条视频（看完或划走），但真正点赞、评论、分享的可能只有几十条。如果全部塞进同一个用户序列，稀疏但高价值的互动信号很容易被海量的普通浏览淹没。

MoT 把历史拆成两条独立的序列——**消费序列（C-seq）** 和 **互动序列（E-seq）**，分别用独立的 HSTU encoder 编码，最后再融合（Fuse）两者的表示。这样一来，稀有的点赞和分享就拥有了专属的序列空间：相比 16K 单序列 HSTU，“10K C-seq + 3K E-seq” 的 MoT 让互动指标 **E-NE** 改善了 **0.30%**，同时推理 FLOPs 暴降 **69%**。

---

## 一表总结：原版 HSTU vs ULTRA-HSTU

| 维度 | 原版 HSTU (2024) | ULTRA-HSTU (2026) |
|:---|:---|:---|
| 序列规模 | 最长 8,192 token（约 4K 次交互） | 最长 **16,384 次交互**（线上 **18 层**） |
| 输入表示 | Item 与 Action 交替（`2L` 个 token） | Item + Action 合并（`L` 个 token，候选 action=0） |
| 训练长度采样 | 各 GPU 独立 Stochastic Length（易负载不均） | Load-Balanced Stochastic Length（LBSL） |
| Attention 机制 | Full causal self-attention：`O(L²)` | Semi-Local Attention：`O(L · (K₁ + K₂))` |
| 网络深度拓扑结构 | 所有层均处理全序列 | Attention Truncation（前层用全序列、后层用短序列）或 MoT（分为子序列） |
| 底层实现与精度 | Triton FlashAttention-2，BF16 | 定制 FlashAttention-3 SLA（H100/MI300X），BF16/FP8/INT4，HBM 降 67% |

---

## 实验与线上结果

本节离线评估使用前文提到的 **C-NE**（消费，如完播）和 **E-NE**（互动，如分享），越低越好。在 Meta 的生产规模下，**0.03%–0.05%** 的 NE 改善就已经非常显著。

### 1. 掰弯 Scaling 曲线

在超过 60 亿样本的工业数据集上，固定模型宽度（`d = 512`），把历史长度从 3K 扩到 16K、层数扩到 18 层：

![论文 Figure 1：对比 C-NE 改善与训练（左）、推理（右）GFLOPs 的关系。ULTRA-HSTU 的训练 scaling 斜率是原版 HSTU 的 5.3 倍，推理斜率达到 21.4 倍。](scaling-efficiency.png)

*更陡峭的曲线意味着“每一份算力都能换来更多的效果提升”。（[论文](https://arxiv.org/abs/2602.16986) Figure 1）*

| 模型 | 历史长度 | 层数 | Δ C-NE（对比 3K HSTU） | 训练 TFLOP | 推理 TFLOP |
|:---|---:|---:|---:|---:|---:|
| 原版 HSTU | 3,072 | 6 | 0.00% | 0.085 | 0.118 |
| 原版 HSTU | 16,384 | 10 | −0.44% | 1.584 | 4.692 |
| **ULTRA-HSTU** | **16,384** | **18** | **−0.78%** | **0.639（−59.7%）** | **0.436（−90.7%）** |

*数据节选自[论文](https://arxiv.org/pdf/2602.16986v2#page=10) Table 2，Δ C-NE 越低越好。*

在 16K 用户序列长度下，18 层的 ULTRA-HSTU 拿到了接近原版 HSTU **两倍**的 C-NE 收益（−0.78% vs −0.44%），但训练算力少了 **59.7%**，推理算力更是狂省 **90.7%**。

### 2. 同等算力对比：Self-Attention 依然明显强于 Cross-Attention

在 3,072 序列长度、**相同 FLOPs 预算**下，ULTRA-HSTU 全面领先各类长短序列 Baseline Models（表中正值表示比 ULTRA-HSTU 差）：

| 模型 | Attention 类型 | Δ C-NE | Δ E-NE |
|:---|:---|---:|---:|
| **ULTRA-HSTU** | 稀疏 Self-Attention（SLA） | **0.00%** | **0.00%** |
| 原版 HSTU | Full Self-Attention | +0.43% | +0.04% |
| Transformer | Full Self-Attention | +0.57% | +0.59% |
| STCA（抖音） | Cross-Attention | +0.94% | +0.74% |
| SASRec | Self-Attention | +1.12% | +1.28% |
| DIN | Target-aware Pooling | +1.41% | +1.91% |

*数据来自论文 Table 1。*

这里最值得注意的结论是：**在同等算力下，保留历史间交互的 self-attention 显著优于纯 cross-attention（STCA）**，消费和互动分别拉开 0.94% 和 0.74% 的差距；而 ULTRA-HSTU 又因为把算力省下来堆进了更深的层数，比原版 HSTU 多赢出 0.43% C-NE。

### 3. 线上 A/B Test

Meta 在日活数十亿的视频推荐平台上，用数百张 H100 训练的 18 层 ULTRA-HSTU 替换了线上原版 HSTU，经过 30 天 A/B Test：

* **消费指标**（如观看时长 / 完播）：**+4.11%**
* **三项互动指标**（点赞 / 评论 / 分享）：**+2.27% / +4.34% / +8.2%**

---

## 我的一些想法

### 1. 把算力花在信噪比最高的地方

ULTRA-HSTU 的几项核心模型设计，其实共享同一个思路——**按信息价值分配算力**：

* 让最近的行为通过全局窗口（`K₂`）attend 整条历史，早期历史只做局部 attend（`K₁`）；
* 用 Attention Truncation 让更深的 Attention Layers 只处理近期行为子序列和候选 item；
* 用 MoT 把稀疏高价值的点赞分享从海量浏览里“抢救”出来单独建模。

### 2. 局限与问题

* **系统工程门槛极高**：这套惊人的 Throughput 增益离不开针对 H100/MI300X 手写的 SLA GPU kernel、融合 FP8 GEMM、INT4 推理 Quantization 和自定义 Rematerialization。在 Meta 的集群规模下投入产出比极高，但如果这些底层代码不开源，中小团队很难完整复现。
* **Self-Attention + Cross-Attention 混合架构会怎样？** 论文对比了纯 self-attention 和纯 cross-attention。如果前几层用 self-attention 建模历史上下文，后面深层换成 cross-attention 给候选打分，在同等算力下能不能找到更优解？这会是一个很有意思的实验。
* **依然依赖超大的 Atomic Item ID 表**：和[上一篇 HSTU](../hstu/) 中提到的问题一样，ULTRA-HSTU 依然建立在庞大的 item ID embedding table 之上（大到 CPU 到 GPU 的传输都成了瓶颈，不得不上 INT4 Quantization）。未来如果能把 ULTRA-HSTU 高效的长序列骨架，和 [TIGER](../tiger-generative-retrieval/)、[OneRec](../onerec/)、[PLUM](../plum/) 中的 **Semantic ID** 结合起来，或许能同时解决冷启动和显存压力。

### 3. 行业大趋势

现在工业界做超长用户序列 Ranking，已经分化出两条清晰路线：一条是以字节抖音 **STCA** 为代表的 **Cross-Attention 路线**，彻底放弃历史间交互，换取极致的 `O(L)` 速度；另一条则是 Meta **ULTRA-HSTU** 代表的 **稀疏 Self-Attention + Model-System Co-Design 路线**，在保住 Self-Attention 表达力的同时，通过 SLA、Attention Truncation 和定制 GPU kernel，让超长用户序列 Self-Attention 建模成为现实。

大推荐系统正在走上和 LLM（如 DeepSeek-V2/V3）类似的道路——**算法建模、大规模 ML Infra 和底层硬件的深度协同设计**。

---

## 参考文献

1. Ding et al. **[Bending the Scaling Law Curve in Large-Scale Recommendation Systems (ULTRA-HSTU)](https://arxiv.org/abs/2602.16986)**. Meta Recommendation Systems, arXiv, 2026。
2. Zhai et al. **[Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations (HSTU)](https://arxiv.org/abs/2402.17152)**. ICML 2024。— [我的解读](../hstu/)
3. Guan et al. **[Make It Long, Keep It Fast: End-to-End 10K Long User Behavior Sequence Modeling for Billion-Scale Douyin Recommendation (STCA)](https://arxiv.org/abs/2511.06077)**. ByteDance, WWW 2026。
4. Shah et al. **[FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-Precision](https://arxiv.org/abs/2407.08608)**. NeurIPS 2024。
5. DeepSeek-AI. **[DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)**. arXiv 2024。

---

#ai #推荐系统 #生成式推荐 #hstu #ultra-hstu #ranking #scalinglaw #meta #人工智能 #ai学习 #大模型

如果你觉得本文有帮助，欢迎[点赞关注](https://www.rednote.com/user/profile/61d67d89000000001000c76b)支持！

If you like this post, consider star [the repo](https://github.com/sleepingbear-ai/sleepingbear-ai.github.io).
