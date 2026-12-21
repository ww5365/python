# 推理技术洞察｜mHC：DeepSeek-V4 把残差流加宽之后，推理侧真正要付的代价

DeepSeek-V4 把经典的单流残差换成了 4 路并行隐状态流，并用 Sinkhorn-Knopp 迭代把流间混合矩阵约束到双随机流形上。这项改动首先是为了训练稳定和表征容量，但它同时改写了推理引擎里每一层的激活布局、残差边界算子和访存账本。对推理团队来说，真正要回答的问题不是“mHC 能不能提升训练指标”，而是：子层内部仍然按单流计算时，多出来的 4 倍残差宽度、每层两次坍缩/扩展，以及 4×4 的 Sinkhorn，会怎样改变 Prefill 带宽、Decode 启动开销，以及昇腾 NPU 上的算子融合优先级。

本文以公开论文、官方技术报告和开源推理实现为依据，把 mHC 从训练动机一路拆到前向数据流，再落到推理部署需要核对的工程约束。文中的性能数字均来自外部公开材料；涉及我们业务和昇腾平台的部分，只给出可借鉴方向与待验证思路，不把推测写成已落地结论。

## 1. 技术背景与核心问题

Transformer 的残差连接可以写成：

```text
x_{l+1} = x_l + F(x_l, W_l)
```

递归展开后，浅层信号可以不经修改地传到深层。这正是 identity mapping 带来的训练稳定性。问题在于，这条通路的宽度始终等于隐层宽度 `C`。层数加深以后，单流残差要么在反复归一化中被压缩，要么在持续累加中被稀释。字节跳动 2024 年提出的 Hyper-Connections（HC）选择把残差流从 1 条扩成 `n` 条：

```text
x_{l+1} = H_l^res · x_l + (H_l^post)^T · F(H_l^pre · x_l, W_l)
```

其中 `x_l ∈ R^{n×C}`。`H^pre` 把多流读成子层输入，`H^post` 把子层输出写回多流，`H^res` 负责多流之间的线性混合。子层 `F` 的输入输出仍是 `C` 维，因此注意力和 MLP/MoE 的 FLOPs 不必随 `n` 线性放大。HC 论文给出两个变体：静态 HC 把 `pre/post/comb` 当作每层固定参数；动态 HC 则根据当前 token 的隐状态现算这三组系数。

HC 的收益来自残差拓扑变宽，代价也很直接。DeepSeek 的 mHC 论文指出，无约束的 `H^res` 会破坏跨层恒等映射：多层连乘 `Π H^res` 既不保持特征均值，也不限制信号增益。27B 规模实验里，HC 相对 mHC 在约 12k step 出现 loss 上冲，复合映射的 Amax Gain Magnitude 峰值接近 3000。与此同时，残差宽度变成 `nC` 后，前向访存大约按 `n` 放大；流水线并行还要多传 `n` 倍激活。也就是说，HC 把“更深网络里信号传不下去”的问题，换成了“信号可能被逐层放大，以及硬件要搬运更宽的残差”。

mHC（Manifold-Constrained Hyper-Connections）要修的就是后一个缺口。它保留 HC 的多流和动态系数，但把 `H^res` 投影到双随机矩阵构成的 Birkhoff 多面体上：元素非负，每行每列之和为 1。这样残差混合变成特征的凸组合，谱范数不超过 1，多层连乘仍然落在同一流形内。DeepSeek-V4 用这套结构替换了 V3 的「单流 + Pre-Norm + 残差加」。

对推理侧，这个替换意味着三件事同时成立：

1. 模型权重和计算图已经按 4 路残差训练完成，部署时不能退回单流残差而不改数值。
2. 注意力、MoE 仍然吃单流 `[B, S, D]`，多流只出现在子层边界。
3. 边界上的 `pre/post/comb`、Sinkhorn、坍缩、扩展和残差写回，会成为新的常驻算子，而且每层要走两遍。

## 2. 核心技术原理与架构设计

### 2.1 单流残差与多流残差

传统残差每层只有 1 条通路：隐状态进入 attn/mlp，输出再与原隐状态直接相加。HC/mHC 把通路扩成 `hc` 条。DeepSeek-V4 的实际取值是 `hc=4`，`D` 为单流隐层宽度。

| 模型 | 层数 | hc | D | 多流形状 | Sinkhorn 迭代 |
| --- | --- | --- | --- | --- | --- |
| V4-Flash | 43 | 4 | 4096 | `[B, S, 4, 4096]` | 20 |
| V4-Pro | 61 | 4 | 7168 | `[B, S, 4, 7168]` | 20 |

这里的 `D` 是整网隐层宽度，不是注意力内部的 `head_dim=512`。官方 `config.json` 与上述取值一致：`hc_mult=4`，`hc_sinkhorn_iters=20`，`hc_eps=1e-6`。

（纯文字版省略配图）图 1　左：传统单流残差，每层 1 条进、1 条出。右：HC/mHC 多流，V4 实际为 4 条；子层内部仍是单流计算，层间有 4 条通路。

图 1　左：传统单流残差，每层 1 条进、1 条出。右：HC/mHC 多流，V4 实际为 4 条；子层内部仍是单流计算，层间有 4 条通路。

直觉上，多流让不同尺度、不同来源的信息可以分路保存，减轻单流残差在深层被 norm 或累加淹没的问题。工程上，每层都要先把 4 条流收成 1 条送给子层，算完再扩回 4 条。子层 FLOPs 几乎不变，变的是边界上的读写和系数计算。

### 2.2 一个 mHC 模块的七步数据流

mHC 是套在子层外面的壳。进来是多流，出去也是多流。单个模块的生命周期可以按图 2 的 ①→⑦ 走完。

（纯文字版省略配图）图 2　mHC 模块数据流。pre 负责多流坍缩，post 负责单流扩展，comb 负责旧多流的跨流重组。

图 2　mHC 模块数据流。`pre` 负责多流坍缩，`post` 负责单流扩展，`comb` 负责旧多流的跨流重组。图中 `comb_w/pre_w/post_w` 在实现里合成一次投影。

1. 上游传入 `hidden_streams [B, S, hc, D]`。
2. 根据当前多流，为每个 token 动态生成 `pre`、`post`、`comb`。
3. 用 `pre` 对 `hc` 条流加权求和，得到单流 `collapsed [B, S, D]`。
4. attn 或 mlp/MoE 只接收和输出 `[B, S, D]`，不必感知多流。
5. 用 `post` 把子层输出扩展回 `hc` 条流。
6. 用 `comb` 对进入子层前的旧多流做一次线性混合。
7. 扩展后的子层输出与重组后的旧多流逐元素相加，得到新的 `hidden_streams`。

`pre/post/comb` 都是 token 级动态量，这是从动态 HC 继承来的。mHC 独有的一步，是把 `comb` 再投影成近似双随机矩阵。需要分清三条路径的职责：`pre` 与 `post` 是多流和单流之间的读写口；`comb` 走的是残差捷径，对应经典残差里那条本该恒等加回的旧状态，只是先被 4×4 矩阵重组过。

### 2.3 放回完整前向

把单个模块放回整网，入口、层内和出口的形状变化是固定的。

（纯文字版省略配图）图 3　完整前向。紫色框是 mHC 的多流处理，绿色框是多流残差合并；attn/mlp 始终只看见单流。Flash 为 43 层，Pro 为 61 层。

图 3　完整前向。紫色框是 mHC 的多流处理，绿色框是多流残差合并；attn/mlp 始终只看见单流。Flash 为 43 层，Pro 为 61 层。

- **入口。** `embed_tokens` 仍输出 `[B, S, D]`。实现上先 `unsqueeze` 出 stream 维，再 `expand/repeat` 成 `hc` 份并实体化为独立内存，得到 `[B, S, hc, D]`。此时 4 条流的初值完全相同，后续差异由各层动态读写慢慢拉开。
- **DecoderLayer。** 每层有两个 mHC 模块：`attn_hc` 包住 `input_layernorm + attn`，`ffn_hc` 包住 `post_attention_layernorm + mlp`。因此每层发生两次坍缩、两次扩展、两次 `comb` 混合。
- **出口。** 全部层跑完后，`hc_head` 只做一次 `pre` 加权坍缩，把 `[B, S, hc, D]` 压回 `[B, S, D]`，再接 RMSNorm 和 `lm_head`。出口不再需要 `post/comb/Sinkhorn`。

官方推理代码与这条数据流一致。`Block.hc_pre` 生成系数并坍缩；子层前再做 RMSNorm；`Block.hc_post` 完成扩展和残差写回。MTP 模块同样走多流，并带自己的 `hc_head`。

### 2.4 为什么约束的是 comb，而不是把残差重新变回恒等

若强制 `H^res = I`，多流之间就不能交换信息，HC 论文里对 loss 贡献最大的恰恰是残差映射本身。mHC 的折中是：允许混合，但把混合限制在双随机流形

```text
M^res = { H ∈ R^{n×n} | H·1 = 1,  1^T·H = 1^T,  H ≥ 0 }
```

上。这个选择有三条对训练和推理都成立的性质：

1. **非扩张。** 双随机矩阵的谱范数 `||H||_2 ≤ 1`。精确双随机时，因为 `H·1 = 1`，谱半径为 1，谱范数也就等于 1。有限次 Sinkhorn 之后只能做到近似。
2. **乘法封闭。** 双随机矩阵的乘积仍是双随机矩阵，所以跨层复合映射不会因为连乘而离开这个流形。
3. **几何解释。** Birkhoff 多面体是置换矩阵的凸包，残差混合可以看成置换的凸组合。

`pre` 和 `post` 也被限制为非负：`pre = σ(·) + ε`，`post = 2σ(·)`。`post` 的值域跨过 1，允许对写回强度做放大或衰减；`pre` 是逐流门控，不是归一化分布。因为多流是加权后直接相加，`pre` 这条坍缩路径本身并不保证“整体不放大”。真正被流形约束住的，是 `comb` 那条残差捷径。

## 3. 关键实现机制与优化策略

### 3.1 系数如何从多流里算出来

每个 mHC 模块先把 `hc` 和 `D` 压平，做 RMSNorm，再用一次线性投影同时打出三组 logits。`hc=4` 时，投影输出维是 `(2+4)*4=24`。这正是 V4 报告里提到的“输出维只有 24 的小 GEMM”。

讲解实现时，常见写法是先 RMSNorm 再 Linear：

```python
flat = hidden_streams.flatten(start_dim=2)          # [B, S, hc*D]
flat = flat.float()
flat = self.input_norm(flat)                        # 无参数 RMSNorm
mix_logits = F.linear(flat, self.fn.float())        # [B, S, (2+hc)*hc]
```

官方推理实现把 RMSNorm 改写成先做 Linear、再乘 `rsqrt`：

```python
x = x.flatten(2).float()
rsqrt = torch.rsqrt(x.square().mean(-1, keepdim=True) + self.norm_eps)
mixes = F.linear(x, hc_fn) * rsqrt
```

mHC 论文明确说明，这两种顺序在数学上等价，但把除以范数放到矩阵乘之后，可以减轻高维 `nC` 上 RMSNorm 的延迟。推理引擎如果直接复用训练期的“先 norm 再投影”，功能可以对齐，性能却可能对不齐。

投影矩阵在物理上是一整块 `[hc*D, (2+hc)*hc]`，逻辑上等于 `pre/post/comb` 三组投影按输出维拼接。合成一次 GEMM 是为了少几次 kernel launch。随后 `mix_logits` 被切成三段，分别乘上长度为 3 的可学习温度 `scale`，再加上偏置 `base`。

（纯文字版省略配图）图 4　三组 logits 的激活方式。pre 走 sigmoid 门控，post 走 2·sigmoid，comb 先 softmax 再进入 20 次 Sinkhorn。

图 4　三组 logits 的激活方式。`pre` 走 sigmoid 门控，`post` 走 `2·sigmoid`，`comb` 先 softmax 再进入 20 次 Sinkhorn。

- `pre = sigmoid(pre_logits) + ε`，`ε=1e-6`，避免某条流被彻底关死。
- `post = 2·sigmoid(post_logits)`，值域落在 `(0, 2)`。
- `comb` 先按最后一维 softmax，再做 Sinkhorn。softmax 已经保证行和为 1，所以第一次迭代只需补列归一。

坍缩本身很短：

```python
weighted = pre.unsqueeze(-1) * hidden_streams   # [B, S, hc, D]
collapsed = weighted.sum(dim=2).to(hidden_streams.dtype)
```

注意这里乘的是原始多流，不是 RMSNorm 之后的 `flat`。系数生成用归一化后的特征，真正送进子层的 collapsed 仍来自未归一化的残差流。子层算完后，DecoderLayer 再写回：

```python
sub = post.unsqueeze(-1) * sublayer_out.unsqueeze(-2)
mixed = torch.matmul(comb.transpose(-1, -2), hidden_streams)
hidden_streams = sub + mixed
```

官方 `hc_post` 写成等价的广播形式：

```python
y = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.sum(
    comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2
)
```

两种写法都是在做 `post ⊙ sublayer_out + comb` 对旧多流的线性混合。推理实现必须与训练权重的矩阵轴向约定一致，否则会出现“能跑但数值 silently 错位”。

### 3.2 Sinkhorn：把 4×4 矩阵投到双随机流形

`comb` 如果不受约束，元素可以在学习中持续变大，深层就会数值爆炸。只做 softmax 得到的是行随机矩阵：行和为 1，谱半径为 1，但列和没有保证，谱范数仍可能大于 1，某些方向上的 L2 能量仍可能被放大。双随机矩阵同时要求行和、列和为 1，才能给出非扩张保证。

Sinkhorn-Knopp 的做法是交替做行归一和列归一。元素全为正的矩阵，在这一过程中收敛到双随机矩阵。

（纯文字版省略配图）图 5　3×3 示例。softmax 后行和为 1、列和不为 1；交替归一后偏离幅度逐轮缩小。

图 5　3×3 示例。softmax 后行和为 1、列和不为 1；列归一修好列和后行和偏离，再做行归一后列和又轻微偏离。偏离幅度逐轮缩小。

（纯文字版省略配图）图 6　comb 从 logits 到近似双随机矩阵的完整链路。实现里因分母加 ε、迭代次数有限，行和列和只是接近 1。

图 6　官方实现里的 `comb` 生成链路。softmax 完成第 0 次行归一，随后 20 次迭代把矩阵投影到近似双随机。图底部“谱范数恰好等于 1”对应精确双随机的理想情形；实现里因为分母加了 `ε`、迭代次数有限，行和列和只是接近 1。

官方 TileLang kernel 的实际步骤是：

1. `comb = softmax(logits) + ε`
2. 列归一：`comb /= (col_sum + ε)`
3. 再重复 19 次“行归一 + 列归一”

`hc_sinkhorn_iters=20` 没有收敛判据，属于固定迭代。mHC 论文的 27B 实验也用 20 次：单层反向增益会轻微偏离 1，跨层复合后最大增益大约到 1.6，而 HC 的对应峰值接近 3000。对推理来说，20 次 4×4 归一本身算力很小，真正贵的是它如果被拆成大量小算子，会在 Decode 阶段放大启动开销。

### 3.3 出口只保留坍缩

`DeepseekV4HyperHead` 是 HyperConnection 的减法版：投影矩阵从 `[hc*D, (2+hc)*hc]` 收成 `[hc*D, hc]`，只生成 `pre`，不再计算 `post/comb/Sinkhorn`。原因很简单：后面没有子层要跑，只需要把 4 条流收成单流，交给最终 RMSNorm 和词表投影。`attn_hc`、`ffn_hc`、`hc_head` 里用于生成系数的 flatten、norm、linear、激活和 Sinkhorn，都在 fp32 下计算，然后再把 collapsed 转回原 dtype。

### 3.4 训练期已经暴露、推理期同样躲不开的系统账

mHC 论文把 HC/mHC 的前向访存单独列了出来。经典残差合并大约读 `2C`、写 `C`；未融合的 HC 边界大约读 `(5n+1)C+n²+2n`、写 `(3n+1)C+n²+2n`。`n=4` 时，仅残差维护这一段的元素读写就接近单流的数倍。论文进一步给出融合后的数字：把 `post`、`res` 和残差合并做成一个 kernel 后，这一段的读从 `(3n+1)C` 降到 `(n+1)C`，写从 `3nC` 降到 `nC`。

这些数字首先是训练账，但推理前向走的是同一条残差边界。差别在于：

- 推理没有反向激活存储，但 Prefill 仍要为每个 token 维护 4 路残差，层间传递的激活宽度变成原来的 4 倍。
- Decode 每步 token 很少，4×4 Sinkhorn 和小 GEMM 的算力占比更低，kernel launch 和中间张量读写占比更高。
- V4 报告写明，训练和推理都做了 mHC 融合 kernel；训练侧再配合重计算和 DualPipe 重叠，才把 `n=4` 的额外墙钟时间压到流水线阶段的 6.7%。这个 6.7% 是训练测量，不能直接当成推理开销。

## 4. 性能数据与收益分析

本节只引用外部公开数据，并标明测量场景。训练收益、稳定性收益和推理开销不是同一件事。

### 4.1 训练稳定性与下游指标

mHC 论文在 DeepSeek-V3 风格的 MoE 上比较了 Baseline、HC 和 mHC，扩展率均为 `n=4`。27B 主实验的公开结果如下。

| Benchmark | BBH | DROP | GSM8K | HellaSwag | MATH | MMLU | PIQA | TriviaQA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 指标 | EM | F1 | EM | Acc | EM | Acc | Acc | EM |
| 27B Baseline | 43.8 | 47.0 | 46.7 | 73.7 | 22.0 | 59.0 | 78.5 | 54.3 |
| 27B w/ HC | 48.9 | 51.6 | 53.2 | 74.3 | 26.4 | 63.0 | 79.9 | 56.3 |
| 27B w/ mHC | 51.0 | 53.9 | 53.8 | 74.7 | 26.0 | 63.4 | 80.5 | 57.6 |

相对 Baseline，mHC 在 8 项里全面更高；相对 HC，多数项继续上升，BBH 和 DROP 分别再高 2.1 和 2.3。论文同时报告：mHC 相对 Baseline 的最终 loss 低 0.021，梯度范数形态接近 Baseline，而 HC 会出现 loss 上冲。跨层复合映射的最大增益从 HC 的近 3000 降到 mHC 的约 1.6。

这些结果说明，流形约束首先保住了 HC 的精度收益，并补上了规模化训练所需的稳定性。它们并不直接等于线上推理的时延收益。V4 的端到端效果还叠加了 CSA/HCA 混合注意力、Muon 优化器和更长的训练，不能把 V4 相对 V3.2 的推理 FLOPs、KV cache 下降记到 mHC 名下。V4 报告给出的 1M 上下文数字是：V4-Pro 的单 token 推理 FLOPs 约为 V3.2 的 27%，KV cache 约为 10%；V4-Flash 分别约为 10% 和 7%。这些收益主要来自注意力压缩和精度策略。

### 4.2 训练开销：6.7% 的适用边界

mHC 论文和 V4 报告都写到：在 `n=4`、融合 kernel、选择性重计算和通信重叠之后，mHC 给重叠 1F1B 流水线阶段带来的额外墙钟时间约为 6.7%。这是训练基础设施优化后的结果。推理侧没有 DualPipe，也没有反向重计算，对应的问题变成：

- Prefill 大 token 数时，4 路残差的 HBM 读写能否被融合 kernel 吃掉；
- Decode 小 batch 时，新增边界算子会不会把原本已经 launch-bound 的一步再拉长。

公开材料没有给出“打开 mHC 后推理时延增加百分之几”的端到端数字。任何把 6.7% 直接套到线上 TPOT 的说法，都超出了原文测量范围。

### 4.3 训练后的 4 路残差并没有被均匀用满

2026 年 9 月的一篇公开分析在 DeepSeek-V4-Flash 上做了真前向诊断和推理期干预。其观察是：典型的 attention 或 FFN 位点有效使用大约 2 条流，但主流通路会随深度切换，4 条流的表征方向并不重合；残差混合主要发生在前半网，第 22–42 层的混合矩阵更接近单位阵。干预结果是：

| 干预 | 范围 | C4 PPL 相对变化 | 六项任务均分变化 |
| --- | --- | --- | --- |
| 残差混合替换为单位阵 | 第 22–42 层 | +1.9% | +0.04 |
| 残差混合替换为单位阵 | 全部层 | +42.3% | -3.28 |
| 每 token 只保留最大的 3 个读写权重 | 全部位点 | 最多 +2.7% | 最多 -0.4 |
| 每 token 只保留最大的 2 个读写权重 | 全部位点 | +12% 到 +14% | -2.9 到 -6.6 |

这组数据对推理优化有启发，但不能直接当成可上线的剪枝方案。它说明训练后的 mHC 存在局部冗余，后半网的 `comb` 可能接近恒等；同时也说明，若把 4 路粗暴收成 2 路，质量会明显下降。是否能在昇腾推理里做“后层跳过 Sinkhorn”或“近似恒等短路”，必须单独做数值和精度回归，目前仍属待验证推测。

### 4.4 推理侧可以先算清的尺寸账

下面是按公开配置做的静态估算，不是实测带宽。

以 BF16、`hc=4` 计，每个 token 的残差状态从 `D` 变成 `4D`：

| 模型 | 单流残差 | 4 路残差 | 每层两次边界的残差状态读写量级 |
| --- | --- | --- | --- |
| V4-Flash，D=4096 | 8 KiB | 32 KiB | 明显高于 V3 同类单流残差 |
| V4-Pro，D=7168 | 14 KiB | 56 KiB | 同上，且层数更多 |

系数投影的输出维只有 24，4×4 Sinkhorn 的 FLOPs 也可以忽略。推理代价主要不在“多算了多少矩阵乘”，而在：

1. 每层两次读取 4 路残差、两次写回 4 路残差；
2. collapsed 若先写出再被 RMSNorm 读回，会多一次 `[T, D]` 往返；
3. 若 `pre/post/comb`、Sinkhorn、坍缩、扩展、残差加、RMSNorm 各自独立发射，Flash 43 层、Pro 61 层会把小算子数量放大。

这也是官方实现把 split、sigmoid、Sinkhorn 收进一个 TileLang kernel，并把 RMSNorm 的 `rsqrt` 后置的原因。社区推理引擎如果只完成了“数值正确的多算子拼接”，在 Decode 上仍可能明显慢于融合路径。公开的 llama.cpp 讨论里，未融合 Sinkhorn 曾被拆成大量微小 dispatch；这类数字依赖具体后端，只能说明融合的必要性，不能外推到我们的昇腾环境。

## 5. 对我们现有推理业务的启发

我们当前的推理栈以昇腾 NPU 和 vLLM-Ascend 为主，业务上已经在跟踪 DeepSeek-V4 系列的长上下文和 MoE 部署。mHC 对这条栈的影响，集中在残差边界，而不是注意力公式本身。

### 5.1 先把 mHC 当成必须对齐的数值路径

V4/V4.1 权重按 4 路残差训练。推理引擎至少要正确实现：

- embedding 后的 4 路扩展，且 4 路初始值相同；
- 每层 attention 前、MoE 前各一次 `hc_pre`；
- 子层后各一次 `hc_post`；
- 最终 `hc_head` 坍缩；
- `pre/post/comb` 与 Sinkhorn 的 fp32 计算，以及与训练一致的矩阵轴向。

任何一步用错 `comb` 的左右乘、漏掉 `ε`、把 `pre` 误做成 softmax，都可能在长生成里被放大。第一优先级是和官方参考实现做逐层或逐段数值对齐，然后才是性能。

### 5.2 昇腾上更值得做的是边界融合，而不是改写子层

attn 和 MoE 仍然是单流，现有 FlashAttention、稀疏 MLA、专家并行路径可以继续复用。新增工作量集中在向量侧：

- 4 路残差的加权坍缩与写回；
- 输出维为 24 的小 GEMM，Decode 小 batch 下容易落入低效区间；
- 固定 20 次的 4×4 Sinkhorn；
- collapsed 与 RMSNorm 之间的多余 HBM 往返。

对 Atlas A3 这类推理卡，Prefill 大 chunk 时，融合的价值主要是减少 4 路残差和 collapsed 的反复读写；Decode 时，融合的价值主要是减少 launch。两者对 kernel 形态的要求并不相同。大 token 数可以把一行或一块 token 做满向量单元；小 batch Decode 若仍按“一个 program 吃一整行、grid 等于 token 数”来写，向量核可能吃不饱。因此融合开关不宜做成进程级一刀切，至少要按 Prefill / Decode、token 数和 dtype 分开评估。这是工程判断，具体阈值需要在目标硬件上测。

### 5.3 并行策略要重新核对残差通信

mHC 论文指出，流水线并行下 HC/mHC 的 stage 间通信量约为单流的 `n` 倍。推理若采用 PD 分离或跨机流水，P 侧交给 D 侧的不再只是单流 hidden，还要考虑 4 路残差、以及某些实现里延迟到下一边界才使用的 `pre` mix。张量并行通常切的是注意力和 MoE 的矩阵乘，mHC 边界往往仍对完整隐层宽度操作。于是同一份边界 kernel 在 TP 较大、每卡 token 很少时，占单步时间的比例会上升。这些都需要按我们实际的 DP/TP/EP 配方重新画像，不能直接套用训练论文里的 6.7%。

### 5.4 建议的验证顺序

下面是待验证清单，不是已经完成的内部实验结论。

1. **数值。** 用官方 `inference/model.py` 与 `hc_split_sinkhorn` 作为参考，核对 `pre/post/comb`、collapsed、写回后的 4 路残差，以及最终 logits。覆盖 Flash 的 `D=4096` 和后续若要部署的更大隐层。
2. **算子。** 分别测量未融合路径和融合路径在 Prefill 8K chunk、Decode 小 batch 下的耗时、HBM 流量和 launch 次数。先看 mHC 边界在整网 trace 里的真实占比，再决定融合投入。
3. **图模式。** 确认 Decode 静态图或 ACLGraph 重放不会被 mHC 边界上的动态分配、动态 grid 切开。
4. **精度。** 在 C4/业务集上对比融合前后的 logits 误差和生成一致性。BF16 路径要固定舍入顺序，避免融合后“更快但和基线不对齐”。
5. **可选研究。** 公开分析提示后半网 `comb` 接近恒等，但这只构成研究线索。没有我们自己的精度回归之前，不应在生产路径上跳过 Sinkhorn 或裁剪流数。

## 6. 我们的总结与思考

mHC 解决的关键问题，是 HC 把残差流加宽之后，跨层恒等映射被无约束混合矩阵破坏。核心创新不在“再发明一种多流结构”，而在把残差混合投影到双随机流形：允许流间交换，同时把信号增益关进非扩张约束。`pre/post` 的非负有界，则是为了避免读写口上的正负抵消。对 DeepSeek-V4 而言，这是把 HC 从“有效但难训深”推进到“可以替换经典残差”的那一步。

收益来源要拆开看。训练侧，公开的 27B 实验显示 mHC 保住并部分超过了 HC 的下游收益，同时把复合增益从约 3000 压到约 1.6。推理侧，模型能力上的收益已经固化在权重里；我们能做的是把这条更宽的残差路径跑正确、跑满带宽。适用场景是已经按 mHC 训练的 V4 系列模型。局限同样清楚：残差激活变宽，边界算子变多，小矩阵和固定次数 Sinkhorn 在 Decode 上容易变成启动开销；`pre` 坍缩并不具备 `comb` 那样的非扩张保证；有限次 Sinkhorn 只给出近似双随机。工程代价是必须补齐融合 kernel、图模式和并行通信，否则多流结构会把本可忽略的边界计算放大成可见时延。

对推理性能优化的启发是：宏观结构改动会把瓶颈从子层内部推到子层边界。过去优化残差，往往只是一次 add；现在每层要处理 4 路状态、动态系数和归一化投影。未来若更多模型采用加宽残差或跨层混合，推理引擎需要把“残差边界”当成与 Attention、MoE 并列的一等公民，而不是若干 elementwise 的附属。另一个判断是，训练后的多流容量未必被均匀使用，但这首先是分析结论，距离可部署的结构压缩还有验证距离。

结合我们的业务和昇腾 NPU，可借鉴的方向比较具体。第一，优先保证 V4 系列 mHC 数值路径与官方实现一致。第二，把 `hc_post → collapse → RMSNorm` 以及 Sinkhorn 小矩阵作为融合候选，但必须按 Prefill 和 Decode 分开测，避免大 chunk 上的带宽优化在小 batch 上变成回退。第三，在 PD 分离和 TP 配方下重新统计 4 路残差的传输与重算成本。第四，所有“跳过后层混合”“减少流数”的想法都先放在实验分支，用业务精度和长稳生成来卡。上述迁移在算子层面可行，因为子层仍是单流；真正的风险在边界融合的硬件效率和数值对齐，需要在目标昇腾环境里实测后才能下结论。

## 7. 参考资料

1. 公开解读文章《mHC：DeepSeek-V4 的流形约束超连接》，微信公众号“硅基纪元生存指南”，2026-08-09。原文链接：https://mp.weixin.qq.com/s/hFx-w8Yv2v0nB7M7w1SSWw 。本文配图来自该文，技术细节已与下列一手资料交叉核对。
2. Xie et al., *mHC: Manifold-Constrained Hyper-Connections*, arXiv:2512.24880, 2025-12-31 / v2 2026-01-05. https://arxiv.org/abs/2512.24880
3. Zhu et al., *Hyper-Connections*, arXiv:2409.19606, 2024. https://arxiv.org/abs/2409.19606
4. DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348, 2026. https://arxiv.org/abs/2606.19348
5. DeepSeek-V4-Flash / DeepSeek-V4-Pro 官方配置与推理实现：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash ，https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro
6. Zhao et al., *How Does mHC Use Its Residual Streams? Selective Routing and Near-Identity Mixing*, arXiv:2609.05309, 2026. https://arxiv.org/abs/2609.05309
7. Sinkhorn & Knopp, *Concerning nonnegative matrices and doubly stochastic matrices*, Pacific Journal of Mathematics, 1967.
