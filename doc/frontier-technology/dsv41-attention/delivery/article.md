# 推理技术洞察｜CSA2 与 CED：DeepSeek-V4.1 把长上下文注意力拆成短窗、跨层复用和半网 Prefill

DeepSeek-V4.1-Flash 的注意力仍然是「近处细看、远处压缩、再用 Indexer 挑选」，但压缩通路已经从 V4 的 CSA/HCA 交替，收成单一的 CSA2；40 层也被拆成 20 层因果编码器和 20 层解码器。对推理团队来说，真正要回答的问题不是「注意力公式有没有换」，而是：全局 KV 还要不要每层各存一份，Prefill 时后 20 层还要不要让整段 prompt 走完，以及短窗 KV 能不能从持久缓存里拿掉。

本文以 V4.1-Flash 技术报告、官方 `config.json`、Hugging Face 参考推理实现和开源生产推理框架为依据，把 CSA2、CED 和 Decoder SWA Bounded Replay 从层配置一路拆到 Prefill 数据流，再落到我们现有推理栈需要核对的工程约束。文中的性能数字均来自外部公开材料；涉及我们业务和昇腾平台的部分，只给出可借鉴方向与待验证思路，不把推测写成已落地结论。公开解读文章是系列第一篇，正文写到单层六模块和两路 KV 拼接；Compressor、Indexer、跨层复用、RoPE 和持久 KV 的更细实现，本文用技术报告和官方配置补齐到推理部署需要核对的粒度。

## 1. 技术背景与核心问题

长上下文 agent 负载的特点是输入长、输出相对短，工具调用还会反复触发 Prefill。KV cache 一旦未命中，整段 prompt 都要重算；即便命中，全局 KV 仍要长期占 HBM 或 SSD。V4 已经用滑动窗口加压缩稀疏注意力把计算压下来，但每层仍各自维护压缩 KV，Prefill 时每个 token 仍要走完全部层，才能给后面的 token 准备各层 KV。

V4.1-Flash 把这两件事拆开处理：

1. **CSA2** 在序列维压缩之外，再沿层维共享全局 KV、Indexer K 和 Top-K 索引。
2. **CED** 让解码器的全局 KV 直接从编码器最终隐状态投影，Prefill 时大部分 token 不必进入后 20 层。
3. **SWA Bounded Replay** 承认短窗跨层依赖无法用最后 128 个 token 精确重建，改用近似重放，换取 Prefill 计算量和持久缓存容量。

官方报告给出的部署结果是：主干 552B 参数；Prefill 每 token 激活约 8B，Decode 激活约 16B；全局 KV 降到每 token 890 字节，约为 V4-Flash 的 1/4；持久 KV 约为 V4 的 1/8。这些数字是架构、FP4 KV 和缓存策略叠在一起的结果，后面会拆开看各自贡献。

对推理侧，这个替换意味着四件事同时成立：

1. 权重已经按 40 层、`compress_ratios`、`kv_source_layer_ids` 和 `index_source_layer_ids` 训练完成，部署时必须按同一套源层关系取 KV 和索引。
2. 短窗 KV 仍每层各算各存，窗口固定 128；全局 KV 只在少数源层产生。
3. Prefill 是否启用 Decoder SWA Bounded Replay，会改变后 20 层的序列长度、激活参数量和短窗数值。
4. 全局 KV 跨层共享之后，HBM 账本、前缀缓存命中条件和 PD 分离时要传输的状态都会跟着变。

## 2. 核心技术原理与架构设计

### 2.1 两路 KV：短窗每层自算，压缩 KV 可跨层共享

V4.1-Flash 每层注意力都有滑动短窗，窗口 128，覆盖包括当前位置在内的最近 token。40 层都有这条路，而且每层用自己的 hidden states 单独计算、单独存储。压缩 KV 只出现在部分层，由 Compressor 把连续若干 token 收成 1 条，用来看更远的历史。少数源层算好之后，后面的层可以直接复用。

V4-Flash 的压缩层分 CSA 和 HCA 两种。CSA 每 4 个 token 压成 1 条，再由 Indexer 为每个 query 挑选 top-k；HCA 每 128 个 token 压成 1 条，不挑选，全部压缩条目都参与注意力。V4 的压缩层按 CSA、HCA 交替排列。V4.1 去掉 HCA，压缩只剩 CSA2。于是层类型只剩两类：纯短窗层，以及短窗加 CSA2 的层。

CSA2 相对 CSA 有三处简化。CSA 在压缩比 `m` 时，每条压缩 KV 来自 `2m` 个原始位置，相邻条目重叠，并带绝对位置编码；CSA2 去掉重叠和绝对位置编码，每条只看自己那一组 token。Indexer 的 key 不再从 hidden states 另压一份，而是由压缩 KV 投影得到。官方参考实现里，Compressor 先交出尚未做 RoPE 的 latent，Indexer 用它生成 index key 之后，才给压缩 KV 补 RoPE 并写入缓存。

![V4.0 与 V4.1 的两路 KV 与压缩方式](images/fig01.png)

图 1　左：V4.0-Flash，短窗之外 CSA 与 HCA 交替，Indexer key 另从 hidden states 压缩。右：V4.1-Flash，压缩只剩 CSA2，Indexer key 由压缩 KV 投影，压缩 KV 可跨层复用。开头两层仍是纯短窗。

### 2.2 40 层配置：compress_ratios 只说明粒度，不说明谁在压缩

官方 `config.json` 里，主干关键字段如下。

| 字段 | 取值 |
| --- | --- |
| `hidden_size` | 5120 |
| `num_hidden_layers` | 40 |
| `sliding_window` | 128 |
| `num_attention_heads` / `num_key_value_heads` | 64 / 1 |
| `head_dim` / `qk_rope_head_dim` | 512 / 64 |
| `q_lora_rank` | 1280 |
| `o_groups` / `o_lora_rank` | 8 / 1024 |
| `index_n_heads` / `index_head_dim` / `index_topk` | 32 / 128 / 512 |
| `kv_source_layer_ids` | `[2, 8, 14, 20]` |
| `index_source_layer_ids` | `[2, 8, 14, 20, 24, 28, 32, 36]` |
| `candidate_source_layer_id` | 20 |
| `candidate_topk_blocks` / `candidate_block_size` | 2048 / 8 |
| `rope_theta` / `compress_rope_theta` | 10000 / 160000 |

`compress_ratios` 共 43 个数：前 40 个对应主干，末尾 3 个 0 属于 DSpark 草稿层。主干可以分成三段。

| 层区间 | compress_ratios | 注意力 |
| --- | --- | --- |
| 第 0–1 层 | 0 | 纯短窗 |
| 第 2–19 层 | 2 | CSA2，每 2 个 token 压成 1 条 |
| 第 20–39 层 | 1 | CSA2，每个 token 对应 1 条 |

![V4.0-Flash 与 V4.1-Flash 的层配置](images/fig02.png)

图 2　左：V4.0-Flash 主干 43 层，压缩层 CSA/HCA 交替，末尾 1 层 MTP。右：V4.1-Flash 主干 40 层，开头两层短窗，编码器其余层压缩比 2，解码器压缩比 1，末尾 3 层 DSpark 不计入主干。

`compress_ratios` 大于 0，只说明这一层会使用压缩 KV，以及压缩粒度是多少。真正执行 Compressor 的是 `kv_source_layer_ids` 里的 4 层。例如第 3 到 7 层的压缩比是 2，但它们读取第 2 层已经压好的 KV。解码器压缩比是 1，条目数并不比 token 数少；第 20 层仍要走 Compressor，是为了把编码器输出投影成解码器要用的全局 KV。

技术报告把 CSA2 层静态分成三种模式：

- **Full**：本层计算全局 KV，从该 KV 投影 Indexer K，并跑 Indexer 得到新的 Top-K。
- **Reindex**：复用最近一个 Full 层的全局 KV 和 Indexer K，但用自己的 Indexer Q 重新打分，得到新的 Top-K。
- **Reuse**：同时复用全局 KV 和最近一次由 Full 或 Reindex 层算出的 Top-K，本层不再计算 Indexer Q，也不再打分。

三种模式都在本层计算自己的 Q 和短窗 KV。按报告第 4.2.1 节，编码器 18 个 CSA2 层分成 3 组、每组 6 层：每组第 1 层 Full，其余 5 层 Reuse。解码器 20 层分成 5 组、每组 4 层：第 1 组是 Full 加 3 层 Reuse；后 4 组是 Reindex 加 3 层 Reuse。这与配置中的源层列表一致：KV 源层是 2、8、14、20；索引源层再补上解码器的 24、28、32、36。

因此，「解码器 20 层共用一份全局 KV」成立；「解码器后 19 层的 Top-K 也全部复用第 20 层」并不成立。第 24、28、32、36 层会在共享 KV 上重新挑选。

### 2.3 CED：因果编码器-解码器

CED（Causal Encoder-Decoder）借鉴 YOCO（You Only Cache Once）。YOCO 让后半网直接使用前半网产出的一份 KV。CED 把前 20 层当作因果编码器，后 20 层当作解码器；解码器的全局 KV 不再由本层 hidden states 计算，而是从第 20 层之前、也就是编码器最终隐状态投影出来。

CED 和传统编码器-解码器有三处差别。输入只有一路，40 层前后串成一摞，编码器输出就是解码器输入。编码器也是因果注意力，每个位置只看前文。模型里没有单独的交叉注意力子层；解码器用编码器投影出的全局 KV，是和本层短窗 KV 拼进同一次注意力。

![传统编码器-解码器与 V4.1 CED](images/fig03.png)

图 3　左：传统编码器双向、解码器因果，并带独立交叉注意力。右：CED 的 40 层都是因果注意力。压缩 KV ①②③ 分别由第 2、8、14 层自算，第 3–7、9–13、15–19 层复用；④ 由第 20 层从编码器输出投影，第 21–39 层复用这份全局 KV。

报告里 CED 的公式是：对解码器层 `l > L/2`，

```text
C_l = H_{L/2} W_l^{KV}
Z_l = H_{L/2} W_l^{Z}
```

也就是说，按 CED 本身，解码器各层仍可以用自己的投影权重。V4.1-Flash 又叠了一层 CSA2 复用：既然各层投影的输入都是同一份编码器输出，就只让第 20 层做这次投影，其余 19 层直接读 ④。配置里 `kv_source_layer_ids` 在解码器侧只有 20，与这一实现一致。

CED 和 YOCO 还有两点不同。YOCO 后半网看近处也依赖那份共享 KV；V4.1 解码器每层仍用本层 hidden states 计算短窗 KV。报告原话是这加深了局部 KV 的计算深度。另一点是，解码器看全局 KV 时并不看全部条目，而是由 Indexer 选出 512 条再做注意力。

短窗仍按层计算，带来一个直接后果：Prefill 时解码器不能像 YOCO 那样只算最后一个 token。短窗 KV 必须由对应 token 真正走过该层才会出现。精确重建时，最后 1 个 token 在第 39 层要看 128 个短窗位置，而这 128 个位置在第 39 层的 KV，又依赖它们在第 38 层再往前看一个窗口。理论重放长度是 `n_win × L/2 = 128 × 20 = 2560`。

### 2.4 Decoder SWA Bounded Replay：Prefill 计算量接近减半

报告引入 Decoder SWA Bounded Replay：Prefill 时解码器只重放 prompt 最后 `n_win=128` 个 token，并按同样的窗口截断做短窗注意力。这样 Prefill 复杂度从 `O(NL)` 降到约 `O(NL/2 + n_win × L/2)`，在 `N` 远大于窗口时接近一半。报告同时写明，这样得到的解码器短窗 KV 与完整前向并不数学等价；实验里对回复质量影响很小，后训练阶段还模拟了同样的重放，让模型适应这一近似。

![Prefill 时各层在哪些位置上计算](images/fig04.png)

图 4　上图：编码器 0–19 层对全部 S 个位置计算；第 20 层用全部位置投影全局 KV ④，注意力和 MoE 只算最后 128 个位置；第 21–39 层也只算这 128 个位置。下图：重放段里越靠前的 query，短窗缺口越大；每个 query 仍能从完整的 ④ 里取 512 条压缩 KV。

以 6400 token 的 prompt 为例，两种跑法可以对照如下。B 是批大小，5120 是隐藏维。

| 层 | Decoder SWA Bounded Replay | 全长精确 Prefill |
| --- | --- | --- |
| 第 0–19 层 | 6400 个位置都算，输出 `[B, 6400, 5120]` | 同左 |
| 第 20 层 | 用全部 6400 个位置投影 ④ 和 Indexer key；注意力和 MoE 只算最后 128 个位置 | 投影同左；注意力和 MoE 仍输出 `[B, 6400, 5120]` |
| 第 21–39 层 | 注意力和 MoE 输出 `[B, 128, 5120]` | 输出 `[B, 6400, 5120]` |
| 预测下一个词 | 只取最后位置 | 同左 |

报告给出的激活账是：Prefill 每 token 平均约 8B，Decode 约 16B。这一半节省来自大部分 token 不走解码器。跨层复用省的是全局 KV 显存，以及各层重复跑 Compressor、为 Indexer 造 key 的计算，和半网 Prefill 是两笔账。

实现上还要分清三套代码路径。Hugging Face 仓库里的参考 `inference/model.py` 在 `start_pos == 0` 时按整段 chunk 做 Prefill，短窗按完整因果窗口计算，没有做解码器截断。DeepSeek 开源的 DeepInfer 提供 Decoder SWA bounded replay，默认通过 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 和 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` 打开；140 覆盖窗口 128 再加回退长度。社区推理引擎是否默认打开该开关，要以实际启动参数为准，不能从模型结构直接推断。

### 2.5 单层六个模块，以及两路 KV 如何拼进同一次注意力

压缩层的注意力可以看成六个模块：Q 分支、短窗 KV 分支、压缩 KV 分支、带 Attention Sink 的注意力主体、RoPE 反旋转、Grouped LoRA 输出投影。纯短窗层没有压缩 KV 这一路。压缩层里也只有 KV 源层真正跑 Compressor。

![V4.1-Flash 压缩层注意力数据流](images/fig05.png)

图 5　hidden=5120，64 个 query 头，每头 512 维。Q 走 LoRA 降到 1280 再升维；短窗 KV 为单头 512 维，K 与 V 共享；压缩分支含 Compressor 与 Indexer。两路 KV 拼接后进入带 sink 的注意力，再对输出末尾 64 维做 RoPE 反旋转，最后 8 组 LoRA 投回 5120。

和 V4.0-Flash 相比，多数模块只是尺寸变化：隐层从 4096 到 5120，Q LoRA 从 1024 到 1280，输出投影最后从 8192 投回 5120。机制上的改动集中在两处。对照官方参考实现，Q 在 `wq_a` 之后做一次 rank 维 RMSNorm，`wq_b` 升到每头 512 维后直接做 RoPE，不再对每个头单独归一化。压缩分支则换成 CSA2：Indexer 32 个头、每头 128 维，key 由压缩 latent 投影，top-k 为 512。

两路 KV 拼接前要处理位置和可见性。压缩条目代表一组 token，RoPE 位置取该组第一个 token，压缩比 `r` 时第 `j` 组位置为 `j × r`。短窗使用 `rope_theta=10000`，压缩通路使用 `compress_rope_theta=160000`。Indexer 返回的是压缩条目编号；短窗段按窗口规则给出可见下标。两段 KV 沿条目维拼接，两段下标也拼成一份清单，再送进同一次稀疏注意力。参考实现里，压缩 KV 按 16 通道一组做 FP4 量化、scale 为 E4M3；Indexer 的 Q/K 按另一套 FP4 配置量化。主 KV 的 FP4 格式在报告里写成 E2M1，每 16 通道一个 E4M3 scale，并去掉二级 global scale。

解码器还有 Hierarchical Sparse Indexer。第 20 层作为 candidate source，先在全部因果可见的压缩位置上打分，选出自己的 Top-512，再按块内最大分数选出最多 2048 个块、每块 8 个位置，形成最多 16384 个候选。之后的 Reindex 层只在这个候选池里重新挑选。这样后续 Indexer 的每 query 打分规模不再随上下文线性增长；第 20 层自己仍要扫一遍可见范围。该机制在后训练引入，训练和推理使用同一套候选限制。

## 3. 关键实现机制与优化策略

### 3.1 源层发布，其余层只读

参考实现用一份共享运行时保存跨层状态：KV 源层写入 `compress_kv` 和 `index_k`，索引源层写入 `topk_idxs`，candidate source 写入候选块。非索引源层直接复用上一份 Top-K；非 KV 源层跳过 Compressor，只读已经写好的压缩缓存。`compress_ratio > 0` 并不表示本层自己压缩。

这对推理引擎的含义很具体。层间不再只传递 hidden states，还要传递：

- 当前组尚未压完的 Compressor 状态；
- 源层发布的压缩 KV 与 Indexer K；
- 最近一次 Top-K；
- 解码器第 20 层产生的候选池。

流水线并行或 Prefill/Decode 分离时，这些状态的生命周期和切分方式必须与源层对齐。报告在训练侧已经提到 CSA2 的跨阶段共享状态；推理侧如果只按「每层一份 KV」来建缓存布局，会把已经共享掉的全局 KV 重新复制回去。

### 3.2 全局 KV 的存储账，和短窗 KV 的生命周期账

报告把 KV 成本拆成三个可相乘的维度：单条大小、序列维压缩、层维共享。V4.1 同时动了这三项，又把主 KV 做到 FP4。公开结果是全局 KV 每 token 890 字节，常驻 HBM，约为 V4-Flash 的 1/4。短窗 KV 的条数不随序列变长，窗口固定 128，因此长上下文下全局 KV 仍是运行时占用的主体。

持久缓存是另一本账。V4 部署里，SWA KV 大约占持久缓存一半；它的复用窗口只有分钟级，会话结束后很快失效。V4.1 不再把 SWA KV 放进持久缓存，改为放进每台机器约 10% 主机内存构成的分布式池，TTL 只有几分钟。全局 KV 仍留在持久缓存，保证至少 72 小时。全局 KV 命中但 SWA KV 未命中时，用 Encoder SWA Bounded Replay：只重放缓存前缀的最后 128 个 token，重放段只重建 SWA KV，已缓存的全局 KV 直接复用。报告称，这两项合在一起，把同等负载下的持久 KV 降到 V4 的约 1/8。

这两本账不能混用。890 字节说的是 HBM 里的全局 KV；1/8 说的是持久缓存，里面还包含「不再持久化 SWA」这一项。推理引擎如果继续按 V4 的方式把 SWA 写入 SSD 前缀缓存，就拿不到报告里的持久缓存收益。

### 3.3 Prefill 路径上真正要调度的，是三种长度

启用 Decoder SWA Bounded Replay 之后，一次 Prefill 里同时存在三种有效长度：

1. 编码器全长 `S`，用于产出编码器各层短窗 KV、源层压缩 KV，以及交给第 20 层的最终隐状态。
2. 第 20 层投影仍看全长 `S`，因为 ④ 必须覆盖整段历史，供后续 decode 的全局注意力使用。
3. 解码器注意力和 MoE 只跑最后 128 个位置。

调度器、CUDA Graph/ACLGraph 的静态形状、以及 chunked prefill 的边界，都要能表达「同一层里投影全长、注意力短长」这种分裂。若引擎图模式要求整网同一序列长度，就只能退回全长精确 Prefill，报告中的 8B 激活和近半计算节省都不会出现。

Decode 阶段没有这层节省。每个新 token 仍要走完 40 层，激活约 16B。CED 优化的是 Prefill 和全局 KV 的生产方式，Decode 的逐步计算仍在完整深度上进行。

### 3.4 Reuse 层的 kernel 路径被刻意收短

报告写明，Reuse Mode 层在 Prefill 走 15 个 kernel，Decode 走 11 个。这类层不算 Compressor，也不跑 Indexer，只计算本层 Q 和短窗 KV，再拿共享的全局 KV 与已有 Top-K 做稀疏注意力。40 层里 Reuse 层占多数，因此整网时延很大程度取决于这条短路径是否真的少发射、少读缓存。

Full 层和 Reindex 层仍是重路径：前者要压缩、投影 Indexer K 并全范围打分，后者要在候选池或全范围上重打分。优化时不宜用 Reuse 层的 kernel 数去代表整网，也不宜为了融合方便，让 Reuse 层重新走一遍 Indexer。

## 4. 性能数据与收益分析

本节数字全部来自 V4.1-Flash 技术报告。它们说明架构和部署策略在官方口径下改变了什么，不代表我们集群上的时延或吞吐。

### 4.1 计算与激活

| 项目 | 公开数字 | 适用边界 |
| --- | --- | --- |
| Prefill 激活参数 | 约 8B / token | 依赖 CED，且大部分 token 不走解码器 |
| Decode 激活参数 | 约 16B / token | 每个新 token 仍走 40 层 |
| Prefill 复杂度 | 约 `O(NL/2)` | `N` 远大于窗口，且启用 Decoder SWA Bounded Replay |
| 精确 SWA 重放长度 | `128 × 20 = 2560` | 解码器 20 层、窗口 128 的理论值 |
| Bounded Replay 长度 | 128 | 近似重建，报告称质量影响很小 |
| Reuse 层 kernel 数 | Prefill 15 / Decode 11 | 仅 Reuse Mode 层 |

报告还给出：上下文从 4K 增到 1M，单 token Decode FLOPs 只增加约 1/4。这一结果同时包含 CSA2、CED、稀疏注意力和精度策略，不能记到某一个模块名下。

### 4.2 缓存容量

| 项目 | 公开数字 | 适用边界 |
| --- | --- | --- |
| 全局 KV | 890 字节 / token，常驻 HBM | 含 CSA2 跨层共享和 FP4 KV |
| 相对 V4-Flash 运行时 KV | 约 1/4 | 同等序列长度 |
| 相对 V4 持久 KV | 约 1/8 | 全局 KV 压缩到约 1/4，且持久缓存不再保存 SWA KV |
| SWA 持久化策略 | 改为约 10% 主机内存池，TTL 分钟级 | 全局 KV 仍保证至少 72 小时 |
| SWA 未命中回退 | 只重放 128 token | Encoder SWA Bounded Replay |

Base 模型评估方面，报告称 V4.1-Flash-Base 在世界知识、推理和代码上可与 V4-Pro-Base 相比，held-out 评估有 5%–10% 提升，同时总参数约为 1/3、激活参数约为 1/4。这是整模结果，包含数据、CED、CSA2、Engram 等多项变化，不能单独记到注意力结构上。

### 4.3 推理侧可以先算清的尺寸账

下面是按公开配置做的静态估算，属于我们的技术分析，不是实测带宽。

1. **全局 KV 份数。** 主干 38 个 CSA2 层里，真正产出全局 KV 的只有 4 层。若引擎仍按 38 份存储，HBM 占用会回到接近「每层一份」的量级，890 字节/token 的公开数字就对不上。
2. **压缩条目数。** 编码器压缩比 2，长度为 `S` 时每份编码器全局 KV 大约 `S/2` 条；解码器压缩比 1，大约 `S` 条。Indexer 在 Full 层要对这些条目打分，Decode 时第 20 层仍是全范围扫描。
3. **短窗。** 每层每请求最多保留 128 条短窗 KV，40 层就是 5120 条量级，和序列长度无关，但和层数、并发请求数成正比。
4. **Prefill 尾窗。** 打开 Bounded Replay 后，解码器有效 token 数从 `S` 降到 128。`S=6400` 时，解码器侧序列长度变为原来的 1/50；`S` 越大，这一段相对整网的占比越小，半网节省越接近报告口径。
5. **候选池。** 解码器后续 Reindex 层最多在 16384 个候选位置上打分。1M 上下文、压缩比 1 时，全范围条目约 100 万，候选池把后续 Indexer 的扫描面压到固定上限。

这些估算只说明容量和访问形态。真实耗时要在目标硬件上按 Prefill 全长、Decode batch 和是否打开 Bounded Replay 分别测。

## 5. 对我们现有推理业务的启发

我们当前的推理栈以昇腾 NPU 和 vLLM-Ascend 为主，已经在跟踪 DeepSeek-V4.1-Flash 的长上下文部署。现有启动记录里同时出现过两类配置：一类打开 `--swa-bounded-replay` 和 prefix caching，面向 Prefill 路径分析；一类使用 `--no-swa-bounded-replay` 和 `--no-enable-prefix-caching`，面向另一组混部或对比实验。下面各条是对照公开实现后的工程判断和待验证清单。

### 5.1 先把源层关系和数值路径对齐

V4.1 权重按 CSA2 三种模式和 CED 投影训练。推理引擎至少要正确实现：

- `compress_ratios` 与层类型的对应关系；
- 仅 2、8、14、20 层运行 Compressor 并发布全局 KV；
- 仅索引源层运行 Indexer，Reuse 层复用最近 Top-K；
- 第 20 层生成候选池，后续解码器 Indexer 只在池内挑选；
- 短窗 KV 每层自算，窗口 128；
- 压缩 KV 在 Indexer 取走未旋转 latent 之后再做 RoPE、量化和写缓存；
- Q 路径为 `wq_a → RMSNorm(1280) → wq_b → RoPE`，升维后不再做逐头归一化。

源层读错、Reuse 层误跑 Indexer、或把解码器全局 KV 改回本层 hidden states 投影，都会让后续层看到另一套注意力输入。第一优先级是和官方参考实现做逐层数值对齐，然后才是截断 Prefill 和缓存策略。

### 5.2 昇腾上更值得先核对的是 Prefill 长度分裂和缓存布局

对我们更具体的核对项是：

- **全局 KV 是否真的只存 4 份。** 若 vLLM-Ascend 的 cache 布局仍按层分配压缩 KV，HBM 和 PD 传输量都会高于报告口径。
- **Bounded Replay 打开后，图模式能否接受解码器短序列。** 当前部分启动脚本显式关闭该开关。关闭后数值更接近全长精确 Prefill，但拿不到近半计算节省。打开后要核对最后 128 个位置的短窗可见域、第 20 层全长投影，以及 logits 是否只取最后位置。
- **prefix cache 命中条件是否改成「全局 KV 命中即可」。** 报告允许 SWA 未命中后做 Encoder SWA Bounded Replay。若我们的缓存仍要求 SWA 与全局 KV 同时命中，持久缓存容量和命中率都会偏离 V4.1 的设计。
- **Indexer 在 A3 上的无效工作。** 内部代码阅读记录显示，部分 index-source 层会写 `topk_lengths`，但 A3 路径并不消费它。这是代码路径观察，收益大小要靠跳过该写入后的测量，目前没有可引用的内部对比数字。社区 PR 自述在 910B2C 上，8188 行时 prepare 段大约下降 11.6%，该数字不能直接外推到我们的 A3 Prefill 配方。

### 5.3 并行和 PD 分离要重新核对共享状态

CSA2 的共享发生在层间，不发生在短窗上。需要按实际 DP/TP/EP 和 PD 拓扑重算三笔账：

1. 每张卡或每个 PD 角色保存几份全局 KV、几份 Indexer K、几份 Top-K 和候选池。
2. Prefill 侧交给 Decode 侧的，除了最后 128 个位置的解码器短窗 KV，还有全长全局 KV。
3. 打开 Bounded Replay 后，Decode 使用的是近似短窗状态；若 Prefill 与 Decode 一侧开一侧关，两边短窗数值会对不齐。

报告采用 Encoder–Prefill–Decode 分离，让视觉编码、Prefill 和 Decode 独立扩展。我们若继续用现有 PD 连接器，需要确认传输的是共享后的全局 KV，以及 Decode 起步所需的那一段短窗，而不是把 40 层短窗和 38 层压缩 KV 整包搬走。

### 5.4 建议的验证顺序

下面是待验证清单。

1. **数值。** 用官方权重和参考前向，核对源层压缩 KV、Indexer Top-K、Reuse 层注意力输出和最终 logits。覆盖纯短窗层、编码器 CSA2 层和解码器 Reindex 层。
2. **开关。** 在同一请求集上对比打开与关闭 SWA Bounded Replay 的 Prefill 时延、激活长度和生成一致性。先确认质量可接受，再谈性能。
3. **缓存。** 记录全局 KV 实际份数、每 token 字节数、短窗是否进入持久缓存，以及全局命中、SWA 未命中时是否走 128 token 重放。
4. **图模式。** 确认 Prefill 图或 eager 路径能表达第 20 层「全长投影 + 短长注意力」，Decode 图仍按单 token、40 层执行。
5. **精度。** FP4 全局 KV、Bounded Replay 和候选池截断都必须回到同一组生成一致性；任何近似路径都要单独做业务集回归。
6. **可选研究。** 把持久 SWA 池的 TTL、主机内存比例和未命中率放到真实多轮会话里统计。没有命中率数据之前，不把「SWA 不进 SSD」直接写成我们的默认容量结论。

## 6. 我们的总结与思考

CSA2 和 CED 一起解决的关键问题，是长上下文推理里「每层都存一份全局 KV、每个 token 都走完全部层」。核心做法是把注意力拆成两条生命周期不同的通路：短窗负责近处、每层自算、长度有界；全局通路负责远处、少数层生产、多层共享。CED 再把全局 KV 的生产收到编码器出口，让 Prefill 的后半网只为最后一小段短窗服务。Bounded Replay 则承认短窗跨层精确重建太贵，用训练可感知的近似换计算量和缓存容量。

收益来源要拆开看。890 字节/token 来自跨层共享、压缩和 FP4；Prefill 激活从 16B 降到约 8B，来自大部分 token 不走解码器；持久 KV 降到约 1/8，还加上了 SWA 不再进入长寿命缓存。适用场景是已经按 V4.1 结构训练的模型，以及输入长、Prefill 频繁的 agent 负载。局限同样清楚：Decode 仍走 40 层；第 20 层 Indexer 仍要全范围打分；Bounded Replay 给出的是近似短窗；Reuse 层省下的 Indexer 计算，会把正确性完全绑在源层发布的 Top-K 上；参考实现、生产框架和社区引擎对截断 Prefill 的默认开关并不相同。工程代价是缓存布局、层间共享状态、Prefill 多长度调度和近似路径的精度回归要一起做，否则结构上的节省会在实现里被复制和全长重算抵消。

对推理性能优化的启发是：长上下文的瓶颈已经从「单层注意力怎么算」转到「哪些层有资格生产 KV、哪些 token 有资格进入后半网」。未来若更多模型采用跨层 KV 共享或半网 Prefill，推理引擎需要把源层、共享缓存和重放窗口当成与 Attention kernel 并列的一等公民。另一个判断是，全局 KV 和短窗 KV 的复用时间尺度不同，继续用同一套 SSD 持久化策略管理两者，会把已经可以丢掉的短窗状态长期留下来。

结合我们的业务和昇腾 NPU，可借鉴的方向比较具体。第一，优先保证源层、三种 CSA2 模式和 Q 路径与官方实现一致。第二，把全局 KV 份数、每 token 字节数和短窗是否进入持久缓存做成上线核对项。第三，把 SWA Bounded Replay 作为 Prefill 开关做质量和性能对照，而不是默认沿用某一份启动脚本里的开或关。第四，PD 分离时按「全长全局 KV + 尾窗短窗」重新定义交接内容。上述迁移在接口层面已经有公开实现可对照；真正的风险在昇腾上的共享缓存布局、变长 Prefill 图模式和近似短窗的精度，需要在目标硬件上实测后才能下结论。

## 7. 参考资料

1. 公开解读文章《DeepSeek-V4.1 的注意力机制（第一篇）》，微信公众号“硅基纪元生存指南”，2026-11-20。原文链接：https://mp.weixin.qq.com/s/QzftZMu9uO0h-xwHXLrdvg 。本文配图来自该文，技术细节已与下列一手资料交叉核对。该文为系列第一篇，正文写到单层模块对比和两路 KV 拼接。
2. DeepSeek-AI, *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*, arXiv:2609.19969, 2026. https://arxiv.org/abs/2609.19969
3. DeepSeek-V4.1-Flash 官方配置与参考推理实现：https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
4. DeepSeek DeepInfer 开源推理框架说明：https://github.com/deepseek-ai/DeepInfer
5. Sun et al., *You Only Cache Once: Decoder-Decoder Architectures for Language Models*, 2024. YOCO 为 CED 的直接参照。
6. DeepSeek-AI, *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence*, arXiv:2606.19348, 2026. https://arxiv.org/abs/2606.19348
