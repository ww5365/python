# DeepSeek V4.1 Flash · Ascend A3 Prefill 优化优先级

**第一批做两件事：跳过中间 chunk 的普通采样，以及让 decoder 尾窗输出保持紧凑。** 两处冗余都能在本地源码里定位，可以分别做 A/B，也能沿用当前 Mooncake 交接。接着根据部署拓扑处理 **P 侧 DSpark** 或 **PCP 输出通信**。算子方向首选 **A3 BF16 mHC 融合**，因为它能覆盖全量 encoder 层。

下面以 **A3、V4.1 Flash 1017 W4A8、Model Runner V2、P 侧 eager、Mooncake pull** 为基准。收益分为**源码可以核算的工作量**和**需要 A3 trace 量化的时延**。

## 优先级与收益

| 优先级 | 可以做什么 | 依据 | 预期收益 |
|---|---|---|---|
| **P1** | **中间 Prefill chunk 跳过普通 LM head 和采样** | 没有 draft token 时，Runner 仍给每个请求准备一行 logits，执行 LM head 和采样后，才将尚未完成 Prefill 的请求标为 `num_sampled=0`。把判断提前，混合批次只为到达 prompt 末尾的请求计算生成 logits。保留请求状态更新、KV 写入和 prompt 打分。 [输入准备](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/worker/v2/model_runner.py:1029) · [采样结果屏蔽](/E:/MegaKernel_GPT/vllm/vllm/v1/worker/gpu/sample/sampler.py:188) | **128K 冷请求按 8K 分成 16 步时，可少算 15/16 的普通生成 logits 行。** 整批都是中间 chunk 时，可以整次跳过普通 LM head 和采样。实际毫秒数直接从 A3 trace 量。 |
| **P2** | **让 decoder 尾窗输出保持紧凑，直接进入 mHC collapse 和 final norm** | 现有 decoder 已裁剪到尾窗，但返回前会分配原始行数的 tensor 并 scatter 回去。之后 final norm 仍处理全行。采样本身已经按需取行，这里要改的是输出布局和索引。DSpark 的 aux 行映射需要同步适配。 [Replay 输出](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py:88) · [模型末尾](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:2037) | **单条 8K chunk、保留 128 行时，少处理 8064 行**。可省 **315 MiB** 的全尺寸 BF16 残差输出。按 eager 中间张量分别写出，约少 **3.46 GiB 逻辑读写**。以假设有效带宽换算约 **2.5–7.4 ms/step**，尚待 A3 验证。 |
| **P3** | **P 侧 DSpark 只生产 draft context KV** | 本地已有 `prefill_context_kv_only`。这条路径保留 context KV 构建，跳过 draft query forward、draft 采样和 lookahead 槽位。先核对当前 Mooncake 配置下 D 侧能否接续，以及首轮 proposal 和接受率是否一致。 [配置定义](/E:/MegaKernel_GPT/vllm/vllm/config/speculative.py:632) · [执行路径](/E:/MegaKernel_GPT/vllm/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:603) | **若当前 P trace 仍有 draft query，相关 forward 和采样可整段省掉**，同时减少部分 draft 常驻资源和 lookahead 槽位。收益以上线配置实际命中的路径为准。 |
| **P4** | **PCP 先选行、再通信** | 当前需要恢复全局布局时，先 all-gather hidden states，再重排和取样。普通生成每个完成请求只需要一行。可以在各 rank 先选出采样行，再交换它们。DSpark aux 按实际 context 覆盖另算。 [PCP all-gather](/E:/MegaKernel_GPT/vllm/vllm/v1/worker/gpu/pcp_manager.py:827) · [Ascend 输出恢复](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/worker/v2/pcp_manager.py:687) | **采样分支的通信量可从按 token 行数增长，降到按完成请求数增长。** `PCP1` 无收益。如果生产主要用 `PCP4`，把这项提到 **P3**。A/B 单独统计主 hidden 和 DSpark aux 的通信字节。 |
| **P5** | **A3 BF16 融合 `HC post → HC pre → RMSNorm`** | 本地已有 `npu_hc_pre_v3` 和 `npu_hc_post`，相邻阶段仍分开执行。上游 950 Mega-MHC PR 已给出融合边界，以及 Engram、PP 和 replay 改变行布局时的处理方式，可以参考实现 A3 版本。 [本地执行顺序](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/models/deepseek_v41/model.py:1099) · [950 Mega-MHC PR](https://github.com/vllm-project/vllm-ascend/pull/24151) | **减少全量 encoder 层的 HBM 往返和 kernel launch**，覆盖面比尾窗优化大。先用 `H=5120、HC=4` 的实际行数测融合前后耗时和 HBM 流量，再乘上整网 trace 中该段的占比。**这是首个值得做的融合算子原型。** |
| **P6** | **减少 A3 SparseFlashMLA 前的 SWA gather/rebase** | 当前特定 replay 路径会按块号和 offset gather SWA cache，再重排后传给 `npu_sparse_flash_mla`。可以尝试让算子按原 paged 布局读取，或把重排融合进读取。压缩 KV 要保持原始因果坐标。 [A3 SWA 路径](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/attention/dsa_v41.py:769) | **可省一份 SWA 临时张量和相应搬运**。收益集中在命中该路径的批次。若高命中率流量的 trace 显示它占比高，可以提前。 |
| **P7** | **精简 Prefill metadata 和 MoE 中间搬运** | DSA 已复用部分 RoPE、C2 lengths 和计划。A3 也已有 CANN MegaMoE 和共享专家融合。增量主要在实测仍存在的重复 metadata 构建、H2D、CPU 同步，以及 Gate、量化和 dispatch 之间的中间张量。 [DSA metadata](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/attention/dsa_v41.py:1117) · [A3 MegaMoE 能力](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/device/hardware_profile.py:455) | **按热点决定是否提级。** 例如某段占 P 关键路径的 20%，把它缩短一半才对应约 **10% P 时延下降**。如果 trace 显示长输入主要耗在 MoE 通信，应把这项提到 mHC 前面。 |
| **P8** | **Encoder-only P，把 decoder 尾窗和首 token 迁到 D** | 当前 Mooncake 交接依赖 P 的完成状态和 `last_token_id`。需要新增 cache-ready 语义，让 P 只运行 `L0–L19` 和 `L20` 必需的共享 KV 生产，D 重建 SWA、初始化 DSpark 并生成首 token。 [当前交接](/E:/MegaKernel_GPT/vllm-ascend/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/pull_scheduler.py:661) · [Encoder-only RFC](https://github.com/vllm-project/vllm/issues/57738) | **最大收益在 P 常驻显存和副本密度**。按 `EP16` 均匀分片估算，仅 `L20–L39` 的 4-bit routed expert 裸权重约 **7.9 GiB/逻辑设备**。端到端收益取决于 D 首步 replay 和对在途 Decode 的影响，单独立项验收。 |

## 第一轮怎么测

用同一套 A3 PD 配方，先跑 **8K 单 chunk**、**128K 多 chunk 冷请求**和**长短混合并发**。在同一基线上分别打开 **P1** 和 **P2**，同时记录：

- **工作量**：每步 LM head 行数和调用次数、replay 输出行数、final norm 行数、P 侧 draft query 次数。
- **时延**：P step 时延、P KV-ready 时间、端到端 p95 TTFT 和同一 TTFT SLO 下的 goodput。
- **正确性**：首 token、确定性输出、DSpark 接受率、跨 chunk 的 KV 覆盖。`PCP4` 额外记录 hidden 和 aux 的通信量。

第一轮就能回答两个问题：**中间 chunk 的采样实际花了多少时间，以及尾窗展开值不值得改整个输出契约。** 两项的工作量已从源码核实，A3 实测收益和当前生产拓扑仍待确认。



## 截至 **2026-12-02**，vLLM-Ascend 社区已有几项重叠工作。**P3 的 DSpark context-KV-only 已有直接对应的 RFC 和作者实现。P5 的 Mega-MHC、P7 的新版 MegaMoE 已有 950 PR。我们最想先做的 P1「跳过中间 chunk 的主模型采样」和 P2「尾窗输出一路保持紧凑」，本次没有找到同范围的开放 PR。**

| 上轮方向 | 社区状态 | 对我们 A3 的判断 |
|---|---|---|
| **P1 · 中间 chunk 跳过主模型 LM head / 采样** | **未找到直接 PR。** 名字最像的 [#19538](https://github.com/vllm-project/vllm-ascend/pull/19538) 是 **Draft**，处理的是 AR **draft** 采样。上游已合入的 [vLLM #62784](https://github.com/vllm-project/vllm/pull/62784) 也针对用不到的草稿生成。 | **可以独立做。** 范围是 target LM head 和普通生成采样，保持 draft context KV 和请求状态更新。 |
| **P2 · 尾窗输出保持紧凑，直到 final norm 和采样** | **有相关 PR。** [#19286](https://github.com/vllm-project/vllm-ascend/pull/19286) **Open**，做的是 replay 尾部的 PIECEWISE ACL Graph。[#22453](https://github.com/vllm-project/vllm-ascend/pull/22453) 已合入，修的是 PCP prefix hit 时的 replay 裁剪判定。当前 `main` 的 replay 返回路径仍会分配全尺寸输出再 scatter。 [当前源码](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/models/deepseek_v41/decoder_replay_layers.py) | **可以独立做。** 首版限定 A3 eager，目标是用紧凑行完成末尾归一化并映射采样索引。 |
| **P3 · P 侧 DSpark 只生产 context KV** | **直接重叠。** [Ascend RFC #22613](https://github.com/vllm-project/vllm-ascend/issues/22613) 明确覆盖 V4.1 DSpark，作者 fork 已有[实现提交](https://github.com/Liuchenbing-2026/vllm-ascend/commit/b52f34db8fe39b53464b04284da9eb4a2c6769eb)，本次未确认主仓有对应开放 PR。基础开关已在 [vLLM #65217](https://github.com/vllm-project/vllm/pull/65217) 合入。Ascend [#23540](https://github.com/vllm-project/vllm-ascend/pull/23540) 也已合入，修复 K=0 时 DSpark 逐层 KV 保存。 | **沿用社区实现，补 A3 + Mooncake 验证。** 先用 trace 确认现有配置是否已经跳过 draft query，再测 context KV 交接、显存和 D 侧接受率。 |
| **P4 · PCP 先选采样行，再通信** | **未找到直接 PR。** 已合入的 [#8050](https://github.com/vllm-project/vllm-ascend/pull/8050) 做的是先选 **KV cache blocks** 再 all-gather。我们讨论的是采样前的 **hidden states** 回收。 | **PCP4 下可独立做。** 先测 target hidden 和 DSpark aux 各自的通信量，再确定先裁哪一条。 |
| **P5 · A3 BF16 Mega-MHC** | **同一融合边界已有 950 PR。** [#24151](https://github.com/vllm-project/vllm-ascend/pull/24151) **Open**，实现 `HC post → HC pre → RMSNorm`，启用条件面向 Ascend 950。本次未找到 A3 对应 PR。 | **值得做 A3 移植。** 复用其融合边界和回归用例，先跟本地 HC pre/post 做算子 A/B。 |
| **P6 · 省掉 A3 SWA replay gather/rebase** | **未找到直接 PR。** [#21244](https://github.com/vllm-project/vllm-ascend/pull/21244) 已关闭，做的是 replay **可见长度 metadata 复用**。当前 `main` 的 A3 路径仍有 SWA cache 的索引 gather。 [当前源码](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/attention/dsa_v41.py) | **有独立空间。** 先量 gather 在 cache-hit 流量中的耗时，再决定是否改 SparseFlashMLA 的读法。 |
| **P7 · Metadata 和 MoE 中间搬运** | **已有多项。** 950 的 [#24148](https://github.com/vllm-project/vllm-ascend/pull/24148) 是 **Draft**，涉及 Mega Gate 直接写对称缓冲。A3 已合入 [#21885](https://github.com/vllm-project/vllm-ascend/pull/21885) 的 W4A8 GMM1 + SiLU 量化融合，以及 [#23642](https://github.com/vllm-project/vllm-ascend/pull/23642) 的共享专家权重复用。另有 A3 [#22658](https://github.com/vllm-project/vllm-ascend/pull/22658) **Open**，处理 TP 分片共享专家融合。V4.1 的 [#23110](https://github.com/vllm-project/vllm-ascend/pull/23110) 已合入，消除 FULL replay 下重复的 draft metadata 构建。 | **先按现有实现做基线。** P7 范围太宽，等 A3 Prefill trace 指出具体的重复 H2D、分配或搬运，再选切口。 |
| **P8 · Encoder-only P，D 生成首 token** | **已有上游设计讨论。** vLLM [#57738](https://github.com/vllm-project/vllm/issues/57738) 和 [#57383](https://github.com/vllm-project/vllm/issues/57383) 覆盖两种非对称 PD 方案。本次未找到 vLLM-Ascend 上对应 A3 + Mooncake 的实现 PR。 | **以已有 RFC 为设计起点。** 等确认 P 的权重常驻确实限制部署密度，再做协议原型。 |

**按重复开发风险调整后，我建议先做 P1 的小原型，再做 P2；P3 接社区代码验证；算子方向保留 P5 的 A3 移植。** P1 尤其值得先验证，因为社区近似工作已经明确覆盖了 *draft*，而我们从本地源码看到的冗余发生在 *target* 的普通采样路径。

这次核对了公开可检索的 PR、RFC、关联提交和部分 `main` 源码。GitHub 的部分过滤搜索页未能直接读取，所以表里的“未找到”以本次能核实的公开结果为限。



**对，P1～P8 都可以纳入 A3 Prefill 优化路线，但每项的下一步不同。**

| 方向 | 怎么做 |
|---|---|
| **P1 · 跳过中间 chunk 的主模型采样** | **先做。** 这是目前边界最清楚、最容易独立验证的一项。 |
| **P2 · 尾窗输出保持紧凑** | **接着做。** 先省掉全尺寸 scatter 和 final norm 的冗余行，再验证 DSpark 的辅助状态索引。 |
| **P3 · P 侧 DSpark 只产 context KV** | **接社区实现做 A3 + Mooncake 验证。** 已有直接重叠的 RFC 和作者代码。 |
| **P4 · PCP 先选行再通信** | **`PCP4` 时做，可以提前。** `PCP1` 没有这部分通信开销。 |
| **P5 · A3 BF16 Mega-MHC** | **可以做 A3 移植。** 参考 950 PR 的融合边界，先做算子 A/B。 |
| **P6 · 省掉 SWA gather/rebase** | **先量热点。** 如果 cache-hit 流量里这段搬运明显，再改 SparseFlashMLA 的读取。 |
| **P7 · Metadata 和 MoE 搬运** | **只做 trace 确认还存在的冗余。** 已合入的融合和复用计入基线。 |
| **P8 · Encoder-only P** | **可以单独立项。** 需要改 P/D 交接和 D 首步，主要看 P 显存能否转化成副本密度或吞吐。 |

**第一批开发排 P1、P2。** P3 的社区方案可以同时验证。如果生产跑 `PCP4`，把 P4 提到首批；如果想并行推进算子，先起 P5 的 A3 BF16 原型。





https://github.com/vllm-project/vllm-ascend/pull/24334

https://cursor.com/agents/bc-ef182a75-76a5-41a5-b40f-243de445eb26