---
cursor:
  subagentId: "bc-ef182a75-76a5-41a5-b40f-243de445eb26"
---

# A3 V4.1 Flash Prefill：P1~P8 之外的优化点

基线：`docs/source/tutorials/models/DeepSeek-V4.1-Flash.md` §5.2.1.2
（DP16/TP1/PCP1、`--enforce-eager`、`--swa-bounded-replay`、`--enable-prefix-caching`、
`--max-num-batched-tokens 8192`、`--max-model-len 1048576`、MRV2、W4A8、block-size 128、
`MooncakeConnectorV2` `kv_producer`、`--enable-eplb` + STAIR `step_interval:128`、
`enable_fused_mc2:3`、`engram-config {"cpu_offload":true,"dp_shared_memory":true}`）。

所有代码位置均来自本仓当前 `main`。**无任何 NPU 实测数据**：本环境无硬件，性能数字只引用社区 PR
自述。社区状态截至 2026-12-02。

---

## A 类：社区已有 PR，不要重做，复现 / 推动 / A-B 即可

### N1. A3 上 `topk_lengths` 是"写了没人读"的死工作 —— 已有 #22328

**代码依据**

| 环节 | 位置 | 事实 |
| --- | --- | --- |
| 分配 | `vllm_ascend/models/deepseek_v41/model.py:1329-1331` | `topk_lengths = torch.zeros_like(candidate_lengths)`，无条件分配 `[max_num_batched_tokens, 1]` |
| 传入 | `vllm_ascend/attention/dsa_v41.py:714` | 每个 index-source 层都传 `topk_lengths=shared.topk_lengths[:num_tokens]` |
| 写入 | `vllm_ascend/models/deepseek_v41/indexer.py:370-375` | `prepare_indexer_indices(..., lengths_output=topk_lengths)` |
| 唯一真消费者 | `vllm_ascend/attention/dsa_v41.py:730-741` | `backend.qsmla(..., compressed_lengths=...)`，仅在 `packed_cache_ops is not None`（A5 packed cache）时 |
| A3 分支 | `vllm_ascend/device/device_op.py:196-198` | A3 `get_dsv41_packed_cache_ops()` 返回 `None` → `compressed_lengths` 永不从 `topk_lengths` 取 |
| 其余引用 | `model.py:724`（PP transport，PP>1）、`decoder_replay_layers.py:206,234`（replay 行缓冲 / PP>1 输出缓冲） | §5.2.1.2 是 PP1、PCP1，都不触发 |

**量级（纯算术，非实测）**

`prepare_indexer_indices.py:20` `_FUSED_LENGTHS_MAX_ELEMENTS = 1024 * 512 = 524_288`。
T=8192、`index_topk=512` → `reduction_cols = 512` → `8192 * 512 = 4_194_304 > 524_288`
→ `write_lengths = False`（`:265`）→ 走 `:294-301` 的独立
`torch.sum(output >= 0, dim=-1, out=lengths_output)`，对 `[8192, 512]` INT32（16 MiB）整读一遍。
index-source 层 8 个（`index_source_layer_ids` 典型 `[2,8,14,20,24,28,32,36]`）
→ 每个 8192-token chunk 约 **128 MiB 无效读 + 8 次额外 kernel launch**，产物在 A3/PP1 下无人读。
把 `lengths_output` 传 `None` 时，kernel 拿 `lengths=output`、`WRITE_LENGTHS=False`，且不跑 `torch.sum`，
两份开销同时消失。

**社区**：[#22328](https://github.com/vllm-project/vllm-ascend/pull/22328)
`[Performance] Skip unused Top-K lengths in DeepSeek V4.1 attention`，OPEN，+16/-7，
只动 `vllm_ascend/attention/dsa_v41.py` + UT。创建 2026-11-18，**此后无更新**。
自述 910B2C 实测：8188 行 / ratio 1 时 prepare 段 1673.47 → 1479.44 µs（**-11.6%**），
4104 行 -14.2%，12 行 -2.3%。

**动作**：A3 上复测 #22328，或在其基础上续推。**不要另开 PR。**

---

### N2. A3 index-K 发布链（Wk→Norm→RoPE→量化→双 scatter）未融合 —— 已有 #21526

**代码依据**：`vllm_ascend/models/deepseek_v41/indexer.py:149-168`，每个 KV-source 层：
`wk` → `k_norm` → partial RoPE → `torch_npu.npu_dynamic_quant` → `npu_scatter_nd_update_sk` ×2（K + scale）。
A5 有融合对应物 `write_index_cache` / `kv_compress_epilog_v2`
（`models/deepseek_v41/mixed_quant_attention.py:296-329`），A3 因 `DSV41_PACKED_CACHE` 不在
`_A3_CAPABILITIES`（`device/hardware_profile.py:541`）拿不到。

**社区**：[#21526](https://github.com/vllm-project/vllm-ascend/pull/21526)
`[Performance][Kernel] Fuse DeepSeek-V4.1 indexer prologue on Ascend A2/A3`，OPEN，+1136/-17，
新增 AscendC `FusedIndexerPrologue`（BF16 Wk 投影 + FP32 累加 RMSNorm + 末 64 维交错 partial RoPE +
逐 token INT8 动态量化 + 直写 strided 分页 INT8 key / FP16 scale 缓存），单次 mixed AIC/AIV launch。
自述数据是 **910B（A2）8 卡**：concurrency 6 时 TTFT +0.26%（反向），concurrency 15 时 TTFT -0.61%。
即 **A2 上 TTFT 基本没动**，A3 收益未知。

相关：[#23859](https://github.com/vllm-project/vllm-ascend/pull/23859)（A2/A3 indexer quant+scale 按
stream role 融合，OPEN）；[#21220](https://github.com/vllm-project/vllm-ascend/pull/21220)
（A3 LI 量化 + cache-write 融合，**CLOSED**）。

**动作**：若要推 A3，先用 #21526 在 A3 实测 —— A2 数据不支持"必赚"。

---

### N3. A3 MLA prologue 未融合 —— 已有 #22569（draft）

**代码依据**：`vllm_ascend/attention/dsa_v41.py:459-477` 现状是
`wq_a` → `q_norm` → `wq_b` → unflatten；`wkv` → `kv_norm` → `apply_partial_rotary_inplace` → SWA scatter；
Q partial RoPE。全部独立调用，A3 没有任何融合入口（`indexer_prologue_qw` 要 A5 packed cache，
`indexer.py:95-103`；`GRAPH_QKV_NORM_ROPE_FUSION` 虽在 A3 能力表里
`hardware_profile.py:145-147,398`，但 QKV 切分布局不同，**未接入 `AscendDSAV41Impl`**）。

**社区**：[#22569](https://github.com/vllm-project/vllm-ascend/pull/22569)
`[Performance] Fuse the DeepSeek-V4.1 MLA prologue on Atlas A3`，OPEN 但 **draft**，+2023/-15，
带 CATLASS v1.6.3 子模块。scope 明确写死 Atlas A3 + DeepSeek-V4.1-Flash，
**eager 且含 prefill 的 batch 自动派发 `dsv41_mla_prolog_no_cache`** —— 正好是 §5.2.1.2 的形态。
前身 [#22431](https://github.com/vllm-project/vllm-ascend/pull/22431) 已 CLOSED（release 分支）。

**判断**：attention 侧 A3 prefill 最大的一块未落地融合，但依赖 CATLASS 子模块 + AscendC 算子，
接入成本远高于 P5。属于"盯着它合入"而不是"自己再写一版"。

---

### N4. 开双流前必须带上 #23464（否则 aux stream 吃满 AIV 反而变慢）

§5.2.1.2 **没有开** `multistream_dsv4_dsa_overlap`，所以 `dsa_v41.py:555-612` 的双流 QKV 路径当前不走。
如果要开，[#23464](https://github.com/vllm-project/vllm-ascend/pull/23464)
（OPEN，更新到 11-30）给出的 910C/A3 profiler 结论是：aux stream 上 SWA 准备
（`kv_norm` + `apply_partial_rotary_inplace` + `scatter_cache_sk`）不设 AIV 核预算会占满 40/40 AIV，
main stream 的 `wq_b` MatMulV2 被 STARS 队列拖慢 **+66%~+99%**（19.2 → 38.2 µs/层）。
且 Triton kernel 绕过 `torch_npu.npu.set_stream_limit`，必须显式 cap launch grid。

**动作**：这条是"前置依赖"而非独立优化项。

---

## B 类：代码里已有、当前 A3 Prefill 配置没开 —— 零开发，纯 A/B

### N5. `multistream_engram_overlap` 在 A3 默认关

| 事实 | 位置 |
| --- | --- |
| 默认值仅在 `DeviceAdaptorFamily.FP8_OPTIMIZED`（A5）为 True | `vllm_ascend/ascend_config.py:672-679` |
| A3 是 `DeviceAdaptorFamily.STANDARD` | `vllm_ascend/device/hardware_profile.py:467` |
| §5.2.1.2 prefill additional-config 未设该键 | `DeepSeek-V4.1-Flash.md:1115-1122` |
| 于是 `prepare_engram` 同步跑在主流上 | `models/deepseek_v41/model.py:1945-1947` |
| eager 机制上允许 overlap（放行 `CUDAGraphMode.NONE`） | `model.py:1728-1738` |

**被挡住的开销有多大**：`cpu_offload: true` 下表在 host（registered/UVA），没有 device 侧表缓存；
每步对 **chunk 内每 token × 每本地 head** 跑一次 Triton host-UVA gather+dequant
（`ops/triton/engram_lookup.py:109-164`，`models/deepseek_v41/engram/npu.py:266-276`，
`rows = tokens * local_heads`）。T=8192、`dp_shared_memory` 下每 rank 持全部 24 个 hash 列
→ 单层约 **19.7 万行**从主机内存读，层 1 和 14 各一次。这段目前整体串在主流上。

**动作**：prefill additional-config 加 `multistream_engram_overlap: true`，直接 A/B。
这是本轮里**成本最低**的一项。

### N6. #22785 的 host-UVA grid-stride + AIV 预算只做了 A2，A3 空缺

[#22785](https://github.com/vllm-project/vllm-ascend/pull/22785)
`[Performance][Engram] Cap the Host-UVA lookup grid on Atlas A2 prefill`（OPEN）给 host-UVA Engram
lookup 加了可选的 vector-core 预算 + grid-stride kernel，触发条件是
"eager、prefill-only batch、无 KV transfer 配置的混部 或 **专用 P/D producer**" ——
与 §5.2.1.2 的 A3 Prefill 形态完全吻合，但 PR scope 写死 A2。

**注意耦合**：#22785 自述"model applies it when lookup preparation runs on the existing auxiliary
stream"，即它依赖辅流路径 → 在 A3 上必须先做 N5。两者是一个包。

**这是本轮唯一一个"没人占、方向明确"的开发项。**

### N7. Mooncake 走 pull 非 layerwise，128K prompt 只在结束时交接一次

| 事实 | 位置 |
| --- | --- |
| `use_layerwise` 缺省 → `MooncakePullConnector` | `distributed/kv_transfer/kv_p2p/mooncake/connector.py:327-349` |
| pull facade 的 `save_kv_layer` / `wait_for_save` 是显式 no-op | `connector.py:221-234` |
| producer 的 `start_load_kv` 只在 `is_kv_consumer` 时入队 | `mooncake/pull_worker.py:1606-1622` |
| 只在 `request_finished` 且 `FINISHED_LENGTH_CAPPED` 时暴露 `remote_block_ids` | `mooncake/pull_scheduler.py:665-700` |
| block 一直租到 `DONE_RECVING_MSG` 或租约过期 | `pull_scheduler.py:95-98, 189-191, 202-222` |
| `MooncakeConnectorV2` 本身支持 `use_layerwise: true` → `MooncakePushConnector` 逐层 push | `connector.py:275-314, 343-344`；`push_worker.py:910-981` |

**结论**：128K → 16×8192 的分块 prefill，**每块结束后什么都不发**，只在整个请求完成后交接一次。

**它不降 TTFT**（前向本来就不等 RDMA，`wait_for_save` 是空的），它降的是两样东西：
① P→D 衔接时延；② **P 侧 KV block 占用** —— 算完之后 block 仍被租住，直接压 P 的并发上限。

**社区**：[#24007](https://github.com/vllm-project/vllm-ascend/pull/24007) 是 DeepSeek **V4**（非 V4.1）；
[#21301](https://github.com/vllm-project/vllm-ascend/pull/21301) 通用 Mooncake layerwise offload；
[#23121](https://github.com/vllm-project/vllm-ascend/pull/23121) layerwise DSA prefill 只 gather
TopK 选中的 Main-KV 行。**V4.1 Flash + A3 的 layerwise 没有人做。**
另有 [#20192](https://github.com/vllm-project/vllm-ascend/pull/20192)（给 MooncakeConnectorV2 加心跳租约）
和 [#19282](https://github.com/vllm-project/vllm-ascend/pull/19282)（校验 producer 在 KV 读完前不释放）
在处理租约侧。

---

## C 类：没人碰，但要先量化再决定

### N8. Prefill 节点上的 EPLB 开销

**记录本身不是问题**：`routed_experts.py:631-649` → `eplb_state.py:135-211` →
`ops/triton/eplb.py:149-199`，device 侧 Triton 累加，`record_load` 内**无 D2H**。

**问题在 rearrange**。Ascend 强制 async（`platform.py:1341-1347`），但前台仍有：

1. `collect_global_load_stats`：CPU inclusion mask reduce + **load tensor 的 device `all_reduce`**
   （`eplb_state.py:769-811, 750-767`）
2. commit 阶段 `_move_changed_layer_to_workspace` → `move_from_buffer` + 路由表刷新
   （`patch_eplb.py:761-785, 846-884`）
3. 跨 rank 就绪性可能 `previous_work.wait()` 在**推理线程**上（`eplb_state.py:943-966`）

EP16 下任何一个 rank 卡住就是全局同步点。

**配置面**：教程 prefill 用 `step_interval: 128`，这是 benchmark 取值；
`docs/source/user_guide/feature_guide/expert_parallelism_load_balancer.md:105` 说明它是重排尝试间隔。
128 意味着重排尝试频率比生产建议高一个数量级。

**另外两条事实**：Ascend EPLB 里**没有** `kv_role`/`kv_producer` 短路
（`worker/v2/eplb.py` / `ops/fused_moe/eplb_state.py` 内无 producer 分支）；
`load_collection_phase` 默认 `"all"`（`ascend_config.py:298`），prefill 每个采样步都记录。

**社区相关但不重合**：[#9061](https://github.com/vllm-project/vllm-ascend/pull/9061)
（PD 混部区分 prefill/decode 热度）、[#16800](https://github.com/vllm-project/vllm-ascend/pull/16800)
（EPLB 前置 workload 筛查）。

**动作**：先做 `step_interval` 128 vs 1024 vs 3000 的 A/B，再谈改代码。

### N9. Prefill RoPE 每 chunk 重建（低优先）

`dsa_v41.py:1272`：prefill（`num_prefills != 0`）走 `use_cache=False`，
落到 `ops/rope_dsv4.py:184-186` 的 `full_rope_cos[pos_tensor]` 高级索引新分配，
而非 decode 路径的 `torch.gather(..., out=buf_cos)` 常驻 buffer。
**但**它按 chunk 缓存在 `common_v41_batch_metadata["rope"]`（`dsa_v41.py:1270-1273`），40 层只算一次，
量级有限。列为低优先。

---

## D 类：勘察时被证伪 —— 别浪费时间

### `pad_sparse_indices` 不是拷贝

`dsa_v41.py:349-353`：`shared.topk_indices` 宽度本就是 `index_topk`（`model.py:1247-1254` 分配
`[max_num_batched_tokens, index_topk]`），`pad_sparse_indices(compressed_indices, index_topk)`
不触发 `F.pad`；`unsqueeze(1).contiguous().int()` 在连续 INT32 上全是 no-op。

### `candidate_lengths` 在 A3 上**是被读的**，不要跟 `topk_lengths` 一起删

`models/deepseek_v41/indexer.py:336`：
`candidate_block_length = candidate_lengths if uses_candidate_filter else None`，
随后作为 `candidate_block_length=` 传给 `npu_quant_lightning_indexer_v3`（`indexer.py:351-367`）。
只有 `topk_lengths` 在 A3/PP1 下是死的。

### P6（SWA gather/rebase）的结论在本轮再次被独立确认

Engram 的 `EngramModelState._initialize_decoder_replay` 置 `decoder_replay = None`
（`engram/model_state.py:84-87`），只通过 common metadata 传 `replay_start`
（`attention/default.py:56-64`），喂的是 `ori_topk_length` 的 band clamp，
而不是 `replay_block_table`。gather 路径在 MRV2 + Engram 下不可达 —— **P6 维持撤回。**

---

## 与 P1~P8 的交叠（顺手核到的，供对账）

| 原项 | 社区现状 |
| --- | --- |
| P1 中间 chunk 跳过 LM head / 采样 | [#24188](https://github.com/vllm-project/vllm-ascend/pull/24188) `[Feature][MRV2] Skip target sampling for non-final DeepSeek V4.1 Flash prefill`（OPEN）**高度重合** |
| P2 紧凑 decoder 尾窗输出 | [#24255](https://github.com/vllm-project/vllm-ascend/pull/24255) `[Performance][PCP] Gather compact DeepSeek V4.1 sampling rows on A3`（OPEN）相关 |
| P3 P 侧 DSpark 只留 context KV | [#22892](https://github.com/vllm-project/vllm-ascend/pull/22892) `Support prefill_context_kv_only for DFlash-family P/D prefill`（OPEN）**高度重合** |
| P5 mHC 边界融合 | 已实现，upstream [#24334](https://github.com/vllm-project/vllm-ascend/pull/24334) |
| P7 MoE 中间拷贝 | [#24290](https://github.com/vllm-project/vllm-ascend/pull/24290)（A2/A3 MegaMoE 仅 decode）、[#22511](https://github.com/vllm-project/vllm-ascend/pull/22511)（A2 prefill MegaMoE） |

另注意 [#24093](https://github.com/vllm-project/vllm-ascend/pull/24093)
`[Doc] Document DeepSeek V4.1 Flash peak-performance configurations`（OPEN）——
若合入，§5.2.1.2 基线本身可能变，所有 A/B 应以它为准重做一遍对照。

---

## 建议顺序

1. **N5**（加一个 config 键跑 A/B）—— 零成本，先做。
2. **N1 / #22328** —— 已有 +16/-7 的现成补丁且带 -11.6% 自测数据，A3 复测即可。
3. **N8** —— `step_interval` A/B，零成本。
4. **N7** —— V4.1 + A3 layerwise 无人认领，但属于 P/D 衔接与 P 侧容量，不是 TTFT。
5. **N6** —— 唯一方向明确的新开发项，但要先有 N5。
6. **N3 / #22569** —— 盯合入，不自研。
