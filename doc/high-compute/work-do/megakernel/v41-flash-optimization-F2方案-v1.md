[TOC]

# DeepSeek-V4.1-Flash 框架减负方案 v1：F2 槽位映射

本方案落实 [`v41-flash-optimization-priorities.md`](./v41-flash-optimization-priorities.md) 中第（2）类 **F2**：「一次生成需要的槽位，别每次都处理最大尾部」。  
2a 优先 **A3**；2b 覆盖两平台的原始 slot 核，先在 A3 测量；A5 已有 packed 合批，2a 不为 A5 重复记账。只改框架侧槽位生成与坐标转换，不改 V4.1 模型内部算子。

**代码基线（分析日 2026-12-30）**

| 仓 | 提交 | 说明 |
|---|---|---|
| vllm-ascend | [`e9e3d994c`](https://github.com/vllm-project/vllm-ascend/commit/e9e3d994c142d0b1106d828762d10b4f1f93e022) | 当日同步的 `main`；对应发行说明语境 v0.35.0rc1 |
| 上游 vLLM | [`15ed2a49b`](https://github.com/vllm-project/vllm/commit/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034) | `.github/vllm-main-verified.commit` |

三项 **2a / 2b / 2c 独立开关、独立对拍、再叠加**。实施顺序：先阶段 0 测量门，再 2a，再 2b，最后 2c。

本版相对初稿的硬决策：

1. **2a 语义**：与今日 A3 eager **bit-exact**。对齐 #25935 的 `mask_all_padded_rows=False`。禁止把今日 A5 packed 核直接接到 A3。
2. **2b 派发**：只用 CPU 上的 `max_query_len`，热路径禁止 `.item()` / 读设备 `query_start_loc`。
3. **2c 不变量**：dummy 整表 PAD 之后 `H = 0`。默认 A3 开 DSpark，草稿写者协议进入 2c 第一期；协议未完成前 2c 不合入默认路径。

---

## 1. 问题与现状

### 1.1 每步在做什么

目标模型每步 `prepare_attn`：

1. 上游 gather 块表；
2. 插件 `AscendBlockTables.compute_slot_mappings` 发射 Triton，写持久缓冲 `[G, C]` 的原始 flat slot；
3. V4.1 metadata builder `_build_cache_slots` 再把原始 slot 转成算子要用的 `[page, offset]` 与 flat 视图。

符号：

- `G`：KV cache 组数。启动时记录实际 `num_kv_cache_groups`，不要写死。带 DSpark 的默认 A3 常见十余组；INT8 长 KV 会更多；
- `C`：`slot_mappings.shape[1]` = `max_num_batched_tokens`。文档值：A3 单机 **8192**，A3 PD Prefill **8192**，A3 PD Decode **432**。950DT Decode 文档值是 1024，不要和 A3 Decode 混用；
- `T`：真实 `query_start_loc[num_reqs]`；
- `P`：本图 token 档（FULL 时为 padded 容量），也是 builder 的 `req.num_input_tokens`。

返回给调用方的是 `[:, :P]` 切片，但核函数拿到的是底层容量 **`C`**。  
`_build_cache_slots` 写出的坐标长度是 **`P`**，不是真实 `T`。尾部契约按 `P` 对拍。

### 1.2 今日 `main` 上仍未做完的部分

| 子项 | 今日状态 | 关键代码 |
|---|---|---|
| 2a A3 坐标一次写出 | **未做**。A3 `_uses_a5_packed_cache=False`，走 `div/remainder/where/copy_` 张量链；同布局组内复用已有 | `attention/dsa_v41.py` `_build_cache_slots` |
| 2b 短行窄 tile | **未做**。生产路径写死 `TRITON_BLOCK_SIZE=1024` | `ops/triton/block_table/compute_slot_mappings.py` |
| 2c 按脏尾上界清尾 | **未做**。每组末程序仍写 `[T, C)` 为 PAD | 同上 + `worker/v2/block_table.py` |

已有、做 F2 时要复用而不是重做：

- `#25588`：slot 视图 / 组行缓存（只减 host 切片）；
- 同组同布局 `slot:coordinates:c*:b*` 复用；
- 环形 state 组 `uses_slot_mapping=False` 跳过 token slot；
- A5 packed kernel + FULL decode `flush_packed_cache_slot_mappings` 合批；
- INT8 路径 `batch_swa_slot_mapping`（默认 A3 命令通常未开）。

### 1.3 成本画像（相对基线，非跑分）

- **清尾**：逻辑约 `4·G·(C−T)` 字节（int32），不是 `4·G·(P−T)`，也不是额外 G 次 launch。
- **短验证批**：现核已按请求发射，grid 为 `(G, num_reqs+1)`。DSpark 常见 `max_query_len≈6`，每个请求仍占 1024 lane + 窗口 gather。
- **A3 转换**：按 unique `(compress_ratio, storage_block_size)` 桶计。#28933 在相近 serving 上看到每步约 25 次 `_build_cache_slots`，其中约 13 次真正建映射、其余 cache hit。收益按 unique launch 计，不把已有复用算进 2a。
- **异步重叠**：A3 文档命令开了 `--async-scheduling`。#28933 在 910B3 上测到 host 时间下降，但默认 async 下 TPOT 几乎不动。阶段 0 必须同时报 host、device、async 开/关。

---

## 2. 总原则

1. **类型归属**：第（2）类框架减负——V4.1 不需要通用模型兼容路径上的多余工作；不改模型架构与注意力核。
2. **消费者契约**：原始 flat slot 仍由 `BlockTables.slot_mappings` 提供给 DSpark / PCP / 其它读者；2a 只替换坐标转换，不删原始生成。
3. **不可把 `C` 改成 `P`**：上游存在越过请求范围的读者；dummy 也会整表 `fill_(PAD)`。2c 用脏上界，不靠缩短缓冲。
4. **A5 的 2a 不计重复收益**：A5 已合批坐标生成。2b 的 1024 tile 在 A5 上仍然存在，2b 测量包含 A5，但先报 A3。
5. **社区 PR 优先复用**：2a 先对齐已开 PR 的语义与入口，避免再写第二套转换核；合入后按当日 `main` 重对拍。
6. **无新环境变量，无临时 A/B 配置键**：默认由 capability + 运行时守卫派生。测量对照用本地补丁或启动参数里已有的 `--async-scheduling` 开关，不新增生产 `additional_config`。
7. **先测量再改代码**：阶段 0 未完成前，不把任何子项默认打开。

---

## 3. 方案 2a：A3 一次写出需要的槽位坐标

### 3.1 目标与语义选择

对非 PCP 的 V4.1，把 `_build_cache_slots` 里 A3 的 eager 链：

`compressed_slot_mapping → valid → ratio-2 边界/奇偶 → div/rem → where/copy`

收成融合 Triton launch，同时写出长度 **`P = req.num_input_tokens`** 的：

- `[P, 2]` 的 `page/row`（`req.slot_mapping`，供 `scatter_cache_sk`）；
- `[P]` 的 flat（`req.flat_slot_mapping`，供部分写缓存路径）。

原始 `common.slot_mapping` **不动**。

**语义选择（已定）**：2a 与今日 A3 eager **bit-exact**（`rtol=0, atol=0`），覆盖有效行和 `[T, P)` 尾部。

今日两条路径的差别：

| plane | 今日 A3 eager | 今日 A5 packed 核 |
|---|---|---|
| SWA / C1（ratio 1） | 只看 `slot >= 0` | 再加 `tokens < valid_end` |
| C2（ratio 2） | live 上界、奇数 `positions`、完成组 | 同样有 live 上界，且默认对所有 plane 屏蔽尾部 |

#28933 把 ratio 1 的 live 上界写成 intentional graph-safety。本方案不采用该语义。若后续要改成 live-end mask，必须单独立项、重做对拍，不能混进 2a。

因此 **禁止** 在 A3 上直接调用今日的 `build_packed_cache_slot_mapping(...)`。现核无条件：

```python
valid = mask & (tokens < valid_end) & (slots >= 0)
```

这会改掉 SWA/C1 尾部，对拍必失败。

### 3.2 改动点

| 文件 | 改动 |
|---|---|
| `vllm_ascend/attention/dsa_v41.py` | `_build_cache_slots`：A3 走 fused legacy mapper，传入 `mask_all_padded_rows=False`；守卫失败回 eager |
| `vllm_ascend/ops/triton/packed_cache_slot_mapping.py` | 增加 A3 legacy 特化：padding 策略、可选 positions、decode 短 `P` 的 tile；A5 packed 默认行为保持不变 |
| `vllm_ascend/device/hardware_profile.py` | A3 增加 capability `DSV41_FUSED_LEGACY_CACHE_SLOTS`，与 A5 `DSV41_PACKED_CACHE` 分开 |
| `vllm_ascend/ops/triton/docs/dsv41_cache.md` | 写明 A3 非 packed 调用路径与 padding 契约 |
| 测试 | 见 3.5。现成 `test_packed_cache_slot_mapping.py` 默认 `skipif A5`，A3 必须打开 |

#27168 也改 `_build_cache_slots` 的 eager fallback。2a 开工前先看该 PR 是否已合入，避免并行改同一函数。

### 3.3 语义守卫（必须）

A3 fused 路径必须同时满足：

- `device.type == "npu"`；
- 非 PCP（PCP 继续原路）；
- `compress_ratio in (1, 2)`；
- `common.query_start_loc` 可用，且 `0 <= req.num_actual_reqs < query_start_loc.shape[0]`；
- 输出缓冲预分配且地址稳定（FULL graph）；
- 环形 state 组继续跳过。

padding 与 positions：

- **SWA / C1**：`mask_all_padded_rows=False`，有效条件与 eager 相同，只看转换后的 `slot >= 0`。不把 `tokens < valid_end` 加到 ratio 1。
- **C2**：保留 eager 的 live 上界 `min(query_start_loc[num_actual_reqs], num_actual_tokens)`、完成组、以及 `positions` 存在时的奇数位置。`positions is None` 时与今日 eager 一样：不做奇数过滤；融合核若不能表达该分支，回 eager。
- **ratio ≠ 1 的完成组过滤** 与 **C2 的 live 上界** 分开实现，不要绑成一条。
- 今日 A3 eager **没有** `skip_update`。2a 不新增该开关；A5 packed 的 `skip_update` 保持原样。

`compressed_slot_mapping` 在 ratio 不是 1 时就会做完成组过滤。C2 的 storage page 常见为 64，SWA/C1 常见为 128，二者都是 2 的幂。

### 3.4 实施步骤

1. **2a.1 单组融合**  
   扩展 wrapper，而不是复用今日 packed 默认核。A3 命中守卫时调用带 `mask_all_padded_rows=False` 的 legacy 入口，写 `_slot_mapping_2d` / `_flat_slot_mapping` 的 `[:P]` 视图；共享字典键保持 `slot:coordinates:c*:b*`。  
   页大小为 2 的幂时用移位/掩码替代 64 位整除；ratio 2 完成条件用最低位。  
   现核 `_SLOT_BLOCK_SIZE = 256`。A3 单机 `max_num_seqs=32`、DSpark 5 时，验证批大约 `P≈192`，一次 launch 只有 1 个 program。2a.1 必须单列 decode 短 `P` 的 occupancy：在 `{8, 32, 64, 256}` 里按阶段 0 / 微基准选 tile，不预先锁死 #20194 的 8。  
   A3 继续在 ACLGraph 外执行该核；`in_graph=True` 仍仅 A5 packed。

2. **2a.2 可选跨组合批**  
   复用 V2 runner 的 `packed_slot_groups` 队列与 `flush_packed_cache_slot_mappings`。  
   仅 FULL、causal、无 prefill；overlap / capture / 非 contiguous 走逐组。  
   合批键必须带上 padding 策略，A3 legacy 与 A5 packed 分桶，避免 SWA 误继承 packed 的 live 上界。  
   #28933 只做了单组，合批仍要单独做或跟 #25936。

3. **2a.3 INT8 SWA**  
   默认 BF16 路径先不做；若部署开 `int8_swa_bf16`，再把 `_batch_swa_slots` 的 eager 链并进同一套核或保留现有 batch 路径并单独测。

### 3.5 正确性与测量

- 与 eager 链 **bit-exact**：ratio 1/2、`[T, P)` 尾部、C2 未完成对、`positions is None`、图 padding、int32/int64 输入 slot。
- 覆盖旧大批→小批、前缀命中、目标步后立刻 DSpark、PIECEWISE idle-DP 短切片（#29346）。
- UT：`tests/ut/attention/test_dsa_v41_shared_metadata.py` 扩 A3 dispatch 与 eager 回退。
- NPU：把 `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_packed_cache_slot_mapping.py` 的设备门扩到 A3，并加 A3 eager 对拍。
- 指标：unique launch 数、`_build_cache_slots` **host 时间与 device 时间**、decode 短 `P` 的 program 数、A3 Decode TPOT。async 开与关各报一遍。不把 A5 合批率算进来。

### 3.6 与社区 PR 的关系

| 若合入 | 本地 2a 动作 |
|---|---|
| #25935（+ 可选 #25936） | 单组部分直接跟；合批跟 #25936；按当日 `main` 重对拍，并补 A3 实测 |
| #20194 或 #28933 | 可复用入口与移位，但必须补 `mask_all_padded_rows=False` 后再开默认。#20194 的 C2 ring 改动不算 F2 |
| 均未合入 | 按 3.4 自研最小 diff，语义对齐 #25935，避免第二套算法 |

---

## 4. 方案 2b：短行窄 tile 的原始 slot 核

### 4.1 目标

`compute_slot_mappings` 在 **CP=1** 且本步 CPU 侧 `max_query_len` 明确很短（Decode / DSpark 验证，常见 ≤ 8～16）时，不再用 1024 宽 tile + 大窗口 gather。  
长 Prefill、CP>1 仍走现核。

范围是 **两平台**：A3 与 A5 的原始 slot 核今日都是 1024 tile。A5 已合批的是后面的坐标转换，不是这一步。先在 A3 默认配置测量，再决定 A5 是否默认打开。

现核已经按请求发射。2b.1 只缩小每请求的 tile 与 gather 窗口，不改 grid 结构。

### 4.2 改动点

| 文件 | 改动 |
|---|---|
| 上游 / 插件 runner 调用点 | 把 CPU `max_query_len` 传到 `compute_slot_mappings`。今日该函数签名没有这个参数 |
| `vllm_ascend/worker/v2/block_table.py` | 按 CPU `max_query_len` / CP 选择 tile；为新 constexpr 注册 warmup |
| `vllm_ascend/ops/triton/block_table/compute_slot_mappings.py` | 同一核的小 `TRITON_BLOCK_SIZE` 特化 |
| `vllm_ascend/ops/triton/docs/compute_slot_mappings.md` | 记录短行派发条件与 CPU 上界来源 |
| 测试 | 现有 nightly / two_card 的 `test_compute_slot_mapping.py` 扩短 query、跨块边界、`idx=-1` |

`compute_slot_mappings` 今日没有独立 warmup 注册，通常靠 dummy 跑触发编译。新增 tile 后，要么补 warmup，要么保证 dummy 覆盖全部会走到的 constexpr 组合。capture 期间禁止现编译。

### 4.3 派发规则

CPU 上界只允许来自已经在 host 上的值，按优先级：

1. `input_batch.max_query_len`，若它不是 `None`；
2. 否则 `max(scheduler_output.num_scheduled_tokens.values())`；
3. dummy / profile：用 runner 构造 dummy batch 时的 CPU query 长度。拿不到就走 1024 核。

禁止：

- 热路径读设备 `query_start_loc`；
- `tensor.item()` / `.cpu()` 同步。`AscendModelState.prepare_attn` 里已有 `num_scheduled_tokens.max().item()` 回退，发生在 `compute_slot_mappings` **之后**，2b 不能复用这条回退。

走短行核当且仅当：

- `CP_SIZE == 1`；
- CPU 上界存在且 `max_query_len <= SHORT_QUERY_LIMIT`（先用常量 16，不暴露用户旋钮）；
- 对应 tile 变体已 warmup，或 dummy 跑已覆盖。

否则原核。`max_query_len is None` 时走原核。

短行核要求：

- 输出语义与现核一致：manager block 单位、`idx_mapping==-1`→PAD、`slot_mapping_enabled=False`→PAD、返回 `[:, :num_tokens_padded]`；
- 保持按请求发射，只把 tile 从 1024 降到能覆盖短 query 的宽度，避免 6 个有效 token 占满 1024 lane；
- 跨页、tile 贴块边界时窗口仍要覆盖（可缩小窗口公式，不能丢边界项）。

### 4.4 实施步骤

1. **2b.1** 先把 CPU `max_query_len` 传入 `AscendBlockTables.compute_slot_mappings`，再增加 `TRITON_BLOCK_SIZE∈{32,64}` 特化。先不改算法结构。
2. **2b.2** 若 profiling 显示 gather 窗口仍浪费，再做「只读本步涉及页」的短路径；与 2b.1 分开开关。
3. Warmup / dummy 覆盖新特化；capture 期间禁止现编译。

### 4.5 正确性与测量

- 与 1024 核 bit-exact：空请求、跨 127/128/129、多组不同 `block_size`、禁用组、dummy `-1`。
- 派发测试：CPU 上界缺失时必须走 1024 核；短 decode 必须走窄 tile。
- 指标：有效行 / program 数、kernel device 时间、额外 JIT 二进制数；A3 Decode 短批与 Prefill 长批分别报。A5 同样报 kernel 时间，但不和 2a 收益加总。

### 4.6 与社区 PR 的关系

已知相近 PR（#20194 / #25935 / #25936 / #28933 / #27168）**均不修改** `compute_slot_mappings`。  
**2b 必须自研**；合入 2a 相关 PR 后仍要单独做。

---

## 5. 方案 2c：按脏尾上界清尾

### 5.1 目标

末程序不再无条件写满 `[T, C)`。对同一持久缓冲跟踪脏上界 `H`，含义是：

> `[H, C)` 已全部是 PAD；`[0, H)` 可能含非 PAD。

本步只补仍可能脏、且本步消费者可能读到的区间，然后按所有写者更新 `H`。

逻辑少写约 `4·G·max(0, C − max(P, H))` 字节；**不能直接换算成延迟**。若实测清尾占比极低，保留全清。

默认 A3 单机和 PD Decode 都开 DSpark 5。草稿会写共享缓冲，所以 2c 第一期就必须带上草稿协议。只做「无 draft」对照，不能作为默认路径方案。

### 5.2 写者清单（实施前先核对当日代码）

对目标模型默认路径，持久 `block_tables.slot_mappings` 的写者是：

| 写者 | 行为 | 对 `H` 的影响 |
|---|---|---|
| 启动分配 | `torch.zeros`，不是 PAD | 视为未知，先整表 PAD，再 `H = 0` |
| `get_dummy_slot_mappings` | 整表 `fill_(PAD)` | `H = 0` |
| 目标步 `compute_slot_mappings` | `[0, T)` 写真实 slot 或按组写 PAD；`[T, clear_end)` 写 PAD | 见 5.3 |
| DSpark / DFlash `prepare_dflash_inputs` | 上游把 `query_slot_mapping` 绑到 `self.block_tables.slot_mappings[gid]`，并按 `max_num_tokens` 填尾 | 非 PAD 写入抬高 `H`；只写 PAD 的尾巴不抬高 `H` |
| PCP `out=` | 写 gathered / global 自有缓冲 | 该缓冲单独记账；未完成协议前全清 |
| 其它 `slot_mappings[gid] = ...` 或未知外写 | 未证明 | `H = C`，本步全清 |

DSpark `set_attn` 与目标共享同一 `block_tables`。草稿 `_context_slot_mappings` 是另一块缓冲，不纳入目标 `H`。  
实施 2c 前用一次指针对比确认：`query_slot_mapping.data_ptr() == block_tables.slot_mappings[gid].data_ptr()`。对不上就停，先改协议。

### 5.3 不变量与更新规则

`H` 只升不降，除非发生整表 PAD。

1. **启动或 dummy 之后**：整表 PAD，**`H = 0`**。  
   dummy 后若把 `H` 留在 `C`，下一步仍会清满 `[T, C)`，优化不会生效。
2. **本步目标核**：  
   `clear_end = max(P, H)`，清 `[T, clear_end)` 为 PAD。  
   核参数 `max_num_tokens` 仍传 `C`。禁止改成 `P`。
3. **本步目标核结束后**：`H = T`。  
   因为 `[0, T)` 可能含真实 slot，`[T, C)` 在 `clear_end >= T` 且旧不变量成立时已是 PAD。
4. **草稿随后写入同一缓冲**：  
   设草稿非 PAD 写入的最大下标为 `D-1`，则 `H = max(H, D)`。  
   草稿若把 `[D, C)` 写成 PAD，不把 `H` 抬到 `C`。
5. **证不出写者集合**：`clear_end = C`，本步结束后 `H = C`。下一步继续全清，直到再次整表 PAD。

下列情况强制 `clear_end = C` 且随后 `H = C`：

- 传入 `out=`；
- 跨流、恢复、capture；
- 草稿刚写过共享 `slot_mappings` 且没有回报 `D`；
- 任何未知外写。

### 5.4 改动点

| 文件 | 改动 |
|---|---|
| `vllm_ascend/worker/v2/block_table.py` | 每块持久缓冲维护 `H`；dummy 后置 0；把 `clear_end` 传给核 |
| `vllm_ascend/ops/triton/block_table/compute_slot_mappings.py` | 末程序循环上界改为 `clear_end`（默认仍为 `C`） |
| DSpark / DFlash 准备路径 | 写共享 `slot_mappings[gid]` 后回报非 PAD 上界 `D` |
| PCP manager | 第一期继续全清 |
| 测试 | 大批→小批→升档、目标→DSpark→下一目标、dummy 整表 PAD、`out=`、指针 alias |

### 5.5 实施步骤

1. **2c.0 写者核对**：列出当日所有写 `slot_mappings` 的路径，做指针 alias 确认。未完成则 2c 停工。
2. **2c.1 目标 + 默认 DSpark**：在非 PCP、无 `out=` 路径上启用 `H`，同时接入草稿回报。无 draft 对照只用于测量，不作为默认开关条件。
3. **2c.2 PCP**：gathered / global 缓冲单独做；默认 PCP 继续全清直到协议完整。

2c 与 2a/2b 正交，可独立回退。阶段 0 若显示清尾几乎不占步时，2c 整项不做。

### 5.6 正确性与测量

- 整块缓冲对拍（含调用方看不见的尾部）；
- dummy 之后下一步即使 `T` 很小，`[T, C)` 也必须是 PAD，且允许 `H` 从 0 开始只清到 `P`；
- 旧大批 → 小批 → 升档；目标 → DSpark → 下一目标；
- 指标：清尾写入字节、末 program 循环次数、清尾 device 时间、Decode 步时。清尾占比过小则默认关优化、保留安全全清。

### 5.7 与社区 PR 的关系

无社区 PR 覆盖 2c。**整项自研**。

---

## 6. 落地顺序与开关

```text
阶段 0  测量门（见第 7 节）。未过门的子项不进入默认打开
阶段 1  2a.1 单组融合（A3，bit-exact，legacy padding，decode tile 实测）
阶段 2  2a.2 可选 FULL decode 合批（对齐 #25936）
阶段 3  2b.1 CPU max_query_len + 短行 tile + warmup；A3 先测，A5 另报
阶段 4  2c.0 写者核对 → 2c.1 目标+DSpark；PCP 留 2c.2
```

开关：

- 2a：A3 capability `DSV41_FUSED_LEGACY_CACHE_SLOTS`，运行时再加 3.3 守卫；
- 2b / 2c：启动期按模型与 CP 派生，不新增用户旋钮；
- 测量对照：本地关闭对应路径，或开关已有 `--async-scheduling`。不新增临时 `additional_config`。

---

## 7. 验证计划

### 7.1 阶段 0 测量门

在改代码前，用 A3 默认配置采集基线。配置至少包括：

- A3 单机：DP4/TP4、DSpark 5、`FULL_DECODE_ONLY`、`max-num-batched-tokens 8192`、`--async-scheduling`；
- 同一配置关闭 async，作对照；
- A3 PD Decode：`max-num-batched-tokens 432`、DSpark 5。

每步按 rank 记录，循环内不加设备同步：

| 子项 | 必报 | 过门条件 |
|---|---|---|
| 2a | unique launch 数、`_build_cache_slots` host 与 device 时间、async 开/关的 TPOT | host 或 device 至少一项落在可见临界路径；只看到 host 下降、async 下 TPOT 不动，则 2a 仍可做，但默认打开要以 device / 关 async 的步时为准，并在方案记录里写明 |
| 2b | `compute_slot_mappings` device 时间、有效行/program 数 | kernel 时间可测且短批占比高；否则 2b 降级 |
| 2c | 清尾写入字节、清尾 device 时间占步时比例 | 清尾时间占比过小则 2c 不做 |

无 NPU 数字前，不把逻辑字节当收益。910B3 上 #28933 的 host 数字只作参考，A3 必须重测。

### 7.2 正确性

1. **离线等价**：固定 `SchedulerOutput` / 合成 batch，2a、2b、2c 各自对原版，再 2a+2b、全开。
2. **形状**：127/128/129、C2 仅完成组、空请求、`idx=-1`、禁用组、FULL padding 到 `P`、PIECEWISE idle-DP 短切片。
3. **流程**：目标 → DSpark → 下一目标；前缀命中；旧大批→小批→升档；dummy 整表 PAD 后的下一步。
4. **2a 对拍范围**：`[0, P)` 全长，含尾部。不得只比对有效 `T` 行。

### 7.3 端到端与回归

- 端到端：上述 A3 单机与 A3 PD Decode；报 TPOT / 净输出 token/s，以及拆步 host/device 时间。
- 回归：
  - `tests/ut/worker/v2/test_v2_block_table.py`
  - `tests/ut/attention/test_dsa_v41_shared_metadata.py`
  - `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compute_slot_mapping.py`
  - `tests/e2e/pull_request/two_card/ops/triton/test_compute_slot_mapping.py`
  - `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_packed_cache_slot_mapping.py`（扩 A3）

准确性或尾延迟变差、快路几乎不命中、只见 Python 变快而无端到端改进 → 默认关闭对应子项。

---

## 8. 风险与非目标

**风险**

- 把今日 packed 核直接接到 A3，SWA/C1 尾部与 eager 不一致；
- 2a 只融合、不改 decode tile，短 `P` 仍只有 1 个 program；
- 2b 为取 `max_query_len` 读设备，打断 async；
- 2c dummy 后 `H` 处理错误，或漏记 DSpark 对共享 `slot_mappings[gid]` 的写入；
- 短行 JIT 特化在 capture 中触发编译；
- 社区 PR 与当日 `main`（replay view、`packed_slot_groups`）冲突，需变基而非 cherry-pick 旧头；
- #27168 与 2a 同时改 `_build_cache_slots`。

**非目标**

- 不把 A3 SWA/C1 改成 A5 / #28933 的 live-end mask；
- 不删 gather 的脏行清理与滑窗失效块；
- 不把 F1 注意力组计划、F3 DSpark 输入模板并进本方案；
- 不把 #20194 的 C2 ring 优化算进 F2；
- 不修改 V4.1 模型层内注意力 / MoE / Engram 算法；
- 不为「只服务一个模型」删除其它模型注册或加载校验。

---

## 9. 参考

### 9.1 本仓库分析文档

- [`v41-flash-optimization-priorities.md`](./v41-flash-optimization-priorities.md) — F2 条目与排序依据  
- [`20261225_dsv41_框架减负.md`](./20261225_dsv41_框架减负.md) — 任务背景与 v0.35.0rc1 基线说明  

### 9.2 社区相关 PR（槽位 / 坐标）

状态核对时间：2026-12-30 晚间。

| PR | 状态（2026-12-30） | 与 F2 关系 |
|---|---|---|
| [#20194](https://github.com/vllm-project/vllm-ascend/pull/20194) Speed up packed-cache slot mapping and C2 ring on A2/A3 | open，`merge-conflicts`，12 月 12 日后未更新 | **2a 单组**：开 A2/A3 走 packed mapper + 移位 + 更小 tile；**不做** 2b/2c；默认 packed padding 与 A3 eager 不一致；C2 ring 超出 F2 |
| [#25935](https://github.com/vllm-project/vllm-ascend/pull/25935) Fuse non-packed cache slot coordinates on A3 | open，`merge-conflicts`，12 月 16 日后未更新 | **2a 单组（本方案语义基准）**：`DSV41_FUSED_LEGACY_CACHE_SLOTS` + `mask_all_padded_rows=False` |
| [#25936](https://github.com/vllm-project/vllm-ascend/pull/25936) Batch A3 non-packed KV slot updates on V2 decode | open，**draft**，`merge-conflicts`，依赖 #25935 | **2a 合批**：FULL decode 跨组；合批键区分 padding 策略；**不做** 2b/2c |
| [#28933](https://github.com/vllm-project/vllm-ascend/pull/28933) Enable single-launch packed_cache_slot_mapping on non-A5 | open；12 月 30 日已 rebase，`merge-conflicts` 已去掉；`ci-gate` 仍待 precision / CODEOWNERS | **2a 单组** 另一实现。ratio 1 额外 live-end mask，与本方案 bit-exact 目标不同。910B3 有 host 数字，A3 未测。不合批 |
| [#29346](https://github.com/vllm-project/vllm-ascend/pull/29346) Handle short slot_mapping slices | open，12 月 29 日 | **正确性**：短切片 / idle-DP；2a 实现时必须兼容 |
| [#27168](https://github.com/vllm-project/vllm-ascend/pull/27168) Cache sentinel tensors and config reads in DSA V4.1 metadata builder | open，12 月 28 日 | **同文件竞争**：优化 eager fallback，不替代 2a。2a 需按其合入状态 rebase |
| [#20291](https://github.com/vllm-project/vllm-ascend/pull/20291) Fuse DSA V4.1 slot-mapping 2D/flat | **closed** | 作者确认与 #20194 同点优化，以 #20194 为超集 |
| [#25662](https://github.com/vllm-project/vllm-ascend/pull/25662) Batch packed-cache slot mappings in decode replay | **已合入** | A5 合批现状；2a 合批应对齐其队列模型 |
| [#25588](https://github.com/vllm-project/vllm-ascend/pull/25588) Streamline decode attention metadata preparation | **已合入** | 视图缓存；F2 设备路径仍独立 |

结论：**即使 #20194 与 #25936（含 #25935）全部合入，也只覆盖 2a 的部分或全部；2b、2c 仍须本方案落地。**  
#25935 合入后，2a 仍要按当日 `main` 重对拍，并补 A3 实测与 decode tile。  
#28933 即使合入，也还要改 padding 契约，才能达到本方案的 bit-exact 目标。

### 9.3 关键源码入口（基线 `e9e3d994c`）

- `vllm_ascend/worker/v2/block_table.py` — `AscendBlockTables.compute_slot_mappings`  
- `vllm_ascend/ops/triton/block_table/compute_slot_mappings.py` — 原始 slot 核与清尾  
- `vllm_ascend/attention/dsa_v41.py` — `_build_cache_slots` / `_batch_swa_slots`  
- `vllm_ascend/ops/triton/packed_cache_slot_mapping.py` — 坐标融合与 A5 合批 flush  
- `vllm_ascend/patch/worker/patch_block_table.py` — 替换上游 `BlockTables`  
- 上游 `vllm/v1/worker/gpu/model_runner.py` — `prepare_attn` gather + compute_slot_mappings；CPU `max_query_len`  
- 上游 `vllm/v1/worker/gpu/block_table.py` — `get_dummy_slot_mappings` 整表 PAD 契约  
- 上游 `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` — 草稿把 query slot 写入共享 `block_tables.slot_mappings[gid]`  

### 9.4 部署参考

- [DeepSeek-V4.1-Flash 教程](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)（A3 单机 8192 / PD Prefill 8192 / PD Decode 432、DSpark、`FULL_DECODE_ONLY`、`--async-scheduling`）  
- vLLM-Ascend [v0.35.0rc1 Release Notes](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.35.0rc1)  
