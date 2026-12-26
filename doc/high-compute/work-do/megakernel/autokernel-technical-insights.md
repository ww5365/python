# AutoKernel DeepSeek-V4.1-Flash 4P+4D 技术洞察

分析对象：`ww5365/autokernel-deepseek-v4.1-flash-4p4d`，分支 `br01`，提交 `4aaa869`（Initial release）。本文结论来自仓库内 README、硬件说明、调度与交接实现、内核启动配置、主机集成代码，以及归档的 `results/`。性能数字仅引用仓库已给出的归档结果，未做新的实测。

---

## 1. 仓库是什么

这是一套面向 **DeepSeek-V4.1-Flash-1017** 的单机推理实现：一台服务器上的 **8 张 NVIDIA B200** 或 **8 张昇腾 950DT**，按 **4 张预填充（4P）+ 4 张解码（4D）** 拆开。四张卡处理新 prompt，另外四张卡继续为已有请求生成 token。交接发生在 YoCo 边界层；以 8K 输入为例，预填充组传送 KV 缓存、滑动窗口状态和最后 140 个 token 的激活，解码组用这 140 个 token 完成剩余预填充，之后每步解码跑完整模型。

仓库本身是 DeepSeek DeepInfer 的双平台分叉，而不是单一引擎：

- `/workspace/b200/`：基于 `deepseek-ai/DeepInfer@cdd32f0`，Linux amd64，CUDA。
- `/workspace/dt950/`：基于 `deepseek-ai/DeepInfer@68f0edbe`，Linux aarch64，CANN / torch_npu。
- 根目录 `/workspace/README.md`、`/workspace/README.zh-CN.md` 给出总览、归档性能和 Docker 启动方式。
- `/workspace/NOTICE` 写明两条基线提交与 Apache 2.0。

代码主体仍是 DeepInfer 的引擎、MoE、MLA、Engram、DFlash 投机解码和 TileLang 算子库。本仓库新增或明显改写的部分集中在：

- 4P+4D 进程编排与交接：`b200/deepinfer/disagg/`、`dt950/deepinfer/disagg/`
- 压测 worker：`b200/benchmarks/_b200_worker.py`、`dt950/benchmarks/_dt950_worker.py`
- 平台专用 Engram / 投影 / 投机路径
- 归档结果与微基准

没有加速卡时，`./images/build.sh cpu` 只测调度器并生成压测计划，跳过真实推理（根 README）。

---

## 2. 架构

### 2.1 部署拓扑

两套实现都把 8 卡切成两个独立的 4 卡组，组内 `EP=4`、`CP=1`、`data_parallel_size=4`。跨阶段交接是 4 条一对一通道：设备 `0→4`、`1→5`、`2→6`、`3→7`。

| 角色 | B200 | 950DT |
| --- | --- | --- |
| 4P | GPU 0–3，Socket 0 | NPU 0–3，NUMA 3 |
| 4D | GPU 4–7，Socket 1 | NPU 4–7，NUMA 1 |
| 互联 | NVLink 5.0 / NVSwitch 全互联 | 单层灵衢 `1DMESH` Unified Bus |

来源：`/workspace/b200/docs/HARDWARE.md`、`/workspace/dt950/docs/HARDWARE.md`。

4P 进程设置 `DEVICE_OFFSET=0`、`DEEPINFER_PRODUCER_ONLY_PREFILL=1`；4D 设置 `DEVICE_OFFSET=4`。两侧各自 `WORLD_SIZE=1` 启动独立 LLM 引擎，再用多进程队列交换 IPC/HCCL 句柄和请求元数据。见 `b200/benchmarks/_b200_worker.py` 的 `_disagg_4p_worker` / `_disagg_4d_worker`，以及 `dt950/benchmarks/_dt950_worker.py` 的同名函数。

### 2.2 YoCo 切分：为什么交接可以只传 140 token

YoCo 由配置里的 `n_prefill_layer` 决定：`compress_ratios` 中第一个 `ratio==1` 的层是边界。`yoco_enabled` 要求 `n_prefill_layer < num_hidden_layers`。实现见：

- `/workspace/b200/deepinfer/hugging_face/config.py` 的 `_n_prefill_layer`
- `/workspace/b200/deepinfer/model_executor/models/v4_modules/yoco.py`

归档运行时记录显示：

- B200 4P：`num_layers=21`（生产者层 + 边界层）
- B200 4D：`num_layers=40`
- 两侧 `keep=140`、`window=128`、`yoco=compact`

见 `/workspace/b200/results/out512/A_4p4d_online/runtime_4p_rank0.json` 与 `runtime_4d_rank0.json`。950DT 微基准同样记录 4P 加载 21 层、4D 加载 40 层：`/workspace/dt950/results/microbenchmarks/lingqu_p2p_handoff.json`。根 README 把交接层称为 YoCo 第 20 层，与「4P 加载 21 层」一致（层号 0–20）。

生产者路径 `forward_producer_prefill`（`/workspace/b200/deepinfer/model_executor/models/deepseek.py`）做三件事：

1. 跑 `[0 .. n_prefill_layer-1]`。
2. 在边界层做完整 KV 写入。
3. 用 compact 模式只保留末尾 `keep_tokens` 的 hidden / HC residual，供 4D 继续跑消费者层。

4P 构建时，`DEEPINFER_PRODUCER_ONLY_PREFILL` 只加载生产者层，边界层 `include_experts=False`（`/workspace/b200/deepinfer/model_executor/models/v4_modules/builder.py`）。这解释了 950DT 微基准里 4P 权重占用 38.34 GiB、4D 全模型 78.66 GiB 的差异：4P 不必常驻后半段专家权重。

`compact` 与 `mask` 两种截断模式的等价性由 `/workspace/b200/examples/yoco/` 验证。环境变量要求 `KEEP_TOKENS >= window_size + DEEPINFER_MAX_BACKTRACKING_TOKENS`（`b200/deepinfer/environ.py`）。Worker 把 keep 固定为 140、窗口为 128、回溯 token 为 1，并在启动时断言。

消费者尾部 `forward_consumer_tail` 从边界层跑到最后一层，并假定 KV 已由交接预填（`yoco_full_kv_prepopulated=True`）。因此 4D 不必重放整段 8K prefill，只需对最多 140 个 token 做尾部前向，再进入逐步解码。

### 2.3 一次请求的数据流

```text
请求到达
  -> 4P 调度组批
  -> 4P: embed + 层 0..19 + 边界层 KV 写入 + compact 140 token
  -> 跨卡交接: KV blocks + Producer SWA 状态 + compact hidden/HC residual
  -> 4D: 写入本卡 VMM/分页 KV 与 state
  -> 4D: forward_consumer_tail（最多 140 token）得到首 token / DFlash draft
  -> 4D: 连续批处理图解码（B200: CUDA Graph + 可选 ZOS；950DT: NPUGraph + 可选 TreeSpark）
  -> 槽位释放，通知对应 4P rank
```

交接载荷刻意跳过未使用的 Consumer SWA 区间：B200 在 `nvlink_ipc_bridge.py` 里按 `swa_store_pad` / `swa_total_pad` 分段拷贝；950DT 在 `build_layer20_yoco_p2p_tensors` 里组装同样的分段张量。950DT 微基准给出 L4096 时每 rank 载荷约 15.39 MB，其中 compact boundary 固定约 7.18 MB，不随 prompt 长度线性涨到全序列激活。

---

## 3. 关键技术点

### 3.1 Prefill/Decode 分离，针对的是混部干扰

混部时，长 prefill 会堵住 decode 步，TTFT 和 ITL 互相抢卡。4P+4D 把两类工作放到不同设备组：4P 只做 prompt，4D 只做尾部 prefill 和解码。归档对比的基线是同机 8 卡混部 DeepInfer，而不是另一套集群。

这件事重要，是因为在线 SLO 同时卡 TTFT、TPOT 和 P95 ITL。根 README 写明：950DT 在 10 QPS 时，混部基线每 1000 条有 391 条 TTFT 超时，4P+4D 为 0；代价是单请求解码速度中位数从 122.45 降到 62.49 token/s。B200 在 68 QPS、输出 512 token 时，达标率从 56% 升到 100%。分离换来的是首字延迟和流式间隔，而不是单请求 decode 峰值。

### 3.2 只传边界状态，把跨卡流量从「整段激活」压成「KV + 短尾」

若 4P 跑完全模型再把全部 hidden 交给 4D，跨卡流量和 4D 重算都会随 prompt 长度涨。YoCo compact 把 4D 需要重算的 query 限制在末尾窗口：窗口 128，keep 140。边界张量包括：

- BF16 hidden `[keep, hidden]`
- HC residual / mix（BF16 与 FP32）

见 `allocate_consumer_boundary`（两套 `disagg` 桥）。950DT 微基准在 L2048 / L4096 / L16384 上，`compact_boundary_bytes` 都是 7181440，而 `kv_bytes` 随长度增加（L4096 为 3649536）。跨卡主变量变成 KV 块数，激活侧近似常数。

### 3.3 平台专用 P2P 交接

**B200：CUDA IPC 单边写入。** `/workspace/b200/deepinfer/disagg/nvlink_ipc_bridge.py`

- 4D 预分配 per-slot staging：KV、state、hidden、HC 各字段。
- 4D 通过 `_share_cuda_()` 导出 IPC handle；4P 用 `rebuild_cuda_tensor` 映射远端显存。
- 每轮 prefill，4P 在独立 `copy_stream` 上 `copy_` 到 4D staging，再 `copy_stream.synchronize()`。
- 4D 稍后 `materialize_and_gather`，把 staging 拷进自己的 VMM KV / state。

Staging 容量按空闲 HBM 自动估算，并保留至少 2 GiB 余量；也可用 `DEEPINFER_IPC_MAX_STAGE_BLOCKS` 覆盖。注释写明与 DeepInfer 的 VMM KV allocator 共存。

**950DT：HCCL `HcclBatchSendRecv`。** `/workspace/dt950/deepinfer/disagg/hccl_bridge.py`

- 用 ctypes 加载 `libhccl.so`，每对 rank 建 2-rank communicator。
- `HCCL_IF_BASE_PORT = base_port + pair_idx * 32`，避免四对通道抢同一端口。
- 一次 batched submission 发送多段连续 uint8 缓冲：KV、Producer SWA 两段、compact hidden、HC 字段。
- 张量必须 contiguous，否则直接报错。

950DT 归档微基准（L4096）：设备直传约 0.75 ms，同载荷经 host shared memory 约 22.43 ms；三组 rank-0 用例 token 完全一致。数字来自 `lingqu_p2p_handoff.json` 与 `dt950/README.md`，不是本次复测。

两条路径的共同点：都避免「D2H → 共享内存 → H2D」的弹跳。B200 走 NVLink 映射写；950DT 走灵衢 HCCL。

### 3.4 Engram 放置：HBM 容量是 4D 并发的硬约束

Engram 是按 n-gram hash 取的大表，decode 每步都要 gather。两平台的瓶颈不同，所以放置策略也不同。

**B200：表分片放在 GPU HBM，NVLink 直接 gather。**

- `/workspace/b200/deepinfer/disagg/nvlink_engram.py` 的 `NvlinkEngramBuffer` 替代 DeepEP 的多机 IB/`ncclGin` 路径。
- `/workspace/b200/deepinfer/disagg/_nvlink_engram_ext.cu`：每条 (layer, token, slot) 由 8 个线程协作，按 `int4`（16 B）做合并加载；`__ldg` 读对端指针。
- Launch：`kThreads=256`，每 block 32 条 entry；grid 上限 `num_sms * 8`，默认按 148 SM。
- `userbuffer.allocate_engram` 在 `DEEPINFER_ENGRAM_NVLINK_DIRECT` 时走这条路径（`b200/deepinfer/model_executor/parallel_utils/userbuffer.py`）。
- Worker 同时打开 `DEEPINFER_ENGRAM_FORCE_GPU_STORAGE` 与 `DEEPINFER_ENGRAM_NVLINK_DIRECT`。

`b200/docs/HARDWARE.md` 写明：这台单机的 IB 链路是 PCIe Gen4 x2，默认多机 RDMA Engram 回环会成为瓶颈。归档微基准 `b200/results/microbenchmarks/nvlink_engram_exact.json` 记录了 bit-exact，以及相对 DeepEP GIN 的 gather 延迟差。混部基线则通过 `patches/official_baseline.patch` 走 Host-DDR / PCIe Engram。

**950DT：189 GiB 表放在 host `/dev/shm`，八卡共享，HBM 只留热缓存。**

- `/workspace/dt950/deepinfer/model_executor/models/v4_modules/engram.py`：`DEEPINFER_ENGRAM_TIERED_DDR` 打开后走 `write_tiered` / `fetch_tiered_layer`。
- 共享文件默认 `/dev/shm/deepinfer_engram_v41f.bin`，按 2 MiB 对齐；ready 文件带签名。
- Host 注册走 `aclrtHostRegisterV2`（`dt950/deepinfer/platform.py`）。
- 4P worker：`HOT_CACHE_RATIO=0.10`，warmup 后做一次 hot-cache rebalance。
- 4D worker：`HOT_CACHE_RATIO=0.0`，把 HBM 让给 KV。
- 异步重叠：独立 `torch.npu.Stream` 按层 fetch，主计算流 `wait_event`。

950DT 每卡可用 HBM 约 91.75 GiB（`dt950/docs/HARDWARE.md`），全模型权重量级已到约 78.7 GiB。若不把 Engram 表移出 HBM，4D 的 KV 块会非常紧。归档微基准 `tiered_engram_ub_embed.json`：在 UB 分片 embedding + 2 MiB page fallback 下，四卡测试的每卡 KV 块从 9414 增到 49426。在线 4P+4D 记录为每张 4D 卡 47066 块（`dt950/results/online/disagg_4p4d_online.json`）。

另外，950DT 打开 `DEEPINFER_UB_SHARDED_EMBED=1`：词表 embedding 按 EP rank 分片，经 Unified Bus 单边读，本卡只留 0 行占位参数（`dt950/deepinfer/model_executor/layers/vocab_parallel_embedding.py`）。4D 还打开 `DEEPINFER_KV_ALLOW_2M_HUGEPAGE=1`。

### 3.5 解码侧融合投影：同一套形状约束，不同核数策略

`v41f_qkv_lora` 把 QKV LoRA、RMSNorm、RoPE、SWA cache 写入收成一次 decode 融合核。启用条件写死在主机侧，包括：

- 非 prompt
- FP8 权重，形状 `(5120, 1792)`、`q_lora_rank=1280`、`num_heads=64`
- `q_b_proj.output_size` 为 32768 或 36864
- 当前 `deep_gemm.get_num_sms()` 必须等于初始化时记录的核数

见 `b200/deepinfer/model_executor/models/v4_modules/v41f_projections.py` 与 dt950 对应文件。真正的 GEMM/融合核在外部包 `deep_gemm.experimental`，本仓库负责资格判断、权重补偿和调用。

**B200：** 仅当 `major==10` 且 SM 数为偶数时启用；归档 4D 运行时 40 层全部 `qkv_fused=40`、`wvo_fused=40`。HF 权重若 `q_a_norm.out_scale==1.0`，融合核内部按 2.0x 输出，主机侧另存一份 `0.5x` BF16 视图，并在初始化时检查 `half * 2` 能还原原权重。

**950DT：** `deep_gemm.get_num_sms()` 为 28 或 32 才考虑融合。28 核 950DT **关闭** `v41f_wv_o_proj`，只开 QKV 融合，并要求 NPU + 28 核 + `V4Attention` 才做 0.5x 补偿。`dt950/README.md` 的启动命令带 `--qkv-comp 1`。

归档微基准：

- B200 `sm100_v41f_qkv_lora.json`：部分 shape 上 fused 与 plain 接近，个别点 fused 更慢；Q 输出 `q_max_abs_diff=0`，但有的点 `cache_byte_mismatches=1`。
- 950DT `v41f_qkv_lora_28c.json`：例如 `m=8, n=32768` 时 fused 相对 plain 约 1.20x。

这些是仓库内微基准，不是端到端 goodput。

### 3.6 调度：B200 全局装箱，950DT 积压自适应前瞻

两套调度都服务 4P，但算法不同。

**B200** `/workspace/b200/deepinfer/disagg/adaptive_scheduler.py` 的 `plan_global_round`：

- 只考虑已到达请求（zero-wait）。
- 全局队列，避免静态 `i%4` 造成的 rank 倾斜。
- 紧急请求按剩余 SLA 松弛度（0.25 s 桶）排序，桶内长 prompt 优先（LPT）。
- 长 prompt 轮次用 valley-filling，把短请求填进尚未达到最长 rank 长度的卡。
- Token 预算上限 15872；启动参数常见 `--pack-max-seqs 12 --pack-min-budget 12288`。
- 被跳过的请求累计 bypass，达到 8 次后升为紧急，防止饿死。

4P rank 0 做全局规划，再 broadcast 到 4 个 P rank（`_b200_worker.py`）。一轮可打包多条序列，然后一次 `forward_producer_prefill` + 一次 `push_round`。

**950DT** `/workspace/dt950/deepinfer/disagg/adaptive_scheduler.py`：

- 请求仍按 `req_idx % 4` 分到各 P rank 的本地队列。
- 每轮各 rank 提交 5 个整数做 CPU `all_reduce` 投票。
- 轻载时尽量组成全短 prompt 轮次；积压时扩大前瞻，把长 prompt 聚在一起。
- `promote` 把选中请求提到队头，并给被推迟项加 bypass。

950DT 4P worker 每轮每 rank 处理 **一条** 序列（`_prepare_input([seq], ...)`），不是 B200 那种多序列 pack。这与 4D 默认 `--d-slots 12`、更紧的 HBM 一致。

离线闭环并发用 `ClosedLoopIngress`：`flock` + `mmap` 的跨进程准入账本，完成一条才放入下一条。两平台都有，字段布局相同，完成时间戳的单调处理略有差别。

### 3.7 4D 解码主机路径：图执行 + 投机，B200 再叠加 ZOS

两侧 4D 都设 `lookahead_tokens=1`，用 DFlash/MTP draft。Decode 走 CUDA Graph / NPUGraph（`cuda_graph_runner.py` 在 NPU 上仍使用 `torch.cuda.CUDAGraph` 包装）。

**B200 4D** 在 `--d-zos 1` 时打开 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING`：

- C++ `prepare_zos_inputs`（`b200/csrc/engine/zos.hpp`）根据上一拍采样结果做 remap。
- `copy_streams.h2d_batch` 异步上传 remap / seqlens。
- `compute_seqlens_k_zos` 在设备上修正 K 长度。
- Consumer tail 可与下一步 decode 重叠：有活跃 decode 时推迟 `_flush_prev_tail()`。
- Worker 注释写明：GPU 计算与 CPU 序列状态更新重叠。

归档 4D 运行时 `zero_overhead_scheduling=true`、`d_zos=true`。

**950DT 4D** 的 decode 循环是同步的：`execute_main_model` → `execute_sample` → `torch.cuda.synchronize()`。它没有走 B200 那套 ZOS。额外能力是 TreeSpark。

### 3.8 TreeSpark：吃掉 NPUGraph 填充槽

仅 950DT 有 `/workspace/dt950/deepinfer/model_executor/models/mtp/treespark.py`。

静态图按固定 `graph_size` 捕获。实际 `total_q` 小于图宽时，多出来的行本来是 padding。TreeSpark 把这些空行改成第二条 Markov 条件 draft 分支，并声称：

- T=0 时与 greedy 精确等价
- T>0 时对目标分布无偏（残差拒绝采样）

`model_runner.py` 在 CUDA/NPU Graph 路径上调用 `harvest_padding_slots`。限制包括：`metadata_zos is None`、`CP==1`、存在 MTP 模块。Worker 默认 `--treespark 1`，`DEEPINFER_TREESPARK_MAX_BRANCHES=4`。`worker/base.py` 会为这些分支预留额外 KV 块（`2 * max_branches`）。

这对 950DT 重要：4D 槽位只有约 12，图填充比例可能不低；在不增加主模型前向次数的前提下提高投机接受长度。B200 树没有该模块，B200 4D 还显式 `DEEPINFER_ENABLE_MTP_VARLEN=0`。

### 3.9 TileLang 双后端与 AscendC 通信核

两棵树都带 `tilelang_ops/cuda/`（35 个文件）和 `tilelang_ops/asc/`（34 个文件）。`ops.py` 按 `PLATFORM.tilelang_ops_backend` 只导入一侧，接口模块调用 `ops.xxx_tl`。

同一算子的 launch 配置按硬件重写，而不是简单翻译。以 SWA index 展开为例：

- CUDA：`T.Kernel(..., threads=128)`，`rows_per_tile=4`，`cols_per_tile` 最大 1024，带 `T.pdl_sync()`（`.../cuda/swa_index.py`）。
- Ascend：`T.Kernel(cores)`，`cores = tile_kernels.get_num_vec_cores()`，UB 上 `rows_per_tile=32`、列块最大 256、4 级软件流水，并关闭 vectorize（`.../asc/swa_index.py`）。

950DT 的 EPLB 权重搬运还有 AscendC 核 `dt950/csrc/eplb/asc/udma_copy.asc`：每个 block 独占一个 QP，做 fused UDMA GET。官方基线补丁还探测单层 MESH 是否存在 CLOS Layer-1（`dt950/patches/official_baseline.patch`）。

主机侧引擎关键路径仍在 C++：block allocator、`prepare_tensor_input_v4`、ZOS、共享内存 broadcast。Python 负责 4P+4D 编排。

### 3.10 NUMA 绑定

`deep_cluster/topology/bind.py` 在导入加速器运行时之前做 CPU/内存亲和。

- B200 主机是 SNC-3、6 个 NUMA 节点，其中节点 1 和 4 没有直连 GPU。绑定会扩到同 socket 的 companion 节点，并使用 `MPOL_PREFERRED_MANY`（`b200/docs/HARDWARE.md`、`b200/deep_cluster/topology/bind.py`）。
- 950DT 是 4 NUMA；4P 绑 CPU 288–383，4D 绑 96–191。该平台 `bind.py` 使用 `MPOL_BIND`，没有 B200 的 `MPOL_PREFERRED_MANY`。

Engram 在 950DT 上走 host DDR，NUMA 与 `/dev/shm` 放置会直接影响 miss 路径延迟。

---

## 4. 硬件路径差异

| 维度 | NVIDIA B200 | 昇腾 950DT |
| --- | --- | --- |
| 设备内存 | 约 180 GB HBM3e / GPU | 96 GiB 物理 / 91.75 GiB 可用 HBM / NPU |
| 4P↔4D 交接 | CUDA IPC + NVLink 5.0，4D 本地 staging 再 materialize | HCCL BatchSendRecv，D2D 直写对端缓冲 |
| Engram | FP8 分片驻留 GPU，NVLink P2P gather | 189 GiB 表在 host shm，HBM 热缓存；4D 热缓存比例为 0 |
| Embedding | 常规路径 | UB 分片 + 单边读 |
| 4P 组批 | 全局 LPT / valley-fill，最多约 12 seq | 每 rank 每轮 1 seq，积压自适应投票 |
| 4D 槽位（归档命令） | out128 用 72；out512 用 112 | 默认 12 |
| 4D 主机调度 | ZOS 打开 | 每步同步；无 ZOS |
| 投机增强 | DFlash，MTP varlen 关闭 | DFlash + TreeSpark 填充槽 |
| QKV 融合 | SM100，40 层 QKV 与 WV/O 均融合 | 28 核：QKV 融合 + 0.5x 补偿；WV/O 保持拆分 |
| 图 | CUDA Graph | NPUGraph（代码仍走 CUDAGraph API 包装） |
| 容器 | `--gpus all`，NVLink | 特权容器，挂载 davinci/UB 设备，`/dev/shm >= 256 GiB` |
| 软件栈 | CUDA 13.2.1，PyTorch cu132，deep_gemm/deep_ep/flash_mla NVIDIA 版 | CANN 9.2.1，torch_npu，DeepGEMM-Ascend / DeepEP-Ascend |

B200 4P `gpu_memory_utilization=0.85`，4D `0.92`。950DT 4P 同为 `0.85`，4D 提到 `0.96`，因为可用 HBM 更紧。

B200 基线补丁主要改混部调度：空 decode 步、连续 prefill 上限、Host-DDR Engram（`b200/patches/official_baseline.patch`）。950DT 基线补丁侧重单层灵衢 UDMA/拓扑（`dt950/patches/official_baseline.patch` 与 `patches/vendor/`）。

---

## 5. 风险与缺口

1. **发布镜像尚未在八卡机器上复验。** 根 README 写明：表中数字来自此前归档；B200 镜像过了 13 项 CPU 测试，950DT 镜像核过架构和清单，两份镜像仍需各自八卡验收。本分析环境也没有 B200/950DT，无法复跑。

2. **原始数据集不在仓库内。** README 要求自备 `workload_eval.json` / `workload_warmup.json`。归档 JSON 只有汇总和运行时元数据；B200 README 写明，重算逐请求延迟需要重新跑。

3. **正确性不是逐 token 全等。** B200 README 给出 greedy 对比（N=3000，out=128，conc=192）：首 token 精确匹配 97.70%，4-token 前缀匹配 92.47%。950DT P2P 微基准在其 3 个 rank-0 用例上 token 全等，覆盖面小于 B200 的 3000 条对比。

4. **B200 QKV 融合微基准并非全面加速，且个别点有 1 字节 cache 差异。** 端到端仍打开融合，说明作者接受该路径；复现时需要同时看数值和 cache，不能只看 speedup 字段。

5. **950DT 热缓存命中率在微基准里只有约 10%。** `tiered_engram_ub_embed.json` 的 cold/warm hit_rate 约为 0.102。4D 还把 `HOT_CACHE_RATIO` 设为 0。Host DDR gather 的尾延迟会直接进入 decode TPOT；仓库没有给出该 miss 路径的 P99。

6. **950DT 4P 每轮单序列，扩展性依赖 4 路并行，而不是 pack。** 长 prompt 与短 prompt 的轮次对齐仍靠投票和 barrier。B200 的全局装箱不能直接套到 950DT 当前 worker。

7. **交接同步偏保守。** B200 `push_round` 在 copy stream 上同步；950DT worker 在 `HcclBatchSendRecv` 后 `torch.cuda.synchronize()`。注释里的 async/one-sided 主要指不经过 host bounce，并不等于 4P 计算与 4D decode 完全无等待。两侧都有 `p2p_barrier` 和 `handoff_ready`。

8. **HCCL 桥是 ctypes 绑定。** `HCCL_ROOT_INFO_BYTES = 4108`、数据类型枚举、端口偏移都写死在 `hccl_bridge.py`。CANN 版本漂移可能导致静默不兼容。

9. **TreeSpark 正确性依赖注释中的采样等价声明。** 实现包含 scratch KV/state、SWA chunk 布局检查和 residual rejection。仓库有单元测试目录，但本次未在 NPU 上跑。B200 没有对等模块，两平台投机行为并不相同。

10. **双树复制。** `b200/` 与 `dt950/` 大量同名文件并存，TileLang CUDA/ASC 两套后端也各有一份。后续修 YoCo、Engram 或调度时，容易只改一侧。

11. **NCCL 版本覆盖。** `images/b200/README.md` 写明上游用 NCCL 2.32.3 覆盖 PyTorch 元数据要求的 2.29.7，`pip check` 会报冲突，需要在目标机验证通信。

12. **4P 权重裁剪依赖 YoCo checkpoint。** `n_prefill_layer == n_layer` 的普通模型不能走 producer-only。`examples/yoco` 会在运行时拒绝非 YoCo 配置。

13. **950DT 4D 热路径仍每步 device synchronize。** 相对 B200 ZOS，主机侧调度开销更难藏进 GPU/NPU 计算。这与 950DT 默认 12 槽、较低 QPS 的工作点一致，但是否成为瓶颈，仓库没有单独的 host-overhead 分解。

14. **基线经过补丁。** 对比的不是未改动的上游默认调度。B200 基线打开了 PCIe Engram、空 decode 修复和连续 prefill 限制；950DT 基线打了灵衢兼容补丁。解读加速比时必须把这些条件算进去。

---

## 6. 简短结论

这个仓库的核心不是再写一套通用 serving 框架，而是把 DeepSeek-V4.1-Flash 的 YoCo 结构用满：4P 只跑前半模型并写出边界 KV，跨卡只交接 KV、SWA 状态和 140 token 激活，4D 用短尾完成 prefill 后专注 decode。B200 把瓶颈放在 NVLink 上——IPC 交接和 Engram P2P gather；950DT 把瓶颈放在 91.75 GiB HBM 上——Engram 下沉到 189 GiB host 共享表，并用 HCCL 直传、UB 分片 embedding、28 核 QKV 补偿和 TreeSpark 把解码槽位撑起来。归档数字表明，收益主要体现在 SLO 约束下的 goodput 和 TTFT，而不是单请求 decode 峰值。当前最大缺口是：镜像尚未在目标八卡机器上复验，数据集不在仓内，且两平台实现已经分叉，后续修改需要按路径分别核对。
