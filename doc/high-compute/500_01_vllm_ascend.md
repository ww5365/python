

## 大模型后训练的量化方法

**大模型后训练量化（PTQ）方法总结**：核心都是在不重新训练模型的情况下，用少量校准数据把 FP16 模型压到低比特。区别主要在**量化谁**、**怎么保护精度**。

| 方法 | 量化对象 | 核心思路 | 典型比特 | 优点 | 局限/生态 |
|---|---|---|---|---|---|
| **RTN** | 权重/激活均可 | 直接四舍五入到最近格点 | INT8/INT4 | 最简单、最快 | 误差大，outlier 下容易崩 |
| **GPTQ** | **仅权重** | 逐列量化，用 Hessian 二阶信息把当前列舍入误差补偿给后续列 | W4A16 / W3A16 | 精度好，INT4 显存压缩明显 | 计算较重，依赖校准集，可能过拟合校准分布 |
| **AWQ** | **仅权重** | 观察激活，找出约 1% 显著权重，用缩放保护后再量化 | W4A16 | 简单高效、泛化好，vLLM 主流 | 仍是 weight-only，激活保持 FP16 |
| **SmoothQuant** | **权重 + 激活** | 数学等价缩放：把激活 outlier 的量化难度“迁移”给权重 | **W8A8** | 激活也 INT8，可用 INT8 张量核心，降显存+提吞吐 | 需要校准，主要面向 INT8/FP8 场景 |

**关键区别：**

- **GPTQ / AWQ 是 weight-only**：只压权重，激活仍是 FP16，主要用于省显存。
- **SmoothQuant 是 W8A8**：权重和激活都压到 8-bit，目标是同时省显存和加速矩阵乘。
- **GPTQ 靠“数学补偿”**：用二阶信息补偿量化误差。
- **AWQ 靠“重点保护”**：先看激活，保护少量显著权重。
- **SmoothQuant 靠“难度转移”**：把激活 outlier 的量化压力转移给更容易量化的权重。

**一句话总结：**  
**GPTQ/AWQ 解决“权重怎么压到 4-bit 还不掉点”；SmoothQuant 解决“激活怎么也能压到 8-bit，实现 W8A8 高效推理”。**


## BF16 和  FP16 区别

**BF16（Brain Floating Point 16）**和 **FP16（Half Precision）**都是16位浮点数，但位分配不同：

| 格式 | 符号位 | 指数位 | 尾数位 | 动态范围 | 精度 |
|---|---:|---:|---:|---|---|
| **FP16** | 1 | 5 | 10 | 小，约 ±65504 | 较高 |
| **BF16** | 1 | 8 | 7 | 大，接近 FP32，约 ±3.4e38 | 较低 |

**核心区别：**

- **FP16：精度更高，但范围小**  
  尾数10位，表示小数更精细；但指数只有5位，容易溢出/下溢。深度学习训练中常需要 **loss scaling**。

- **BF16：范围大，精度低**  
  指数8位，和 FP32 一样，动态范围大，不容易溢出；尾数只有7位，精度比 FP16 低。训练中更稳定，常不需要 loss scaling。

**简单理解：**

- **FP16 = 更精细，但容易爆范围**
- **BF16 = 范围大、更稳，但精度粗一些**

**典型用途：**

- **FP16**：推理、图形、部分训练，硬件支持更广。
- **BF16**：深度学习训练/推理，尤其大模型，NVIDIA Ampere 及之后 GPU 支持较好。

一句话：**BF16 用精度换动态范围，FP16 用动态范围换精度。**


## stream 和 pipeline 区别

一个 Stream 是一个任务队列，里面可以依次提交多个算子；每个算子内部或算子之间会使用 GPU 的多个硬件 pipeline。

一个 Stream 里提交多个算子示例：
``` text
Stream S:
  1. cudaMemcpyAsync(H2D): 输入数据从 CPU 拷到 GPU
  2. kernel_conv: 卷积算子
  3. kernel_relu: 激活算子
  4. kernel_gemm: 全连接/矩阵乘算子
  5. cudaMemcpyAsync(D2H): 输出结果拷回 CPU
```


## prefill和decoder

### GEMM vs. GEMV

GEMM：General Matrix-Matrix Multiplication，通用矩阵-矩阵乘法
GEMV：General Matrix-Vector Multiplication，通用矩阵-向量乘法


Prefill 是矩阵-矩阵乘法（GEMM）：一次处理整个 prompt（比如 2048 个 token）。输入是一个 [2048, hidden_dim] 的矩阵，与权重矩阵 [hidden_dim, hidden_dim] 相乘。加载一次权重，可以同时为 2048 个 token 服务，数据复用率极高。

Decode 是矩阵-向量乘法（GEMV）：每个 step 每条序列只输入 1 个新 token。输入退化为 [1, hidden_dim] 的向量。为了计算这一个 token，依然需要把模型中所有的权重矩阵从头到尾读取一遍，但每次读取只参与一次非常有限的乘加运算。

Prefill 的算术强度大致与 prompt 长度（N）成正比，而 Decode 的算术强度则固定在极低的水平（~1）附近。这意味着 Prefill 的 GPU 计算单元是“吃饱”的，而 Decode 的计算单元在绝大部分时间里都在“空转”，等待数据从显存搬运过来。


### prefix caching

Prompt Cache（或者叫 Prefix Caching）的思路很简单，既然 System Prompt 不变，那它算出来的 KV Cache 也不变，直接存下来，下次请求直接复用。

区别：
- KV Cache 是推理过程中自动产生的，每个请求都会有。它存的是这个请求所有历史 token 的 KV 向量，生命周期就是这个请求。
- Prompt Cache 是跨请求复用的。它把多次请求中相同的固定前缀对应的计算结果缓存起来，让后续请求跳过这部分的 Prefill 计算。具体缓存介质和保留时间由服务商实现决定，不应该简单理解成永久持久化。

### 参考

基础性的，一般了解PD： https://mp.weixin.qq.com/s/TAy16nOeB08pRX7IO7ijOw

## vLLM-Ascend启动脚本分析


单机环境下进行数据并行（DP）和模型并行（TP）混合部署 脚本

```shell
#!/usr/bin/env bash

MODEL_PATH="/mnt/weight/DeepSeek-V4.1-Flash-1017-w8a8"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export no_proxy="127.0.0.1,localhost"

export HCCL_SOCKET_IFNAME=enp162s0f0
export GLOO_SOCKET_IFNAME=enp162s0f0
export TP_SOCKET_IFNAME=enp162s0f0
export HCCL_IF_IP=10.246.63.58
export VLLM_HOST_IP=10.246.63.58
export HCCL_WHITELIST_DISABLE=1

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8006 \
    --max-model-len 150000 \
    --max-num-batched-tokens 8192 \
    --served-model-name dsv41 \
    --gpu-memory-utilization 0.9 \
    --max-num-seqs 32 \
    --data-parallel-size 4 \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --quantization ascend \
    --block-size 128 \
    --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --async-scheduling \
    --no-swa-bounded-replay \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{
        "ascend_compilation_config":{
            "enable_npugraph_ex":true,
            "enable_static_kernel":false
        },
        "ascend_fusion_config":{"fusion_ops_mhc_boundary":false},
        "enable_cpu_binding":true,
        "enable_fused_mc2":1,
        "enable_flashcomm1":false,
        "enable_shared_expert_dp":true
    }'
```


### 单机混部(一个 vllm serve,DP4/TP4) ，中DP4 TP4 是什么意思？ 通过启动脚本能看出来是单机混部？


#### DP4/TP4
* TP4 (Tensor Parallel Size = 4)：张量并行，指的是将模型单个Transformer层的权重矩阵切分到4个NPU上。这相当于把一个模型“拆开”放在4张卡上协同计算，主要目的是解决单个模型太大、一张卡放不下的问题。每次前向传播时，这4张卡之间需要进行频繁的通信来同步数据。

* DP4 (Data Parallel Size = 4)：数据并行，模型注意力（Attention）层的权重被完整复制到4个独立的DP rank上。每个DP rank可以独立处理不同的请求批次，目标是提升整体吞吐量。对于 MoE 模型，DP 通常只复制 Attention 等稠密部分，不复制庞大的专家层

* EP: （Expert Parallelism = 8）MoE 层中的专家（Expert）权重被切分到8个EP rank上，每个 rank 只持有全部专家的一部分，而不是每个 rank 都保留全部专家。当前向传播时，token 会被路由（dispatch） 到持有对应专家的 rank 上进行计算，算完后再合并（combine） 回来。这正是 vLLM 中 --enable-expert-parallel 的效果, MoE 层走 EP，Attention 层保持 DP/TP 的逻辑不变。

* CP: （Context Parallelism = 1）
CP 是沿序列维度做切分，把一条长序列的不同 token 块放到不同卡上并行计算。CP1 意味着不切序列，整个 prompt 序列在同一组 rank 上完整处理。脚本里也没有出现 --prefill-context-parallel-size 或 --decode-context-parallel-size，与 CP1 一致。

* 核心标志：DP4与TP4同时存在：脚本中同时设置了 --data-parallel-size 4 和 --tensor-parallel-size 4。这直接表明部署采用了DP与TP混合的并行策略

#### 单机混部

* 怎么判断？ 
“单机”的线索：缺少跨节点参数：脚本中没有出现任何用于多机分布式部署的参数，例如：

--data-parallel-address 或 --data-parallel-master-ip（指定主节点IP）
--data-parallel-start-rank（指定起始rank）
--data-parallel-rpc-port（指定通信端口）
--headless（无头模式，用于从节

* “混部”的意图？
MoE模型与Expert Parallel：脚本中的 --enable-expert-parallel 是关键信号。对于MoE（混合专家）模型，数据并行（DP）和张量并行（TP）的混合使用是一种常见优化。脚本说明中提到的“单机混部”概念，通常就是指这种在单机内同时利用DP和TP/EP来高效服务大模型的策略



### w8a8权重 + 16张卡 * 64G的hbm，DP4 4个模型并行？装4份模型数据能装下吗？

DeepSeek-V4.1-Flash 的 w8a8 量化版本，在昇腾硬件上，权重约 797.6 GB
HBM： 16 * 64G = 1024G
减负载手段？

#### Engram表被卸载到主机内存
```shell
--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'
```
Engram 嵌入表组件（约 203 GB）， 4个DP副本的Engram表压力，绝大部分由主机内存承担。

#### 懒加载 + 专家并行

MoE模型的专家层（Expert）权重也并非全部常驻HBM。结合 --safetensors-load-strategy lazy（延迟加载）和 --enable-expert-parallel，系统可以仅在需要时将特定专家的权重加载到HBM中，用完后即可替换出去。

所以，HBM中实际存放的，主要是非专家骨干网络、共享专家以及当前激活的少量路由专家。这使4个副本的核心计算权重得以被1024GB的HBM容纳。



## vLLM-Ascend的图执行优化
### CANN侧的(GE)图编译优化和vLLM-Ascend的图执行优化区别

| | **CANN GE（编译器）** | **vLLM-Ascend ACLGraphWrapper（播放器）** |
|---|---|---|
| **发生时机** | 编译期（`torch.compile` 触发） | 运行期（每次 forward 调用） |
| **做什么** | 改写计算图结构（如 MatMul+Add → GEMM），生成优化后的执行序列 | 把已生成的执行序列“录制”为 `NPUGraph`，后续直接 `replay()` |
| **代码体现** | `PatternFusionPass` 的 `patterns()` / `replacement` 定义 | `ACLGraphWrapper.forward` 中的缓存查找与 `aclgraph.replay()` |
| **解决的开销** | 算子数量、Kernel 启动次数、内存读写 | Python 调度、主机与设备交互、逐算子 launch |





### 图优化的示例

用一个具体的 **MLP 层**（`Y = GELU(X @ W1 + b1) @ W2 + b2`）为例，分两个层面画图对比：**GE 编译优化改变“图长什么样”**，**ACLGraph 重放改变“图怎么被执行”**。

#### 1、GE 编译优化：图结构从“5 个算子串行”变成“2 个融合算子”



##### 优化前：原始计算图（逐算子执行）

```
         X
         │
    ┌────▼────┐
    │ MatMul  │  ← 算子①  X @ W1
    │  (W1)   │
    └────┬────┘
         │ T1  ──→ 写入 HBM
    ┌────▼────┐
    │   Add   │  ← 算子②  T1 + b1
    │  (b1)   │
    └────┬────┘
         │ T2  ──→ 写入 HBM
    ┌────▼────┐
    │  GELU   │  ← 算子③  GELU(T2)
    └────┬────┘
         │ T3  ──→ 写入 HBM
    ┌────▼────┐
    │ MatMul  │  ← 算子④  T3 @ W2
    │  (W2)   │
    └────┬────┘
         │ T4  ──→ 写入 HBM
    ┌────▼────┐
    │   Add   │  ← 算子⑤  T4 + b2
    │  (b2)   │
    └────┬────┘
         │
         Y
```

**代价**：5 次 Kernel launch + 4 次中间 Tensor 写入 HBM + 4 次从 HBM 读出 → **9 次 HBM 往返**。

##### 优化后：GE 编译后的融合计算图

GE 的 PatternFusionPass 在编译期识别出 `MatMul+Add+GELU` 和 `MatMul+Add` 两个可融合子图，将它们分别替换为单一融合算子：

```
         X
         │
    ┌────▼──────────────────┐
    │  FusedMatMulAddGELU   │  ← 融合算子①  (X @ W1 + b1) → GELU
    │      (W1, b1)         │
    └────┬──────────────────┘
         │ T1' ──→ 写入 HBM（只有一个中间 Tensor）
    ┌────▼──────────────────┐
    │    FusedMatMulAdd     │  ← 融合算子②  T1' @ W2 + b2
    │      (W2, b2)         │
    └────┬──────────────────┘
         │
         Y
```

**代价**：2 次 Kernel launch + 1 次中间 Tensor 写入 HBM + 1 次读出 → **仅 2 次 HBM 往返**。

**融合带来的收益**：算子数 5→2，中间 Tensor 4→1，Kernel launch 5→2，HBM 读写 9→2。融合算子在 NPU 内部连续执行，中间结果留在片上缓存（如 L1/L0），不落地到 HBM。

---

#### 2、ACLGraph 重放：执行方式从“逐算子调度”变成“整图一次播放”

图结构优化后，不管图里有 2 个还是 200 个算子，运行时仍然需要有人**逐个把算子“发射”到 NPU 上**。这一步由 vLLM-Ascend 的 `ACLGraphWrapper` 接管。

##### 没有 ACLGraph：每次 forward 都逐算子调度

```
Host (Python/CPU)                          Device (NPU)
──────────────────                         ────────────
  vLLM 调度器调 model(...)
       │
       ├─ 调 融合算子① ───────────────→  launch kernel①
       │  等待完成 ←───────────────────  kernel① 执行
       │
       ├─ 调 融合算子② ───────────────→  launch kernel②
       │  等待完成 ←───────────────────  kernel② 执行
       │
       └─ 返回输出
```

每个算子都有一次 **Host→Device 的 Kernel launch** 和一次 **同步/等待**。对于大模型一层有几十上百个算子，这种逐算子往返的**主机侧开销**会累积成可观的延迟。

##### 有 ACLGraph：捕获一次，后续整图重放

```
第一次 forward（捕获阶段）：
Host                                      Device
────                                      ──────
  ACLGraphWrapper.forward()
       │
       ├─ 执行一遍完整序列 ──────────→  kernel① → kernel② → ...
       ├─ 同时“录制”为 NPUGraph
       └─ 缓存 entry（key = BatchDescriptor）

后续每次 forward（重放阶段）：
Host                                      Device
────                                      ──────
  ACLGraphWrapper.forward()
       │
       ├─ 命中缓存
       └─ aclgraph.replay() ──────────→  ┌─────────────────────┐
                                          │ kernel① → kernel②   │
                                          │ （整段连续执行，     │
                                          │  无逐算子 host 往返）│
                                          └─────────────────────┘
       ←───────────────────────────────  返回输出
```

**关键区别**：重放阶段，Host 只发起**一次** `replay()` 调用，整个执行序列在设备侧连续跑完，**消除了每个算子各自的 launch 与同步开销**。这就是 vLLM 静态图执行模式在昇腾上的落地方式。

---

#### 3、两层优化叠加后的整体效果

把两个层面画在同一张对比图里：

```
┌─────────────────────────────────────────────────────────────────┐
│                    优化前                                        │
├─────────────────────────────────────────────────────────────────┤
│  图结构：  MatMul → Add → GELU → MatMul → Add   (5 个算子)      │
│           中间 Tensor T1~T4 全部写回 HBM                        │
│                                                                 │
│  执行方式：Host 逐算子 launch，每个算子一次 host-device 往返     │
│                                                                 │
│  总开销： 5 次 launch + 9 次 HBM 往返 + 5 次 host 同步          │
└─────────────────────────────────────────────────────────────────┘
                              ↓
┌─────────────────────────────────────────────────────────────────┐
│                    优化后                                        │
├─────────────────────────────────────────────────────────────────┤
│  图结构（GE 编译期）：                                          │
│    FusedMatMulAddGELU → FusedMatMulAdd          (2 个融合算子)  │
│    中间 Tensor 仅 1 个，且可留在片上缓存                        │
│                                                                 │
│  执行方式（ACLGraph 运行期）：                                  │
│    首次捕获 → 后续 replay()，整段序列设备侧连续执行             │
│                                                                 │
│  总开销： 2 次 launch（首次）/ 1 次 replay（后续）              │
│           + 2 次 HBM 往返 + 1 次 host 交互                      │
└─────────────────────────────────────────────────────────────────┘
```

**直观感受**：
- **GE 做的事**：把“5 个独立小任务”合并成“2 个大任务”，减少任务数量和中间数据的搬运。
- **ACLGraph 做的事**：把这“2 个大任务”的完整执行过程录下来，之后每次直接“一键播放”，不再逐个任务去指挥。

两者叠加，既让**每个任务本身更高效**（融合、少搬数据），又让**任务之间的调度开销几乎归零**（整图重放）。这就是图执行优化在编译期与运行期两个层面协同带来的收益。

> 感知1：ACLGraph：捕获一次后续整图重放，主要收益点？消除了重放阶段 Host 侧逐算子的 Python 调度、Kernel launch 下发、host-device 同步和动态内存分配等一整串开销，让设备侧执行序列以一次调用连续跑完
> 感知2：优化有两个阶段，编译期GE + 运行期ACLGraph