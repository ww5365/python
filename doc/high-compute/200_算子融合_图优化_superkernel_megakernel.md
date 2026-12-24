[TOC]

# Megakernel / 图优化 / 算子融合

> 基于 vLLM Ascend（`vllm-ascend`）与昇腾 CANN / TorchNPU 语境整理。  
> 本仓库里没有单独叫 `megakernel` 的模块；最接近的是 **Super Kernel**。`MegaMoE` 是另一类手写大融合算子，勿与 Super Kernel 混为一谈。

---
第一轮学习时20261208总结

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

**关键区别**：重放阶段，Host 只发起**一次** `replay()` 调用，整个执行序列在设备侧连续跑完，**消除了每个算子各自的 launch 与同步开销**。这就是 **vLLM 静态图执行模式**在昇腾上的落地方式。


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
> 感知2：图优化分两个层面: cann侧GE图编译优化 + vLLM-Ascend侧ACLGraph运行优化
> 感知3：算子融合 主要利好cann侧GE图编译优化


---

第二轮学习时20261222总结，主要是加入了superkernel/megakernel.


## 一、算子融合/图优化/superkernel三者分别是什么

### 1.1 算子融合（Operator Fusion）

把相邻的几个小算子换成一个融合算子。例如：

| 基线子图 | 融合后 |
|---|---|
| `Add + RMSNorm + DynamicQuant` | `AddRMSNormQuant` |
| `Q RMSNorm + K RMSNorm + RoPE` | `QKNormRoPE` |
| `SiLU + Mul` | `SwiGLU` |

收益：

- 减少中间结果写回 HBM
- 减少 kernel 启动次数
- 计算图上的节点变少、变“胖”

实现可以是：

- **手写融合核**（如 MegaMoE：dispatch / GEMM / SwiGLU / combine 收进一个核）
- **图上的 pattern 替换**（如 `GraphFusionPassManager` 中的 fusion pass）

### 1.2 图优化（Graph Optimization）

编译器看着整张计算图做变换。算子融合是其中一类 pass，但图优化更大，还包括：

- 原地化：把非原地算子改回 inplace，少一次拷贝
- 去冗余：去掉 Dynamo Functionalize 插入的 `Copy`
- 常量折叠、布局调整等

在 vLLM Ascend 中，图相关路径大致分为两层：

| 阶段 | 组件 | 做什么 |
|---|---|---|
| 编译期 | `npugraph_ex`、`GraphFusionPassManager` | FX 图优化（含融合、原地化等） |
| 运行时 | `ACLGraph`（capture / replay） | 把已优化过的执行序列录下来回放，降低 Host 逐算子下发开销 |

`npugraph_ex` 在捕获前优化 FX 图；`ACLGraph` 负责运行时 capture / replay。

### 1.3 Megakernel / Super Kernel

**Super Kernel** 是 CANN 的**二进制级**融合：在已编译的多个 kernel 之上，把一段子图收成一个 Super Kernel。子 kernel 仍作为内部子函数被调用，但对外只 launch 一次，并按依赖插入同步。

依赖关系（本项目文档原话）：

```text
Super Kernel → static kernels + ACLGraph capture
```

对应开关大致是：

```text
enable_npugraph_ex     → 融合和其他 FX 图优化
cudagraph_mode         → ACLGraph capture/replay
enable_static_kernel   → 固定 shape 静态 kernel
enable_super_kernel    → 在静态 kernel + ACLGraph 之上做 Super Kernel
```

`enable_super_kernel` 默认跟随 `enable_static_kernel`；静态 kernel 关闭时不能单独开 Super Kernel。

### 1.4 和 MegaMoE 的差别

| | Super Kernel | MegaMoE |
|---|---|---|
| 层级 | 二进制级打包 | 源码级 / 算子级大融合 |
| 是否改计算实现 | 基本不改，子 kernel 仍是原来的实现 | 手写一个大融合算子 |
| 典型入口 | `enable_super_kernel` | `enable_fused_mc2` 等 |


## 二、三者关系（结论先说）

1. **算子融合是图优化的一种形式**（一类 pass），但图优化不止融合。
2. **ACLGraph 与 Super Kernel 都不等于“Device 上也只跑一个 kernel”**：
   - ACLGraph：主要省 **Host** 逐算子下发；Device 上仍可能是多个独立 task。
   - Super Kernel：主要省 **Device** 上多 kernel 之间的调度、等待、算子头开销。
3. **同一条链路可以叠加**：先融合减少节点 → 再图优化 / ACLGraph 改 Host 提交方式 → 最后 Super Kernel 把剩余 kernel 捆成一次 Device launch。

```mermaid
flowchart TB
  A["基线 eager：多算子、Host 逐个下发"] --> B["融合：节点变少"]
  B --> C["其余图优化：原地化、去拷贝"]
  C --> D["ACLGraph：Host 一次 replay，Device 仍多 kernel"]
  D --> E["静态 kernel：按固定 shape 编译"]
  E --> F["Super Kernel：Device 把可融合段收成一次 launch"]
```

## 三、示例计算图（同一层 Transformer decode）

用一层简化 decode 路径做例子。节点名贴近 vLLM Ascend 真实算子。

### 3.1 基线：每个算子单独下发

```mermaid
flowchart TB
  x["hidden"] --> add1["Add"]
  r["residual"] --> add1
  add1 --> rms1["RMSNorm"]
  rms1 --> qnt1["DynamicQuant"]
  qnt1 --> qkv["QKV GEMM"]
  qkv --> qn["Q RMSNorm"]
  qkv --> kn["K RMSNorm"]
  qn --> ropeq["RoPE Q"]
  kn --> ropek["RoPE K"]
  qkv --> v["V"]
  ropeq --> attn["Attention"]
  ropek --> attn
  v --> attn
  attn --> o["O GEMM"]
  o --> add2["Add"]
  add1 --> add2
  add2 --> rms2["RMSNorm"]
  rms2 --> qnt2["DynamicQuant"]
  qnt2 --> gu["GateUp GEMM"]
  gu --> silu["SiLU"]
  gu --> up["Up"]
  silu --> mul["Mul"]
  up --> mul
  mul --> down["Down GEMM"]
  down --> out["layer out"]
```

约 **18 个独立 kernel**。中间结果反复写回 HBM，Host 也要逐个 launch。

### 3.2 算子融合后

```mermaid
flowchart TB
  x["hidden"] --> fuse1["AddRMSNormQuant"]
  r["residual"] --> fuse1
  fuse1 --> qkv["QKV GEMM"]
  qkv --> qkr["QKNormRoPE"]
  qkv --> v["V"]
  qkr --> attn["Attention"]
  v --> attn
  attn --> o["O GEMM"]
  o --> fuse2["AddRMSNormQuant"]
  fuse1 --> fuse2
  fuse2 --> gu["GateUp GEMM"]
  gu --> swiglu["SwiGLU"]
  swiglu --> down["Down GEMM"]
  down --> out["layer out"]
```

节点从约 18 个降到约 10 个。图上的计算语义变了；执行方式仍可以是 eager。

### 3.3 图优化 + ACLGraph 后

编译期继续做原地化、去 `Copy`。运行时整段被 ACLGraph 捕获回放：

```mermaid
flowchart TB
  subgraph acl["ACLGraph：一次 capture，之后 replay"]
    x["hidden"] --> fuse1["AddRMSNormQuant inplace"]
    r["residual"] --> fuse1
    fuse1 --> qkv["QKV GEMM"]
    qkv --> qkr["QKNormRoPE"]
    qkv --> v["V"]
    qkr --> attn["Attention"]
    v --> attn
    attn --> o["O GEMM"]
    o --> fuse2["AddRMSNormQuant inplace"]
    fuse1 --> fuse2
    fuse2 --> gu["GateUp GEMM"]
    gu --> swiglu["SwiGLU"]
    swiglu --> down["Down GEMM"]
    down --> out["layer out"]
  end
```

相对“只做融合”，这里多了三件事：

- `RMSNorm` 等从非原地改回原地
- Functionalize 插入的 `Copy` 被还原掉
- Host 不再逐算子下发，而是一次 `replay`

**注意：** Host 一次 replay ≠ Device 只有一个 kernel。Device 上仍可能是约 9 个独立 task。

### 3.4 Super Kernel 后

capture 完成后调用 `aclgraph.super_kernel_optimize()`：

```mermaid
flowchart TB
  subgraph sk["Super Kernel：一次 Device launch"]
    k1["AddRMSNormQuant"] --> k2["QKV GEMM"]
    k2 --> k3["QKNormRoPE"]
    k2 --> k4["V"]
    k3 --> k5["Attention"]
    k4 --> k5
    k5 --> k6["O GEMM"]
    k6 --> k7["AddRMSNormQuant"]
    k7 --> k8["GateUp GEMM"]
    k8 --> k9["SwiGLU"]
    k9 --> k10["Down GEMM"]
  end
  in["hidden / residual"] --> sk
  sk --> out["layer out"]
```

对外只看到一个 Super Kernel；内部仍是融合后的那些子 kernel，按依赖做核内调用与同步。

若某个算子不支持 Super Kernel（例如某个自定义 Attention），图会裂开：

```text
Host: replay(ACLGraph)
Device:
  SuperKernel_1 { AddRMSNormQuant → QKV → QKNormRoPE }
  Attention                          ← 不支持，单独执行
  SuperKernel_2 { O → AddRMSNormQuant → GateUp → SwiGLU → Down }
```

### 3.5 对照表

| 版本 | 图上节点 | Host 下发 | Device 执行 | 主要变化 |
|---|---|---|---|---|
| 基线 | ~18 个独立算子 | 每个算子一次 | 每个算子一次 launch | 无 |
| 算子融合 | ~10 个，部分变融合算子 | 仍可逐个下发 | kernel 变少变胖 | 改计算图语义 |
| 图优化 + ACLGraph | 节点接近融合后 | 一次 replay | 仍是多个 kernel / task | 原地化、去拷贝、图捕获 |
| Super Kernel | 对外 1 个大核 | 仍一次 replay | 可融合段一次 launch | 二进制级打包子 kernel |

## 四、常见理解纠偏

### 4.1 “算子融合是不是图优化？”

**是。** 融合是图优化里的一类 pass。图优化还包括原地化、去 `Copy`、布局调整等。

### 4.2 “ACLGraph 一次 replay，是不是和 Super Kernel 一样只要一次 launch？”

**Host 侧看起来像，Device 侧不一样。**

| | ACLGraph capture/replay | Super Kernel |
|---|---|---|
| Host 做什么 | 把整段执行录成一张图，之后一次 replay | 依赖图捕获，本身不替代 ACLGraph |
| Device 做什么 | 图里仍按依赖执行多个 kernel / task | 多个已编译 kernel 收成一个大 kernel，一次 launch |
| 主要省什么 | Host 逐算子下发的开销 | Device 上 kernel 之间的调度等待、launch、算子头开销 |
| 本项目入口 | `ACLGraphWrapper` | capture 后 `aclgraph.super_kernel_optimize()` |

比喻：

- **ACLGraph**：Host 对司机说一次“按这张路线图开完全程”。路上仍有多个站点，每个 kernel 仍要在 Device 上被调度一次。
- **Super Kernel**：把其中一段连续站点收成一班直达车。Device 上只发一次车，站点变成车内停靠。

边界：

- `PIECEWISE` 模式下，一层可能对应多张小图，replay 次数会多于 1。
- Super Kernel 遇到不支持的算子会断开，一张图里可能留下多个 Super Kernel 段，外加若干普通 kernel。

### 4.3 “ACLGraph 之后仍是 9 个 kernel，相对 Super Kernel 多付了什么？”

Host 已经不用逐个下发；Device 上这 9 个 kernel 仍是 **9 个独立 task**。相对 Super Kernel，多出来的主要是 **task 之间的调度与空隙**：

1. **每个 kernel 仍要被 Device 调度一次**  
   Runtime / Task Scheduler 仍要为每个 kernel 建 task、入队、启动 AICore。

2. **kernel 与 kernel 之间有等待空隙**  
   前一个 kernel 全部 core 结束后，后一个才能开始；这段时间 Cube/Vector 往往空转。

3. **每个 kernel 都有自己的“算子头”开销**  
   参数准备、Scalar 初始化、流水线拉起。9 个 kernel 就付 9 次。  
   Super Kernel 可用 `SetNextTaskStart` / `WaitPreTaskEnd` 让后一个子 kernel 的头部指令提前跑，形成跨算子流水。

示意时间线（数字仅示意）：

```text
# ACLGraph，仍是 9 个 kernel
K1 compute | gap | K2 compute | gap | ... | K9
   10µs      2µs     10µs       2µs
总时间 ≈ 9×10 + 8×2 = 106 µs

# Super Kernel
SuperKernel { K1 → K2 → ... → K9 }
总时间更接近 90 µs，外加一次 Super Kernel 启动
```

Decode、小 batch 时每个 kernel 本身很短，这些空隙占比会更大。

**Super Kernel 省不下什么：**

- 子 kernel 内部的计算量还在
- 若中间结果本来就要写回 HBM，这笔访存通常还在
- 真正减少 HBM 往返的，主要还是**源码级 / 图上级算子融合**

### 4.4 三层分工一句话

| 优化 | 主要省掉的消耗 |
|---|---|
| 算子融合 | 中间结果写回、部分重复计算、部分 launch |
| ACLGraph | Host 逐 kernel 下发 |
| Super Kernel | Device 上多 kernel 之间的调度、等待、算子头开销 |


## 五、叠加过程（同一条链路逐步叠）

仍用第三节那层 decode 图。

**Step A. 基线 eager**

```text
Host:  Add → RMSNorm → Quant → QKV → QNorm → KNorm → RoPE → Attn → O → Add → RMSNorm → Quant → GateUp → SiLU → Mul → Down
Device: 每个算子单独 launch，中间有调度空隙
```

**Step B. 先做算子融合**

```text
Host:  AddRMSNormQuant → QKV → QKNormRoPE → Attn → O → AddRMSNormQuant → GateUp → SwiGLU → Down
Device: kernel 变少、变胖，但仍是多个 kernel
```

**Step C. 再做其余图优化 + ACLGraph**

```text
Host:  replay(ACLGraph)          ← 一次提交整张图
Device:
  AddRMSNormQuant → QKV → QKNormRoPE → Attn → O → AddRMSNormQuant → GateUp → SwiGLU → Down
  仍是多个 kernel，只是不用 Host 逐个下发
```

**Step D. 最后 Super Kernel**

```text
Host:  replay(ACLGraph)          ← 仍是一次提交
Device:
  SuperKernel {
      AddRMSNormQuant → QKV → QKNormRoPE → Attn → O →
      AddRMSNormQuant → GateUp → SwiGLU → Down
  }                              ← Device 一次 launch，内部按依赖调用子 kernel
```

叠加顺序可以记成：

> **先改图上的算子，再改 Host 怎么提交，最后改 Device 怎么把剩下的 kernel 捆起来跑。**

## 六、参考入口（vLLM Ascend）

| 主题 | 位置 |
|---|---|
| Graph Mode 用户指南 | `vllm-ascend/docs/source/user_guide/feature_guide/graph_mode.md` |
| ACL Graph 设计 | `vllm-ascend/docs/source/developer_guide/Design_Documents/ACL_Graph.md` |
| Npugraph_ex | `vllm-ascend/docs/source/developer_guide/Design_Documents/npugraph_ex.md` |
| Fusion Pass Manager | `vllm-ascend/vllm_ascend/compilation/graph_fusion_pass_manager.py` |
| ACLGraph + Super Kernel 调用 | `vllm-ascend/vllm_ascend/compilation/acl_graph.py` |
| 编译配置项 | `ascend_compilation_config`：`enable_npugraph_ex` / `enable_static_kernel` / `enable_super_kernel` |
| CANN Super Kernel 原理 | 昇腾文档：SuperKernel Principles / TorchNPU SuperKernel Fusion |



---

第三轮学习20261223 megakernel
学习和参考文章：
[拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s/xRQY6XOAbV4OyzuJ9AHskg)

[一个程序跑完 92 层：Megakernel 如何把几百次启动合并成一次](https://mp.weixin.qq.com/s/Ws-FusF-O5IXnbFEE20TbQ)  这篇文章质量很好

## megakernel 

### 文章：一个程序跑完 92 层——Megakernel 如何把几百次启动合并成一次

| 项 | 内容 |
|---|---|
| 原文 | [一个程序跑完 92 层：Megakernel 如何把几百次启动合并成一次](https://mp.weixin.qq.com/s/Ws-FusF-O5IXnbFEE20TbQ)（老许漫谈 AIInfra） |
| 源头 | 斯坦福 Hazy Research《Look Ma, No Bubbles!》(2025-05)；后续含 Inferact TPU、NVIDIA CentML、CMU MPK、浪潮「超级算子」等 |
| 一句话 | **本质不是让芯片算得更快，而是让芯片少被叫醒、少等搬运，一次把活干完。** |

#### 1. 背景：从「堆规模」到「Token 速度」

行业评估焦点从芯片数量 / 显存，转向同等硬件下每用户每秒能吐多少 Token。围绕 Kimi K3（2.8T MoE）等大模型，各家几乎同时交出「整网塞进一个 kernel」的成绩单：

| 团队 | 做法 | 公开口径（勿直接横向比绝对值） |
|---|---|---|
| Inferact（TPU） | `tpu-megakernels`，92 层装进一个程序 | 16×TPU v7，低并发约 709 tok/s |
| NVIDIA CentML | 约 1.2 万行 CuTe DSL 解码 Megakernel | 同硬件约 1.68×；约 423 tok/s/user |
| 浪潮 SD200 Ultra | 本土超节点上的「超级算子」 | 单 Token 时延约 5.85 ms（≈170 tok/s） |
| 斯坦福 Hazy | Llama-1B 整网前向一个 megakernel | H100 带宽利用率约 78%，相对 vLLM/SGLang 约 1.5×+ |

名字不同（巨内核 / Megakernel / 超级算子），思路相同：**把几百次 kernel 启动合并成一次。**

#### 2. 痛点：两堵墙

Decode 常是 **memory-bound**：算力单元大量时间在等数据，而不是在算。

| 墙 | 现象 | 代价 |
|---|---|---|
| **访存空泡** | 每层几十个算子，生成一个 Token 要发射几百次 kernel；即使 CUDA Graph，H100 单次启动仍约 µs 级；收尾阶段大量 SM 空转；下一算子还要等权重 / 激活加载 | 小 batch 下 vLLM/SGLang 往往只用到约一半显存带宽 |
| **跨卡等待墙** | MoE / TP 跨卡交换极频繁；每次同步若走 Host 调度 + Barrier，算力在「等隔壁」中空耗 | 通信与计算串行，等待被放大 |

传统融合（如 FlashAttention）仍是**手工针对热点算子**；面对 92 层 + MoE 路由，手写不可扩展。MegaKernel 的思路是：**别一个个组了，把整栋楼当成一层来盖。**

#### 3. 四个关键设计

| 设计 | 做什么 | 代表 |
|---|---|---|
| **融图为一** | 先看透整网依赖，在更细粒度（甚至 SM 级）重排计算图，抹平「一算子一 kernel」边界 | Hazy 的 instruction-interpreter；CMU MPK 的 SM 级计算图 |
| **一次启动、全程驻留** | Persistent kernel：启动一次后常驻，从第 1 层跑到最后一层；层间同步改走设备端协作组，不再靠 CPU 回合 | Llama-1B 整网 megakernel；Inferact「垂直切分」92 层 |
| **算搬重叠** | kernel 内部编排：算本层的同时加载下一层权重；细粒度计算-通信 overlap | MPK 去中心化 SM 调度；超节点显存直连降通信时延 |
| **自动生成** | 编译器 / AI 辅助写巨内核，降低手写门槛 | MPK：几十行 Python → HF 模型巨内核；CentML AI 辅助 CuTe；浪潮「模型在环」调优 |

门槛：设备端同步稍有不慎就是死锁 / 竞态；这是工程难度所在。

#### 4. 效果与边界

**适合：** 头部模型固定、用量大、追求单用户低并发延迟 / Token 成本（超节点、Agent、推理云）。

**不太适合（边界在后移）：** 模型频繁换代、同时伺候很多小模型——重写 / 编译摊不开；轻量融合往往够用。自动编译器成熟后，这条边界会后移。

**对工程师的意义：** 下一站不是把某个算子再快 10%，而是重新定义「一次计算」的边界——把整个模型当成一个算子来设计。

#### 5. 与前文对照（便于记忆）

```text
算子融合     → 少写 HBM、少几个小 kernel
图 / ACLGraph → 少 Host 逐次下发
Super Kernel → Device 上多 task 调度空隙变小（昇腾二进制打包）
Megakernel   → 持久化：整层/整网一次启动 + 算搬重叠（本文主线）
```



### 文章：拆解 GPU Megakernel 性能神话——重叠收益为何被高估与低估

| 项 | 内容 |
|---|---|
| 原文 | [拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s/xRQY6XOAbV4OyzuJ9AHskg) |
| 论文 | *Understanding GPU Megakernels: Why Residency Can Mislead*（UCSD / RadixArk，[arXiv:2611.00495](https://arxiv.org/abs/2611.00495)） |
| 平台 | H100；基准含 ThunderKittens、VDCores |
| 核心论断 | **CTA 驻留会双向误导对有效重叠机会的判断**——既会低估分离内核潜力，也会高估 Megakernel 收益 |

### 1. Megakernel 是什么

**Megakernel（大内核）**：把多个算子放进**同一个持久化 GPU grid**，让 CTA 跨算子常驻运行。

相对「每个算子一个独立 kernel」：

- 避免重复 kernel 启动
- 可在当前算子未完成时预取后继权重
- 可联合调度多个就绪任务

常见路线：ThunderKittens（静态驻留解释器）、VDCores（内存核与计算核解耦）、MPK（动态分发就绪任务）。

> 注意：Megakernel ≠ 传统「两个小算子融成一个算子」。表面都是「一个大 kernel」，但核心是**执行组织（持久化 / 跨算子调度）**，不是单纯减少 HBM 写回。

#### 与昇腾 Super Kernel 的区别（复习）

| | Megakernel（本文 / GPU 语境） | Super Kernel（昇腾） |
|---|---|---|
| 本质 | 持久化大内核执行组织 | 二进制级多 kernel 打包 |
| 是否改算子实现 | 常伴随重写 / 解释器式子指令 | 基本不改，子 kernel 仍是原实现 |
| 关键点 | CTA 常驻、跨算子预取、联合调度 | 减 Device task 调度空隙与算子头开销 |


### 2. 文章要回答的问题

端到端对比常把三件事混在一起：

1. 算子实现本身更优
2. 同步协议更松（甚至不正确）
3. 持久化执行组织本身

本文用**控制变量**：算子代码、寄存器 / 共享内存占用不变，只改执行组织，回答：

> Megakernel 哪些收益不可替代？哪些可用分离内核 + 现有 CUDA 特性复现？

### 3. 关键结论（四条）

#### 3.1 启动重叠：PDL 几乎就能复现

| 方案 | 相对「有序持久化」TK 基准 |
|---|---|
| 标准 CUDA Graph 分离内核 | 慢约 **98.1 µs** |
| 仅 PDL（启动重叠） | 基本追平 |
| PDL + 早期权重加载 | 快约 **60.9 µs（约 5.7%）** |

**PDL（Programmatic Dependent Launch）**：生产者尚未完全结束时就可启动后继；后继可先做初始化 / 预取，消费依赖数据前再 `griddepcontrol.wait`。

机制是「滚动尾部」：不同 SM 上 CTA 退出时间交错，空出来的 SM 上后继 CTA 先进入准备，不必同 SM 共存。

> 启示：不要一上来就做整网 Megakernel；先用 CUDA Graph + PDL。

#### 3.2 持久化预取更大，但正确同步会吃掉优势

- 持久化预取绝对收益更大（文中约 114.8 µs vs 分离 61.5 µs）
- 但有解释器 / 分发开销；加上正确 release-acquire 后，同步成本上升（有预取时有序化约 +73.5 µs）
- 许多「Megakernel 很快」的结果依赖**松弛同步**，存在脏读风险，不可直接当真

同步要点：仅 volatile 轮询不够；需要 GPU 作用域 release（如 `MEMBAR.ALL.GPU`）+ acquire（如 `CCTL.IVALL`）。预取流量越大，release 往往越贵。

#### 3.3 真正壁垒：整 CTA 资源准入

预取往往只需少量共享内存页，但分离内核后继必须拿到**完整 CTA** 才能启动。

- 持久化 CTA：可用自己已持有的空闲页提前加载权重
- 分离 + PDL：寄存器 / 共享内存被前驱占满时，后继进不去

缩小 CTA 让两算子共存？单点可能变快，整步延迟常变差（挤占后续算子资源）。理想方向是硬件支持更细粒度资源接口（部分准入、按阶段释放），而不是把所有算子塞进一个大内核。

#### 3.4 联合调度：共驻 ≠ 收益

共驻不创造资源，只有用上**瓶颈资源的空闲容量**才有净收益。

| 场景 | 结论 |
|---|---|
| GEMM + AllReduce 重叠 | 48 点中多数融合更慢；预留通信 SM 若导致波次 1→2，常得不偿失 |
| 波次尾部填充 | 需有足够就绪 tile，且负载非带宽饱和；H100 约 32 SM 即可打出 ~95% 带宽 |
| 常驻 worker 利用率 | 文中路径上大量时间在等依赖（约 25%–40% 在干活），「常驻多」≠「并行度高」 |


### 4. 实践准则（可落地）

1. **预取与同步联合调优**：算净收益时必须开正确内存序；只看预取、不管 release 成本会高估。
2. **提前准入做全链路核算**：为早进后继而缩小当前 CTA，可能拖慢整条链。
3. **预留 SM 前先查波次边界**：通信预留导致主任务多一波，阶跃损失常大于重叠收益；对比时两边各自调到最优。

务实顺序：

```text
CUDA Graph（消 Host） → PDL（跨 kernel 早期准备） → 正确同步下再调预取
                                        ↓
                         仍不够，再评估是否值得上 Megakernel
```

### 5. 一句话收束

- Megakernel = **持久化执行组织**，不是普通算子融合。
- 启动重叠多半可用 **PDL + 分离内核** 拿到；持久化的独特处主要在更强预取，但正确同步与运行时开销会抵消。
- 真正缺的是**细粒度跨 kernel 资源复用**；Megakernel 是当前硬件能力下的过渡方案，不是终点。
- 对照前文：算子融合省访存；ACLGraph / CUDA Graph 省 Host；Super Kernel 省 Device 多 task 空隙；Megakernel 追求跨算子常驻与重叠——层次不同，勿混用名词。

---




