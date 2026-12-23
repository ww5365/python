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

**关键区别**：重放阶段，Host 只发起**一次** `replay()` 调用，整个执行序列在设备侧连续跑完，**消除了每个算子各自的 launch 与同步开销**。这就是 **vLLM 静态图执行模式**在昇腾上的落地方式。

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
> 感知2：图优化分两个层面: cann侧GE图编译优化 + vLLM-Ascend侧ACLGraph运行优化
> 感知3：算子融合 主要利好cann侧GE图编译优化


---

## 一、三者分别是什么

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

---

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

---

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

---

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

---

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

---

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
