# 推理技术洞察｜Megakernel：Decode 真正要收的，是启动空泡、跨算子预取和执行边界

小 batch Decode 经常不是算力不够，而是芯片大部分时间在等：等上一个 kernel 收尾，等下一次启动，等权重从 HBM 搬进来，等隔壁卡把 AllReduce 做完。2025 年以来，斯坦福 Hazy Research、CMU MPK、Inferact 的 TPU 实现、NVIDIA 在 vLLM 上的 Kimi K3 解码路径，以及浪潮「超级算子」，都在改同一件事：把「一个算子一次启动」的边界往后推，让计算和搬运尽量叠在一起。

对推理团队来说，真正要回答的问题不是「要不要上一个叫 Megakernel 的名词」，而是三件更具体的事。第一，当前瓶颈是 Host 下发、Device 启动空隙、访存空泡，还是跨卡同步。第二，现有栈里已经有的融合、图捕获和 Super Kernel，分别吃掉了哪一段。第三，公开成绩单里哪些是整网持久化内核，哪些是模块级融合加 PDL，哪些还叠了投机解码和专用硬件。本文以一手博客、论文、开源仓库和厂商发布材料为准，把机制拆开，再落到我们现有昇腾推理栈需要核对的约束。文中性能数字均来自外部公开材料；涉及业务和昇腾平台的部分，只给出可借鉴方向与待验证思路。

## 1. 技术背景与核心问题

Decode 阶段，尤其是单序列、小 batch，负载通常是 memory-bound。每生成一个 token，都要把本步用到的权重从 HBM 读一遍；矩阵乘本身往往很快，真正拉长步长时间的，是权重和激活没到、上一个 kernel 还没收完、以及跨卡数据还在路上。堆更多芯片，并不能按比例缩短这一段。

传统推理引擎把一层 Transformer 拆成一串 kernel：RMSNorm、QKV、RoPE、Attention、输出投影、MLP、通信。几十层叠下来，一步 Decode 就是几百次启动。每次启动前后都有 setup / teardown；下一个 kernel 还要等上一个 grid 里所有 thread block 结束。Hazy Research 在 H100 上测过：普通 CUDA stream 的空 kernel 启动大约 2.1 µs，CUDA Graph 后仍大约 1.3 µs。这段时间 GPU 几乎不做有用功。更隐蔽的浪费有两处。一是收尾阶段 SM 空转：一个 512 个 thread block 的算子，放到 148 个 SM 的芯片上，尾波会空出几十个 SM。二是下一个 kernel 启动后，还要再等权重和激活加载，流水线出现空泡。

跨卡是第二堵墙。万亿参数 MoE 单卡装不下，每步都要做专家路由后的通信。如果每次交换都回到 Host 调度，再插入整网 Barrier，计算单元就会在「等隔壁」里空转。通信本身慢，和通信与计算完全串行，是两笔账。

这两堵墙一直都在。它们现在更疼，是因为低并发、长上下文和 Agent 多轮调用，把「每用户每秒多少 token」重新变成了核心指标。Kimi K3 这类 2.8 万亿参数 MoE，又把跨卡通信推到每步关键路径上。公开解读文章把这一轮竞赛收成一句话：Megakernel 的本质不是让芯片算得更快，而是让芯片少被叫醒、少等搬运。这句话方向对，但落地时必须再拆一层：各家交出来的并不都是「整网一个 kernel」。

![公开解读把本轮 Token 速度竞赛收成「几百次启动合并成一次」](images/fig01.png)

图 1　公开解读文章的总览图。图中并列了斯坦福、Inferact、NVIDIA CentML 和浪潮超节点的成绩。这些数字口径不同，后文按一手材料拆开，不把它们当成同一基准上的横向排名。

对我们现有栈，这个问题可以收成一张对照表。算子融合减少中间写回和 kernel 个数；ACLGraph / CUDA Graph 减少 Host 逐算子下发；昇腾 Super Kernel 把已编译的多个 kernel 收成一次 Device launch；MegaMoE 是手写的 MoE 大融合算子。Megakernel 再往前走一步：让执行单元跨算子常驻，并在当前算子还没结束时预取后继权重、按更细依赖启动后继任务。四层可以叠加，但不能互相替代。

## 2. 核心技术原理与架构设计

### 2.1 先分清四层，再谈「一个程序跑完整个模型」

公开讨论里，Megakernel、超级算子、Super Kernel、MegaMoE 经常被写成同一件事。它们解决的开销并不相同。

| 层次 | 改什么 | 典型手段 | 主要省下的开销 |
| --- | --- | --- | --- |
| 算子融合 | 计算图节点 | FlashAttention、AddRMSNorm、SwiGLU | 中间结果写回 HBM，以及若干次启动 |
| 图捕获回放 | Host 提交方式 | CUDA Graph、ACLGraph | CPU 逐算子下发和同步 |
| 二进制打包 / 模块融合 | Device 上一段子图 | 昇腾 Super Kernel、浪潮超级算子、MegaMoE | Device 调度空隙，或模块内通信与计算串行 |
| 持久化 Megakernel | 整步或整网的执行组织 | Hazy Llama-1B、MPK、Inferact TPU megakernel | 跨算子启动边界、跨层预取、细粒度依赖 |

Megakernel 的核心不是「把两个小算子焊成一个」，而是执行组织：一个持久化 grid 或一段常驻程序，跨算子继续跑；后继任务在依赖满足、片上存储可用时就可以开始准备。传统融合仍然重要，但它通常停在热点子图。面对 92 层、MoE 路由和跨卡通信，只靠手工把每个热点再快 10%，很难消掉 kernel 边界上的空泡。

![Decode 的两堵墙：算子间访存空泡，以及跨卡通信等待](images/fig02.png)

图 2　左：小算子串行执行，启动、收尾和访存等待把 SM 空出来。右：多卡之间频繁通信，若同步点过粗，一张卡算完也要等其他卡。这张图是机制示意，不是某次实测波形。

### 2.2 斯坦福路径：解释器、分页共享内存和计数器同步

Hazy Research 2025 年 5 月的博客《Look Ma, No Bubbles!》把 Llama-3.2-1B 的整段前向收进一个 megakernel。他们面对的是 batch size 1、强 memory-bound 的低延迟场景：vLLM 和 SGLang 在 H100 上最多用到大约一半显存带宽。

实现上有三件事必须同时成立。

1. **指令 + 片上解释器。** 前向被拆成一组指令，例如融合的 RMSNorm+QKV+RoPE、Attention、O 投影加残差、融合的 RMSNorm+UpGate+SiLU、Down 投影加残差，以及最后的 RMSNorm+LM head。每个 SM 按预先排好的指令序列执行。调度在 Python 侧完成，同一份 schedule 可以复用很多步。
2. **分页共享内存。** 权重从 HBM 进 shared memory。下一指令要提前加载，前提是有地方放。他们把 H100 上前 213 KB shared memory 切成 13 个 16 KiB 页，指令显式申请和释放；解释器把释放的页交给下一指令，让加载尽早发出。
3. **计数器同步。** 没有 kernel 边界之后，CUDA 不再保证输入已经就绪。他们在全局内存放一组计数器：指令完成时加一，后继指令等到目标值再读。MLP 的 down projection 还按 4 个 chunk 分别计数，不必等整段 hidden state 写完。

这条路径证明了整网持久化在小模型、单卡、低延迟 Decode 上可以成立。它也暴露了代价：同步、页管理和解释器本身都有开销。博客给出的 B200 前向拆分里，激活存储与再加载、同步和 setup 仍然占掉相当一部分时间；真正花在等权重上的时间已经很短，说明流水线起来了，但激活依赖和同步还在。

### 2.3 MPK：把 SM 级任务图做成编译器和运行时

手写整网 megakernel 很难跨模型复用。CMU 的 Mirage Persistent Kernel（MPK，arXiv:2512.22219）把这件事做成编译器加运行时：把多卡推理自动收成一个 persistent mega-kernel。

MPK 引入 SM 级图 `t Graph`。节点是单个 SM 上的 task 或同步 event。传统计算图只看到算子之间的依赖；`t Graph` 能看到「某个 AllReduce tile 只依赖对应的 MatMul tile」。这样，计算和通信可以按 tile 重叠，而不必等整个前序 kernel 结束。运行时在一个 mega-kernel 里做去中心化调度：worker SM 领任务，scheduler SM 处理事件。论文实现里，A100 / H100 / B200 分别留出一部分 SM 做调度，其余做计算。

对工程的含义是：自动 megakernel 的前提仍然是「看透依赖」。只有依赖细到 tile / SM，跨算子流水线和计算-通信重叠才排得出来。粗粒度的算子 Barrier，即使外面套了一个大 kernel，也排不出这些重叠。

![把独立算子重排成 SM 级任务图](images/fig03.png)

图 3　上：传统「一个算子一个 kernel」。下：在一个 megakernel 内按依赖重排加载、计算和输出。图是公开解读的示意，对应的一手机制是 Hazy 的 instruction-interpreter，以及 MPK 的 SM 级 `t Graph`。

### 2.4 一次启动、全程驻留，同步必须改到设备侧

持久化内核的直接收益，是把启动次数从「每层很多次」降到「一步一次」甚至「整网一次」。Hazy 的 Llama-1B 是整段前向一个 kernel。Inferact 的 Kimi K3 实现，是把 92 层 MoE 收进一次 Pallas 调用，层循环留在 kernel 内部，按层号在 KDA 和 MLA 之间选择。

![小算子反复启动，对比持久化内核一次启动后常驻](images/fig04.png)

图 4　上：每层独立启动、计算、退出。下：一次启动后常驻，层间改走设备侧同步。图中「92 层」对应 Kimi K3 的公开实现口径；Hazy 的学术原型是 Llama-1B 的 16 层前向，不是同一模型。

常驻之后，层间同步不能再靠 CPU 回合，否则启动开销会从 Host 回到 Device 门口。常见做法是设备侧计数器、cooperative group，或通信库提供的信号等待。这件事难，是因为同步写松了会出现脏读，写紧了又会把预取收益吃回去。NVIDIA 在 vLLM 博客里也记录过一次真实问题：编译器把激活读取提前到同步等待之前，后来把这类 load 限制为静态权重才修好。正确性不能只靠短 kernel 单测。

### 2.5 重叠的前提是片上存储和细粒度依赖，通信墙还要硬件配合

光「不退出」不够。当前算子在算的时候，下一份权重就要开始搬。Hazy 靠分页 shared memory；Inferact 靠 TPU v7 每个 TensorCore 上 64 MiB 的软件管理 VMEM，以及显式异步 DMA。他们的博客写得很具体：第 N+1 层的注意力投影权重，可以在第 N 层还在做 routed expert 和通信时就开始搬。GPU 的 shared memory 按 SM 切开后，每个 SM 能提前囤的权重少得多，所以 GPU 上更常见的是 L2 prefetch、PDL，以及模块内融合，而不是直接复刻 TPU 的跨层囤货方式。

![串行的算完再搬，对比计算与搬运重叠](images/fig05.png)

图 5　上：计算和搬运串行，中间留下空泡。下：同一时间段内边算边搬。右侧的 0.69 µs 和 AllReduce 降低 3.5 倍，来自浪潮 SD200 Ultra 发布材料，属于超节点互连优化，不是 megakernel 单独贡献。

跨卡等待墙往往要硬件和软件一起拆。MPK 把 AllReduce 拆成 NVSHMEM 传输 task 和本地 reduce task，让通信按 tile 触发后继计算。浪潮 SD200 Ultra 则从互连下手：统一编址、对称内存、GPU 显存直连。厂商口径是跨芯片访问时延 0.69 µs、AllReduce 通信时间降低 3.5 倍。这些数字说明通信路径变短了；它们不能直接记到「超级算子」或 Megakernel 名下。

## 3. 关键实现机制与优化策略

### 3.1 各家落地的粒度并不一样

把公开实现按粒度排开，差别比成绩单上的 tok/s 更重要。

| 实现 | 融合范围 | 执行形态 | 一手材料里的关键约束 |
| --- | --- | --- | --- |
| Hazy Llama-1B | 整段前向 | 单卡 persistent megakernel | 指令解释器、shared memory 分页、计数器同步 |
| MPK | 整模，含多卡通信 | 编译生成的 persistent mega-kernel | SM 级 `t Graph`，调度 SM 与 worker SM 分离 |
| Inferact TPU | Kimi K3 的 92 层 Decode | 一次 Pallas 调用，层循环在 kernel 内 | 16 颗 TPU v7、64 MiB VMEM、跨层异步预取 |
| NVIDIA / vLLM Kimi K3 | Decode 专用路径 | 约 1.2 万行 CuTe DSL；一层从 23 个 kernel 收到 13 个，放进 CUDA Graph，并用 PDL / 侧流预取衔接 | 仅 Decode，batch 1–64，TP8/TP16，GB300；Prefill 和混合 batch 回退原路径 |
| 浪潮超级算子 | KDA、Gated MLA、MoE 等模块 | 通算融合、Tile 级流水的大算子 | 算子数约降到 1/10；同时依赖超节点互连 |
| VDCores | 研究型运行时 | 把 memory core 和 compute core 拆开，用显式依赖重连 | 5 条计算指令 + 23 条访存/控制指令；博客口径相对 MPK 代码少 67%、快约 12% |

NVIDIA 这条路径尤其容易被标题带偏。SemiAnalysis 称之为 megakernel，vLLM 博客的原话是 fused CuTe DSL kernels：一层仍有 13 个 kernel，只是从 130 µs 收到 69 µs，并靠融合通信、侧流预取和 CUDA Graph 把空隙压下去。它抓住了 Megakernel 的目标，但执行形态更接近「专用 Decode 路径 + 更少的 kernel + 更松的跨 kernel 衔接」，不是 Hazy / Inferact 那种整网一个程序。

浪潮「超级算子」同样是模块级融合，不是 92 层一个 kernel。新智元转述的对比也承认：Inferact 把整个解码过程收成一个算子，浪潮收的是 KDA、Gated MLA、MoE 这些模块。两者都在减少停靠，合并范围不同。

### 3.2 自动生成降低手写成本，但不取消验证成本

![编译器自动生成，以及模型在环调优](images/fig06.png)

图 6　左：MPK 一类编译器把高层描述收成面向特定硬件的巨内核。右：模型在环，按画像、生成、跑测、迭代改融合策略。后者对应浪潮公开材料里的「K3 优化 K3」，以及 NVIDIA 博客里的 agent-assisted kernel 开发。

MPK 的价值是把「手写 CUDA」换成「几十行 Python 描述输入输出，再编译」。项目页写明，相对常规 kernel-per-operator 系统，延迟最多降低 1.7 倍。VDCores 走另一条抽象：计算和访存拆成不同虚拟核，依赖满足且本地存储足够时，load 就可以先发。WukLab 博客称，用这套指令集能拼出 Qwen-8B 推理所需算子，相对 MPK 代码量少 67%、性能高 12% 以上。后续论文 arXiv:2605.03190 给出的更大范围结果是：48 组模型/硬件/batch 上几何平均 1.31 倍。两套数字来自不同文本，引用时要分开。

NVIDIA 和浪潮都把大模型或 Agent 放进了优化环。NVIDIA 的 vLLM 博客同时强调：agent 写核的速度已经超过人工逐行审查，所以必须把优化隔离在模型代码内、限定硬件和 batch 范围，并用正确性与性能套件验收。对我们来说，自动生成可以缩短第一版，不能替代数值回归、同步正确性和回退路径。

### 3.3 持久化不是免费午餐：PDL 能拿回一部分，正确同步会吐回一部分

UCSD / RadixArk 的论文 *Understanding GPU Megakernels: Why Residency Can Mislead*（arXiv:2611.00495）专门拆过这件事。他们在 H100 上把 ThunderKittens 和 VDCores 的 megakernel，用原来的算子代码重构成分离 kernel，只改执行组织。结论对我们很有用：

1. 启动重叠这一段，PDL 几乎就能复现。分离 kernel 加上 PDL 和早期权重加载后，TK 重构路径的 decode step 还快了约 5.7%；VDCores 在双方都做对内存序之后，性能接近。
2. 持久化预取的绝对收益可以更大，但解释器、分发和正确的 release-acquire 同步会把优势吃掉。只看预取、不管完成信号的内存序，会高估 Megakernel。
3. 真正难被分离 kernel 复现的，是整 CTA 资源准入：后继 kernel 必须拿到完整 CTA 才能启动，即使前驱已经空出一部分 shared memory。持久化 CTA 可以在自己还没退休时复用这些页。
4. 共驻不等于收益。为通信预留 SM，可能让 GEMM 多出一个 wave，重叠收益被阶跃损失抵消。带宽已经打满时，再填空闲 SM 也几乎没有用。

这篇论文把实践顺序说得很清楚：先用 Graph 消 Host 开销，再用 PDL 做跨 kernel 早期准备，在正确同步下核算预取净收益；仍然不够，再评估是否值得上整网 Megakernel。它也提醒我们：公开对比如果混进了更松的同步或更好的算子实现，就不能把加速全部记到「常驻」上。

### 3.4 和昇腾现有机制怎么对齐

我们当前推理栈以昇腾 NPU 和 vLLM-Ascend 为主。仓库学习笔记里已经把几层机制分开：

- 融合 pass 减少图上的节点，例如 `AddRMSNormQuant`、`QKNormRoPE`、`SwiGLU`。
- `npugraph_ex` 做 FX 图优化，ACLGraph 负责 capture / replay，主要省 Host 下发。Host 一次 replay，不等于 Device 上只剩一个 kernel。
- Super Kernel 在静态 kernel 和 ACLGraph 之上，把可融合段收成一次 Device launch；子 kernel 仍是原来的实现。某个 Attention 若不支持，图会裂开。
- MegaMoE 是另一类手写大融合，把 dispatch / GEMM / SwiGLU / combine 收进一个核，入口和 Super Kernel 不是同一条。

这四层已经覆盖了「少写 HBM、少 Host 下发、少 Device 调度空隙、少 MoE 中间搬运」。它们还没有覆盖 GPU 语境里 Megakernel 最独特的两件事：跨算子常驻后的片上预取，以及 tile 级计算-通信重叠。昇腾上对应的硬件接口、同步原语和片上存储模型与 CUDA SM / TPU VMEM 都不同，不能把 H100 或 TPU v7 的 megakernel 直接翻译过来。

## 4. 性能数据与收益分析

本节数字全部来自公开一手或厂商材料。它们说明各团队在自己的口径下测到了什么，不代表我们集群上的时延或吞吐。不同硬件、是否投机解码、统计的是 tok/s 还是 tok/s/user，都不能直接相减。

### 4.1 学术与编译器路径

| 项目 | 公开数字 | 适用边界 |
| --- | --- | --- |
| Hazy，H100 带宽利用率 | 从主流引擎不到 50% 提到 78% | Llama-3.2-1B，单序列，bfloat16 |
| Hazy，相对 vLLM / SGLang | H100 上约 2.5× / 1.5× 以上 | 32 token prompt，生成 128 token，无投机 |
| Hazy，前向时延 | H100 低于 1 ms；B200 低于 680 µs | 同上，低延迟单序列 |
| Hazy，启动开销 | stream 约 2.1 µs，CUDA Graph 约 1.3 µs | H100 上空 kernel 测量 |
| MPK，相对 vLLM / SGLang | 单 batch 约 1.0–1.7× | 五款模型，A100/H100/B200，论文 v2 |
| MPK，多卡 | 8 张 H100 上相对 vLLM/SGLang 约 1.1–1.4× | Qwen3-1.7B，张量并行 |
| MPK，Qwen3-8B 启动账 | 每 token 293 次 kernel launch；B200 上 CUDA Graph 后每次约 0.8 µs，合计约 0.2 ms | 说明 Graph 之后仍有 Device 侧空隙 |
| MPK，流水线消融 | 最终线性层 1.2–1.3×；计算-通信重叠约 1.1× | 局部消融，不是端到端 6.7× |

公开解读文章写 MPK「端到端延迟降低 1.2 到 6.7 倍」。当前论文和项目页的端到端口径是最多约 1.7 倍；1.2–1.3 倍出现在单层流水线消融。本文按论文 v2 和项目页引用，不沿用 6.7 倍。

### 4.2 Kimi K3 相关公开成绩

| 项目 | 公开数字 | 适用边界 |
| --- | --- | --- |
| Inferact TPU | 投机解码、acceptance length 6 时 709 tok/s；对照 16× GB200 的 452 tok/s，约 1.57× | 16 颗 TPU v7；无投机时 batch 1–8 大约 1.4–2× |
| Inferact 精度 | GPQA-Diamond 0.944，GSM8K 0.972 | greedy，max reasoning effort |
| vLLM / NVIDIA，有投机 | TP16、DSpark、合成 AL=6、batch 1：842 tok/s，相对同配置 stock vLLM 488 tok/s 为 1.73× | GB300，ISL=1，OSL=1k，不含 Prefill |
| vLLM / NVIDIA，无投机 | TP16 batch 1：256.4 tok/s，1.88×；batch 16–64 仍有 1.62–1.71× | 吞吐按整个 TP 组计 |
| SemiAnalysis | 423 tok/s/user，1.68× | P90 interactivity；与 842 不是同一工作负载 |
| vLLM AgentX | 并发 1 时 P90 从 223.7 到 403.2 tok/s/user，约 1.8× | 博客写明：优化跑在 16 张 GB300，对照是更早的 8 卡结果 |
| 浪潮 SD200 Ultra | 单 token 时延 5.85 ms，约 170 tok/s；厂商称约业界平均 5 倍 | 128 颗本土 AI 芯片超节点；含架构、互连和超级算子，尚无第三方复测 |

Inferact 仓库 README 还写到 Kimi 演示需要四机、每机 8 颗 TPU，也就是 32 个 TPU device；博客的 709 tok/s 则明确按 16 颗 TPU v7、32 个 TensorCore 来报。引用 709 时，硬件口径以博客的 16 chip 对照实验为准，部署拓扑以仓库说明为准。

NVIDIA 的 842 和 423 也不能互换。842 是受控投机解码、合成 acceptance length 6 的 Decode 吞吐；真实流量的 acceptance 往往更低。423 是 SemiAnalysis 的每用户交互指标。vLLM 自己的 AgentX 1.8× 还换了卡数，博客已经标明这一点。

### 4.3 收益从哪里来，哪些数字不能记到 Megakernel 名下

按公开材料，收益大致来自四段，而且经常叠在一起：

1. **少启动、少收尾。** 小模型、小 batch 上最明显。Hazy 和 MPK 的启动账都说明，Graph 之后仍有微秒级空隙；模型越小、硬件越快，这段占比越高。
2. **跨算子预取。** 当前层还在算或还在通信时，下一层权重已经在路上。TPU 的大 VMEM 让这件事更容易做满；GPU 上 shared memory 更碎，收益更依赖分页和资源准入。
3. **更细的依赖和通信重叠。** tile 级 AllReduce、模块内 Tile 流水，减少的是「整算子等整通信」。
4. **投机解码和专用并行。** 709 和 842 都叠了 DSpark。把它们直接写成「Megakernel 让 K3 跑到 700+ tok/s」，会把投机收益算进去。

浪潮的 5.85 ms 还叠了 3D Hyper Mesh、统一编址和显存直连。超级算子、互连和整机拓扑是三笔账。厂商自己也把 5.85 ms 写成系统级优化结果。

## 5. 对我们现有推理业务的启发

我们服务的是昇腾上的生产推理，不是 H100 单卡 Llama-1B，也不是 TPU v7 上的 Kimi K3。下面各条是对照公开实现后的工程判断和待验证清单，不是已经完成的内部改造。

### 5.1 先用 trace 判断瓶颈落在哪一层

不要先决定「做不做 Megakernel」，先看一步 Decode 的时间花在哪里：

- Host 侧是否仍在逐算子下发，ACLGraph 是否真正命中；
- Device 侧融合后还剩多少次 launch，Super Kernel 是否因为某个算子不支持而裂开；
- MoE 路径走的是普通 dispatch/combine，还是已经打开的 MegaMoE / fused MC2；
- 跨卡时间是通信本身，还是通信前后的 Barrier 和空等；
- 小 batch 下，权重加载是否已经把 HBM 带宽打满。

如果带宽已经打满，再追求「常驻」几乎没有意义。如果大量时间耗在 launch 空隙和短算子收尾，优先把 Graph、融合和 Super Kernel 的覆盖面做满，通常比直接上整网持久化更划算。UCSD 的归因实验也支持这个顺序：启动重叠有相当一部分可以在分离 kernel 上拿回来。

### 5.2 昇腾上更值得先核对的是现有四层有没有叠满

对我们更具体的核对项是：

- **ACLGraph 命中率和静态 shape。** Graph 不命中时，Host 下发会重新变成主因。动态 batch、动态投机长度和混合 Prefill/Decode，都会让专用 Decode 路径回退。NVIDIA 的 K3 路径也是 Decode 专用，Prefill 和混合 batch 走原实现。我们若做类似专用路径，必须先定义回退边界。
- **Super Kernel 覆盖面。** 不支持的算子会把大核切开。要记录的是裂开次数和裂开位置，不是开关有没有打开。
- **MegaMoE 与 Super Kernel 不要混用验收。** 前者改 MoE 计算和通信组织，后者打包已有 kernel。MoE 通信若已是关键路径，MegaMoE 的优先级可能高于继续打包普通 kernel。
- **同步和数值。** 任何跨算子预取或通信-计算重叠，都要回到同一组生成一致性。NVIDIA 已经公开过「load 被编译器提前到 wait 之前」这类问题。我们若做设备侧重叠，长上下文和长生成要比短 kernel 单测更优先。

### 5.3 整网 Megakernel 目前更像专项，而不是默认架构

公开成功案例有几个共同点：模型固定、Decode 为主、batch 小、硬件和并行拓扑固定。Inferact 为 16 颗 TPU 的 2×2×4 拓扑手写集体通信；NVIDIA 限定 GB300、TP8/TP16、batch 到 64。模型一换、拓扑一换，kernel 和调度都要重做。自动编译器能降低重做成本，但 MPK 当前公开结果仍是 1.0–1.7 倍，不是数量级变化。

因此，对我们更现实的路径是：

1. 头部模型、低并发 Decode 上，评估「专用 Decode 路径」：更少的 kernel、模块内融合、通信与计算重叠、权重预取。
2. 把 Super Kernel 和 MegaMoE 的未覆盖段用 trace 列出来，按占比排序。
3. 只有当 Graph + 融合 + Super Kernel + MegaMoE 之后，小 batch Decode 仍明显卡在跨算子空隙和无法预取时，再单独立项评估持久化执行。
4. 预取和重叠必须在正确同步下测净收益。为了早启动后继而缩小当前核的资源占用，可能让整步变慢。

### 5.4 建议的验证顺序

下面是待验证清单。

1. **画像。** 在目标模型和典型 Decode batch 上，拆出 Host 下发、Device launch 空隙、HBM 带宽利用率、跨卡通信和 Barrier 等待。
2. **叠层。** 分别打开融合、ACLGraph、静态 kernel、Super Kernel、MegaMoE，记录每层实际覆盖的算子和裂开点。
3. **对照。** 同一请求集上比较步长时间、生成一致性和回退比例。先确认数值，再谈加速。
4. **预取。** 若做跨算子权重预取，同时记录带宽、片上存储占用和同步等待，避免只看到「加载提前了」。
5. **专用路径。** 若为头部模型做 Decode 专用实现，限定硬件、并行度和 batch 范围，并保留 Prefill / 混合 batch 回退。
6. **不提前下结论。** 在没有昇腾实测之前，不把 Hazy 的 78% 带宽、Inferact 的 709 tok/s 或浪潮的 5.85 ms 写成我们可达到的目标。

## 6. 我们的总结与思考

Megakernel 要解决的关键问题，是小 batch Decode 里「算得动，但一直在等」。核心创新不在某一个新的矩阵乘公式，而在重新定义一次计算的边界：让执行单元跨算子继续工作，让后继权重在依赖允许时提前进入片上存储，让通信按更细的 tile 释放后继计算。Hazy 证明了整网持久化在单卡小模型上能把带宽利用率从一半附近拉到 78%；MPK 证明了这件事可以交给编译器；Inferact 证明了在大 VMEM 的 TPU 上，92 层 Decode 可以收进一个程序；NVIDIA 和浪潮则说明，生产系统里更常见的落地，是专用 Decode 路径或模块级超级算子，再叠加图捕获、预取和互连优化。

收益来源必须拆开。少启动解释小模型低延迟；跨层预取解释 memory-bound Decode；细粒度依赖解释通信重叠；投机解码和专用拓扑解释 700+ tok/s 的标题数字。适用场景是模型相对固定、低并发、Decode 占比高、硬件拓扑稳定的服务。局限同样清楚：Prefill 和混合 batch 往往要回退；大 batch 后瓶颈会从启动空隙转到计算、KV 和调度；手写或专用生成的核难以跨模型复用；同步写松会错，写紧会慢；公开对比经常把算子实现、同步协议和执行组织混在一起。工程代价是验证范围、回退路径和长期维护，而不只是第一版 kernel 写出来。

对推理性能优化的启发是：下一站不一定是把某个热点再快 10%，而是先问这一步里还有多少时间花在边界上。边界包括 Host 下发、kernel 启动、整算子 Barrier、整卡通信等待。谁先把这些边界的账算清，谁才知道该停在融合和 Graph，还是继续走到 Super Kernel、模块融合，或真正的持久化执行。另一个判断是，硬件会决定 Megakernel 的形态。TPU 的大块软件管理 VMEM 适合跨层囤权重；GPU 更依赖 shared memory 分页、PDL 和 L2 prefetch；昇腾则要回到自己的图模式、Super Kernel、融合算子和互连语义。把 CUDA 上的 persistent grid 直接当成跨平台目标，会把问题看窄。

结合我们的业务和昇腾 NPU，可借鉴的方向比较具体。第一，继续把融合、ACLGraph、Super Kernel 和 MegaMoE 当成四层独立开关，用覆盖面和裂开点验收。第二，对头部模型的低并发 Decode，优先评估专用路径和模块内计算-通信重叠，而不是先承诺整网一个 kernel。第三，任何预取或重叠改动，都要在正确同步下做生成一致性回归。第四，公开成绩只作为机制可行性的外部参照；是否迁移、能迁多少，要在目标硬件上按同一套 batch、上下文和投机配置实测后才能下结论。我们目前没有可引用的内部 Megakernel 对比数字，也不把外部 tok/s 换算成昇腾预期收益。

## 7. 参考资料

1. 公开解读文章《一个程序跑完 92 层：Megakernel 如何把几百次启动合并成一次》，微信公众号“老许漫谈AIInfra”，2026-10-24。原文链接：https://mp.weixin.qq.com/s/Ws-FusF-O5IXnbFEE20TbQ 。本文配图来自该文。文中部分转述数字已按下列一手资料校正，包括 MPK 的端到端加速比，以及 NVIDIA 路径并非单 kernel。
2. Spector et al., *Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B*, Hazy Research, 2025-05-27. https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles
3. HazyResearch/Megakernels：https://github.com/HazyResearch/Megakernels
4. Cheng et al., *MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*, arXiv:2512.22219, 2025/2026. https://arxiv.org/abs/2512.22219
5. Mirage Persistent Kernel 项目页：https://catalyst.cs.cmu.edu/projects/mpk.html
6. Inferact, *700 TPS on Kimi K3: A Case for TPU Megakernels*, 2026-09. https://inferact.ai/blog/tpu-megakernels
7. Inferact/tpu-megakernels：https://github.com/Inferact/tpu-megakernels
8. Benjamin Chislett, *Hyper Optimizing Kimi K3 in vLLM: Moving Fast and Responsibly*, vLLM Blog, 2026-10-16. https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel
9. SemiAnalysis InferenceX 对 423 tok/s/user 的披露：https://inferencex.semianalysis.com/news/2026-10-18-kimi-k3-vllm-megakernel
10. Guo et al., VDCores 博客与论文：https://mlsys.wuklab.io/posts/vdcores/ ；arXiv:2605.03190 https://arxiv.org/abs/2605.03190
11. Qiang et al., *Understanding GPU Megakernels: Why Residency Can Mislead*, arXiv:2611.00495, 2026. https://arxiv.org/abs/2611.00495
12. 浪潮信息，元脑 SD200 Ultra 发布材料，2026-09-21. https://www.ieisystem.com/about/news/23425.html
13. 浪潮信息产品页：https://www.ieisystem.com/product/ai/sd200-ultra.html
