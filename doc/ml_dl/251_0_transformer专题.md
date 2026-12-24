# Transformer专题



## transformer 比较好的材料

- A Survey of Large Language Models ： https://arxiv.org/abs/2303.18223  
- 中文的材料： 大语言模型综述中文版-202308-LLM_Survey_Chinese.pdf   github：https://github.com/RUCAIBox/LLMSurvey
- This post is all you need（上卷）——层层剥开Transformer V1.3.2.pdf   https://zhuanlan.zhihu.com/p/420820453
- https://jalammar.github.io/illustrated-transformer/
- https://towardsdatascience.com/transformers-explained-visually-part-1-overview-of-functionality-95a6dd460452
- 手算transformer用excel计算：https://github.com/ImagineAILab/ai-by-hand-excel
- 可视化计算过程dry run，并配有公式： https://llm.manogya.dev/#inference/overview  (githbu项目：https://github.com/manogyasingh/transformer-visualisation)



## 上述材料学习情况


* https://jalammar.github.io/illustrated-transformer/  [材料的数学形式化总结]()
* [Transformer dry run](https://llm.manogya.dev/#inference/overview) [学习总结]()




# deepseek v4.1

## v4.1 架构可视化

**1. `petergpt/transformer-architecture`**
这是交互式 3D 架构探索项目，可以直接在线体验。
- **GitHub 仓库**：https://github.com/petergpt/transformer-architecture
- **在线演示**：https://transformer-architecture.petergostev.chatgpt.site/ 

**2. `geekchow/deepseek-v41-flash-inference-guide`**
这个仓库包含了推理部署的流程图示，其中有两个关键文件值得关注：
- **`walkthrough-annotated.drawio`（静态全景图）**：https://github.com/geekchow/deepseek-v41-flash-inference-guide/blob/main/diagrams/walkthrough-annotated.drawio 
- **`06-walkthrough-interactive.html`（交互式逐跳演示）**：https://github.com/geekchow/deepseek-v41-flash-inference-guide/blob/main/06-walkthrough-interactive.html 

**3. `zardini.mit.edu` 交互式架构图表**
这是 MIT 提供的 Deep Learning Diagrams 页面，其中包含 DeepSeek-V4.1-Flash 的交互式完整架构图。
- **交互式图表页**：https://zardini.mit.edu/diagrams/ 
- 你也可以在该页面直接寻找 DeepSeek-V4.1-Flash 的专属入口，它被描述为一件“绝对的艺术品”（absolute artwork），涉及混合流（mixed streams）、批量索引器（batched indexers）等复杂机制。


**4. FlashScope —— 源码级的 3D 推理观测台**
项目地址：https://github.com/hyfine/flashscope

核心定位：一个基于源码的3D推理观测台，用于DeepSeek V4.1 Flash。它通过回放从真实参考实现中追踪到的执行轨迹（trace），来可视化一次查询是如何在模型中流动的。


**5. 静态模型解剖的网站**

https://model.ai-muninn.com/zh-TW/?model=deepseek&layer=1&region=embedding


**6. LLM Architecture Gallery

Sebastian Raschka 的“LLM Architecture Gallery”（大语言模型架构画廊），它是一个系统化收集、整理并可视化展示各类大语言模型架构的在线参考图谱。
https://sebastianraschka.com/llm-architecture-gallery/#card-deepseek-v4-1-flash



## v4.1 整体架构解读


1. [DeepSeek-V4.1-Flash 到底改了什么 -- 打印了当中架构图片--可以看到ds进化过程](https://mp.weixin.qq.com/s/MLatexEz4d5VmZ8V-iVGFA)
2. [详细分析 DeepSeek-V4.1 Flash 技术报告(1) : 模型结构](https://mp.weixin.qq.com/s/2Apx01jPq98D_MNxmKLjpw)
3. [技术报告深度解析](https://aceee-1222.github.io/technical-report-notes/DeepSeek/V4.1/analysis/deepseek-v4.1-analysis.html?utm_source=chatgpt.com#provenance)
4. [DeepSeek V4.1 Flash用了哪些黑科技？](https://eu.36kr.com/zh/p/3980013761182466)
5. [DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression - 论文精读-高质量](https://suckl.github.io/research-atlas/papers/deepseek-v4-1-flash.html)
6. [深入理解 AI Infra：量化分析与系统设计 - 李博杰 书](https://github.com/bojieli/ai-infra-book)
7. [DeepSeek-V4.1 的注意力机制（第一篇）--硅基纪元--高质量--一个系列都可参考](https://mp.weixin.qq.com/s/QzftZMu9uO0h-xwHXLrdvg)
8. [155 万亿 Tokens/天是怎么跑出来的：拆解 DeepSeek V4.1 Flash 推理系统](https://mp.weixin.qq.com/s/x3BtIpp6SzER_XjxXKnHPQ)

9. 视频解读，还是比较高质量的 [DeepSeek-V4.1-Flash 为什么能加快模型推理？理解 Causal Encoder-Decoder（CED） 架构](https://www.bilibili.com/video/BV1FVYk6gEZ1/?spm_id_from=333.1387.favlist.content.click&vd_source=ff1d5f0f1a1b50dc5fc0b20e64d1bba6) 

hw 内部：
1. [hw-内部-松鼠会-DeepSeek V4.1 Flash 模型结构、特性与部署-已打印ppt](https://2012labs.XX.com/#/spark/lab/1334346547864350720/detail)

2. [DeepSeek昇腾大EP推理解决方案-ileaning-](https://ilearning.XX.com/course/100000/application-learn/COU20250606000007?classCode=&sourcesType=&blockType=&blockId=&sxz-lang=zh_CN&courseId=1930450422310817793&resourceId=1930450424185675777&typeId=micro#c47e5cbb61574f1fb47974e631d018d9)

## v4.1 关键技术点和源码解读

1. [v4.1 源码学习](https://github.com/Lebhoryi/deepseek_v41_flash_learning.git)

2. 关键技术点汇总：
**1. CED：Causal Encoder–Decoder**

20 层因果 Encoder + 20 层 Decoder。输入和输出阶段采用不同的计算路径。

[DeepSeek-V4: a million-token context that agents can actually use](https://images.openai.com/static-rsc-4/sSMDVDO6VFvinKPmEOX4dSMbR9ZiO0E7XY2FlBQsvmxiPWcrEEakaLR1FyfoJ8oxQ7UhXgdYcBARejF0-fb6KY8ck7N9pgn0wkib5V3tjDbACEjNuKbdDwdVp0qPKP7M7KcH5qdyVownxB_nIykBtmRTbQiiIqzmLS4fOVLqbP4?purpose=inline)

**2. CSA2：Compressed Sparse Attention 2**

压缩 KV、跨层复用 KV，并结合稀疏注意力降低长上下文计算和缓存开销。

[一文通透让Meta恐慌的DeepSeek-V3：在MoE、GRPO、MLA基础上提出Multi-Token预测(含FP8训练详解)\_moe mla-CSDN博客](https://images.openai.com/static-rsc-4/WyoS_6nF-pJS42-BCyyOZ2LcIkvOS4PzG7Mk03VAImf7gnf7sD1e5gwKMQ_s5vV3BCS1DxRyovTazHa1KhjIS15YpPDW74nF8UGUlu5Ghp-Y2xiXMjRkzmaaBIDk7mBX6mwPyGSXxsTYyFtEkMsFHM7VLhdz22vGBKAKySCrpEQ?purpose=inline)

**3. MoE：专家混合网络**

552B Backbone 参数，Prefill 每 Token 激活约 8B，Decode 每 Token 激活约 16B。

[Engram: DeepSeek AI가 공개한 대규모 언어 모델을 위한 조건부 메모리(Conditional Memory) 아키텍처 - 읽을거리&정보공유 - PyTorchKR](https://images.openai.com/static-rsc-4/38KG6ZeoxhQdixbsCWdgIlmJOAl6_oCjZO4CQ87wllN9-HyBQZhlnEuk5PdaBgJBlBjibgJnmNWS2HHmP9arS2gUxPftpjNNki3dQM_sRNx8SjSiEXVUxtyacgBXsUaq-uOp-c1nnR57sOvDzMT8-_x_pftIGSFTTLuY2dfyNrk?purpose=inline)

**4. Engram：条件记忆模块**

利用 N-gram 哈希检索记忆，补充传统神经网络的计算式知识存储。

[推理提速80%！DeepSeek新品突然发大招！ - 雷科技](https://images.openai.com/static-rsc-4/MGPFGWsKQIXYH0DAA9TsoBiQLFuJTt0mePHH6yLoNY2ZT2hgwRxvXx-XxqvLKLbIx8W8IpSVG1F6ZetN548xGwkBMmogwPgtdt9GYvrLsws59NGb3oDclMkItzdie8Iy2DcwGYKbidQGZ5DQb_xIZdHBMz4FDMrljceEtwC2YO4?purpose=inline)

**5. DSpark：推测解码**

半自回归草稿生成与置信度调度验证，提高 Token 生成效率。

[A Technical Tour of the DeepSeek Models from V3 to V3.2](https://images.openai.com/static-rsc-4/O0D_uIOL13wPpKPQoQJ5N0KkgAySHytFwWRT41pD0Z9pf6W20ghS7zq9nk4L8oE5W93qr5MU8HotwsGz6sIA7AuRBhN5K8-876rBc_Hk-NPzQq5xpMoDUIHgQ45ss-32aVTItgimq79AaMAw0s6SC2m-MWeNCBH5UWxUIUFI26I?purpose=inline)

**6. Single-Pass mHC：超连接**

多条残差流之间进行受约束的信息混合，并优化执行时的内存流量。

此外还要学习：

- SWA：滑动窗口注意力。
- Hierarchical Sparse Indexer：分层稀疏索引。
- FP4 KV Cache：低精度缓存。
- SWA Bounded Replay：通过有限窗口重放重建局部 KV 状态。
- DeepSeek-ViT：视觉编码器及多模态输入。

这些是理解 V4.1 Flash 的核心知识点，而不应只学习普通 Transformer + MoE。


## 数学原理和示例

1. [DeepSeek V4.1 Flash 深度拆解：从架构到计算，讲透 CSA2](https://www.bilibili.com/video/BV1qMhy6eEMT?spm_id_from=333.788.videopod.sections&vd_source=ff1d5f0f1a1b50dc5fc0b20e64d1bba6)


## v4.1 学习思路

整体架构   -》 关键技术点 -》 数学原理+数据示例计算

正在学习的是：

DSv41架构：

7. mhc和engram 都写了技术前沿：[DeepSeek-V4.1 的注意力机制（第一篇）--硅基纪元--高质量--一个系列都可参考](https://mp.weixin.qq.com/s/QzftZMu9uO0h-xwHXLrdvg)

9. 视频解读，还是比较高质量的 [DeepSeek-V4.1-Flash 为什么能加快模型推理？理解 Causal Encoder-Decoder（CED） 架构](https://www.bilibili.com/video/BV1FVYk6gEZ1/?spm_id_from=333.1387.favlist.content.click&vd_source=ff1d5f0f1a1b50dc5fc0b20e64d1bba6) 

10. hw 内部：[hw-内部-松鼠会-DeepSeek V4.1 Flash 模型结构、特性与部署-已打印ppt](https://2012labs.XX.com/#/spark/lab/1334346547864350720/detail)  12月的记事中可以找到材料




megakernel:

[一个程序跑完 92 层：Megakernel 如何把几百次启动合并成一次](https://mp.weixin.qq.com/s/Ws-FusF-O5IXnbFEE20TbQ) 质量高
[拆解 GPU Megakernel 性能神话：为什么重叠收益经常被高估与低估](https://mp.weixin.qq.com/s/xRQY6XOAbV4OyzuJ9AHskg) 
[整网性能优化10%+！DeepSeek-V4.1-Flash 的 Megakernel 融合实践](https://mp.weixin.qq.com/s/eBnl3RVeQhBEICBNTpHVWw) 昇腾cann官方文章