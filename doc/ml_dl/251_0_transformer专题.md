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

**6. 区别**
| 项目 | 可视化焦点 | 与前向计算的关系 |
| :--- | :--- | :--- |
| **FlashScope** | **执行轨迹 (Execution Trace)**：Token在层间的流动、缓存状态、路由决策等动态事件。 | **直接相关**。它尝试可视化的正是“计算如何一步步发生”。 |
| **petergpt/transformer-architecture** | **架构与数据流 (Architecture & Data Flow)**：提供交互式3D模型，展示Transformer和DeepSeek V4.1 Flash的组件与连接。 | **间接相关**。作者明确说明其Token流量、注意力模式等是**示意性的（schematic）** ，并不运行真实的神经网络，因此无法展示真实计算过程。 |
| **MIT Deep Learning Diagrams** | **交互式架构图 (Interactive Architecture Diagram)**：以交互式图表的形式呈现DeepSeek-V4.1-Flash的复杂结构，被描述为“绝对的艺术品”。 | **间接相关**。它是理解模型静态结构的优秀工具，但通常不包含动态执行过程的追踪。 |

## v4.1 整体架构解读


1. [DeepSeek-V4.1-Flash 到底改了什么](https://mp.weixin.qq.com/s/MLatexEz4d5VmZ8V-iVGFA)
2. [详细分析 DeepSeek-V4.1 Flash 技术报告(1) : 模型结构](https://mp.weixin.qq.com/s/2Apx01jPq98D_MNxmKLjpw)
3. [技术报告深度解析](https://aceee-1222.github.io/technical-report-notes/DeepSeek/V4.1/analysis/deepseek-v4.1-analysis.html?utm_source=chatgpt.com#provenance)
4. [DeepSeek V4.1 Flash用了哪些黑科技？](https://eu.36kr.com/zh/p/3980013761182466)
5. [DeepSeek-AI. DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression - 论文精读-高质量](https://suckl.github.io/research-atlas/papers/deepseek-v4-1-flash.html)
6. [深入理解 AI Infra：量化分析与系统设计 - 李博杰 书](https://github.com/bojieli/ai-infra-book)

## v4.1 关键技术点和源码解读

1. [v4.1 源码学习](https://github.com/Lebhoryi/deepseek_v41_flash_learning.git)

## v4.1 学习思路

整体架构   -》 关键技术点 -》 数学原理+数据示例计算
