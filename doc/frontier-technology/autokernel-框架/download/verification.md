# 一手资料核对

对照原文、开源仓库归档数据和 DeepSeek 公开文档，核对关键技术细节与性能数字。本地没有 AutoKernel / vllm-ascend 代码仓副本。

## 资料范围

- 原文 HTML、正文、5 张内容图已落到 `download/`。原文无 GIF、无公式、无代码块、无 HTML 表格；表格和图都是 PNG。
- 文章引用的一手仓库是 [autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d](https://github.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d)。
- 任务说明中的 [ww5365/autokernel-deepseek-v4.1-flash-4p4d `br01`](https://github.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/tree/br01) 是上述仓库的 fork。`br01` 与 fork 的 `main` 指向同一提交 `4aaa869f`；与官方 `main` 的 886 个文件路径和 blob SHA 完全一致。
- [ww5365/vllm-ascend `br01`](https://github.com/ww5365/vllm-ascend/tree/br01) 未被原文引用。该 fork 的 `br01` / `br02` / `main` 指向同一提交 `73f01e89`。
- DeepInfer 开源说明见 [deepseek-ai/DeepInfer](https://github.com/deepseek-ai/DeepInfer) 与 [inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)。
- 模型配置见 Hugging Face `deepseek-ai/DeepSeek-V4.1-Flash-1017` 的 `config.json`：40 层、Engram 层为 1 和 14、`candidate_source_layer_id=20`、`kv_source_layer_ids` 含 20。

## 已对上的数字

| 原文说法 | 一手资料 | 结论 |
| --- | --- | --- |
| 在线有效吞吐 12.22 vs 3.64，3.36 倍 | `dt950/results/online/summary.json`：4P+4D 在 13 QPS 的 strict goodput 为 12.2187；基线在 3.8 QPS 为 3.6396 | 对得上。这是各自最高连续达标档的达标吞吐，不是全负载峰值。 |
| 约 5.1 / 13.1 QPS，2.56 倍 | 仓库写 5.14 / 13.14 QPS，由 90% 达标率线性插值；未四舍五入基线为 5.144，比值 2.5544 | 原文做了约数。 |
| 188.30 vs 149.21 Token/s/卡，+26.2%；输入 6,241.94 | `offline/summary.json` 与 `offline.csv` 在 Dual-SLA-55 最高并发点一致；基线输入 4,945.99 | 对得上。口径是整机吞吐除以 8。 |
| 最大达标并发 23 → 39，+69.6% | 同上 | 对得上。 |
| 10 QPS 时首字超时 391 → 0，达标率 60.9% → 99.5% | `online.csv` | 对得上。 |
| 前 20 层 / 后 20 层，Prefill 卡只加载前 20 层 | 仓库：切分点在 YoCo layer 20；微基准中 Prefill rank0 权重 38.34 GiB，Decode 全模 78.66 GiB，下降 51.3% | 对得上。微基准记录 Prefill `num_loaded_layers=21`，与“前 20 层 + 边界”一致。 |
| 189 GB 记忆表放到主机内存、八卡共享 | 仓库写 189 GiB Engram 表，放在 `/dev/shm`，八卡共享 | 数量级对得上；单位是 GiB。 |
| 单卡并发缓存 1 GB → 5 GB 以上 | `tiered_engram_ub_embed.json`：KV block 从 9,414 增至 49,426。按微基准 891 B/token、128 token/block 估算，约 1.00 GiB → 5.25 GiB | 对得上。 |
| PD 交接 0.75 ms | `lingqu_p2p_handoff.json`：4,096 token 时 `ub_p2p_handoff_ms=0.753` | 对得上。 |
| B200：QPS +38.7%，在线峰值有效吞吐 +26.1%，离线每卡净吞吐 +40.4%，最大达标并发 +40.0% | `b200/README.md`：62→86 QPS，54.13→68.28 req/s，3,161.05→4,438.02 token/s/GPU，320→448 | 对得上。这组是 512 输出 token、对照调优后的 8K/i4 基线。 |
| B200 记忆表以 FP8 常驻显存 | B200 README：Engram 以 FP8 shard 留在 GPU 显存，经 NVLink 直读 | 对得上。 |

## 原文省略或口径更窄的地方

1. **3.36 倍不是全负载峰值比。** 仓库写明：若看所有测试档的峰值达标吞吐，基线在 10 QPS 达到 5.88 req/s，但达标率只有 60.9%；此时比值是 2.08 倍。最高连续达标到达率之比是 13.0 / 3.8 = 3.42 倍。
2. **10 QPS 时单请求解码速度下降。** 仓库和 CSV 都写了：中位解码速度从 122.45 降到 62.49 token/s。原文未提这一交换。4P+4D 在 10 QPS 的 5 条未达标请求全部超过 TPOT 上限。
3. **基线不是未改动的开源默认包。** 950DT 对照是 `DeepInfer@68f0edbe` 加 `patches/official_baseline.patch`，用来适配 8×950DT（原版面向 32 核、140 GB）。B200 对照是调优后的 `DeepInfer@cdd32f0` 8K/i4，并带 scheduler / PCIe Engram 修补。图 2 写了“最小必要工程适配”，正文“DeepInfer（开源版）”更容易读成未改动默认配置。
4. **开源版 DeepInfer 本身还没有完整 PD 分离。** DeepInfer README 写明：完整服务所需的 KV cache 系统、VE/Prefill/Decode 分离、跨 DP 负载均衡尚未包含在该开源版本中。原文说开源版默认“常规队列混部”，与这一点一致；生产集群里的 DeepSeek 官方系统本身是 E/P/D 分离的。
5. **官方文档写明 NPU 上 Engram 尚不支持 CPU offload。** DeepInfer Q&A：GPU 上 Engram 词表放在本地主机内存；NPU 上全部留在 NPU 显存。AutoKernel 把 189 GiB 表放到主机内存，是相对当前开源 NPU 路径的特化，不是相对 DeepSeek 生产 GPU 路径的新发明。
6. **PD 交接的对照基线，原文和仓库不完全相同。** 原文写“从约 7 毫秒压缩至 0.75 毫秒”。仓库 README 写 4,096 token 时直传 0.75 ms，同一 payload 经主机共享内存为 22.43 ms。微基准里接近 7 ms 的是 2,048 token 的 `raw_shm_read_h2d_ms=7.88`。0.75 ms 有归档；“约 7 ms”在公开 README 中找不到同一口径。
7. **“排队时间 P90 降低 84%”。** 公开 CSV 没有单独的排队时延列，TTFT 含排队。10 QPS 时整体 TTFT P90 从 3,484 ms 降到 1,201 ms，降幅 65.5%。11.5 QPS 时从 9,540 ms 降到 1,536 ms，降幅 83.9%，接近 84%。该档基线达标率已掉到 25.1%。84% 能在高负载 TTFT P90 上对上，但不能直接当成 10 QPS 的排队时间。
8. **4P+4D 评测打开了 TreeSpark。** 950DT README 的 4P+4D 命令含 `--treespark 1`；`--system official` 命令未带这一开关。原文未提投机解码。
9. **仓库声明镜像仍需八卡验收。** 官方 README：表中数字来自此前归档测试；B200 镜像过了 13 项 CPU 测试，950DT 镜像核过架构和清单，两份镜像仍需在各自八卡机器上跑通。原始 ShareGPT / LongBench 评测集未随仓库发布。
10. **“日产超万亿 Token / 已实现盈利 / KerAPI”** 只出现在原文后半，仓库和 DeepSeek 文档都不能核实。DeepSeek 公开材料写的是官方集群日服务 155 万亿 Token，口径不同。

## 架构补充（原文未展开、仓库和模型配置可核对）

- 单机 8 卡拆成 4P+4D。8K 输入时，Decode 组接收 KV、滑动窗口状态和最后最多 140 个 token 的激活，先补完这段短尾 Prefill，再跑全模 Decode。
- 950DT 交接走 4 条 Lingqu P2P：NPU 0→4、1→5、2→6、3→7。
- Decode 侧使用 28 核 QKV 融合。`v41f_qkv_lora_28c.json` 给出融合相对未融合大约 1.20×–1.29× 的微基准加速，数值误差为 0。
- 模型 `config.json` 显示 40 层文本主干，Engram 挂在第 1 和第 14 层，候选源层为第 20 层。这与“前 20 层生成全局状态、后 20 层复用”一致。

## 本地文件

- 原文可读稿：`download/article.md`
- 高清图：`download/images/fig01.png` … `fig05.png`，另附仓库架构图 `download/images/4p4d.svg`
- 原始页面：`download/_raw/weixin.html`
- 一手资料：`download/firsthand/`
