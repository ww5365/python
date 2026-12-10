 P5 做的是 DeepSeek V4.1 在 Atlas A3 上、attention 到 MoE 这一段 mHC 边界的向量融合。实现在 [vllm-project/vllm-ascend#24334](https://github.com/vllm-project/vllm-ascend/pull/24334)，默认关闭。

## 问题背景

V4.1 Flash 每层有 4 路残差流（`hc_mult = 4`），隐藏维 5120，一共 40 层。eager prefill 时，每一层 attention 算完，到 MoE 之前要过三个算子：

1. `npu_hc_post` 把 attention 输出重组进 4 路残差，写出 `[T, 4, H]`。
2. `npu_hc_pre_v3` 用上一边界延迟下来的 pre-mix 把这 4 路收成一行，写出 `[T, H]`，同时算出下一边界要用的 `post`、`comb`、`pre`。
3. RMSNorm 读回这行 collapse，写出 MoE 的输入。

collapse 写出去只是为了马上被 RMSNorm 读回来。每个 token、每个边界多一次 `[T, H]` 的写出和读回，eager prefill 还要为这三段各发一次 launch。40 层就是 120 次 launch。

按张量尺寸算，H=5120、BF16、4 路时，每个 token 这一段的搬运是：


| 阶段                              | 每个 token  |
| ------------------------------- | --------- |
| 重组：读 attention 输出和 4 路残差，写回 4 路 | 92,160 B  |
| collapse：读 4 路，写 collapse       | 51,200 B  |
| RMSNorm：读 collapse，写归一化结果       | 20,480 B  |
| 合计                              | 163,840 B |


这是尺寸账，不是 A3 实测。社区里 #24163 用 AscendC 融合了同一段，范围是 1–4096 个 token、H=5120、20-Cube 的 A3，并且要 PTO 头文件。长 prefill、其它隐藏维、24-Cube、没有 PTO 头文件的构建仍走这三段。RFC #24242 要补的就是这块。

## 目标

- 把 attention→MoE 边界的重组、collapse、RMSNorm 合成一次 Triton launch，collapse 留在 UB，不再写出再读回。
- `post`、`comb`、`pre` 仍由 `npu_hc_pre_v3` 计算，和基线逐位一致。
- 覆盖任意 token 数，以及 8192 以内的隐藏维，包括 Flash 的 5120 和超过 4096 的 prefill chunk。
- 数值上复现未融合路径的每一个 BF16 舍入点。
- 开关默认关闭。不满足条件的部署继续走原来的三算子。

H=5120 时，这一段从 163,840 B/token、3 次 launch，变成 153,600 B/token、2 次 launch。少掉的是 RMSNorm 那 20,480 B。剩下的 51,200 B 是系数投影还在读更新后的残差、并写出一份用不到的 collapse。

## 优化思路

融合的是纯向量的那一段：重组、按延迟 pre-mix 做 collapse、再做 RMSNorm。系数投影含 GEMM 和 Sinkhorn，留在已有的 `npu_hc_pre_v3` 里。这样系数不变，也不把 Cube 计算挪进 Triton。

MoE 到下一层 attention 的边界跨两个 decoder 层，中间还有 Engram 和 aux hidden state 读残差，这次不动。

一行 token 的 FP32 collapse 累加器要留在 UB 里做整行 RMS 统计。A3 的 UB 是 192 KB，装不下 H=5120 的整行工作区，所以按列切块：最多 3 个 2 的幂满块，再加一个可选的 masked 尾块。5120 正好是 2048 + 2048 + 1024。一个 program 处理一个 token，token 数只决定 grid。

数值约定和未融合算子对齐：重组结果先舍入到 BF16，collapse 再读它；collapse 再舍入到 BF16，RMSNorm 再读它。乘和加保持分开，累加按 stream 下标顺序。`enable_fp_fusion=False` 是 Triton 的编译选项，用来禁止把乘加算成一条 FMA。

## 设计实现

层的 `forward` 在 attention 之后进入 `hc_attention_boundary`。融合打开时，kernel 直接给出更新后的残差和归一化后的 MoE 输入；`hc_pre` 仍被调用，只用它返回的 FFN 系数。

```1211:1216:vllm_ascend/models/deepseek_v41/model.py
        hidden_states, x, ffn_post, ffn_comb, ffn_pre = self.hc_attention_boundary(
            x,
            residual,
            attn_post,
            attn_comb,
            attn_pre,
        )
```

```1139:1168:vllm_ascend/models/deepseek_v41/model.py
        if not self._fuse_attention_boundary() or not _mhc_boundary_inputs_contiguous(
            residual, post, comb, pre_mix, self.post_attention_layernorm.weight,
        ):
            residual = self.hc_post(x, residual, post, comb)
            collapsed, ffn_post, ffn_comb, ffn_pre = self.hc_pre(...)
            return residual, self.post_attention_layernorm(collapsed), ffn_post, ffn_comb, ffn_pre

        residual, normalized = mhc_boundary_norm(
            x.contiguous(), residual, post, comb, pre_mix,
            self.post_attention_layernorm.weight, self.norm_eps,
        )
        _, ffn_post, ffn_comb, ffn_pre = self.hc_pre(
            residual, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base, pre_mix,
        )
```

上面第二段是按当前实现缩过的。残差、系数或 norm weight 不连续时走第一支，避免 kernel 的连续性检查把 forward 打崩。

开关在初始化时判定，bias 要等权重加载完再看：

```1073:1102:vllm_ascend/models/deepseek_v41/model.py
    def _resolve_mhc_boundary_fusion(self, vllm_config: VllmConfig) -> bool:
        ascend_config = get_ascend_config()
        if not ascend_config.ascend_fusion_config.fusion_ops_mhc_boundary:
            return False
        if not get_current_hardware_profile().supports(HardwareCapability.MHC_BOUNDARY_FUSION):
            return False
        if ascend_config.rl_config.enable_batch_invariant:
            return False
        return mhc_boundary_fusion_applies(self.hidden_size, self.hc_mult, vllm_config.model_config.dtype)
```

`fusion_ops_mhc_boundary` 默认 `False`。另外要求 A3 的 `MHC_BOUNDARY_FUSION`、BF16、4 路 stream、隐藏维有分块方案、batch-invariant 关闭、post-attention norm 没有已加载的 bias。打开方式：

```bash
--additional-config '{"ascend_fusion_config": {"fusion_ops_mhc_boundary": true}}'
```

kernel 里每个 stream 的重组按未融合算子的顺序累加，先写成 BF16，collapse 再读这份 BF16：

```64:81:vllm_ascend/ops/triton/mhc_boundary.py
    for stream in tl.static_range(HC_MULT):
        value = y * tl.load(post_ptr + stream)
        value += r0 * tl.load(comb_ptr + stream)
        value += r1 * tl.load(comb_ptr + HC_MULT + stream)
        value += r2 * tl.load(comb_ptr + 2 * HC_MULT + stream)
        value += r3 * tl.load(comb_ptr + 3 * HC_MULT + stream)
        rounded = value.to(tl.bfloat16)
        tl.store(updated_ptr + stream * HIDDEN_SIZE + columns, rounded)
        merged += rounded.to(tl.float32) * tl.load(pre_mix_ptr + stream)
    return merged.to(tl.bfloat16).to(tl.float32)
```

列分块在 host 上算好，作为编译期常量传进 kernel。5120 得到 `(2048, 2, 1024)`，也就是两块满的 2048 加一块 1024 的尾：

```199:208:vllm_ascend/ops/triton/mhc_boundary.py
def plan_mhc_boundary_parts(hidden_size: int) -> tuple[int, int, int] | None:
    if not 0 < hidden_size <= MHC_MAX_HIDDEN_SIZE:
        return None
    part_size = min(MHC_PREFERRED_PART_SIZE, 1 << (hidden_size.bit_length() - 1))
    while hidden_size // part_size > MHC_MAX_FULL_PARTS:
        part_size *= 2
    num_full_parts = hidden_size // part_size
    tail = hidden_size - num_full_parts * part_size
    return part_size, num_full_parts, triton.next_power_of_2(tail) if tail else 0
```

平方和按列块各做一次部分和再相加，然后 `rsqrt(sum / H + eps)`，对各块做仿射并写 BF16。算子注册为 `ascend_mhc_boundary_norm`，非 NPU 设备走同公式的 PyTorch fallback。

和未融合路径的唯一数值差别是 RMS 统计的 FP32 求和顺序：这里是每列块一个部分和，未融合算子是整行一次归约。CPU 解释器上 17 组形状里 16 组逐位一致；`T=65, H=5120` 有 1 个元素差 1 ULP，在 BF16 容差内。

## 还没做的

1. **A3 实测。** nightly 算子测试、算子延迟、V4.1 Flash prefill TTFT 都还没在设备上跑。默认保持关闭，有数字再考虑打开。推送不会自动重跑 CI，PR 里需要评论 `/run`。
2. **去掉那份废弃的 collapse 写出。** 系数投影如果能改成只算 `post`、`comb`、`pre`、不写 collapse，每个 token 还能再少 10,240 B，到 143,360 B。这要改 `npu_hc_pre_v3` 的入口，不在这个 Triton kernel 里。
3. **MoE→下一层 attention 的边界。** 要改 decoder 循环，让 Engram 和 aux hidden state 改读融合后的状态。这次没有做。
4. **和 #24163 串起来。** 两边都落地之后，1–4096 token、H=5120、20-Cube 且有 PTO 头文件时走 AscendC，其余覆盖范围走这个 Triton kernel。
5. **地址对齐导致的重编译。** 白盒上看一个部署只会编一个变体。要在真实服务负载上确认；如果出现多个变体，给指针参数加 `do_not_specialize_on_alignment`。


## 本次改动

[#24334](https://github.com/vllm-project/vllm-ascend/pull/24334) 目前是 OPEN，12 个文件，+1146 / −11。改动就是把 DeepSeek V4.1 每层 attention 到 MoE 之间的 mHC 边界（residual 重组 → 延迟 stream collapse → RMSNorm）收成一个 Triton kernel，默认关，只在 A3、BF16、4 路 hyper-connection、hidden size ≤ 8192 时生效。

**算子本体**

- `vllm_ascend/ops/triton/mhc_boundary.py`（新增，+369）是核心。Triton kernel 一次做完 post 重组、按 pre-mix 折叠、RMSNorm；按 hidden size 切成最多 3 段 2 的幂加一段尾部（5120 → 2048×2 + 1024）。注册自定义算子 `ascend_mhc_boundary_norm`，并带一个走原来三算子的 fallback。`enable_fp_fusion=False` 是给 Triton launcher 的编译选项，用来保住和未融合路径一致的舍入。

**接入模型**

- `vllm_ascend/models/deepseek_v41/model.py`（+95 / −9）。decoder layer 初始化时解析开关；`hc_attention_boundary` 在开关打开、硬件能力满足、无 batch-invariant、norm 没有已加载 bias、五个输入都连续时走融合算子，否则回退原路径。系数张量原样返回，不改。

**开关和硬件门控**

- `vllm_ascend/ascend_config.py`（+6 / −2）。`AscendFusionConfig` 增加 `fusion_ops_mhc_boundary: bool = False`，示例配置里也补了这个键。
- `vllm_ascend/device/hardware_profile.py`（+5）。新增能力位 `MHC_BOUNDARY_FUSION`，只授给 A3。

**测试**

- `tests/ut/ops/test_mhc_boundary.py`（新增，+151）。算子的 CPU 单测：part 规划、适用条件、校验、fallback。
- `tests/ut/models/test_deepseek_v41_hyper_connection.py`（+100）。模型侧：融合路径保留系数、norm bias 已加载时回退、residual 不连续时回退。
- `tests/ut/device/test_hardware_profile.py`（+1）。A3 期望能力集合补上 `MHC_BOUNDARY_FUSION`。
- `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mhc_boundary.py`（新增，+174）。A3 nightly：对照 `npu_hc_post` + collapse + `npu_rms_norm`，覆盖各 part 规划、NPUGraph replay 和非法输入。

**文档和 release note**

- `vllm_ascend/ops/triton/docs/mhc_boundary.md`（新增，+226）。算子文档：接口、适用条件、生产接入点和数值约定。
- `vllm_ascend/ops/triton/README.md`（+1）。算子清单加一行。
- `docs/source/user_guide/configuration/additional_config.md`（+7）。`ascend_fusion_config` 表加 `fusion_ops_mhc_boundary` 的类型、默认值和生效条件。
- `release_notes/fragments/24334.yaml`（新增，+11）。`performance` 类别，说明默认关闭的开关，以及打开后每层少两次 kernel launch、不再写回再读一遍折叠后的 hidden state。


## 本次验证

不依赖其它 PR。#24334 自带 Triton kernel 和开关，默认关闭，和 #24163 那条 AscendC 融合是并列关系，不会去调用它。同一份这个 PR 的代码就能跑基线和优化两组，Decode 和 proxy 不用换。

两组只差 Prefill 的一行配置。基线就是教程 §5.2.1.2 的 `run_dp_template.sh`，原样启动。优化组在同一段 `--additional-config` 里加一个键，其余字段保持不动：

```json
"ascend_fusion_config": {"fusion_ops_mhc_boundary": true}
```

Decode 脚本不要加这个键。融合跑在 Prefill 的 eager 前向里，Decode 保持 `FULL_DECODE_ONLY` 原配置，TPOT 应该落在噪声范围内。只重启 Prefill 十六个引擎，proxy 仍指向 `1999`。

压测打 proxy，用固定长 prompt，两组用同一条命令。融合的收益按 token 计，所以用长输入，和线上的 8192 chunk 对齐：

```shell
vllm bench serve \
  --base-url http://<PREFILL_IP>:1999 \
  --endpoint /v1/completions \
  --model dsv41 \
  --tokenizer <YOUR_MODEL_PATH> \
  --tokenizer-mode deepseek_v41 \
  --trust-remote-code \
  --dataset-name random \
  --random-input-len 8192 \
  --random-output-len 128 \
  --num-prompts 32 \
  --request-rate inf \
  --max-concurrency 8 \
  --ignore-eos \
  --temperature 0 \
  --seed 0 \
  --save-result \
  --result-dir <RESULT_DIR>
```

看 Mean / P99 TTFT。输入长度再跑一档 32768 或 131072，收益应该随 prompt 变长更明显。`random-output-len` 只影响 Decode，两组保持一致即可。

有三个条件不守住，对比会失真：

- Prefill 开了 `--enable-prefix-caching`。同一批 prompt 打第二次会命中缓存，边界 kernel 根本不跑。每个配置都要新起一轮引擎，用一组短 prompt（比如 128 token）热身，测量用的长 prompt 不能和热身重复。
- 先确认融合真的生效。抓一次 profiler，应该能看到 `ascend_mhc_boundary_norm`，同时每层的 `npu_hc_post` 加 collapse 加 RMSNorm 从三次 launch 变成一次。如果 `npu_hc_post` 次数没变，就是静默回退了。回退条件是：不是 A3、开了 batch-invariant、post-attention norm 的 bias 已加载、residual 或系数不连续、不是 BF16、不是 4 路 hyper-connection，或 hidden size 超过 8192。V4.1 Flash 的 W4A8 是 BF16 激活、hidden 5120、4 路，正常会命中。
- 输出不是逐 bit 相同。RMS 的部分和顺序可能有 1 ULP 的差别，后面的层会把它放大，所以不要用 token 是否一致来判断性能跑没跑对。正确性用单卡 nightly 先确认一遍：`pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mhc_boundary.py`。

端到端 TTFT 的幅度可能不大。这个边界相对 indexer 和 MegaMoE 只是一小段，账面上是每 token 少 6.25% 的边界流量、每层少两次 launch，40 层叠在 8192 token 上。TTFT 用来说明用户能看到的变化；kernel 耗时用来说明这块本身变了多少。两边都还没有 A3 实测数字。





