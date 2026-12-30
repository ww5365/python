# TF侧numpy_function使用引起造成HCCL超时优化方案

## 1. 问题分析过程

问题发现：通过性能对比，屏蔽掉numpy_function，从3.8->2.5s
后向中numpy_function的使用，影响性能？ 引起子图重编译，造成HCCL超时？

### 1.1 numpy_function的使用

优化前：`_alltoall_backward` 在 LazyAdam `apply_gradients` 后用 `tf.numpy_function` 做 post-apply 元数据：

```text
update_op
  └─ tf.numpy_function(_post_apply_step_meta)
        ├─ _all2all_need_d2h[tid] = True          # Python dict
        ├─ bump_all2all_global_step(tid)          # pybind
        └─ mark_all2all_incremental_keys(tid)     # pybind → FromForward
```

### 1.2 HCCL超时问题日志

```text
3619 2026-09-07 12:01:31.46027 [INFO] [2026-09-07 12:01:31.423988: /pks/sfps/SFPS/common/uniquer/npu_hash_uniquer.hpp:1022] UniqueAndPartition4AllI2AIDPS table_id=8 num_keys=1664400 ukeyNum=295194 us=203553
3620 2026-09-07 12:01:31.960332 [INFO] [2026-09-07 12:01:31.488740: /pks/sfps/SFPS/common/uniquer/npu_hash_uniquer.hpp:1022] UniqueAndPartition4AllI2AIDPS table_id=24 num_keys=2604368 ukeyNum=258689 us=317393
3621 
3622 2026-09-07 12:32:13.341227 [ERROR] [PID:1042] 2026-09-07-12:32:13.195.623 Execution Error_Stream_Synchronize_Timeout(EE1002): Stream synchronize timeout. rtStreamSynchronizeWithTimeout execution failed.
3623 2026-09-07 12:32:13.341227 [ERROR] Possible Cause: 1. The timeout interval may be improperly set.
3624 2026-09-07 12:32:13.341227 [ERROR] Solutions: 1. Check whether the timeout interval is properly set. 2. Check whether the network is normal.
3625 2026-09-07 12:32:13.341227 [ERROR] Traceback (most recent call last):
3626 2026-09-07 12:32:13.341227 [ERROR] synchronize stream timeout; timeout = 1841000ms[FUNC:ReportCallError][FILE:log_inner.cpp][LINE:148]
3627 2026-09-07 12:32:13.341227 [ERROR] Failed to execute rt v2 model for graph npu f_npu_cluster_1682, model id 463.[FUNC:Execute][FILE:graph_model_rt_v2_executor.cc][LINE:1558]
3628 2026-09-07 12:32:13.341227 [ERROR] failed to execute graph, model_id = 463[FUNC:HandleResult][FILE:hybrid_model_rt_v2_executor.cc][LINE:941]
3629 2026-09-07 12:32:13.341227 [ERROR] Run graph async failed, error code:1343225860, session_id:0, graph_id:434[FUNC:RunGraphAsyncCallback][FILE:inner_session.cc][LINE:166]
3630 2026-09-07 12:32:13.341227 [ERROR] Run graph async failed, error code:1343225860, session_id:0, graph_id:434[FUNC:RunGraphAsyncCallback][FILE:ege_api.cc][LINE:88]
3631 2026-09-07 12:32:13.341227 [INFO] traceback (most recent call last):
3632 2026-09-07 12:32:13.364287 [INFO] File "/usr/local/miniconda3/envs/py37/lib/python3.7/site-packages/train/train_actors/worker_actor.py", line 91, in execute_train
3633 2026-09-07 12:32:13.364287 [INFO] fn(*args, **kwargs)
3634 2026-09-07 12:32:13.364287 [INFO] File "/usr/local/miniconda3/envs/py37/lib/python3.7/site-packages/train/launch/run_train.py", line 42, in wrapper
3635 2026-09-07 12:32:13.364287 [INFO] return model_train_func(*args, **kwargs)
3636 2026-09-07 12:32:13.364287 [INFO] File "/opt/huawei/schedule-train/algorithm/npu_test_main.py", line 34, in main
3637 2026-09-07 12:32:13.364287 [INFO] from core import npu_tf_keras_train
3638 2026-09-07 12:32:13.364287 [INFO] File "/opt/huawei/schedule-train/algorithm/core/npu_tf_keras_train.py", line 160, in <module>
3639 2026-09-07 12:32:13.364287 [INFO] shuffle=False
3640 2026-09-07 12:32:13.364287 [INFO] File "/usr/local/miniconda3/envs/py37/lib/python3.7/site-packages/keras/engine/training.py", line 1184, in fit
3641 2026-09-07 12:32:13.364287 [INFO] tmp_logs = self.train_function(iterator)
3642 2026-09-07 12:32:13.364287 [INFO] File "/usr/local/miniconda3/envs/py37/lib/python3.7/site-packages/npu_device/npu_device.py", line 253, in _new_nested_function_call
3643 2026-09-07 12:32:13.364287 [INFO] return_hacked_def_function function call(self.*func_args, **func_kwargs)
```

### 1.3 tf.numpy_function 机制

1）机制：在 TensorFlow 中numpy_function为计算图提供一个“逃生舱”，它本身是图中的一个特殊操作（Op），但在执行时会将控制权交还给 Python 解释器。
2）语义：把输入 tf.Tensor 转成 NumPy 数组，调用Python函数，再把返回值转回Tensor。

### 1.4 tf.numpy_function 影响

1). **每 step Python 回调 + GIL**

- 影响：每步训练都要从 TF 执行器切回 Python 解释器，获取/释放 GIL（**Global Interpreter Lock，全局解释器锁**）。
- 后果：在 `update_op` 关键路径上引入固定开销和线程串行化，数据管道/通信线程共存时更明显。

2). **Tensor ↔ NumPy 转换与 D2H/H2D 同步**

- 后果：即使小标量也有固定成本；设备执行流要等 CPU 回调，打断流水线；大张量时开销严重。

3). **图优化受阻**

- 影响：`PyFunc` 是不透明、通常 stateful 的黑盒节点。
- 后果：阻碍算子融合、常量折叠、内存复用和跨节点调度，形成执行边界，降低效率。

4). **条件性图重编译风险**

- 影响：Python 状态变化、shape/type 不稳定或 JIT Fallback/重 trace 可能触发子图重编译。
- 后果：某步突然增加编译时间，放大 rank 间延迟差；但通常是放大因素，不是常态根因。

### 1.5 numpy_function影响分析

![image.png](../assets/20261230110524_zitu_youhua1.jpg)

它把每步训练的关键路径变成了“图执行 → CPU Python 回调 → pybind → 改全局状态 → 回到图执行”的跨边界调用

引起HCCL超时原因：每步训练在关键路径上做一次 Python 回调，拿 GIL，做 Tensor/NumPy 转换和潜在 D2H/H2D 同步，可能导致某些 rank 因回调慢、锁竞争或同步等待而晚到集合通信点，其他 rank 在 All2All/AllReduce 处等待超过 HCCL_EXEC_TIMEOUT。

核心优化点：去掉 Python 回调/GIL/pybind 带来的不确定性和同步开销。

## 2. 优化： `tf.numpy_function` 优化

### 2.1 目标结构

优化后：**CPU 自定义 Op 一次收口，去掉 numpy_function / GIL / pybind 往返**。

```text
update_op
  └─ SfpsAll2AllPostApplyMeta(table_id)   # DEVICE_CPU
        └─ All2AllEmbedding::OnPostApplyMeta()
              ├─ BumpGlobalStep()
              ├─ MarkIncrementalKeysFromForward()   # unique_recv_keys_
              └─ need_d2h_ = true                   # C++ 权威
```

bump **不**进 keyprocess（语义是「更新完成」时钟，见 checkpoint global_step 设计）。

### 2.2 优化后图结构

```mermaid
flowchart TB
subgraph fwd["前向 SfpsKeyProcess"]
UK["unique_recv_keys_[U]"]
end

subgraph bwd["_alltoall_backward"]
APPLY["apply_gradients"]
OP["SfpsAll2AllPostApplyMeta<br />CPU · Attr table_id"]
NOOP["no_op"]
end

subgraph cpp["All2AllEmbedding::OnPostApplyMeta"]
B["BumpGlobalStep"]
M["MarkIncrementalKeysFromForward"]
N["need_d2h_ = true"]
end

subgraph save["Save / Load"]
Q["NeedD2H() / SetNeedD2H"]
end

UK -.-> M
APPLY -->|control_dependencies| OP
OP --> B --> M --> N
OP --> NOOP
N --> Q
```

### 2.3 核心代码

```cpp
void All2AllEmbedding::OnPostApplyMeta()
{
    BumpGlobalStep();
    MarkIncrementalKeysFromForward();  // 用前向缓存 U keys，无 offset D2H
    need_d2h_ = true;
}
```

```python
# TFWorker._alltoall_backward
with tf.control_dependencies([update_op]):
    post_op = _all2all_post_apply_meta(tid)   # SfpsAll2AllPostApplyMeta
with tf.control_dependencies([post_op]):
    return tf.no_op(...)
```

依赖必须 **先 apply 再 Op**，不可与 `update_op` 仅并列挂在同一`control_dependencies`。