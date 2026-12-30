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

![image.png](https://2012labs.huawei.com/spark/media/v1/image/preview/71677db0-6724-4468-97ac-814cdc699442_1441x494.png)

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

![image.png](https://2012labs.huawei.com/spark/media/v1/image/preview/d351b77f-bb90-493b-b088-3d7af4867dfb_1756x1290.png)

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