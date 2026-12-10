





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

## 参考

基础性的，一般了解PD： https://mp.weixin.qq.com/s/TAy16nOeB08pRX7IO7ijOw


