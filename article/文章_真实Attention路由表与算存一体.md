# 从真实 Attention 路由表到算存一体：一种近存稀疏注意力方案

## 摘要

本文基于 Qwen3-0.6B 浅层实验，提出一种“先查表路由，再回原模型参数精算”的 Attention 稀疏方案。它不使用映射表替代 Attention，而是用离线构建的真实 Attention 对齐表筛选候选 key，再只在候选 key 上使用原模型 `q/k/v/o`、`q_norm/k_norm`、RoPE 和 causal mask 精算。

实验显示，在 `L0-L3`、16 个 Q head、每 head 1024 rank 的完整表上，真实 Attention 对齐表无漏 head，总记录 `65,536`。最佳配置 `KEEP=96,map_n=-0.3` 达到：真实 `μ+2σ` 核心范围覆盖 `98.80%`，真实 top1 命中 `88.97%`，top3 命中 `99.39%`，top5 命中 `99.96%`，真实 softmax 权重覆盖 `89.00%`。QA 对照中，`sparse_true_L0/L0_L1` 的答案出现率从 full 的 `0.875` 提升到 `1.0`。工程统计显示，候选 key 约占 full visible key 的 `58%`，高维 Attention 精算量减少约 `42%`。

本文认为，该方案最适合的硬件方向不是普通 GPU，而是算存一体、近存计算或存内计算芯片：在存储侧先做低成本路由，减少 K/V cache 搬运，再把少量核心 key/value 送入计算核心精算。

---

## 1. 问题：Attention 的长尾 key 带来大量无效搬运

自回归 LLM 推理中，每个 query 都要扫描历史 key/value：

```text
score(q_i, k_j) = q_i · k_j / sqrt(d)
weight_i = softmax(score_i + causal_mask)
out_i = Σ_j weight_ij v_j
```

上下文越长，KV cache 越大。标准实现会把所有可见 key/value 都参与计算，但真实 Attention 权重通常高度不均匀：少数 key 承担主要权重，大量长尾 key 只产生很小贡献。

因此可以提出一个问题：

```text
能不能在读取和精算全部 K/V 之前，先找出最可能重要的 key？
```

本文方案就是把流程从：

```text
全量读取 K/V → 全量 q@k → softmax → V 聚合
```

改成：

```text
查表路由 → 找候选 key → 只读取候选 K/V → 原模型参数精算
```

---

## 2. 核心原则：表只路由，不替代 Attention

本方案最重要的原则：

```text
映射表不是 Attention 替代器；
映射表只是候选 key 路由器；
最终输出必须回到原模型 q/k/v/o 参数精算。
```

推理流程为：

```text
1. 当前层 hidden_states 输入
2. 映射表查候选 key 范围
3. 候选 key 范围通过 causal mask 过滤
4. 在候选 key 上使用原模型 q/k/v/o、q_norm/k_norm、RoPE 精算
5. 对候选 key 做 softmax 和 V 聚合
```

这样做有两个好处：

1. 表不直接改变模型参数语义。
2. 可以明确核对表是否找到真实 Attention 的核心范围。

---

## 3. 为什么必须对齐真实 Attention

不能直接用 raw `WQ/WK` 建表：

```text
score_raw = (x @ W_Q_h) @ (x @ W_K_h)^T
```

因为 Qwen3 的真实 Attention 还包含：

```text
q_norm / k_norm
RoPE
GQA repeat_kv
causal visible range
attention mask
```

所以建表目标必须改为真实路径：

```text
hidden_states
→ q_proj / k_proj
→ q_norm / k_norm
→ RoPE
→ GQA repeat_kv
→ causal visible range
→ true_score = q_real @ k_real.T
```

真实 `2σ` 核心范围定义为：

```text
visible_scores = true_score[当前 query 可见 key]
true_tail = visible_scores > mean(visible_scores) + 2 * std(visible_scores)
```

真实排序与权重定义为：

```text
true_rank = argsort(true_score within visible keys, descending=True)
true_weight = softmax(true_score within visible keys)
true_weight_mass = sum(true_weight[candidate_keys])
```

---

## 4. 离线建表算法，可复现

### 4.1 模型与范围

实验模型：

```text
Qwen3-0.6B
layers = 28
Q heads = 16
KV heads = 8
hidden_size = 1024
head_dim = 128
```

浅层验证范围：

```text
layers = [0, 1, 2, 3]
heads = 0..15
每 head 1024 rank
总记录 = 4 × 16 × 1024 = 65,536
```

完整性：

```text
complete = True
rows = 65,536
```

### 4.2 每 head 的 SVD 路由分解

对每层 `l`、每个 Q head `h`：

```text
WQ_lh ∈ R^{1024×128}
WK_lh ∈ R^{1024×128}
M_lh = WQ_lh @ WK_lh^T
M_lh ∈ R^{1024×1024}
M_lh = U S V^T
```

每个 rank `r` 产生一个路由分数：

```text
route_score_r(i,j) = (x_i @ U_r) * S_r * (x_j @ V_r)
```

注意：rank 不是按奇异值大小选，而是按它对真实 Attention 核心范围的贡献选。

### 4.3 rank 贡献评估

对校准文本跑真实模型，收集每层每头的：

```text
hidden_states
q_real after q_proj/q_norm/RoPE
k_real after k_proj/k_norm/RoPE/repeat_kv
causal mask
```

对每个 rank 计算候选：

```text
candidate_r = route_score_r > mean(route_score_visible) + map_n * std(route_score_visible)
```

然后与真实 Attention 核对：

```text
true_tail_recall = recall(candidate_r, true_tail)
true_top1_hit = hit(candidate_r, true_top1)
true_top3_hit = hit(candidate_r, true_top3)
true_top5_hit = hit(candidate_r, true_top5)
true_weight_mass = sum(true_weight[candidate_r])
```

排序规则：

```text
按 true_tail_recall、true_weight_mass、true_top1_hit 降序排序
每 head 选前 KEEP 个 rank
```

### 4.4 建表伪代码

```python
for layer in [0,1,2,3]:
    for head in range(16):
        WQ = q_proj.weight.T[:, head*d:(head+1)*d]
        WK = k_proj.weight.T[:, kv_head*d:(kv_head+1)*d]
        U, S, VT = svd(WQ @ WK.T)

        for rank in range(1024):
            route = ((X @ U[:, rank]) * S[rank]) @ (X @ VT[rank, :].T)
            cand = route > mean(route_visible) + map_n * std(route_visible)
            score_rank_by_true_attention(cand)

        selected = top_rank_by(true_tail_recall, true_weight_mass, true_top1_hit)
        save(U[:, selected], S[selected], V[:, selected])
```

---

## 5. 在线查表与精算算法，可复现

在线推理时，每层每头先用表路由：

```text
route_score = ((X @ U_selected) * S_selected) @ (X @ V_selected)^T
candidate_i = route_score_i > mean(route_score_i_visible) + map_n * std(route_score_i_visible)
```

然后只对候选 key 精算：

```python
for query i:
    idx = candidate_keys[i]
    if idx is empty:
        idx = visible_keys[i]

    score = (q_real[i] @ k_real[idx].T) * scaling
    score += attention_mask[i, idx]
    weight = softmax(score)
    out[i] = weight @ v_real[idx]
```

该流程确保：

```text
查表只减少候选范围；
最终 Attention 仍是原模型参数上的真实计算。
```

---

## 6. 实验结果

### 6.1 真实 Attention 核对

第一组配置 `KEEP=64,map_n=0.5`：

| 指标 | 数值 |
|---|---:|
| true_tail_recall | 0.9515 |
| true_top1_hit | 0.7715 |
| true_top3_hit | 0.9517 |
| true_top5_hit | 0.9881 |
| true_weight_mass | 0.7701 |
| cand_ratio | 0.3608 |
| avg_cand | 2.3445 |

说明：2σ 核心范围、top3/top5 已经较好，但 top1 和权重质量不足。

参数扫描后最佳配置为 `KEEP=96,map_n=-0.3`：

| 指标 | 数值 |
|---|---:|
| true_tail_recall | 0.98799 |
| true_top1_hit | 0.88974 |
| true_top3_hit | 0.99390 |
| true_top5_hit | 0.99958 |
| true_weight_mass | 0.89001 |
| cand_ratio | 0.59271 |
| avg_cand | 4.49664 |

结论：真实 `μ+2σ` 核心范围基本覆盖，top3/top5 几乎全覆盖，top1 和权重质量接近 90%。

### 6.2 QA 对照结果

8 个浅层可回答问题，结果如下：

| condition | contains_answer | gold_first_prob | gold_first_rank | gold_answer_nll | top1_prob | top1_margin | logit_entropy |
|---|---:|---:|---:|---:|---:|---:|---:|
| full | 0.875 | 0.6638 | 1.250 | 0.6373 | 0.7261 | 0.5596 | 1.0414 |
| sparse_true_L0 | 1.000 | 0.6447 | 1.250 | 0.6724 | 0.6981 | 0.5588 | 1.2229 |
| sparse_true_L0_L1 | 1.000 | 0.5532 | 1.250 | 0.7114 | 0.6439 | 0.4786 | 1.4685 |
| sparse_true_L0_L3 | 0.875 | 0.6001 | 1.125 | 0.6075 | 0.6147 | 0.4238 | 1.5017 |

解释：

```text
稀疏后 entropy 没有下降，top1_prob 也没有整体上升；
但答案出现率提升，说明它不是简单“更尖锐”，而更像提高正确答案可达性。
```

尤其：

```text
sparse_true_L0/L0_L1: contains_answer 从 0.875 提升到 1.0
sparse_true_L0_L3: gold_first_rank 从 1.25 改善到 1.125，gold_answer_nll 从 0.6373 降到 0.6075
```

---

## 7. 工程意义：高维精算减少约 42%

在 `KEEP=96,map_n=-0.3` 下，候选 key 比例约 `58%`：

| condition | candidate_ratio | highdim_qk_v_reduction | fallback_rows |
|---|---:|---:|---:|
| sparse_true_L0 | 0.5804 | 0.4196 | 0 |
| sparse_true_L0_L1 | 0.5857 | 0.4143 | 0 |
| sparse_true_L0_L3 | 0.5834 | 0.4166 | 0 |

这意味着：

```text
被替换层中，高维 q@k 与 softmax@v 精算量减少约 41%-42%。
```

如果 C++ 查表，且表提前离线做好：

```text
被替换 Attention 精算部分理论加速 ≈ 1 / 0.58 ≈ 1.72 倍
```

但整模型收益取决于替换层数和 Attention 占比。只替换 `L0-L3` 时，整模型加速有限；如果全层都能达到类似覆盖质量，收益才会明显。

---

## 8. 为什么它适合算存一体

普通 GPU 擅长规则密集矩阵计算，但本方案带来的是：

```text
按 query/head 动态候选
不规则 key 访问
稀疏 gather
```

这对 GPU 不一定友好。

而算存一体/近存计算的核心优势是：

```text
数据在哪里，就在哪里先筛选；
不要把无用数据搬到计算核心。
```

本方案正好匹配：

```text
存储侧保存映射表和 KV cache 索引
近存侧根据 query 做路由
只返回核心 key/value
计算侧做原模型精算
```

也就是：

```text
memory-side routing + exact attention refinement
```

它减少的不只是 FLOPs，更关键是减少 K/V cache 搬运。

---

## 9. CPU、GPU、算存一体三种实现比较

### 9.1 纯 GPU

优点：

```text
无 CPU/GPU 同步
可做 fused kernel
高吞吐
```

风险：

```text
候选不规则
gather 开销
warp 利用率下降
block-sparse kernel 难写
```

预计：如果没有 fused/block-sparse kernel，收益可能很小甚至变慢；如果 kernel 做得好，全层可能获得中等收益。

### 9.2 纯 CPU

CPU 上更容易体现减少 key 扫描的价值，尤其：

```text
长上下文
batch=1
KV cache 解码
无 GPU 部署
```

但必须是：

```text
C++/SIMD 路由
表常驻 cache 友好内存
批量化候选生成
小 GEMM 或 gather 精算
```

当前 Python prototype 很慢，不能代表优化后性能。

### 9.3 算存一体/近存计算

这是最自然的硬件形态：

```text
近存侧：查表、路由、候选 key 生成
计算侧：只对候选 key 做真实 Attention 精算
```

收益来源：

```text
少搬 K/V
少扫历史 token
少做长尾 attention 精算
```

随着上下文增长，收益可能放大。

---

## 10. 局限性

当前实验仍是早期验证：

1. 只验证了 Qwen3-0.6B 的 `L0-L3`。
2. QA 样本只有 8 个，统计量不足。
3. 当前候选比例仍有约 `58%`，不是极限稀疏。
4. Python 实现没有性能代表性。
5. 尚未验证全 28 层、长上下文和真实 C++/硬件实现。

因此当前结论应表述为：

```text
真实 Attention 路由表方向成立；
浅层质量有正向信号；
工程上存在减少高维精算和 K/V 搬运的空间；
但还不是完整产品级加速结论。
```

---

## 11. 下一步实验

建议下一步按以下顺序推进：

1. 增加 QA 和长上下文样本，验证答案可达性是否稳定。
2. 做 oracle 对照：直接保留真实 top-k 或真实 2σ key，估计理论上限。
3. 扫描更稀疏配置，例如 `map_n=0.0/0.1/0.3`，得到质量-稀疏曲线。
4. 扩展到更多层，检查全层是否仍能达到 `true_weight_mass≈0.9`。
5. 实现 C++ 路由 benchmark，单独测候选生成吞吐。
6. 面向算存一体设计 block 化候选格式，减少随机访问。

---

## 12. 结论

本文实验说明，真实 Attention 对齐的路由表可以在不替代原模型参数的前提下，找到浅层 Attention 的核心 key 范围。最佳浅层配置达到：

```text
true_tail_recall ≈ 98.80%
true_top3_hit ≈ 99.39%
true_top5_hit ≈ 99.96%
true_weight_mass ≈ 89.00%
```

同时，候选 key 约为 full visible key 的 `58%`，意味着被替换层的高维 Attention 精算量减少约 `42%`。QA 结果显示，稀疏后正确答案出现率有提升，但它不是简单让 logits 更尖锐，而更像是减少错误路径支配，提高正确答案可达性。

因此，这个方案最合理的定位是：

```text
面向长上下文 LLM 的近存路由式稀疏 Attention。
```

它真正适合的硬件方向是算存一体或近存计算：

```text
在存储侧先查表筛选核心 key，
减少 K/V cache 搬运，
再在计算侧对候选 key 使用原模型参数精算。
```

一句话概括：

```text
这不是用表替代 Attention，
而是让存储先告诉计算：哪些 key 值得被真正计算。
```
