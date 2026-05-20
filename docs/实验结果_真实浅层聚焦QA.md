# 真实浅层核心 Attention 聚焦 QA 实验结果

## 1. 实验目的



> 浅层最核心、真正意义上概率最高的 Attention 参数，也就是真实 Attention 的 `μ + 2σ` 核心范围内参数，是否会让回答更聚焦。

本轮实验不再使用 raw `WQ/WK` 表，而是使用真实 Qwen3 Attention 路径对齐后的映射表：

```text
hidden_states
→ q_proj / k_proj
→ q_norm / k_norm
→ RoPE
→ repeat_kv
→ causal mask
→ 真实 q @ k.T 排序、2σ 范围、softmax 权重
```

稀疏过程仍遵守原则：

```text
映射表只负责找候选 key 范围；
最终 Attention 分数、softmax、V 聚合仍使用原模型 q/k/v/o 参数精算。
```

## 2. 参数扫描结果

扫描范围：

```text
KEEP ∈ [64, 96, 128, 192]
map_n ∈ [0.5, 0.3, 0.1, 0.0, -0.3]
```

最佳配置按 `true_tail_recall/top3/top5` 达标、`true_weight_mass` 尽量高、候选数尽量小选择：

```text
KEEP = 96
map_n = -0.3
```

对应真实 Attention 核对指标：

| 指标 | 数值 |
|---|---:|
| true_tail_recall | 0.98799 |
| true_top1_hit | 0.88974 |
| true_top3_hit | 0.99390 |
| true_top5_hit | 0.99958 |
| true_weight_mass | 0.89001 |
| cand_ratio | 0.59271 |
| avg_cand | 4.49664 |

结论：这次映射表已经基本对齐真实 Attention 的 `μ + 2σ` 核心范围，top3/top5 几乎全覆盖，top1 与权重质量约 89%。

## 3. QA 对照结果

测试条件：

```text
full：原模型全量 Attention
sparse_true_L0：只稀疏第 0 层
sparse_true_L0_L1：稀疏第 0-1 层
sparse_true_L0_L3：稀疏第 0-3 层
```

浅层可回答问题数量：8 个。

| condition | contains_answer | first_answer_match | top1_prob | top1_margin | logit_entropy |
|---|---:|---:|---:|---:|---:|
| full | 0.750 | 0.625 | 0.7261 | 0.5596 | 1.0414 |
| sparse_true_L0 | 0.875 | 0.625 | 0.6981 | 0.5588 | 1.2229 |
| sparse_true_L0_L1 | 0.875 | 0.625 | 0.6439 | 0.4786 | 1.4685 |
| sparse_true_L0_L3 | 0.750 | 0.750 | 0.6147 | 0.4238 | 1.5017 |

## 4. 直接结论

### 4.1 回答命中率

有改善：

- `sparse_true_L0` 的 `contains_answer` 从 `0.75` 提升到 `0.875`。
- `sparse_true_L0_L1` 的 `contains_answer` 从 `0.75` 提升到 `0.875`。
- `sparse_true_L0_L3` 的 `first_answer_match` 从 `0.625` 提升到 `0.75`。

说明真实 Attention 对齐表不是 raw 表那种破坏性稀疏；浅层核心范围确实能在部分字面/浅层问题上提高答案命中。

### 4.2 是否更聚焦

目前不能证明“更聚焦”。

原因是聚焦指标没有提升：

- `logit_entropy`：所有 sparse 条件都高于 full。
- `top1_prob`：所有 sparse 条件都低于 full。
- `top1_margin`：所有 sparse 条件都低于或接近 full。

也就是说，虽然答案命中率局部提高，但输出概率分布没有变得更尖锐，反而更分散。

更准确的结论是：

```text
真实浅层核心 2σ Attention 稀疏后，回答命中有局部改善；
但当前配置没有让 logit 分布更集中，不能称为更聚焦。
```

## 5. 对现象的解释

当前 best 配置为了达到真实范围覆盖，选择了：

```text
KEEP=96, map_n=-0.3
avg_cand≈4.50
cand_ratio≈0.59
```

这说明它已经不是非常激进的稀疏，而是为了保住 top1/top3/top5 和权重质量，放宽了候选范围。因此它可能改善了局部答案路径，但还不足以形成更低 entropy 的输出。

另一个可能原因是：只改浅层 Attention 会改变后续层输入分布，后层仍会重新混合信息，所以最终 logits 不一定更尖锐。

## 6. 当前结论一句话

```text
这次真实 Attention 对齐表已经把 top1/top3/top5 和 μ+2σ 核心范围基本做好；浅层稀疏在答案命中上有正向信号，但没有在 entropy/top1_prob/top1_margin 上表现出更聚焦。
```

## 7. 建议下一步

如果继续验证“聚焦”假设，建议做三件事：

1. 增加 QA 样本数，当前 8 个 case 太少。
2. 做 oracle 对照：直接保留真实 top-k 或真实 2σ key，判断上限是不是本身能聚焦。
3. 继续扫描更高权重覆盖配置，例如把 `true_weight_mass` 推到 `0.90+`，再观察 entropy 是否下降。

相关结果文件：

```text
experiment_results/true_attn_param_sweep_summary.csv
experiment_results/true_focus_qa_summary.csv
experiment_results/true_focus_qa_compare.csv
```
