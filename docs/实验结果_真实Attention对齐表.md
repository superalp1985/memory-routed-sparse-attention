# 真实 Attention 对齐映射表核对结果

## 1. 这次改动目的

你说得对：如果映射表一开始没有对齐真实 attention，那么后面的 QA/PPL 都是在错误表上跑，确实会白做。

本轮已把建表目标从 raw `x @ W_Q/W_K` 改成真实 Qwen3 attention 路径：

```text
hidden_states
→ q_proj / k_proj
→ q_norm / k_norm
→ RoPE
→ GQA repeat_kv
→ causal visible range
→ true_score = q_real @ k_real.T
→ true_tail = true_score > row_mean(visible) + 2σ(visible)
```

然后映射表仍然只做“查范围/路由”：

```text
x → SVD rank 映射表 → 候选 key 范围
候选 key 范围再拿去和真实 attention 排序、真实 2σ 范围、真实 softmax 权重核对
```

## 2. 新增脚本和输出

新增脚本：

- `exp_true_attention_table.py`

新增结果文件：

- `experiment_results/true_attn_rank_contrib.csv`
- `experiment_results/true_attn_table_completeness.csv`
- `experiment_results/true_attention_tables_rank64.pt`
- `experiment_results/true_attn_verify.csv`
- `experiment_results/true_attn_verify_summary.csv`

## 3. 完整性检查

范围：

```text
layers = [0, 1, 2, 3]
heads = 0..15
每 head = 1024 ranks
总记录 = 4 × 16 × 1024 = 65,536
```

结果：

```text
complete = True
rows = 65,536
```

结论：真实 attention 对齐表这次也是完整表，没有漏 head。

## 4. 核对指标定义

这次核对了三件事：

### 4.1 真实范围

`true_tail_recall`：候选范围覆盖真实 attention `μ + 2σ` 右尾 key 的比例。

### 4.2 真实排序

- `true_top1_hit`：候选范围是否命中真实 attention 排名第 1 的 key。
- `true_top3_hit`：候选范围是否命中真实 attention 前 3。
- `true_top5_hit`：候选范围是否命中真实 attention 前 5。

### 4.3 真实权重

`true_weight_mass`：候选范围覆盖真实 softmax attention 权重总质量的比例。

## 5. 核对结果

`map_n=0.5`，每 head 选 top-64 rank。

| group | true_tail_recall | true_top1_hit | true_top3_hit | true_top5_hit | true_weight_mass | cand_ratio | avg_cand |
|---|---:|---:|---:|---:|---:|---:|---:|
| all | 0.9515 | 0.7715 | 0.9517 | 0.9881 | 0.7701 | 0.3608 | 2.3445 |
| L0 | 0.9416 | 0.7669 | 0.9477 | 0.9896 | 0.7676 | 0.3759 | 2.4709 |
| L1 | 0.9258 | 0.6611 | 0.9299 | 0.9793 | 0.6619 | 0.3856 | 2.5612 |
| L2 | 0.9577 | 0.7203 | 0.9363 | 0.9869 | 0.7148 | 0.3632 | 2.3472 |
| L3 | 0.9809 | 0.9375 | 0.9929 | 0.9966 | 0.9363 | 0.3185 | 1.9985 |

## 6. 当前结论

这次表终于对齐到真实 attention 目标了：

```text
真实 2σ 右尾覆盖：95.15%
真实 top3 命中：95.17%
真实 top5 命中：98.81%
真实 softmax 权重覆盖：77.01%
平均候选 key：2.34 个/query/head
```

这说明映射表现在确实能找到真实 attention 的核心范围，而不是 raw `WQ/WK` 的假范围。

但也有一个明显问题：

```text
true_top1_hit = 77.15%
true_weight_mass = 77.01%
```

也就是候选范围已经能抓住大部分真实右尾和 top3/top5，但真实 top1 与权重质量还没有接近 90%+。如果要拿去做 QA，建议先调参：

- 降低 `map_n`，例如 `0.3` 或 `0.0`，扩大候选范围；
- 或增加 `KEEP`，例如 `96/128` rank；
- 核对目标应先定为：`true_tail_recall >= 0.95` 且 `true_weight_mass >= 0.90`。

## 7. 和上一版 raw 表对比

上一版 raw `WQ/WK` 表整体：

```text
tail_recall ≈ 0.7134
```

这版真实 attention 对齐表整体：

```text
true_tail_recall ≈ 0.9515
```

所以问题确认了：不是算法完全不行，而是上一版建表的“数”没对齐真实 attention。