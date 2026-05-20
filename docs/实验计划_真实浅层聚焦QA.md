# 真实浅层核心 Attention 聚焦实验计划

## 1. 实验目的

本轮只验证一个问题：

> 浅层真正意义上概率最高的 attention 核心参数，也就是经过 `q_proj/k_proj → q_norm/k_norm → RoPE → causal mask` 后真实 attention 排序最高、且落在真实 `μ + 2σ` 核心范围内的 key，被映射表找到以后，是否能让浅层可回答问题的输出更聚焦？

这里不再用 raw `WQ/WK` 的假范围，不再在表没核对前跑 QA。

## 2. 实验前置核对

QA 前必须先核对映射表是否命中真实 attention 的核心：

```text
true_tail_recall  >= 0.95
true_top1_hit     尽量 >= 0.90
true_top3_hit     >= 0.95
true_top5_hit     >= 0.98
true_weight_mass  尽量 >= 0.90
```

如果 `true_top1_hit` 或 `true_weight_mass` 不够，先调参，不进入 QA。

## 3. 真实 attention 定义

真实 attention score 定义为：

```text
hidden_states
→ q_proj / k_proj
→ q_norm / k_norm
→ RoPE
→ GQA repeat_kv
→ causal visible key 范围
→ true_score = q_real @ k_real.T
```

真实 2σ 核心范围：

```text
visible_scores = true_score[当前 query 可见 key]
true_tail = visible_scores > mean(visible_scores) + 2 * std(visible_scores)
```

真实排序：

```text
true_rank = argsort(true_score within visible keys, descending=True)
true_top1 / top3 / top5 = true_rank 前 1/3/5
```

真实权重：

```text
true_weight = softmax(true_score within visible keys)
true_weight_mass = sum(true_weight[candidate_keys])
```

## 4. 映射表仍然只做路由

稀疏计算流程必须保持：

```text
1. 当前层 hidden_states 输入
2. 映射表查候选 key 范围
3. 候选范围必须先核对真实 top1/top3/top5/2σ/权重
4. QA 时只在候选 key 范围上回到原模型 q/k/v/o 高维精算
5. 表不直接替代 attention 输出
```

## 5. 调参策略

基于上一轮结果：

```text
KEEP=64, map_n=0.5
true_tail_recall = 0.9515
true_top1_hit = 0.7715
true_weight_mass = 0.7701
```

说明 2σ 范围基本对了，但 top1/权重还不够。因此先固定真实 rank 排序表，扫描：

```text
KEEP ∈ [64, 96, 128, 192]
map_n ∈ [0.5, 0.3, 0.1, 0.0, -0.3]
```

选择满足：

```text
true_tail_recall >= 0.95
true_top3_hit >= 0.95
true_top5_hit >= 0.98
true_weight_mass 尽量最高
avg_cand 尽量小
```

的配置进入 QA。

## 6. QA 对照条件

只用通过核对后的配置。

```text
A. full baseline
B. sparse_true_L0
C. sparse_true_L0_L1
D. sparse_true_L0_L3
```

稀疏层只替换浅层，未替换层保持 full attention。

## 7. 问题集原则

问题必须是浅层可回答问题，不测试深推理：

- 字面抽取
- 数量抽取
- 简单否定
- 局部顺序
- 原样拷贝
- 简单分类
- 英文短句字面抽取

要求：

```text
只回答答案，不要解释。
```

但评分不能只看 exact match，因为 0.6B full 经常会答对后继续啰嗦。主指标用：

```text
contains_answer
first_answer_match
answer_prefix_correct
```

## 8. 聚焦指标

对每个条件记录：

```text
contains_answer
first_answer_match
generation_length
top1_prob
top1_margin
logit_entropy
```

如果 sparse 的回答质量不低于 full，且：

```text
logit_entropy 更低
top1_margin 更高
top1_prob 更高
```

才说明是真聚焦。

如果 sparse 更自信但答错，是错误聚焦。

如果 sparse entropy 更高、margin 更低，是信息流被破坏。

## 9. 输出文件

```text
experiment_results/true_attn_param_sweep.csv
experiment_results/true_attn_param_sweep_summary.csv
experiment_results/true_focus_qa_compare.csv
experiment_results/true_focus_qa_summary.csv
实验结果_真实浅层聚焦QA.md
```
