# Memory-Routed Sparse Attention

A reproducible experiment repository for **true-attention-aligned routing tables** and **memory-side routed sparse attention** for LLMs.

This project studies a simple idea:

> Do not replace attention with a table. Use a table only to route candidate keys, then refine attention with the original model parameters.

The current experiments use Qwen3-0.6B shallow layers (`L0-L3`) to verify whether offline routing tables can recover the true high-probability attention region and reduce high-dimensional attention refinement work.

## Key Results

Model and scope:

- Model: `Qwen3-0.6B`
- Layers tested: `L0-L3`
- Q heads: `16`
- Hidden size: `1024`
- Head dim: `128`
- Full table size: `4 × 16 × 1024 = 65,536` rank records

Best verified setting:

```text
KEEP = 96
map_n = -0.3
```

True-attention verification:

| Metric | Value |
|---|---:|
| true_tail_recall | 0.98799 |
| true_top1_hit | 0.88974 |
| true_top3_hit | 0.99390 |
| true_top5_hit | 0.99958 |
| true_weight_mass | 0.89001 |
| candidate_ratio | 0.59271 |
| avg_cand | 4.49664 |

Engineering measurement:

| Condition | candidate_ratio | highdim_qk_v_reduction |
|---|---:|---:|
| sparse_true_L0 | 0.5804 | 0.4196 |
| sparse_true_L0_L1 | 0.5857 | 0.4143 |
| sparse_true_L0_L3 | 0.5834 | 0.4166 |

Main interpretation:

- The routing table can recover most of the true `μ + 2σ` attention region.
- It does not directly make logits sharper.
- It improves answer reachability in shallow QA cases.
- It reduces high-dimensional attention refinement work by about `41%-42%` in replaced layers.
- The idea is especially suitable for compute-in-memory / near-memory computing: memory-side routing first, exact attention refinement later.

## Repository Layout

```text
article/
  文章_真实Attention路由表与算存一体.md

docs/
  实验计划_*.md
  实验结果_*.md

scripts/
  exp_shallow_table.py
  exp_shallow_qa.py
  exp_true_attention_table.py
  exp_true_focus_qa.py
  exp_true_engineering_verify.py

results/
  *.csv
```

## Core Algorithm

### 1. Offline table building

For each tested layer/head:

```text
M_lh = WQ_lh @ WK_lh^T
M_lh = U S V^T
```

Each rank produces a route score:

```text
route_score_r(i,j) = (x_i @ U_r) * S_r * (x_j @ V_r)
```

Ranks are not selected by singular value magnitude. They are selected by contribution to true attention targets:

```text
true_tail_recall
true_top1_hit
true_top3_hit
true_top5_hit
true_weight_mass
```

### 2. True attention alignment

The target is the real Qwen3 attention path:

```text
hidden_states
→ q_proj / k_proj
→ q_norm / k_norm
→ RoPE
→ GQA repeat_kv
→ causal visible range
→ true_score = q_real @ k_real.T
```

The true high-probability region is:

```text
true_tail = visible_scores > mean(visible_scores) + 2 * std(visible_scores)
```

### 3. Online routing and refinement

At inference time:

```text
route_score = ((X @ U_selected) * S_selected) @ (X @ V_selected)^T
candidate_i = route_score_i > mean(route_score_i_visible) + map_n * std(route_score_i_visible)
```

Then refine only over candidate keys with original model parameters:

```text
score = q_real[i] @ k_real[candidate_i].T
weight = softmax(score + mask)
out[i] = weight @ v_real[candidate_i]
```

## Reproduction Notes

The scripts assume a local Qwen3-0.6B model path configured in `utils.py` one directory above the experiment folder in the original local setup.

You may need to adapt:

```python
MODEL_PATH = r"E:\Qwen3-0.6B"
```

and provide a compatible `utils.py` with:

```python
load_model()
get_model_info(model)
```

Suggested environment:

```text
Python 3.12
PyTorch
Transformers
NumPy
```

Install basic dependencies:

```bash
pip install -r requirements.txt
```

Run order:

```bash
python scripts/exp_true_attention_table.py
python scripts/exp_true_focus_qa.py
python scripts/exp_true_engineering_verify.py
```

## Important Caveats

This is an early research prototype:

- Only shallow layers `L0-L3` are tested.
- QA sample size is small.
- Python implementation is not optimized and is slower than full attention.
- `.pt` table files and model weights are intentionally not included.
- The repository focuses on reproducibility of the method and reported CSV results.

## License

MIT License. See `LICENSE`.
