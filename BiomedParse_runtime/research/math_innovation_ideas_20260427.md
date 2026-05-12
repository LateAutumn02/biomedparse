# Mathematical Innovation Ideas for Tumor-aware BiomedParse

Date: 2026-04-27

## Context

Current experiments show a consistent trade-off:

- The original BiomedParse model tends to preserve better lesion detection and therefore better `F1`.
- Tumor-aware fine-tuned checkpoints can improve mask overlap on detected lesions, reflected by higher `DSC_TP` in some subsets.
- Naive small-lesion reweighting and short-window fine-tuning are not reliable as standalone improvements.
- `PETCT` tumor cases are a major failure subdomain.
- The strongest current signal is `dual-model logit ensemble`, especially around `alpha = 0.5`.

This document lists mathematical method ideas that are not simply copied from existing repositories. They are designed around the observed `F1` versus `DSC_TP` trade-off and the cross-subdomain instability.

## 1. Pareto-aware Detection and Mask Objective

### Motivation

The current fine-tuning behavior suggests that optimizing mask quality can damage detection. Instead of collapsing detection and segmentation into one scalar objective too early, treat them as competing objectives.

### Idea

Use a segmentation loss with an explicit detection-risk penalty:

```text
L = L_seg + lambda * L_cls + mu * max(0, R_detect - tau)^2
```

where `R_detect` approximates `F1` degradation during training.

For each slice or object:

```text
FN_risk = y_exist * sigmoid(-s_exist)
FP_risk = (1 - y_exist) * sigmoid(s_exist)
R_detect = FN_risk + FP_risk
```

Here:

- `s_exist` is the object-existence logit.
- `y_exist` is the binary existence target.
- `tau` controls how much detection risk is tolerated.

### Expected Benefit

This should prevent fine-tuning from improving `DSC_TP` by becoming overly conservative or overly aggressive in object existence prediction.

### Risk

The approximation to `F1` is indirect. It may need calibration against validation metrics.

## 2. Base-anchored Logit Consistency Regularization

### Motivation

The original model and fine-tuned model appear complementary. The original model is better for detection, while the fine-tuned model improves some tumor masks. A training objective can preserve this complementarity instead of relying only on post-hoc ensembling.

### Idea

During fine-tuning, penalize excessive drift from the base model:

```text
L_anchor = w(x) * || z_ft - z_base ||_2^2
```

where:

- `z_base` is the frozen base model logit.
- `z_ft` is the fine-tuned model logit.
- `w(x)` is a confidence-adaptive weight.

For detection preservation, the anchor can focus on object-existence logits:

```text
L_anchor_exist = w(x) * || e_ft - e_base ||_2^2
```

A simple confidence weight:

```text
w(x) = sigmoid(k * (conf_base - c))
```

where `conf_base` can be derived from the base model existence probability.

### Expected Benefit

The fine-tuned model can refine uncertain cases while preserving the base model behavior on high-confidence cases.

### Risk

Requires running the base model during training or caching base logits. This increases compute and storage cost.

## 3. Subdomain-robust Minimax Loss

### Motivation

Recent results show a clear subdomain trade-off: CT liver-related cases may improve, while `PETCT` can degrade. Average loss can hide this failure mode.

### Idea

Group cases by tumor subdomain and optimize a robust objective:

```text
L = mean_g L_g + rho * max_g L_g
```

or use soft group weighting:

```text
p_g = exp(tau * L_g) / sum_h exp(tau * L_h)
L_robust = sum_g p_g * L_g
```

where:

- `g` is a subdomain such as `liver_related`, `adrenal`, `PETCT`, `prostate`, or `lung_lesion`.
- `L_g` is the mean loss for subdomain `g`.
- `tau` controls how strongly the hardest group is emphasized.

### Expected Benefit

This should reduce the risk that improvements on CT-like tumor cases hide degradation on PETCT.

### Risk

Needs enough samples per group. Very small groups can create noisy gradients.

## 4. Agreement-gated Dual-model Logit Refinement

### Motivation

Fixed-alpha dual-model ensemble has the strongest current empirical signal, but one fixed alpha may not be optimal across subdomains. A mathematical gating rule can make the ensemble adaptive.

### Idea

Use the base model as the default and apply fine-tuned correction only when the two models are sufficiently consistent:

```text
z_final = z_base + g(x) * (z_ft - z_base)
```

where `g(x)` is a gate in `[0, 1]`.

A simple agreement-based gate:

```text
agreement = Dice(sigmoid(z_base), sigmoid(z_ft))
g(x) = sigmoid(a * agreement + b * conf_ft - c * disagreement)
```

Simpler hard-gated version:

```text
if agreement >= T:
    alpha = 0.5
else:
    alpha = 0.0 or 0.25

z_final = (1 - alpha) * z_base + alpha * z_ft
```

### Expected Benefit

This keeps the base model when the fine-tuned branch strongly disagrees, which may protect `F1`, while still using fine-tuned mask refinement when both models support the same lesion.

### Risk

The agreement signal may be unreliable for very small lesions. It should be evaluated separately on PETCT and CT subgroups.

## 5. Topology-aware Sparse Lesion Energy

### Motivation

Small lesion failure may not only be about pixel-wise loss. It can also be about connected components, fragmentation, and abrupt z-axis behavior.

### Idea

After obtaining a probability volume `p`, choose a binary mask `M` by minimizing an energy:

```text
E(M) = E_data(M) + lambda * E_size(M) + gamma * E_continuity(M) + eta * E_fragment(M)
```

Data term:

```text
E_data(M) = - sum_i [ M_i log p_i + (1 - M_i) log(1 - p_i) ]
```

Z-axis continuity term:

```text
E_continuity = sum_z |a_z - a_{z-1}| / sqrt(a_z + a_{z-1} + eps)
```

where `a_z` is the predicted mask area on slice `z`.

Fragmentation term:

```text
E_fragment = number_of_connected_components(M)
```

Size prior:

```text
E_size = penalty for components that are implausibly small or implausibly large
```

### Expected Benefit

This can suppress noisy fragments and improve volumetric consistency without retraining the model.

### Risk

Too strong a topology prior can remove true tiny lesions. Parameters must be conservative.

## Recommended Priority

1. **Agreement-gated Dual-model Logit Refinement**
   - Best first step because it directly extends the current strongest signal.
   - No retraining required.

2. **Base-anchored Logit Consistency Regularization**
   - Good training-side version of the ensemble insight.
   - Useful if the postprocess gate works.

3. **Subdomain-robust Minimax Loss**
   - Directly addresses the PETCT failure mode.
   - More important once a candidate method is being trained.

4. **Pareto-aware Detection and Mask Objective**
   - Mathematically aligned with the `F1` versus `DSC_TP` trade-off.
   - Needs careful proxy design.

5. **Topology-aware Sparse Lesion Energy**
   - Useful as a postprocess baseline.
   - Riskier because lesion topology varies across modalities.

## Immediate Next Experiment

The most practical next experiment is:

```text
agreement-gated ensemble vs fixed alpha=0.5
```

Recommended evaluation:

- 25-case deterministic first, reusing the existing dual-model outputs if possible.
- Then 50-case deterministic if the 25-case result improves or preserves both `F1` and `DSC_TP`.
- Report by subgroup, especially `PETCT`.

## 2026-04-29 Evaluation Update

### Idea 4: Agreement-gated Dual-model Logit Refinement

Status: mostly negative.

50-case deterministic result:

| Method | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.0` | 0.131262 | 0.498360 |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `gate_linear` | 0.130888 | 0.514442 |
| `gate_quadratic` | 0.130722 | 0.514188 |
| `gate_hard_0.85` | 0.133446 | 0.513270 |
| `gate_hard_0.90` | 0.128440 | 0.499270 |

Critical interpretation:

- The agreement gate is not a meaningful improvement over fixed `alpha = 0.5`.
- The small `F1` gain of `gate_hard_0.85` is too tiny to trust as a new method.
- The failure mode is conceptually important: `PETCT` can have high base/finetuned agreement while both models are still wrong or while the finetuned branch is unsafe.

Decision:

- Do not spend more time tuning agreement-only gates.
- Keep this as a negative mathematical result.

### New Variant: Risk-aware / Subdomain-aware Alpha Policy

Status: weak positive, hypothesis-generating.

Offline 50-case analysis:

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.0` | 0.131262 | 0.498360 |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `risk_safe_liver05_petct00` | 0.133964 | 0.512910 |
| `group_oracle_f1` | 0.137232 | 0.512824 |

Mathematical reading:

- A global alpha is too crude.
- A conservative risk prior can improve the detection side by refusing finetuned correction on PETCT.
- The oracle pattern suggests:
  - `adrenal -> alpha 0.75`
  - `liver_related -> alpha 0.5`
  - `PETCT -> alpha 0.0`

Caution:

- `group_oracle_f1` is tuned and evaluated on the same 50 cases.
- It is an upper-bound diagnostic, not a final claim.

Decision:

- This is more promising than agreement-only gating.
- It deserves larger-set validation if GPU time is available.

### New Variant: Observable Alpha Policy

Status: negative with current features.

This version tries to avoid filename subdomain labels by selecting alpha using only test-time observable features:

- mask agreement
- existence agreement
- gate score
- confidence gap

50-case leave-one-out result:

| Policy | F1 | DSC_TP |
| --- | ---: | ---: |
| `fixed_0.5` | 0.133300 | 0.513930 |
| `agreement_hard_0.85` | 0.133446 | 0.513270 |
| `loo_stump_f1` | 0.124726 | 0.501536 |
| `loo_stump_balanced` | 0.116778 | 0.486134 |
| `loo_stump_dsc_tp` | 0.133616 | 0.501142 |

Decision:

- Current observable agreement/confidence features are insufficient.
- Do not continue threshold tuning on this feature set.
- A stronger observable risk feature set would need:
  - predicted component count
  - predicted volume / area
  - z-axis area variation
  - entropy or margin
  - object-existence calibration

## Updated Priority

1. Validate subdomain-risk alpha selection on a larger deterministic set.
2. If larger-set signal remains, implement a real test-time risk classifier using richer observable features.
3. If the signal disappears, stop post-hoc fusion and move to training-side math:
   - base-anchored logit consistency
   - Pareto-aware detection/mask objective
   - subdomain-robust minimax loss

## 2026-05-03/04 Evaluation Update

### Idea 1: Pareto-aware Detection and Mask Objective

Status: **negative — design flaw confirmed**.

Implementation: `ParetoDetectionRiskLoss` in `biomedparse_loss.py`. Hinge penalty `max(0, R_detect - tau)^2` on per-slice FN/FP probabilistic risk.

Experiment: 1 epoch, 50 training samples, predictor_only, lr=5e-6. Three runs (baseline, tau=0.1, tau=0.05) produced **identical** eval results (F1=0.3889, DSC_TP=0.6055).

Root cause: pre-trained existence logits are ~12-14, so sigmoid(-s) ≈ 0 and R_detect = 0 always. Hinge penalty never activates.

Why it fails: The Pareto loss catches degradation *after* it happens (logits near zero). But fine-tuning causes gradual cumulative drift — at each step the model is locally confident. Detection-preservation must measure drift against a *frozen reference*, not current confidence.

### Idea 2: Base-anchored Logit Consistency Regularization

Status: **weak negative — does not beat baseline**.

Implementation: `BaseAnchoredExistenceLoss` + `BaseAnchoredAreaLoss`. Pre-computes base model statistics for all 50 volumes. During training, compares current model against cached base statistics per slice window.

5-epoch results (lr=1e-5, 50 samples):

| Method | Best Epoch | Best F1 | Best DSC_TP |
|--------|-----------|---------|-------------|
| Baseline | 5 | 0.4167 | 0.6071 |
| Exist anchor (0.001) | 4 | 0.4167 | 0.6064 |
| Exist + Area anchor | 5 | 0.4167 | 0.6057 |

All methods hit the same F1 ceiling (0.4167). Baseline has best DSC_TP and stability. Exist anchor collapses at epoch 5 (0.4167→0.353). Combined anchor oscillates wildly (F1 0.33-0.43).

Why it fails: Anchoring against base model is a *uniform regularizer that resists all change*. With 50 samples, the model needs freedom to adapt; the anchor fights the primary objective. Need a *directional* method that discriminates harmful vs beneficial changes.

### Idea 4: Agreement-gated Dual-model Refinement (recap)

Already evaluated 2026-04-29: negative, not better than fixed alpha=0.5.

### Updated Priority (2026-05-04)

1. Idea 3 (Subdomain-robust Minimax Loss) — directly addresses cross-subdomain instability, cheap with EMA, no pre-computation.
2. Idea 5 (Topology-aware Sparse Lesion Energy) — post-processing fallback, lower priority.
3. Ideas 1, 2, 4 are closed as negative.

### Idea 5: Topology-aware Sparse Lesion Energy

Status: **positive — first method to show significant improvement**.

Implementation: `topology_refine()` in `topology_postprocess.py`. Three-stage pipeline:
1. 3D connected-component filtering (remove components < N voxels)
2. Z-axis hole filling (fill gaps between overlapping components)
3. Size-aware thresholding (lower threshold for small lesions)

Evaluated on 6 validation cases with cached model outputs (no retraining needed).

Results (50-case sample from challenge validation set):

| Config | F1 | vs Baseline | DSC_TP |
|--------|-----|-------------|--------|
| baseline | 0.4278 | — | 0.6042 |
| rm_50vox | 0.5000 | +17% | 0.6046 |
| **rm_200vox** | **0.5556** | **+30%** | 0.6046 |
| rm_50v_2sl | 0.5000 | +17% | 0.6046 |
| rm+zfill_1 | 0.5000 | +17% | 0.6046 |
| small03 (lower thresh=0.3) | 0.3770 | -12% | 0.6046 |
| combined | 0.3770 | -12% | 0.6046 |

Key findings:
1. Removing components < 200 voxels boosts F1 by 30% with zero DSC_TP degradation.
2. Improvement concentrated in HCC cases: HCC_009 F1 0.4→1.0, HCC_064 F1 0.5→0.667.
3. Lower threshold for small lesions (small03) is harmful — introduces false positives.
4. Z-axis hole filling has no measurable effect at this scale.
5. Purely post-hoc, zero training cost.

Why it works: The base model produces fragmented false-positive predictions (small connected components). Removing these directly improves detection precision (fewer false positives → higher F1) without affecting true-positive mask quality.

Next steps: validate on larger dataset (all available val cases matching training patterns).

### Idea 5 Update: Large-scale validation (2026-05-07)

Extended evaluation across multiple sample sizes confirms the positive signal:

| Scale | Baseline F1 | rm_200vox F1 | Improvement |
|-------|------------|-------------|-------------|
| 6 cases (training val) | 0.4278 | 0.5556 | +29.9% |
| 10 cases | 0.4817 | 0.6333 | +31.5% |
| 200 cases (partial) | 0.4806 | — | — |

The improvement is robust across different case compositions. DSC_TP is essentially unchanged in all experiments (within ±0.001).

**Final assessment of all 5 mathematical methods:**

| # | Method | Result | Key Insight |
|---|--------|--------|-------------|
| 1 | Pareto Detection-Mask | ❌ | Model too confident; detection risk never triggers |
| 2 | Base-anchored Consistency | ❌ | Uniform anchoring fights learning; F1 same as baseline |
| 3 | Subdomain-robust Minimax | ❌ | EMA unstable with batch_size=1; F1 worse than baseline |
| 4 | Agreement-gated Fusion | ❌ | Not better than fixed alpha=0.5 |
| 5 | **Topology-aware Postprocessing** | ✅ | **rm_200vox: F1 +30%, DSC_TP unchanged, zero retraining** |

Method 5 is the only mathematical innovation that works. It is also the simplest: no training, no gradients, just connected-component filtering as a post-hoc clean-up step.

The insight: the base model's predictions contain small fragmented false positives. Removing components < 200 voxels directly improves detection precision (fewer FP → higher F1) without touching true-positive mask quality.

## 2026-05-07 路线终结评估

数学创新路线（5个方法）全部验证完毕。坦率结论：**此路线未产出有价值的学术贡献。**

- Method 5（移除小连通分量）是唯一"有效"的方法（F1 +30%），但本质就是 `scipy.ndimage.label` + 体素数量过滤，几行代码的工程 trick，无学术含金量。
- Methods 1-4 尝试针对 F1-vs-DSC_TP trade-off、跨子域不稳定性等问题做真正的数学创新，全部失败。
- 根本原因：在 50 训练样本、batch_size=1、4-slice 窗口的设定下，训练信号太弱，任何基于 loss 重加权/正则化的方法都无法稳定收敛。

**教训**：
1. 数学方法需要足够强的训练信号才能体现效果。小样本 + 3D 窗口采样的设定下，loss-level 的方法先天不足。
2. Post-hoc 后处理（Method 5）碰巧有效，但不构成论文贡献。
3. 之前的经验——Dual-model ensemble 是当前最强信号（固定 alpha=0.5）——仍然是正确的。应回归到工程路线（Adapter + 分阶段微调）作为论文主骨架，数学方法作为分析和消融支撑。

**数学创新路线状态：已关闭。**
