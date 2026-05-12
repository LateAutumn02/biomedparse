# BiomedParse Tumor Research Overview

本文件是当前决策版总览，只保留结论、关键数字和下一步。完整历史流水账已归档：

- [experiment_overview_full_20260429.md](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/research/archive/experiment_overview_full_20260429.md)
- [tumor_aware_finetuning_README_full_20260429.md](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/research/archive/tumor_aware_finetuning_README_full_20260429.md)

## Current Decision

截至 2026-04-29：

- `small-lesion / sparse-slice reweighting` 不适合作为主方法，保留为负结果和 failure analysis。
- 单模型 tumor-aware finetuning 不可靠：更高 `DSC_TP` 往往伴随 `F1` 损伤。
- `dual-model logit ensemble, alpha=0.5` 是当前最稳 baseline，但收益很小。
- agreement-only gate 与粗子域 alpha policy 已止损。
- 不继续扩大 fixed-alpha / group-alpha sweep；下一步只做有新数学结构的方案。

## Key Numbers

### Small-lesion / sparse-slice deterministic 50-case

| Model | F1 | DSC_TP | Judgment |
| --- | ---: | ---: | --- |
| Original | 0.131262 | 0.498360 | baseline |
| `w4 baseline` | 0.129050 | 0.484114 | failed |
| `w4 + smallalpha05` | 0.141978 | 0.484268 | F1 only, DSC_TP worse |

Conclusion:

- 不是稳定总体增益。
- PETCT 是主要失败子域。

### Dual-model ensemble 119-case mid-run

数据：官方 `3D_val_npz` / `3D_val_gt_text` tumor-like subset 当前 `n=119`。

| Method | F1 | DSC_TP | Judgment |
| --- | ---: | ---: | --- |
| `alpha=0.0` original | 0.388434 | 0.665965 | baseline |
| `alpha=0.5` fixed ensemble | 0.392935 | 0.673108 | best simple baseline |
| `alpha=1.0` finetuned | 0.337679 | 0.656945 | failed |
| `risk_safe_liver05_petct00` | 0.388670 | 0.672223 | did not beat fixed 0.5 |
| `group_oracle_balanced` | 0.394308 | 0.673071 | tiny upper-bound only |

Conclusion:

- Fixed `alpha=0.5` has a small real gain.
- The oracle gap is too small to justify more crude alpha-policy work.
- Full 213-case sweep was stopped to save GPU time.

## Active Research Question

The remaining value is not in more alpha sweeps. The next question is:

> Can we identify and correct structural prediction failures mathematically, especially fragmentation, implausible tiny components, and poor z-axis continuity?

Immediate experiment:

- topology/volume-aware postprocess on a small validation subset
- compare raw `alpha=0.5` against conservative component filters
- stop if it only trades recall for cleaner masks without improving `F1` or `DSC_TP`

## Pointers

- Main active notes: [tumor_aware_finetuning/README.md](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/tumor_aware_finetuning/README.md)
- Math ideas: [math_innovation_ideas_20260427.md](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/research/math_innovation_ideas_20260427.md)
- Small-lesion analysis draft: [paper_subsection_direction_02_small_lesion_analysis.md](/media/data2/wujingming/biomedsegfm_challenge/BiomedParse_runtime/research/paper_subsection_direction_02_small_lesion_analysis.md)
