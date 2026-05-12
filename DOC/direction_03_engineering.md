# 方向三 · 工程创新：Cross-slice Consistency

## 目标

减少 BiomedParse 在 3D 肿瘤 volume 上的层间跳变、碎片化和 slice-wise jitter，让预测在相邻切片之间更连续。

## 论文依据

| 方法 | 参考论文 | 来源 |
|------|----------|------|
| 时序一致性 | Temporal Ensembling for Semi-Supervised Learning (Laine & Aila) | ICLR, 2017 |
| Mean Teacher | Mean teachers are better role models (Tarvainen & Valpola) | NeurIPS, 2017 |
| 医学体数据一致性 | Volumetric Medical Image Segmentation via 3D Consistency | MICCAI 相关 |
| 跨切片平滑 | 无明显单篇论文，但属于医学图像分割常见 trick | — |

**核心逻辑**：BiomedParse 是 2D slice-wise 推理，缺少 3D 上下文。相邻切片间的一致性约束是最轻量的 3D 先验注入方式——不需要 3D 卷积，仅在 loss 层面约束切片间平滑性。

## 方法

### SmoothL1 Transition Consistency
- 惩罚相邻切片间预测面积变化的幅度
- 仅在两个切片都有病灶时生效（`existence_target` 门控）
- 已实现：`BiomedParseLoss3DCLSConsistency` 中的 `consistency_coeff` 参数

## 实验记录

| 日期 | 实验 | 结果 |
|------|------|------|
| 2026-05-04 | Consistency coeff sweep (方向一附带) | 0 增益 |
| 2026-05-08 | Consistency + A1/A5 adapter | 0 增益 |
| 2026-05-11 | 2.5D Consecutive slice sampling | 更差，F1=0.4167 vs boundary_sparse 0.4278 |

### Consecutive Slice Sampling (2026-05-11)

| Strategy | Best F1 | Epoch 1 Train Loss |
|----------|---------|-------------------|
| boundary_sparse | **0.4278** | 0.327 |
| consecutive_center | 0.4167 | 0.084 |
| center_positive | 0.4167 | 0.084 |

连续切片降低数据多样性，拟合更容易（train_loss 更低）但泛化更差。

### 结论
- SmoothL1 consistency loss 在所有配置下均无效
- 2.5D 连续切片采样反而损害泛化
- **方向三无有效贡献**，辅助增强定位不成立
