# 方向二 · 工程创新：Small Lesion / Sparse Slice Reweighting

## 目标

解决肿瘤分割中最常见的两个实际问题：
- 小病灶体素占比极低，训练信号被背景稀释
- 阳性切片沿 z 轴稀疏，优化被大量阴性切片主导

## 论文依据

| 方法 | 参考论文 | 来源 |
|------|----------|------|
| 小病灶重加权 | Automatic Medical Image Segmentation of Small Target: A Benchmark and Review | IEEE RBME, 2024 |
| 小目标分割方法 | Automatic Medical Image Segmentation of Small Target: Methods and Evaluation | IEEE, 2024 |
| Loss 函数综述 | A Survey of Loss Functions for Semantic Segmentation (Jadon et al.) | arXiv, 2020 |
| Lesion 适配 | LeSAM: Adapt SAM for Medical Lesion Segmentation | arXiv, 2024 |
| 微调配方 | DAFT: A Data-Aware Fine-Tuning Recipe for Medical Image Segmentation FMs | MIDL, 2025 |

**核心逻辑**：lesion segmentation 和 organ segmentation 难点不同——小病灶、边界模糊、低对比、类别不均衡会显著限制 foundation model 直接迁移。专门面向 lesion 的适配是一个独立且合理的问题。

## 可尝试方法

### 切片级重加权（Slice Reweighting）
- positive_slice_weight：阳性切片加权
- small_lesion_alpha：小病灶区域额外加权（逆面积加权）
- 已实现：`compute_slice_weights()` in training script

### 短窗口稀疏切片采样（Short-window Sampling）
- 几种采样策略：center_positive, boundary_positive, boundary_sparse, boundary_context
- 4-slice 窗口，聚焦病灶边界区域
- 已实现：`sample_depth_window()` in training script

### Student-t Robust Loss
- 比 BCE/MSE 对离群值更鲁棒
- 已实现：`StudentTLoss2D` in `biomedparse_loss.py`
- 已集成到 `BiomedParseLoss3DCLSConsistency`（`robust_loss_coeff` + `robust_positive_only`）

## 实验记录

| 日期 | 实验 | 结果 |
|------|------|------|
| 2026-04 | Short-window 4-slice | 稳定有效（训练标配） |
| 2026-04 | Positive slice reweighting | 单独增益有限 |
| 2026-05-10 | 采样策略消融 (3种) | boundary_sparse=boundary_context，center_positive明显差 |
| 2026-05-10 | 阳性切片权重消融 (1.0/2.0/3.0) | **完全无差异**，epoch 1-4 小数点四位相同 |
| 2026-05-10 | Student-t loss消融 (0.05/0.1) | **主动有害**，F1从未达到BCE baseline |

### 消融实验详情 (2026-05-10)

**D2-1: 采样策略 (50 samples, 5 epochs)**

| Strategy | Best F1 |
|----------|---------|
| center_positive | 0.3192 |
| boundary_sparse | **0.4278** |
| boundary_context | **0.4278** |

**D2-2: 阳性切片权重 (boundary_sparse, 50 samples, 5 epochs)**

| pos_weight | Epoch 4 F1 |
|------------|------------|
| 1.0 | 0.4278 |
| 2.0 | 0.4278 |
| 3.0 | 0.4278 |

**D2-3: Student-t Loss (boundary_sparse, 50 samples, 5 epochs)**

| Loss | Best F1 |
|------|---------|
| BCE | **0.4278** |
| BCE + tloss 0.05 | 0.3750 |
| BCE + tloss 0.1 | 0.3889 |

### 结论
- **Short-window 4-slice 采样是方向二唯一有效的贡献**
- 阳性切片重加权在所有权重下均无效果
- Student-t loss 主动损害训练
- 方向二定位确认为：工程增强组件，支撑论文叙事，非独立方法贡献
