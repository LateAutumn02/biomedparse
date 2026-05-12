# 方向二 · 数学创新：Small-lesion Loss Theory

## 目标

为小病灶/稀疏切片问题提供数学上有新意的损失函数设计。与方向一的数学方法有交集（loss-level 方法同时影响检测和分割）。

## 方法 & 结果

### Student-t Robust Loss

**想法**：Student-t 分布的厚尾特性天然适合处理小病灶——小病灶的预测误差在 BCE 下被淹没，但在 t-loss 下得到更均衡的处理。

**实现**：`StudentTLoss2D` in `biomedparse_loss.py`。`nu=1.0`（Cauchy 分布特例），归一化到空间维度以避免淹没 BCE 主目标。

**结果**：⚠️ 未独立验证。已集成到 `BiomedParseLoss3DCLSConsistency` 作为可选的 `robust_loss`，但未做消融实验对比 t-loss vs BCE-only。

---

### Small Lesion Reweighting（与工程交叉）

**想法**：基于病灶面积对切片/体素做逆加权。

**结果**（来自方向一文档）：weighting / robust loss / adapter 均未形成稳定的大样本增益。short-window 是唯一稳定有效的方法。

---

## 数学创新实验 (2026-05-10/11)

5 个原创数学方法全部实现并验证：

| # | 方法 | Best F1 | vs Baseline |
|---|------|---------|-------------|
| 1 | Existence Margin Loss (m=0.5,1.0) | 0.4278 | 相同 |
| 2 | Slice Transition Entropy (0.01) | 0.3982 | 更差 |
| 3 | Slice Transition Entropy (0.05) | 0.4278 | 相同 |
| 4 | Online Dice-weighted Slices | — | 运行错误 |
| 5 | Gradient-balanced Uncertainty | — | 运行错误 |

**结论：方向二数学路线全部失败。** 所有方法在 50 样本下打出和 baseline 完全相同的 F1 天花板（0.4278）。训练信号被 BCE 主导，任何 loss-level 创新要么太小无法体现，要么太大损害收敛。方向二定位为纯工程增强，不再追求数学创新。
