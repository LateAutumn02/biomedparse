# 方向一 · 数学创新：Detection-Preserving Fine-tuning

## 目标

解决肿瘤微调中的核心矛盾：微调提升 mask 质量（DSC_TP）但损害检测能力（F1）。用数学方法显式建模这个 trade-off。

## 方法 & 结果

### 1. Pareto-aware Detection & Mask Objective

**想法**：在 loss 中加入检测风险惩罚项。`R_detect = FN_risk + FP_risk`，当检测风险超过阈值 tau 时触发 hinge 惩罚。

**实现**：`ParetoDetectionRiskLoss` in `biomedparse_loss.py`

**结果**：❌ 失败。预训练模型存在性 logit 极高（~12），sigmoid(-s) ≈ 0，R_detect 恒等于 0，惩罚永不触发。

**教训**：检测退化是渐进累积的，在每步模型仍局部自信。需要锚定冻结参考点（→ 方法 2），而非依赖当前模型的自身置信度。

---

### 2. Base-anchored Logit Consistency Regularization

**想法**：微调时惩罚与基模型 logit 的偏离。`L_anchor = w(x) * ||e_ft - e_base||^2`，权重按基模型置信度缩放。

**实现**：
- `BaseAnchoredExistenceLoss`：锚定存在性 logit
- `BaseAnchoredAreaLoss`：锚定每切片 mask 面积
- 预计算基模型统计量，训练时按切片窗口索引

**结果**：❌ 失败。

3-epoch：Baseline F1=0.3944, DSC_TP=0.6051 vs Exist anchor F1=0.4028

5-epoch：
| Method | Best F1 | Best DSC_TP |
|--------|---------|-------------|
| Baseline | 0.4167 | 0.6071 |
| Exist anchor | 0.4167 | 0.6064 |
| Exist+Area | 0.4167 | 0.6057 |

所有方法打到相同 F1 天花板（0.4167），baseline 反而 DSC_TP 最高。锚定方法训练不稳定（epoch 5 F1 崩溃）。

**教训**：均匀锚定抗拒一切变化，在 50 样本下模型需要自由度去适应。需要方向性方法，区分有害 vs 有益的偏离。

---

### 3. Subdomain-robust Minimax Loss

**想法**：按肿瘤子域（liver/adrenal/prostate/brain）分组，对高损失子域加大权重。`L_robust = sum(p_g * L_g)`，`p_g = softmax(tau * L_g)`。

**实现**：训练循环中维护子域 EMA 损失，per-batch 加权。`infer_subdomain()` 从文件路径推断子域。

**结果**：❌ 失败。

5-epoch：
| Method | Best F1 | Best DSC_TP |
|--------|---------|-------------|
| Baseline | 0.4167 | 0.6071 |
| rho=0.3 tau=1.0 | 0.4000 | 0.6042 |
| rho=0.5 tau=1.0 | 0.3861 | 0.6046 |
| rho=0.3 tau=2.0 | 0.4028 | 0.6044 |

所有子域鲁棒变体都不如 baseline。共同模式：epoch 3 峰值后 epoch 4 崩溃。

**教训**：batch_size=1 下 EMA 更新太慢（每子域每 epoch 仅 10 次更新），softmax 权重放大了噪声而非真实信号。

---

### 4. Agreement-gated Dual-model Logit Refinement

**想法**：基模型与微调模型一致时用微调分支，不一致时退回基模型。

**结果**：❌ 失败（2026-04-29 已实验）。不优于固定 alpha=0.5。

---

### 5. Topology-aware Sparse Lesion Energy

**想法**：后处理优化连通分量、z 轴连续性、碎片惩罚。

**实现**：`topology_refine()` — 3D 连通分量过滤 + z 轴空洞填充 + 小病灶自适应阈值。

**结果**：⚠️ 数值有效但无学术价值。

| 验证规模 | Baseline F1 | rm_200vox F1 | 提升 |
|----------|------------|-------------|------|
| 6 cases | 0.4278 | 0.5556 | +29.9% |
| 10 cases | 0.4817 | 0.6333 | +31.5% |
| **202 cases (full)** | **0.4758** | **0.5427** | **+14.1%** |

唯一"有效"的方法，但本质就是 `scipy.ndimage.label` + 体素过滤，几行代码的工程 trick，不能作为数学贡献。

---

## 路线结论

**2026-05-07 关闭。** 5 个方法中 4 个明确失败，1 个 trivial。在 50 样本、batch_size=1、4-slice 窗口的设定下，loss-level 的数学方法先天不足——训练信号太弱，任何基于重加权/正则化的方法都无法稳定收敛。
