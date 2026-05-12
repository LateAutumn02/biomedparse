# 方向一 · 工程创新：Tumor-aware Fine-tuning

## 目标

将 BiomedParse 从通用医学分割 foundation model 做轻量肿瘤专项适配，尽量保留原有通用能力。

## 论文依据

| 方案 | 参考论文 | 来源 |
|------|----------|------|
| A. 保守冻结 | EMedSAM: Efficient Segment Anything Model for Medical Image Segmentation | Medical Image Analysis, 2024 |
| B. 部分解冻 | Towards Foundation Models and Few-Shot PEFT for Volumetric Organ Segmentation | MIDL, 2024 |
| C. Adapter PEFT | 同上 + LoRA (Hu et al., 2021) | MIDL / ICLR |
| D. 分阶段微调 | DAFT: A Data-Aware Fine-Tuning Recipe for Medical Image Segmentation FMs | MIDL, 2025 |
| E. 多域混合 | MedSAM (Nature Comms, 2024) + LeSAM (arXiv, 2024) | — |
| 整体叙事 | LeSAM: Adapt SAM for Medical Lesion Segmentation | arXiv, 2024 |

**核心逻辑**：这些论文共同支持"基于强 foundation model 做轻量肿瘤专项适配是合理的论文路径"，不需要重新设计大模型，关键是识别肿瘤任务的真实失败模式并提出系统适配 recipe。

## 可尝试方法

### 方案 A：保守冻结微调
- 冻结 backbone + language encoder，只训 decoder/head
- 风险最低，增益可能有限
- 适合做 baseline

### 方案 B：部分解冻微调
- backbone 只解冻后几层，decoder 全训，language encoder 冻结
- 风险高（小数据易过拟合），但消融价值大
- **状态：已完成 (2026-05-09)**

| Exp | 配置 | 可训参数 | Best F1 | Best DSC_TP |
|-----|------|----------|---------|-------------|
| B | unfreeze backbone last 1 layer + predictor_only | 127.6M | 0.4167 | 0.6072 |

**结论：无增益。** 多训了 57M backbone 参数（共 127.6M vs baseline 70.4M），F1 和 baseline 完全相同（0.4167），epoch 2-3 的 F1 跌幅反而更深。验证了文档最初的判断——"小数据下容易过拟合或破坏原始能力"。

### 方案 C：LoRA / Adapter 风格 PEFT
- 在 decoder 中插入低秩 adapter，仅训练少量新增参数
- 论文感更强，参数效率高

### 方案 D：分阶段微调
- Phase 1: tumor-aware fine-tuning
- Phase 2: consistency / reweighting
- Phase 3 (可选): 小学习率全局校准
- 逻辑清晰，容易做消融

### 方案 E：多域肿瘤混合训练
- 混合 HCC / adrenal / prostate / BraTS / RESECT
- 类别平衡采样

## 实现进展

### ResidualAdapter
- **状态**：已实现，未完整训练
- **位置**：`BiomedParse/src/model/transformer_decoder/boltzformer_cls_decoder.py`
- **设计**：rank-16 线性瓶颈 + ReLU + 残差缩放（scale=0.1）
- **集成**：`enable_adapters()` 方法，插入 decoder 每层 FFN 之后
- **训练脚本**：`BiomedParse_runtime/small_lesion_reweighting/train_biomedparse_small_lesion_reweighting.py`
  - 支持 `--peft-mode decoder_adapter` 和 `--trainable-scope adapter_only`

### 训练设置
- 50 训练样本，5 个肿瘤域平衡采样
- 4-slice 窗口，boundary_sparse 采样策略
- freeze_backbone + freeze_language_encoder
- predictor_only 或 adapter_only 训练范围

## 实验记录

| 日期 | 实验 | 结果 |
|------|------|------|
| 2026-05-03 | Baseline 3ep lr=1e-5 | F1=0.3944, DSC_TP=0.6051 |
| 2026-05-04 | Baseline 5ep lr=1e-5 | 最佳 epoch 5: F1=0.4167, DSC_TP=0.6071 |
| 2026-05-08 | Adapter 消融 5ep (5组) | 见下表 |

### Adapter 消融实验 (2026-05-08)

| Exp | 配置 | 可训参数 | Best Epoch | Best F1 | Best DSC_TP |
|-----|------|----------|------------|---------|-------------|
| Baseline | predictor_only | 70.4M | 5 | 0.4167 | 0.6071 |
| A1 | rank=4, adapter_only | 29.5M | 3 | 0.4278 | 0.6054 |
| A2 | rank=8, adapter_only | 29.6M | 4 | 0.4028 | 0.6053 |
| A3 | rank=16 s=0.1, adapter_only | 29.7M | 3 | 0.3982 | 0.6051 |
| A4 | rank=16 s=0.5, adapter_only | 29.7M | 3 | 0.3982 | 0.6050 |
| **A5** | **rank=16 + predictor** | **~70.5M** | **4-5** | **0.4278** | **0.6060** |

### 规模扩展 (2026-05-08)

| 规模 | 配置 | Best F1 | Best DSC_TP |
|------|------|---------|-------------|
| 预训练 | — | 0.4111 | 0.6044 |
| 50 samples, 5ep | A5 | 0.4278 | 0.6060 |
| 50 samples, 5ep | Baseline | 0.4167 | 0.6071 |
| **200 samples, 10ep** | **A5** | **0.4722** | 0.6029 |

**F1 从 0.4278 (+4% over pretrain) → 0.4722 (+14.9% over pretrain)，规模扩展是关键因子。**

### Consistency 实验 (2026-05-08)

| Exp | 配置 | Best F1 | vs 不加 consistency |
|-----|------|---------|---------------------|
| S1 | A1 + consistency 0.2 | 0.4278 | 相同 |
| S2 | A5 + consistency 0.2 | 0.4278 | 相同 |

Consistency loss 在所有配置下均无增益。

### 结论
- Adapter 有效但提升有限（+2.7% F1 at 50 samples）
- **规模扩展是最大杠杆**：50→200 samples, F1 +10.4%
- **F1-vs-DSC_TP trade-off 是全域现象**，不会因方法或规模而消失
- rank 与性能反相关（rank=4 > 8 > 16）
- Consistency loss 在任何规模下均无效
- Epoch 不稳定性在所有配置下持续存在

## 下一步
1. Adapter-only 训练 vs baseline 对比
2. 分阶段微调（先 adapter，再加 consistency）
3. 扩大训练样本（100-200）
4. 多 seed 验证稳定性
