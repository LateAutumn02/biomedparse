# 问题 2：提高肿瘤多实例 F1 的方法清单

## 当前判断

肿瘤 F1 低的核心不是“边界全都画不好”，而是多实例病灶的检测、召回和实例匹配能力不足。

当前诊断结果：

| 指标 | 数量 |
|---|---:|
| 肿瘤/实例病例数 | 686 |
| F1 = 0 的病例 | 108 |
| F1 < 0.5 的病例 | 396 |
| DSC_TP >= 0.75 的病例 | 445 |

训练数据可用，但不建议全量混训。更合理的策略是：用测试/验证集中 F1 低的目标，去训练集中找同源或同类数据做强化微调，同时保留一批高 `DSC_TP` 样本做 preserve set，防止边界 Dice 下降。

| 项目 | 数量 |
|---|---:|
| 肿瘤/病灶训练样本总数 | 9352 |
| train | 7414 |
| val | 1040 |
| test | 898 |
| F1<0.5 的验证/测试病例 | 396 |
| hard-focused 训练样本 | 2683 |
| preserve 训练样本 | 1173 |

清单文件：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_finetune_manifest.tsv
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_hard_train_manifest.tsv
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_preserve_train_manifest.tsv
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_low_f1_val_targets.tsv
```

hard-focused 数据来源：

| 数据集 | 低 F1 验证病例 | hard 训练样本 |
|---|---:|---:|
| CT_AbdTumor | 88 | 800 |
| PET_autoPET | 57 | 495 |
| MR_ISLES2022 | 33 | 337 |
| CT_LNQ | 19 | 265 |
| MR_WMH | 32 | 238 |
| MR_Head | 13 | 239 |
| CT_LungLesions | 11 | 102 |
| MR_QIN-PROSTATE-Lesion | 5 | 50 |

暂不作为第一轮主线：

- `Microscopy_SELMA3D`：不是本项目 CT/MRI 肿瘤主目标。
- `MR_Spider`：更像脊柱结构/椎体实例，不是肿瘤 F1 主线。
- `MR_QIN-PROSTATE-Prostate`：当前 manifest 未匹配到训练集规则，需要单独修规则或先放到第二轮。

## 方法 1：Adapter/Decoder 微调

### 核心思路

先不大改模型结构，复用 BiomedParse 预训练权重，冻结 backbone 和 language encoder，只在低 F1 对应训练集上微调：

- decoder adapters
- mask decoder 后几层
- object existence classifier

这是最小风险路线，适合先确认“模型是否能通过病灶数据适配提升 F1”。

### 代码依据

当前 `BiomedParse_runtime/train_pipeline.py` 已经有类似入口：

```text
model.sem_seg_head.predictor.enable_adapters(...)
freeze model.backbone
freeze predictor.language_encoder
train mask decoder / adapters / classifier
```

### 论文依据

- nnU-Net 证明医学分割中强工程配置和任务适配通常比盲目换网络更稳定。
- BiomedParse 本身是通用基础模型，面向本项目肿瘤数据做参数高效微调，比从零训练更合理。

### 实验设计

| 实验 | 训练参数 | 目标 |
|---|---|---|
| A0 | 不训练 | zero-shot baseline |
| A1 | decoder adapters only | 判断轻量适配是否有效 |
| A2 | adapters + object existence classifier | 提高 slice/instance 召回 |
| A3 | adapters + classifier + mask_embed | 提高召回和边界 |

训练数据：

```text
hard_train: tumor_hard_train_manifest.tsv
preserve_train: tumor_preserve_train_manifest.tsv
val_targets: tumor_low_f1_val_targets.tsv
```

采样比例建议：

```text
70% hard_train
30% preserve_train
```

这样目标是提高低 F1 目标召回，同时用 preserve 样本约束已有高 Dice/DSC_TP 病例不退化。

评估：

```text
lesion-level F1, Recall, Precision, DSC_TP, FP/case
```

预期：

- 如果 A1/A2 F1 明显提升，说明主要问题是模型未适配病灶数据。
- 如果 Recall 提升但 FP 增加，继续做候选筛选。
- 如果 F1 不提升，说明需要实例结构，而不只是微调。

## 方法 2：召回优先损失

### 核心思路

现有 loss 主要是 BCE/MedSAM loss，加 slice existence 分类。肿瘤前景稀疏时，普通 Dice/BCE 容易偏向背景或大结构。应引入偏向召回的损失：

```text
L = L_BCE + λ1 * L_Tversky + λ2 * L_existence + λ3 * L_FN
```

其中 Tversky 让 FN 权重大于 FP：

```text
Tversky = TP / (TP + α FP + β FN), β > α
```

### 论文依据

- Tversky loss for 3D medical segmentation 指出 lesion 前景远少于背景时，Tversky 可以调节 precision/recall。
- Focal Tversky loss 在 lesion segmentation 中用于处理小目标和类别不平衡，并强调比 Dice 更适合小病灶召回。
- MS lesion segmentation 的 asymmetric loss 文献明确指出医学病灶中 false negative 往往比 false positive 更不可接受。

### 项目内落地

当前 `BiomedParse/src/losses/biomedparse_loss.py` 的 `BiomedParseLoss3DCLSConsistency` 已经有扩展点：

```text
loss_fn
cls_loss_fn
slice_weights
existence_margin_loss
robust_loss
```

建议新增或替换：

```text
LesionTverskyLoss(alpha=0.3, beta=0.7)
FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=1.33)
FalseNegativePenaltyLoss
```

### 实验设计

| 实验 | 损失 | 目标 |
|---|---|---|
| B0 | BCE/MedSAM 原始 loss | baseline |
| B1 | BCE + Tversky | 提升召回 |
| B2 | BCE + Focal Tversky | 提升小病灶召回 |
| B3 | B2 + existence margin | 降低 F1=0 |

判定：

- 先看 `F1=0` 病例是否减少。
- 再看 Recall 是否提升。
- 最后看 Precision 是否可通过阈值或候选筛选拉回。

## 方法 3：实例中心热图分支

### 核心思路

多实例 F1 不是单纯语义 mask 指标。一个病例里多个病灶时，模型需要知道“有几个病灶”和“每个病灶中心在哪里”。

在 BiomedParse mask decoder 后增加轻量中心热图分支：

```text
mask feature
-> lesion foreground mask
-> center heatmap
-> connected components seeded by centers
-> instance masks
```

### 论文依据

- CenterNet / Objects as Points 将目标建模为中心点，用 heatmap peak 定位实例中心。
- 医学检测中的 nnDetection/DeepLesion 都说明 lesion 任务需要显式检测目标，而不只是输出语义 mask。

### 项目内落地

先不改 backbone，只从 `pred_gmasks` 或 mask features 派生中心分支：

```text
center_head = Conv3D/Conv2D(mask_feature -> 1)
target_center = connected_component_centroid(gt)
L_center = focal loss / MSE on gaussian center heatmap
```

推理：

```text
pred foreground
center peaks
watershed / seeded connected components
instance masks
```

### 实验设计

| 实验 | 结构 | 目标 |
|---|---|---|
| C0 | 原始 mask 后连通域 | baseline |
| C1 | foreground + center heatmap | 改善实例数量 |
| C2 | C1 + center-seeded split | 改善粘连实例 |

适合数据：

```text
CT_AbdTumor
PET_autoPET
MR_BraTS
MR_WMH
```

## 方法 4：实例 embedding 分离

### 核心思路

当多个病灶距离近、边界低对比时，仅靠连通域可能分不开。可以学习每个 voxel/pixel 的 instance embedding：

```text
同一病灶 embedding 接近
不同病灶 embedding 分开
```

### 论文依据

- Discriminative loss for semantic instance segmentation 用 pull/push loss 约束实例 embedding。
- 医学图像中的 semantic instance segmentation with discriminative deep supervision 使用类似思想处理低对比、形态变化和拥挤实例。

### 项目内落地

新增 embedding head：

```text
mask feature -> K-dimensional embedding
L_var: 同实例聚合
L_dist: 不同实例分离
L_reg: embedding 正则
```

推理：

```text
foreground mask
embedding clustering
instance masks
```

### 风险

- 实现和调参复杂。
- 对单实例病例收益不明显。
- 需要保留实例标签，而不能只把 gt 当二值 mask。

因此它不适合作为第一步，但适合作为论文创新点。

## 方法 5：候选 objectness 与后处理校准

### 核心思路

如果召回优先 loss 导致 FP 增加，需要候选 objectness 分支或后处理校准：

```text
候选连通域 -> objectness score -> 保留真病灶
```

特征：

- 体积
- 最大概率
- 平均概率
- 与目标器官位置关系
- 3D 连续性
- 文本类别先验

### 论文依据

- nnDetection 会根据数据 fingerprint 和目标尺寸进行自配置，并在推理后优化检测参数。
- Universal lesion detection 文献说明 lesion 标注异质、漏标多，需要候选级筛选，而不是只靠像素 loss。

### 项目内落地

第一阶段可以不用训练新网络，先做规则/逻辑回归：

```text
candidate_features.tsv
candidate_objectness_baseline.py
```

第二阶段再训练轻量 MLP。

## 推荐优先级

| 优先级 | 方法 | 原因 |
|---:|---|---|
| 1 | Adapter/Decoder 微调 | 改动小，已有训练入口，最快验证 |
| 2 | 召回优先损失 | 直接针对 F1=0 和 FN 多的问题 |
| 3 | 中心热图分支 | 针对多实例数量和匹配 F1 |
| 4 | 候选 objectness 校准 | 配合召回优先策略控制 FP |
| 5 | embedding 分离 | 论文潜力大，但实现复杂 |

## 第一轮实验排期

### 实验 1：训练入口修复

目标：

```text
让 train_pipeline.py 使用 hard/preserve manifest
```

必须修复：

- 当前训练集 npz 没有 `text_prompts`。
- 旧脚本引用的 `small_lesion_reweighting/prompt_mapping.json` 已不存在。
- 需要按 manifest 提供 prompt。
- 需要支持 hard/preserve 两路采样，并记录采样比例。

### 实验 2：adapter 微调

配置：

```text
hard_train: 2683
preserve_train: 1173
val_low_f1: 396
max_slices: 4 或 8
trainable: decoder adapters + object existence classifier
loss: BCE/MedSAM + cls
```

### 实验 3：Tversky loss

配置：

```text
alpha=0.3
beta=0.7
gamma=1.33
```

比较：

```text
BCE/MedSAM
BCE + Tversky
BCE + Focal Tversky
```

### 实验 4：中心热图最小实现

先不接复杂 transformer，只在 mask feature 或预测 mask 上做轻量 head，验证是否能减少实例匹配错误。

## 参考资料

- DeepLesion: automated mining of large-scale lesion annotations and universal lesion detection with deep learning: https://pubmed.ncbi.nlm.nih.gov/30035154/
- nnDetection: A Self-configuring Method for Medical Object Detection: https://arxiv.org/abs/2106.00817
- Universal Lesion Detection by Learning from Multiple Heterogeneously Labeled Datasets: https://arxiv.org/abs/2005.13753
- CenterNet / Objects as Points: https://arxiv.org/abs/1904.07850
- Tversky loss function for image segmentation using 3D fully convolutional deep networks: https://arxiv.org/abs/1706.05721
- Focal Tversky loss for lesion segmentation: https://arxiv.org/abs/1810.07842
- Asymmetric loss for highly imbalanced medical image segmentation: https://pmc.ncbi.nlm.nih.gov/articles/PMC6746414/
- Semantic Instance Segmentation with a Discriminative Loss Function: https://arxiv.org/abs/1708.02551
