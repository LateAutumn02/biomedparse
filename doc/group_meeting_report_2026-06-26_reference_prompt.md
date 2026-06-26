# 组会汇报报告：Reference Prompt 实验阶段性总结

汇报日期：2026-06-26

## 1. 本阶段目标

本阶段围绕一个问题展开：

```text
给 BiomedParse 增加 reference image + reference mask 后，
能否提升低 Dice 医学分割任务，尤其是病灶 / 小目标的 Dice 和 lesion-level F1。
```

这里的 reference 指：

```text
训练集中已标注的参考图像 + 参考 mask
```

测试时不能从测试 GT 构造 reference。所有 reference 均来自训练集索引。

测试数据使用：

```text
dataset/3D_val_npz
dataset/3D_val_gt
dataset/3D_val_gt/3D_val_gt_text
```

注意：这里的 `3D_val_npz` 和 `3D_val_gt` 在本项目中按 held-out test set 使用，
不称为验证集。

## 2. 已完成工作

本阶段主要完成了两条 reference 接入路线：

```text
方法 A：直接 reference / 输入级融合
方法 B：Dense reference attention / 注意力融合
```

其中，方法 A 可以理解为“把一张 reference 直接塞进模型上下文”，形式上类似给模型一个
额外 memory/support frame，但它不是 SAM2 原生 memory encoder，而是 BiomedParse
2.5D 输入层面的直接替换或混合。

方法 B 则显式编码 reference image + mask，再通过 attention 或残差融合影响 query
dense feature。

## 3. Reference 索引和检索

为避免固定 reference 对所有 query 生效的问题，后续实验改为逐 query 检索：

```text
query 2.5D slice
        ↓
frozen BiomedParse FocalNet res5
        ↓
global average pooling
        ↓
1536-d L2 normalized vector
        ↓
在同一训练数据集 reference index 中检索 top-k
```

索引策略：

- 每个训练数据集独立建索引。
- 只保存训练集阳性切片。
- 检索限定在同一数据集内，避免 CT/MRI/PET 等跨模态直接比较。
- 测试时 reference 只来自训练集 compact vector index。
- 训练和测试均排除从测试 GT 构造 reference。

后续非 BraTS 单前景任务采用：

```text
foreground target = labels > 0
```

因此这些任务的 `wrong reference` 有时只能退化为同前景备用 reference，不能严格解释为真实 wrong-class 对照。

### 3.1 多 Reference 检索可视化

新增完成 10-reference 可视化分析：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

设置：

```text
每个成功数据集选一个 test prompt / class_id
先用 class_id 硬过滤 reference
再用 query 整张 2.5D 图像的 FocalNet res5 GAP 向量检索
从最相似到最不像按 rank 比例抽 10 张 reference
```

结果：

```text
成功数据集: 25
每个数据集输出: multi_ref_quantile_grid.png 和 metadata.json
```

结论：

```text
整图检索是正式测试可用的，因为它不依赖 query GT。
但整图 GAP 主要匹配整体解剖、模态和层面，不保证目标区域外观最优。
因此 top-k reference 后续必须做 reliability-aware aggregation，不能简单平均或拼接。
```

### 3.2 Reference 位置稳定性分析

新增对上述 25 个 dataset/prompt 的 reference mask 位置稳定性分析：

```text
BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626/
```

分析只使用训练 reference bank 的 mask，不使用 test/query GT。

评分：

```text
mobility = 0.65 * XY centroid spread
         + 0.25 * Z spread
         + 0.10 * size variation

fixedness = 1 - mobility
```

结果：

```text
fixed-position: 2
mixed: 18
mobile/variable: 5
```

最移动的主要是 BraTS 肿瘤类：

```text
MRI__MR_BraTS-T2f: fixedness 0.404 / mobility 0.596
MRI__MR_BraTS-T2w: fixedness 0.419 / mobility 0.581
MRI__MR_BraTS-T1n: fixedness 0.425 / mobility 0.575
MRI__MR_BraTS-T1c: fixedness 0.428 / mobility 0.572
```

这说明肿瘤类 reference 不能强依赖位置先验，应主要依赖外观 prototype 扫描 query 全图。
固定器官和 mixed 目标可以使用位置先验，但应拆分 XY、Z 和尺度因素。

## 4. 方法 A：直接 Reference / 输入级融合

### 4.1 核心思路

BiomedParse 原始 2.5D 输入为：

```text
[z-1, z, z+1]
```

直接 reference 方法尝试把 reference image 放入输入通道：

```text
[z-1, z, z+1] -> [reference, z, z+1]
```

也尝试了更温和的混合版本：

```text
[z-1, z, z+1]
-> [alpha * reference + (1 - alpha) * z-1, z, z+1]
```

实现入口：

```text
BiomedParse_runtime/tools/train_reference_input_fusion_brats.py
BiomedParse_runtime/tools/run_reference_retrain_5profiles_input_batch8_blend.sh
BiomedParse_runtime/tools/run_reference_retrain_5profiles_input_mask_blend.sh
```

### 4.2 训练策略

主要策略：

```text
冻结 image encoder
冻结 text encoder
微调 decoder / adapter / 输出相关轻量参数
batch size 按显存调大
prompt chunk 用于降低推理显存
```

### 4.3 实验结论

直接 reference 输入整体不稳定。

观察到的问题：

1. 直接替换 2.5D 通道会破坏 BiomedParse 原始输入分布。
2. reference 与 query 通常不是相邻切片，不满足 2.5D 空间连续性假设。
3. 该方法没有显式建模 reference mask 内目标和 query 目标的对应关系。
4. 有时能提高 F1 或召回，但 Dice 经常下降。

阶段性判断：

```text
直接 reference / 输入级融合不适合作为论文主方法。
它可以保留为 baseline，用来证明简单把 reference 塞进输入不够。
```

## 5. 方法 B：Dense Reference Attention / 注意力融合

### 5.1 核心思路

方法 B 显式提取 reference image + mask 的特征：

```text
query image
        ↓
frozen BiomedParse image encoder
        ↓
query dense feature

reference image + reference mask
        ↓
frozen BiomedParse image encoder / masked pooling
        ↓
reference feature / reference tokens

query dense feature ↔ reference tokens
        ↓
cross-attention / residual fusion
        ↓
BiomedParse decoder
```

实现入口：

```text
BiomedParse_runtime/tools/train_reference_dense_attention_brats.py
BiomedParse_runtime/tools/reference_vector_index.py
```

### 5.2 共同配置

```text
input size: 512 x 512
AMP: BF16
query image encoder: frozen
reference image encoder: frozen
text encoder: frozen
optimizer: AdamW
effective batch size: 16
physical batch size: 根据显存调大
gradient accumulation: 用于补足 effective batch
evaluation batch size: 支持批量 2D slice 推理
```

### 5.3 早期 full finetune 实验

早期尝试过更激进的 full finetune dense attention：

```text
BiomedParse_runtime/train_outputs/reference_full_finetune_20260614
```

冻结：

```text
query/reference shared FocalNet image encoder
BiomedParse language encoder
```

解冻：

```text
reference dense cross-attention
pixel decoder
完整 transformer mask decoder
mask embedding 和 query embedding
存在性分类头
其他分割输出相关层
```

训练规模：

```text
datasets: 56
samples/dataset/epoch: 256
samples/epoch: 14,336
epochs: 5
total samples: 71,680
effective batch size: 15/16
```

训练了两个 reference residual 强度：

```text
ratio_025: reference residual = 25% query feature RMS
ratio_050: reference residual = 50% query feature RMS
```

sample5 测试结果：

| 配置 | Dice 平均变化 | Dice 中位数变化 | Dice 提升任务数 | Dice 下降任务数 | lesion F1 平均变化 |
|---|---:|---:|---:|---:|---:|
| `ratio_025` | -0.0063 | -0.0019 | 66 | 95 | -0.0127 |
| `ratio_050` 截至 84 任务 | -0.0041 | -0.0013 | 34 | 45 | -0.0179 |

结论：

```text
full finetune dense attention 没有证明整体有效。
correct reference 与 wrong reference 差距不稳定，错误 reference 经常接近或超过 correct reference。
```

主要原因判断：

1. wrong reference 仍按正确 mask 做 segmentation loss，会鼓励模型忽略 reference。
2. 多数据集 reference 质量差异很大，无 gate 时坏 reference 会被强行注入。
3. top-k 聚合在检索质量不足时可能引入噪声。
4. 直接 dense attention 更像提高输出积极性，不一定理解 reference 语义。

## 6. 改进实验：Positive-only Top-1 Dense Attention

为避免 wrong reference 训练目标污染，后续改成：

```text
positive-only top-1 reference
不训练 wrong reference segmentation
不把 wrong reference 当作仍需预测正确 mask 的样本
```

目的：

```text
先验证正确 reference 是否能提供正向视觉先验。
```

## 7. BraTS 低 Dice 任务结果

输出目录：

```text
BiomedParse_runtime/train_outputs/reference_retrain_5profiles_dense_20260617_positive_top1_long
```

任务：

```text
brats_t2w_core
brats_t1n_core
brats_t2f_core
brats_t2f_enhancing
brats_t1n_enhancing
```

结果：

| 任务 | text-only Dice | correct ref Dice | Dice 变化 |
|---|---:|---:|---:|
| `brats_t2w_core` | 0.2463 | 0.3811 | +0.1348 |
| `brats_t1n_core` | 0.3103 | 0.3603 | +0.0500 |
| `brats_t2f_core` | 0.3305 | 0.4381 | +0.1076 |
| `brats_t2f_enhancing` | 0.4181 | 0.5184 | +0.1003 |
| `brats_t1n_enhancing` | 0.3957 | 0.5590 | +0.1633 |

汇总：

| 指标 | 平均变化 |
|---|---:|
| Dice | +0.1112 |
| lesion F1 | +0.0789 |
| correct - wrong Dice | +0.0167 |

阶段性判断：

```text
在 BraTS 低 Dice 任务上，positive-only top-1 dense reference attention 有明确正收益。
这说明 reference attention 方向不是完全无效。
但 correct-wrong 差距仍偏小，语义对齐还不够强。
```

## 8. 非 BraTS 低 Dice 任务结果

为避免结论只来自脑肿瘤域，又测试了 5 个非 BraTS 任务：

```text
PET_autoPET lesion
MR_ISLES_DWI stroke lesion
CT_LungLesion lung lesion
CT_LymphNode lymph node
MR_WMH_FLAIR white matter hyperintensities
```

### 8.1 Positive Top-1

输出目录：

```text
BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top1_long
```

| 任务 | text-only Dice | correct ref Dice | wrong ref Dice | Dice 变化 | F1 变化 |
|---|---:|---:|---:|---:|---:|
| `ct_lung_lesion` | 0.5297 | 0.3968 | 0.3647 | -0.1329 | -0.0727 |
| `ct_lymph_node` | 0.4605 | 0.5234 | 0.5187 | +0.0629 | +0.1123 |
| `mr_isles_dwi_stroke` | 0.6833 | 0.6818 | 0.6743 | -0.0015 | -0.0015 |
| `mr_wmh_flair` | 0.4378 | 0.5182 | 0.5286 | +0.0805 | +0.0805 |
| `pet_autopet_lesion` | 0.6492 | 0.7268 | 0.7272 | +0.0776 | +0.0776 |

汇总：

| 指标 | 平均变化 |
|---|---:|
| Dice | +0.0173 |
| lesion F1 | +0.0392 |
| correct - wrong Dice | +0.0067 |
| correct - wrong F1 | -0.0046 |

### 8.2 Positive Top-3

输出目录：

```text
BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top3_long
```

| 任务 | text-only Dice | correct ref Dice | wrong ref Dice | Dice 变化 | F1 变化 |
|---|---:|---:|---:|---:|---:|
| `ct_lung_lesion` | 0.5297 | 0.2703 | 0.2685 | -0.2594 | -0.1981 |
| `ct_lymph_node` | 0.4605 | 0.5328 | 0.5151 | +0.0723 | +0.1271 |
| `mr_isles_dwi_stroke` | 0.6833 | 0.6775 | 0.6693 | -0.0059 | -0.0059 |
| `mr_wmh_flair` | 0.4378 | 0.5274 | 0.5336 | +0.0896 | +0.0896 |
| `pet_autopet_lesion` | 0.6492 | 0.7236 | 0.7237 | +0.0744 | +0.0744 |

汇总：

| 指标 | 平均变化 |
|---|---:|
| Dice | -0.0058 |
| lesion F1 | +0.0174 |
| correct - wrong Dice | +0.0043 |

结论：

```text
非 BraTS 上 top-1 优于 top-3。
方法对 PET、WMH、lymph node 有正收益，对 ISLES 基本持平，对 CT lung lesion 明显负收益。
```

## 9. 两种方法对比

| 维度 | 直接 reference / 输入级融合 | Dense reference attention |
|---|---|---|
| 接入位置 | 2.5D 输入通道 | query dense feature / decoder 前 |
| 是否显式使用 reference mask | 弱，主要通过输入通道体现 | 是，reference mask 用于 masked feature / token |
| 是否建模 query-reference 对应 | 否 | 部分建模 |
| 对原 BiomedParse 输入分布影响 | 大 | 中等 |
| 实验稳定性 | 差 | 中等 |
| 最好结果 | 未形成稳定正结果 | BraTS 5 任务平均 Dice +0.1112 |
| 主要问题 | 破坏 2.5D 空间假设 | correct-wrong 差距小，跨数据集不稳定 |
| 当前定位 | baseline / 负对照 | 后续方法主线的基础 |

当前最好的实验配置是：

```text
positive-only top-1 dense reference attention
```

但它还不是最终可发表方法，因为：

```text
1. 非 BraTS 平均提升较小。
2. CT lung lesion 明显下降。
3. correct reference 与 wrong/reference fallback 差距仍小。
4. reference 可能主要是 recall trigger，而不是可靠语义条件。
```

## 10. 当前结论

可以成立的结论：

1. 直接把 reference 放进输入通道不稳定，不适合作为主方法。
2. Dense reference attention 在部分低 Dice 任务上有明显信号，尤其 BraTS。
3. Positive-only top-1 比 full finetune、wrong segmentation、top-3 聚合更合理。
4. Reference 方向值得继续，但必须增加 reference quality / text-guided matching / correct-wrong suppression。

不能成立的结论：

1. 不能说 reference prompt 已经跨数据集稳定有效。
2. 不能说模型已经可靠理解 reference 语义。
3. 不能忽略 wrong/random reference 对照。
4. 不能只报告 Dice，必须同时报告 lesion-level F1、Recall、Precision 和 FP/case。

## 11. 下一步计划

下一步不建议继续扩大原来的 dense cross-attention，而应改成更可解释的 reference spatial prompt：

```text
Reference image + mask
        ↓
foreground / background / boundary prototypes

Text prompt
        ↓
text embedding

Query image
        ↓
multi-scale features

Text-constrained full-image reference retrieval
        ↓
Reference-to-query appearance heatmap
        ↓
Position prior heatmap
        ↓
Fixedness / mobility adaptive fusion
        ↓
reference reliability gate
        ↓
logit-level fusion / decoder dense prompt
        ↓
final segmentation
```

优先做四件事：

1. **Text-constrained full-image retrieval**：测试时没有 query GT，coarse mask 也可能不准；正式检索应先用 text/label 限定类别，再用整图 2.5D feature 匹配 reference。
2. **Reference reliability gate**：低质量 reference 自动降权或退回 text-only。
3. **Correct/wrong 对比训练**：wrong reference 不做主分割监督，只做 ranking / suppression。
4. **Task-adaptive spatial prompt**：固定器官可以使用位置先验；肿瘤等位置变化目标应主要使用外观/纹理相似度，空间热力图只能低权重、局部化，不能把所有可能区域整体抬高。

## 12. 可用于 PPT 的一句话总结

```text
我们验证了两条 reference 接入路线：直接输入级融合不稳定，只能作为 baseline；
dense attention 在 BraTS 低 Dice 任务上有明显提升，但跨数据集仍不稳定。
后续应从“无条件注入 reference feature”转向“文本约束、可靠性感知的 reference spatial prompt”。
```
