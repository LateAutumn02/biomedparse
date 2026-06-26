# Reference Prompt 低 Dice 数据集实验记录

## 目标

本轮只回答一个问题：

```text
reference image + reference mask 通过注意力或输入级融合进入 BiomedParse 后，
能否在低 Dice 数据集上稳定提升 Dice 和 lesion-level F1。
```

此前单数据集和短训练实验只作为链路验证，不作为本轮结论依据。

## 数据和评估口径

训练数据：

```text
dataset/3D_train_npz
```

测试数据：

```text
dataset/3D_val_npz
dataset/3D_val_gt
dataset/3D_val_gt/3D_val_gt_text
```

注意：这里的 `dataset/3D_val_npz` 和 `dataset/3D_val_gt` 在本项目中按 held-out
test set 使用，不再称为验证集。所有 reference 都只来自训练集索引，不使用测试集 GT
构造 reference。

指标：

```text
Dice
lesion-level precision / recall / F1
correct reference - text-only
correct reference - wrong reference
```

筛选原则：

```text
只选原摸底 Dice < 0.85 的任务。
优先覆盖低 Dice、非饱和任务。
高 Dice 数据集不参与本轮方法有效性判断。
```

## 方法 1：输入级融合

核心思想：

```text
把 reference image 当作 2.5D 输入的一部分。
```

实现入口：

```text
BiomedParse_runtime/tools/train_reference_input_fusion_brats.py
```

尝试过的形式：

```text
[z-1, z, z+1] -> [reference, z, z+1]
[z-1, z, z+1] -> [alpha * reference + (1 - alpha) * z-1, z, z+1]
```

训练策略：

```text
冻结 image encoder
冻结 text encoder
微调 decoder/adapter 或输出相关轻量参数
batch size 按显存调大
prompt chunk 降低推理显存
```

结果判断：

```text
输入级直接替换整体不稳定。
它有时能提高 F1 或召回，但经常破坏 2.5D 空间假设，导致 Dice 下降。
当前不推荐作为论文主方法，只适合作为 baseline。
```

原因：

1. reference 与 query 的 z 方向相邻切片没有空间连续性。
2. BiomedParse 的 image encoder 预训练输入分布是自然 2.5D，直接替换通道会改变输入分布。
3. 该方法没有显式建模 reference mask 内目标与 query 目标的关系。

## 方法 2：Dense Reference Attention

核心思想：

```text
query image -> frozen BiomedParse image encoder -> query dense feature
reference image + mask -> frozen BiomedParse image encoder / masked feature -> reference feature
query dense feature 与 reference feature 做注意力/残差融合
融合后进入 BiomedParse decoder
```

主入口：

```text
BiomedParse_runtime/tools/train_reference_dense_attention_brats.py
BiomedParse_runtime/tools/reference_vector_index.py
```

共同训练配置：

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

reference 检索：

```text
每个训练数据集独立建 compact vector index。
索引只保存训练集阳性切片。
检索限定在同一数据集内。
测试时每个 query 单独检索 reference。
```

本轮最后采用的有效设置：

```text
positive-only top-1 reference
不训练 wrong reference segmentation
不把 wrong reference 当作仍需预测正确 mask 的监督样本
以 Dice + BCE/F1 相关目标优化分割
```

工程原因：

```text
早期 wrong reference 仍监督正确 query mask，会鼓励模型学会忽略 reference。
positive-only 更适合先验证“正确 reference 是否能带来正向视觉先验”。
```

## BraTS 低 Dice 任务结果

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

结论：

```text
在 BraTS 低 Dice 任务上，positive-only top-1 dense reference attention 有明确正收益。
收益不是极小扰动，Dice 平均提升超过 0.11。
但 correct - wrong 差距仍偏小，说明语义对齐还不够强。
```

## 非 BraTS 低 Dice 任务结果

选择非 BraTS 数据集是为了避免结论只来自脑肿瘤域。

任务：

```text
PET_autoPET lesion
MR_ISLES_DWI stroke lesion
CT_LungLesion lung lesion
CT_LymphNode lymph node
MR_WMH_FLAIR white matter hyperintensities
```

说明：

```text
这些任务按 foreground / instance-style target 处理，即 label > 0 作为目标。
由于部分数据集是单前景任务，wrong reference 只能退化为同前景备用 reference，
因此非 BraTS 的 correct-wrong 差距不能严格解释为类别语义区分能力。
```

### Positive Top-1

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

### Positive Top-3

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
非 BraTS 上 positive top-1 优于 top-3。
方法对 PET、WMH、lymph node 有正收益，对 ISLES 基本中性，对 CT lung lesion 明显负收益。
因此该方法不是通用稳定提升，需要 reference quality / target-aware retrieval 控制。
```

## 和早期 Full Finetune 负结果的关系

早期 full finetune dense attention：

```text
BiomedParse_runtime/train_outputs/reference_full_finetune_20260614
```

结论是平均 Dice/F1 小幅下降。主要问题：

1. wrong reference 仍按正确 mask 做 segmentation loss，训练目标鼓励模型忽略 reference。
2. correct 和 wrong 差距弱，说明 reference 语义没有被可靠利用。
3. 多数据集混合训练时 reference 质量差异大，无 gate 时会把差 reference 强行注入 query feature。
4. top-k 聚合在当前检索质量下会引入更多噪声，不一定优于 top-1。

本轮 positive-only top-1 说明：

```text
reference attention 方向有信号，特别是在 BraTS 和部分非 BraTS 低 Dice 任务上。
但它还没有达到“跨数据集稳定有效”的论文主方法标准。
```

## 当前判断

可以成立的结论：

1. 图像示例注意力融合不是完全无效；在 BraTS 低 Dice 任务上平均 Dice 提升 `+0.1112`。
2. 非 BraTS 上也有正例，PET、WMH、lymph node 均提升。
3. 输入级融合不适合作为主方法，最多作为简单 baseline。
4. positive-only top-1 比带 wrong segmentation 或 top-3 聚合更合理。

不能成立的结论：

1. 不能说该方法已经跨数据集稳定提升。
2. 不能说模型已经可靠理解 reference 语义。
3. 不能用非 BraTS 的 wrong reference 差距证明类别对齐，因为部分任务没有真正 wrong class。
4. 不能把 CT lung lesion 的负结果忽略；它说明当前检索和融合还会伤害部分任务。

## 下一步必须改的点

优先级 1：text-constrained full-image retrieval。

```text
测试时不能使用 query GT 目标区域。
coarse mask 也不能作为强检索依据，否则会把 text-only 的错误闭环放大。

正式方案先采用：
text prompt / label 过滤类别
query 全图 2.5D feature 检索同类 reference
reference mask 只用于 reference 侧特征和后续融合，不用于 query 侧 oracle 区域。
```

已补充多 reference 检索可视化：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

该分析说明：正式检索应保留整图 2.5D feature matching，但必须先用 text/class 过滤类别。
整图 GAP 不足以判断目标区域外观质量，因此后续 top-k 需要 reliability-aware weighting。

已补充 reference 位置稳定性分析：

```text
BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626/
```

结果：

```text
fixed-position: 2
mixed: 18
mobile/variable: 5
```

BraTS 肿瘤类属于 mobile/variable，应降低 position prior，提高 appearance prior。
器官类多数是 mixed，说明位置先验有用，但不能只靠一个固定位置图。

优先级 2：reference quality gate。

```text
低质量 reference 时退化到 text-only。
高质量 reference 才增强 query feature。
```

优先级 3：correct/wrong 对比训练。

```text
correct reference: segmentation loss
wrong reference: gate suppression 或 consistency to text-only
correct vs wrong: ranking loss
```

优先级 4：保留 positive-only top-1 作为当前 strongest baseline。

```text
后续所有新方法至少要同时比较：
text-only
positive top-1 dense reference attention
input-level reference baseline
wrong/same-foreground reference
```

## 本轮脚本清单

Dense attention：

```text
BiomedParse_runtime/tools/train_reference_dense_attention_brats.py
BiomedParse_runtime/tools/run_reference_retrain_5profiles_dense_positive_top1_long.sh
BiomedParse_runtime/tools/run_reference_retrain_5profiles_dense_positive_top1_strong.sh
BiomedParse_runtime/tools/run_reference_retrain_nonbrats_positive_top1_long.sh
BiomedParse_runtime/tools/run_reference_retrain_nonbrats_positive_top3_long.sh
```

Input-level fusion：

```text
BiomedParse_runtime/tools/train_reference_input_fusion_brats.py
BiomedParse_runtime/tools/run_reference_retrain_5profiles_input_batch8_blend.sh
BiomedParse_runtime/tools/run_reference_retrain_5profiles_input_mask_blend.sh
```

索引和检索：

```text
BiomedParse_runtime/tools/reference_vector_index.py
BiomedParse_runtime/tools/build_reference_vector_index.py
BiomedParse_runtime/reference_indices/
```

主要输出：

```text
BiomedParse_runtime/train_outputs/reference_retrain_5profiles_dense_20260617_positive_top1_long
BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top1_long
BiomedParse_runtime/train_outputs/reference_retrain_nonbrats_dense_20260618_positive_top3_long
```
