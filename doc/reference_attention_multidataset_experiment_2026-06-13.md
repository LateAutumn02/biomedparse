# Reference Attention 多数据集联合实验

## 目标

本轮只回答一个问题：masked reference image cross-attention 在跨数据集联合训练后，
是否能够稳定提高 BiomedParse 的完整 3D Dice 和 lesion-level F1。

此前单数据集实验不计入本轮进度和最终主结果。

## 数据

- 训练入口：`dataset/3D_train_npz`
- 该目录包含约 40239 个指向 `3D_train_npz_all` 的软链接。
- 数据集和标签文本来自
  `dataset/CVPR25_TextSegFMData_with_class.json`。
- 当前文本映射覆盖 68 个数据集。
- 数据集等概率采样，数据集内标签等概率采样，避免大数据集完全主导训练。

## Reference 索引

对训练子集覆盖的所有数据集分别建立独立索引：

```text
2.5D slice -> frozen BiomedParse FocalNet res5 -> GAP -> 1536-d vector
```

只保存包含至少一个前景标签的切片，跳过纯背景切片。检索限定在同一数据集内，
训练时从同类 Top-5 中采样，并排除 query 病例。

## 共同配置

```text
input size: 512 x 512
target effective batch size: 16
physical batch size: 4 / 8 / 16，按启动时可用显存自动选择
gradient accumulation: 4 / 2 / 1
epochs: 5
batches per epoch: 20
optimizer: AdamW
AMP: BF16
query/reference image encoder: frozen
text encoder: frozen
```

BiomedParse 的 prepacked 2.5D 路径已支持物理 batch，包括不同长度文本的 padding
mask、query/reference 对齐和 batched decoder。完整 3D 推理按切片 batch 执行。

## 并行配置

### Variant A

```text
train: dense reference attention only
loss: BCE + soft Dice
gate: disabled
decoder: frozen
learning rate: 2e-4
```

用于回答最基础的 dense attention 在多数据集训练下是否有效。

### Variant B

```text
train: dense reference attention + similarity-aware zero-init soft gate
loss:
  segmentation loss
  + 0.2 * correct/wrong similarity ranking loss
  + 0.5 * wrong-reference/text-only consistency loss
decoder: frozen
learning rate: 1e-4
```

Ranking loss：

```text
max(0, 0.2 - sim(query, correct) + sim(query, wrong))
```

用于强制 correct reference 的匹配分数高于 wrong reference。

### Variant C

```text
Variant B
+ rank-8 decoder adapter
+ 0.5 * text-only segmentation preservation loss
learning rate: 5e-5
```

用于判断少量 decoder 可训练参数能否把 reference 的检出收益转化为轮廓收益，
同时通过 text-only loss 保护原模型能力。

## 正式评估

所有配置使用相同测试协议：

```text
text-only
correct retrieved reference
wrong-class reference
```

主指标：

- 完整 3D Dice
- lesion-level precision、recall、F1
- TP、FP、FN
- correct-reference 与 wrong-reference 差距
- 无 reference 时原模型能力保持率

只有在多个数据集上同时满足 `correct > text-only > wrong`，才能认为 reference
语义融合有效。单个数据集或仅 F1 上升不作为最终正结论。

## 2026-06-14 全分割路径微调

前三个轻量配置的 correct/text/wrong 输出几乎一致，因此新增完整微调实验。

冻结：

```text
query/reference shared FocalNet image encoder
BiomedParse language encoder
```

解冻约 1.04 亿参数：

```text
reference dense cross-attention
pixel decoder
完整 transformer mask decoder
mask embedding 和 query embedding
存在性分类头
其他分割输出相关层
```

训练集采用 dataset-balanced mixed sampling。每个数据集每个 epoch 固定抽取
256 个样本，数据集内随机抽类别、含该类病例和切片，20% 为同病例阴性切片。
当前 78 个索引中有 56 个数据集同时具备可靠文本类别映射和有效阳性标签，
这 56 个数据集全部参与训练；不为缺少类别语义的数据集伪造 prompt。

每组训练量：

```text
datasets: 56
samples/dataset/epoch: 256
samples/epoch: 14,336
epochs: 5
total samples: 71,680
effective batch size: 15/16
input: 512 x 512, BF16
optimizer: AdamW
fusion lr: 5e-5
decoder lr: 1e-5
```

损失：

```text
correct-reference segmentation
+ 0.25 * text-only segmentation
+ 0.2 * correct/wrong similarity ranking
+ 1.0 * counterfactual segmentation margin
+ 0.1 * object-existence BCE
```

同时训练两个 reference residual 强度：

```text
ratio_025: calibrated reference residual = 25% query feature RMS
ratio_050: calibrated reference residual = 50% query feature RMS
```

正式训练开始前完成 56 数据集跨模态稳定性测试，共 28 个物理 batch、7 次更新，
未出现 NaN；correct/wrong 概率差异已从约 1e-4 增长到最高约 1.7e-3。

## 2026-06-15/16 训练完成与 sample5 评估

两个 full finetune 配置均已完成 5 epoch：

| 配置 | 参考残差强度 | 训练输出 | 状态 |
|---|---:|---|---|
| `ratio_025` | 25% query feature RMS | `BiomedParse_runtime/train_outputs/reference_full_finetune_20260614/ratio_025/last.pt` | 完成 |
| `ratio_050` | 50% query feature RMS | `BiomedParse_runtime/train_outputs/reference_full_finetune_20260614/ratio_050/last.pt` | 完成 |

原计划对所有低 Dice 任务做全量验证，但 170 个任务的完整 3D 评估耗时过长。因此改为工程采样评估：

```text
manifest: BiomedParse_runtime/eval_outputs/reference_full_finetune_20260614/eval_manifest_low_dice.json
筛选: 原始摸底 Dice <= 0.85
范围: 17 个验证数据集，170 个 dataset x label 任务
采样: 每个验证数据集最多 5 个病例
覆盖: 70 个唯一病例，162/170 个任务
batch size: 16
验证数据: dataset/3D_val_npz + dataset/3D_val_gt/3D_val_gt_text
reference: 仅来自训练集 compact vector index
```

`ratio_025` sample5 评估已完成：

```text
BiomedParse_runtime/eval_outputs/reference_full_finetune_20260614/ratio_025_sample5_bs16/summary.json
```

| 指标 | correct reference - text-only 平均变化 | 中位数变化 | 提升任务数 | 下降任务数 | correct > wrong 任务数 |
|---|---:|---:|---:|---:|---:|
| Dice | -0.0063 | -0.0019 | 66 | 95 | 89 |
| lesion F1 | -0.0127 | 0.0000 | 27 | 37 | 35 |

`ratio_050` sample5 评估截至 2026-06-16 10:30 已完成 84 个任务，续跑中：

| 指标 | correct reference - text-only 平均变化 | 中位数变化 | 提升任务数 | 下降任务数 | correct > wrong 任务数 |
|---|---:|---:|---:|---:|---:|
| Dice | -0.0041 | -0.0013 | 34 | 45 | 48 |
| lesion F1 | -0.0179 | 0.0000 | 16 | 11 | 14 |

阶段性判断：

1. 当前 full finetune dense reference attention 没有证明整体有效。
2. `ratio_025` 在 162 个任务上的 Dice/F1 平均变化均为负，不能作为论文正结果。
3. correct reference 在一部分任务中优于 wrong reference，但差距不稳定；错误 reference 仍常常接近或超过 correct reference。
4. reference 模块偶尔能显著提升个别结构，但退化案例同样明显，缺少可靠 gating 或 reference quality 控制。
5. 下一步若继续该方向，应优先做 reference quality gate、top-k reference set 和 decoder-adapter-only baseline，而不是继续扩大相同训练。
