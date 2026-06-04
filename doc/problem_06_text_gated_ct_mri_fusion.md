# 问题 6：CT/MRI 融合不是简单拼接，而是文本门控

## 结论先行

这个问题和问题 3 相关，但更偏论文创新。问题 3 是“项目书要求 CT/MRI 结合，怎么落地”；问题 6 是“如何用文本目标决定 CT/MRI 融合权重”。

核心观点：

```text
不同分割目标依赖不同模态，文本提示应作为模态选择和融合门控。
```

## 本项目证据

- 同一器官在 CT/MRI 数据集上 Dice 不同。
- 项目书同时要求文本信息融合和 CT/MRI 多模态融合。
- 直接 concat CT/MRI 需要配对数据，不一定现实；文本门控可以先做弱融合。

## 工程方向 A：Text-gated model routing

### 方案

先不训练复杂网络，做规则路由器：

```text
if target in bone/vessel/lung:
    prefer CT result
elif target in prostate/brain/soft-tissue tumor:
    prefer MRI result
elif target is lesion:
    use union for recall
else:
    choose model by historical Dice
```

### 论文和工具依据

1. **nnU-Net**

nnU-Net 按数据集特性自动配置模型，说明医学分割中 dataset-aware/model-aware routing 是合理工程思想。

依据链接：

- https://www.nature.com/articles/s41592-020-01008-z

2. **Universal medical segmentation**

多模态统一医学分割研究说明不同模态统一建模是当前方向。

依据链接：

- https://www.nature.com/articles/s41467-025-64469-w

3. **CLIP**

文本语义可作为视觉模型的条件输入，是 text-gated routing 的基础。

依据链接：

- https://arxiv.org/abs/2103.00020

### 项目内实验设计

用当前 `organ_unique_summary.tsv` 建历史性能表：

```text
target, modality, dataset, mean_dice
```

对比：

```text
BiomedParse all
best single modality
text-gated routing
history-aware routing
```

## 工程方向 B：Late fusion mask ensemble

### 方案

对可配对或同目标跨模态病例，分别获得 CT/MRI mask，再由文本目标决定 union/intersection/weighted fusion。

```text
large organ: weighted average
lesion: union for recall
boundary-sensitive target: higher-confidence boundary
```

### 论文依据

- 医学分割 ensemble 是常规强基线。
- nnU-Net winning solutions 常用 ensemble 和 test-time augmentation。

## 数学方向 A：文本门控融合函数

### 方案

```text
F(x) = G(T, x) * F_mri(x) + (1 - G(T, x)) * F_ct(x)
```

其中：

```text
G(T, x) = sigmoid(W_t e_T + W_u U(x) + W_a A(x))
```

- `e_T` 是文本目标 embedding。
- `U(x)` 是局部不确定性。
- `A(x)` 是解剖先验。

### 论文依据

- CLIP 提供文本 embedding 基础。
- DescriptorMedSAM 证明医学描述可以通过 cross-attention 融入分割。
- Universal multi-modal segmentation 证明多模态融合是医学分割趋势。

## 数学方向 B：性能先验贝叶斯路由

### 方案

利用历史评估结果估计某模型对某目标的可靠性：

```text
P(success | target, modality, model)
```

推理时选择：

```text
m* = argmax_m E[Dice | target, modality, model=m]
```

用当前 `organ_unique_summary.tsv` 初始化先验。

## 推荐优先级

1. 先做 rule-based routing，马上能实验。
2. 再做 history-aware routing。
3. 有配对数据后再训练 text-gated fusion network。

## 可交付结果

- `model_routing_table.tsv`
- `text_gated_routing_eval.tsv`
- 论文题目：

```text
Text-Gated Model Routing for Multi-Modal Universal Medical Image Segmentation
```

## 参考资料

- nnU-Net: https://www.nature.com/articles/s41592-020-01008-z
- Universal multi-modal medical segmentation: https://www.nature.com/articles/s41467-025-64469-w
- CLIP: https://arxiv.org/abs/2103.00020
- DescriptorMedSAM: https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/

