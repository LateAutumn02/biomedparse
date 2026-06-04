# 问题 7：验收指标驱动的器官选择和模型组合

## 结论先行

这个问题更偏项目验收和系统论文。项目指标是 `>60 种组织器官 Dice>0.85`，单个模型未必能覆盖全部。实际软件可以做 model routing：不同目标选择最可靠的模型或流程。

问题定义：

```text
如何根据目标器官、模态、历史性能和显存预算，自动选择最可靠的分割路径？
```

## 本项目证据

- 当前去重后 `Dice > 0.85` 的器官/结构只有 28 种。
- `Dice >= 0.75` 有 59 种，说明很多目标接近达标但需要精修或换路径。
- 同一器官在不同数据集/模态上表现不同，说明统一走一个模型不合理。

## 工程方向 A：规则路由器

### 方案

根据当前评估表建立规则：

```text
if target in high_confidence_biomedparse:
    use BiomedParse direct
elif target near_threshold:
    use BiomedParse -> SAM3 refinement
elif target has specialist baseline:
    use specialist model
elif target likely OOM:
    use low-memory inference
else:
    mark uncertain and request review
```

### 论文和工具依据

1. **nnU-Net**

nnU-Net 的核心思想是自动适配数据集和任务，而不是固定网络；这支持“按目标选择配置/模型”的工程思想。

依据链接：

- https://www.nature.com/articles/s41592-020-01008-z

2. **TotalSegmentator**

TotalSegmentator 是多器官 CT 分割强工具，说明专家模型在特定任务上可作为系统组件。

依据链接：

- https://pubs.rsna.org/doi/10.1148/ryai.230024
- https://github.com/wasserth/TotalSegmentator

3. **MONAI bundle / deployment**

MONAI 支持把模型作为可部署 bundle，适合多模型系统工程。

依据链接：

- https://monai.io/model-zoo.html

### 项目内实验设计

用已有评估表：

- `organ_unique_summary.tsv`
- `organ_summary.tsv`
- `tumor_summary.tsv`

建立路由器：

```text
target -> method -> expected_dice -> evidence_dataset
```

对比：

```text
BiomedParse direct
best historical dataset evidence
BiomedParse + SAM3 refinement
router-selected method
```

指标：

- 达标器官数。
- 平均 Dice。
- 失败率。
- 显存峰值。

## 工程方向 B：专家模型补位

### 方案

对 BiomedParse 未达标但专家模型成熟的器官，使用专家模型补位：

- CT 全身器官：TotalSegmentator。
- 3D 通用器官：nnU-Net trained specialist。
- Promptable refinement：SAM3/SAM-Med3D。

### 论文依据

- TotalSegmentator 在 CT 多器官上有强基线。
- nnU-Net 是医学分割强基线。
- MedSAM/SAM-Med3D 支持 prompt-based refinement。

## 数学方向 A：期望 Dice 最大化的模型选择

### 方案

```text
m* = argmax_m E[Dice | target, modality, volume_shape, prompt, memory, model=m]
```

用历史结果估计：

```text
E[Dice] = f(target, modality, dataset, model, case_shape)
```

### 论文依据

- AutoML / nnU-Net 的自配置思想。
- 模型 ensemble 和模型选择是医学挑战赛常用获胜策略。

## 数学方向 B：验收指标约束优化

### 方案

项目不是最大化所有 Dice，而是满足：

```text
count(targets with Dice > 0.85) >= 60
```

可写成选择问题：

```text
maximize count_i 1[Dice_i(m_i) > 0.85]
subject to memory(m_i) <= B, runtime(m_i) <= T
```

这比平均 Dice 更贴合项目验收。

## 推荐优先级

1. 先做 rule-based router。
2. 再接 SAM3 refinement。
3. 最后考虑专家模型补位。

## 可交付结果

- `metric_driven_router.py`
- `route_table.tsv`
- `target_pass_fail_report.md`
- 论文题目：

```text
Metric-Driven Model Routing for Universal Medical Image Segmentation Systems
```

## 参考资料

- nnU-Net: https://www.nature.com/articles/s41592-020-01008-z
- TotalSegmentator paper: https://pubs.rsna.org/doi/10.1148/ryai.230024
- TotalSegmentator code: https://github.com/wasserth/TotalSegmentator
- MONAI Model Zoo: https://monai.io/model-zoo.html
- MedSAM: https://www.nature.com/articles/s41467-024-44824-z
- SAM-Med3D: https://arxiv.org/abs/2310.15161

