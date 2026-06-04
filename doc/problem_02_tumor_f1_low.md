# 问题 2：肿瘤 F1 低，总是检测不到

## 结论先行

肿瘤问题优先按“检测/召回”处理，不要一上来只优化 Dice。当前结果里肿瘤/病灶类的主要失败是漏检，漏检后边界精修没有意义。

当前推荐路线先不接入 SAM3：

1. 工程上先做 **prompt ensemble 召回** 和 **候选连通域后处理**。
2. 数学上做 **召回约束目标函数** 和 **文本-影像-解剖一致性候选评分**。
3. 实验上必须报告 lesion-level Recall/F1，不只报告 Dice。

本轮已新增问题二诊断输出：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/TUMOR_F1_DIAGNOSIS.md
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_f1_by_dataset.tsv
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_f1_by_name.tsv
BiomedParse_runtime/eval_outputs/tumor_f1_research/tumor_f1_worst_cases.tsv
```

当前基线：

| 指标 | 数量 |
|---|---:|
| 肿瘤/实例病例数 | 686 |
| F1 = 0 的病例 | 108 |
| F1 < 0.5 的病例 | 396 |
| F1 >= 0.5 的病例 | 290 |
| DSC_TP >= 0.75 的病例 | 445 |

这个结果说明：很多病例的真阳性边界质量并不差，但实例匹配 F1 很低，优先应提高召回和实例匹配，而不是先做边界精修。

## 本项目证据

- `BiomedParse_runtime/eval_outputs/per_label_survey/tumor_summary.tsv` 中多类肿瘤/病灶 DSC_TP 低于器官。
- `PER_LABEL_REPORT.md` 中肿瘤/实例分割达到 `DSC_TP >= 0.75` 的组只有 18 个。
- 小病灶、低对比病灶和文本目标不清的病例更容易漏检。

## 工程方向 A：多 prompt 召回，不接 SAM3

### 方案

先不引入外部模型。对同一病例生成多种医学文本 prompt，分别用 BiomedParse 分割，再对预测结果取 union 或按连通域筛选，提高 lesion-level recall。

流程：

```text
CT/MRI
-> original prompt
-> organ + lesion prompt
-> disease-specific prompt
-> small lesion / abnormal signal prompt
-> union / connected-component filtering
-> instance mask
```

### 论文和工具依据

1. **DeepLesion / Universal Lesion Detection**

DeepLesion 收集了 32,735 个病灶，覆盖肺结节、肝肿瘤、淋巴结等多类 lesion，并训练 universal lesion detector，说明“先检测多类型病灶”是成熟研究问题。

依据链接：

- https://pmc.ncbi.nlm.nih.gov/articles/PMC6052252/

2. **nnDetection**

nnDetection 是自配置医学目标检测方法，思路类似 nnU-Net：自动适配医学检测任务。它在多个医学目标检测 benchmark 上验证，适合作为候选检测器工程参考。

依据链接：

- https://arxiv.org/abs/2106.00817
- https://github.com/MIC-DKFZ/nnDetection

3. **BiomedParse 当前失败证据**

当前 686 个肿瘤/实例病例中，`F1=0` 有 108 个，`F1<0.5` 有 396 个；但 `DSC_TP>=0.75` 有 445 个。这说明模型一旦命中目标，边界并非完全不可用，优先应提高命中率。

### 项目内实验设计

样本：

- `CT_LungLesions`
- `MR_QIN-PROSTATE-Lesion`
- `MR_BraTS-*`
- `CT_AbdTumor`

对比：

```text
BiomedParse direct text segmentation
prompt ensemble best single prompt
prompt ensemble union
prompt ensemble union + small-component filtering
```

指标：

```text
lesion_recall, lesion_f1, precision, DSC_TP, false_positives_per_case
```

判定：

- 如果 Recall 提升但 Precision 下降，可接受，再通过解剖筛选降低 FP。
- 如果 Recall 没提升，候选检测器方向不成立。

## 工程方向 B：报告文本驱动的 prompt ensemble

### 方案

用 LLM 从报告里抽取病灶位置、大小、密度、器官，生成多个受控 prompt，多个 prompt 的粗分割取 union，提高召回。

示例：

```text
lung lesion
pulmonary nodule in lung CT
small lesion in right upper lung
solid lesion near pulmonary parenchyma
```

### 论文和工具依据

1. **CLIP / text ensemble 思路**

CLIP 类模型常用多模板 text ensemble 提升 zero-shot 稳定性。医学文本分割也可以借鉴多 prompt 降低单一提示失配。

依据链接：

- CLIP: https://arxiv.org/abs/2103.00020

2. **DescriptorMedSAM / text-guided MedSAM**

DescriptorMedSAM 把结构化描述 prompt 融入 MedSAM，说明医学分割中更细粒度的文本描述不是空想，而是已有研究方向。

依据链接：

- https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/

3. **MedCLIP-SAM**

MedCLIP-SAM 把医学文本和 SAM 连接，用于 text-prompt-based universal medical segmentation，和本项目“文本提示驱动分割”一致。

依据链接：

- https://openreview.net/pdf/83ce3093f750be10291afaa78539ad0cd0377baf.pdf

### 项目内实验设计

每个 lesion 目标生成 5 组 prompt：

```text
原始标签
器官 + lesion
报告位置 + lesion
影像特征 + lesion
LLM 细粒度描述
```

融合方式：

```text
union
weighted union
top-k confidence union
organ-constrained union
```

指标：

- lesion-level Recall/F1。
- prompt 方差。
- 假阳性数量。

## 数学方向 A：召回约束目标

### 方案

把肿瘤任务从 Dice 最大化改成召回约束优化。

```text
max Dice(M, Y)
subject to Recall(M, Y) >= rho
```

训练或后处理可写成：

```text
L = L_dice + lambda * max(0, rho - Recall)^2 + mu * FP_penalty
```

### 论文依据

1. **Focal Loss**

Focal Loss 针对 dense detection 的前景/背景类别不平衡，让模型关注难例。肿瘤漏检本质也有严重前景稀疏问题。

依据链接：

- https://arxiv.org/abs/1708.02002

2. **Generalized Focal Loss**

Generalized Focal Loss 把分类置信度和定位质量统一建模，可作为候选评分和质量感知检测的依据。

依据链接：

- https://arxiv.org/abs/2006.04388

3. **Universal lesion detection with partial labels**

病灶检测存在 missing annotation 和异质标注问题，不能只按普通分割损失处理。

依据链接：

- https://arxiv.org/abs/2005.13753

### 项目内实验设计

不用马上训练大模型，先做阈值层面验证：

```text
t* = argmax_t F1(t), subject to Recall(t) >= rho
```

如果拿不到概率图，就用多 prompt 候选数量模拟阈值变化。

## 数学方向 B：文本-影像-解剖一致性候选评分

### 方案

候选不是只看图像分数，还要看文本和解剖位置。

```text
S(c) = w1 * P_img(c)
     + w2 * Sim_text(c, prompt)
     + w3 * A_anatomy(c)
     - w4 * Penalty_size(c)
```

其中：

- `P_img(c)` 是候选检测概率。
- `Sim_text` 是候选区域与文本描述相似度。
- `A_anatomy` 是候选是否位于目标器官内。
- `Penalty_size` 惩罚明显不合理体积。

### 论文依据

- DeepLesion 证明通用病灶检测可跨多病灶类型。
- MedCLIP-SAM / DescriptorMedSAM 支持文本-影像相似度参与分割。
- organ-first tumor-second 是医学肿瘤分割常见层次化策略，可用器官 mask 限制 lesion 候选。

## 推荐优先级

1. 先做 prompt ensemble，最快验证 Recall 是否提升。
2. 再做候选连通域筛选和阈值扫描，提高 F1 稳定性。
3. 数学方向先做候选评分，不急着训练新 loss。

## 两周最小计划

1. 建立肿瘤漏检病例清单。
2. 对每个病例生成 5 个 prompt。
3. 做 direct prompt vs prompt ensemble。
4. 对 union 结果做连通域大小、位置和置信度筛选。
5. 输出 F1/DSC_TP 表；如果评估函数拆出 TP/FP/FN，再补 Recall/Precision。

## 可交付结果

- `tumor_recall_cases.tsv`
- `prompt_ensemble_eval.tsv`
- `candidate_filter_eval.tsv`
- 论文草案题目：

```text
Recall-Constrained Text Prompting for Small Tumor Segmentation in 3D Medical Images
```

## 参考资料

- DeepLesion: https://pmc.ncbi.nlm.nih.gov/articles/PMC6052252/
- nnDetection: https://arxiv.org/abs/2106.00817
- Focal Loss: https://arxiv.org/abs/1708.02002
- Generalized Focal Loss: https://arxiv.org/abs/2006.04388
- Universal Lesion Detection from heterogeneous labels: https://arxiv.org/abs/2005.13753
- MedSAM: https://www.nature.com/articles/s41467-024-44824-z
- SAM-Med3D: https://arxiv.org/abs/2310.15161
- DescriptorMedSAM: https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/
- MedCLIP-SAM: https://openreview.net/pdf/83ce3093f750be10291afaa78539ad0cd0377baf.pdf
