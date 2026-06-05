# 问题 2：肿瘤 F1 低，总是检测不到

## 结论先行

肿瘤问题优先按“检测/召回”处理，不要一上来只优化 Dice。当前结果里肿瘤/病灶类的主要失败是漏检，漏检后边界精修没有意义。

当前推荐路线先不接入 SAM3，但主线应从“推理技巧”升级为“微调和模型结构改造”：

1. 工程上做 **肿瘤/病灶数据监督微调**，先让模型适配多实例 lesion 任务。
2. 结构上增加 **实例感知分割头** 或 **候选中心/embedding 分离模块**，增强多实例区分能力。
3. 数学上做 **召回约束损失、实例匹配损失、前景稀疏重加权**。
4. 实验上必须报告 lesion-level Recall/F1，不只报告 Dice。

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

这个结果说明：很多病例的真阳性边界质量并不差，但实例匹配 F1 很低，优先应提高召回和多实例分离能力，而不是先做边界精修。

## 2026-06-05 全量低 F1 集复测进展

评估集合：`tumor_low_f1_val_targets.tsv`，共 396 例，均为原始低 F1 目标病例。

| 方法 | 进度 | F1 变化 | DSC_TP 变化 | 判断 |
|---|---:|---:|---:|---|
| `decoder_hard70` | 396/396 | `0.1601 -> 0.1655`，`+0.0054` | `+0.0159` | 有正向信号，但幅度很小，保留为后续组合候选 |
| `context4` | 396/396 | `0.1601 -> 0.1567`，`-0.0034` | `+0.0088` | 小样本有效、全量不成立，不作为主线 |
| `threshold0.3_no_nms` | 396/396 | `0.1601 -> 0.1580`，`-0.0021` | `+0.0124` | F1 不升，基本放弃 |
| `hard90` | 23/396 | 已手动停止 | 已手动停止 | 因优先级低且占 GPU 停止 |

结论：昨晚实验中只有 `decoder_hard70` 仍值得保留，但提升不足以作为突破。`context4` 和 `threshold0.3_no_nms` 不能直接作为主线，后续最多只提取其中的局部思想做组合。

新方法队列结果：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/new_methods_queue_20260605_073112
```

| 方法 | 进度 | F1 变化 | DSC_TP 变化 | 判断 |
|---|---:|---:|---:|---|
| `pos_bce_w3` | 82/120 成功，38 OOM | `0.1420 -> 0.1553`，`+0.0133` | `+0.0064` | 有弱正向信号，但 OOM 多、退化病例也多，只作为候选，不作为主线 |
| `focal_tversky` | 120/120 | `0.1308 -> 0.1272`，`-0.0036` | `+0.0212` | F1 下降，放弃 |
| `focal_tversky_margin` | 120/120 | `0.1308 -> 0.1191`，`-0.0116` | `+0.0099` | F1 明显下降，放弃 |
| `context4_focal_tversky` | 20/120，已停止 | `0.0864 -> 0.0721`，`-0.0143` | `+0.0425` | 早期趋势不好，继续评估价值低，手动停止 |

结论：这组“召回加权/Focal-Tversky”方法总体没有解决肿瘤多实例 F1。它们更像是在提高部分命中区域的 `DSC_TP`，但没有稳定提升 lesion-level F1，甚至会带来更多实例级退化。后续不再沿这个损失函数方向加码，除非先加入显式实例检测/中心点/objectness 结构。

重要策略更新：

```text
不要直接把全部肿瘤训练集混在一起训练。
应从 F1 低的验证/测试病例出发，回到训练集找同源/同类数据强化训练。
同时加入 preserve set，约束已有高 DSC_TP 病例不退化。
```

已生成 hard-focused 清单：

| 清单 | 作用 | 数量 |
|---|---|---:|
| `tumor_low_f1_val_targets.tsv` | F1<0.5 的目标验证病例 | 396 |
| `tumor_hard_train_manifest.tsv` | 低 F1 对应训练样本 | 2683 |
| `tumor_preserve_train_manifest.tsv` | 保持 Dice/DSC_TP 的训练样本 | 1173 |

## 本项目证据

- `BiomedParse_runtime/eval_outputs/per_label_survey/tumor_summary.tsv` 中多类肿瘤/病灶 DSC_TP 低于器官。
- `PER_LABEL_REPORT.md` 中肿瘤/实例分割达到 `DSC_TP >= 0.75` 的组只有 18 个。
- 小病灶、低对比病灶和文本目标不清的病例更容易漏检。

## 工程方向 A：肿瘤/病灶监督微调

### 方案

复用 BiomedParse 权重，但不只做零样本推理。用当前肿瘤/实例类数据建立训练/验证拆分，对模型进行小规模监督微调，使其适配多实例 lesion 分割。

流程：

```text
BiomedParse pretrained weights
-> freeze text encoder / image encoder early blocks
-> fine-tune mask decoder and late fusion layers
-> lesion-aware loss
-> instance-level evaluation
```

优先微调对象：

- `CT_AbdTumor`：腹部多器官肿瘤，当前漏检病例多。
- `CT_LungLesions`：肺病灶，F1 低且与项目肿瘤指标相关。
- `MR_QIN-PROSTATE-Lesion`：前列腺病灶，当前 F1 接近失效。
- `MR_WMH`、`MR_ISLES2022`：MRI 小病灶/脑病灶，验证 MRI 病灶泛化。

训练采样建议：

```text
70% hard_train
30% preserve_train
```

其中 hard_train 对应低 F1 测试/验证失败类型，preserve_train 用于防止模型为了提高召回而牺牲已有较高 DSC_TP/Dice。

### 实验设计

```text
baseline: BiomedParse zero-shot
exp1: fine-tune mask decoder only
exp2: fine-tune late image-text fusion + mask decoder
exp3: exp2 + lesion recall weighted loss
```

指标：

```text
lesion-level Recall, Precision, F1, DSC_TP, FP/case
```

判定：

- 如果 Recall 和 F1 提升，但 FP 增加，可以继续做候选筛选。
- 如果 DSC_TP 提升而 F1 不提升，说明仍缺实例分离结构。
- 如果小病灶仍 F1=0，需要改结构或采样策略，而不是继续调 prompt。

## 工程方向 B：实例感知结构改造

### 方案

当前 BiomedParse 更像文本目标驱动的 mask 输出，对多实例 lesion 的“几个病灶、哪些算同一个实例”不一定建模充分。可以在 mask decoder 后增加实例感知分支：

```text
image-text fused feature
-> mask decoder
-> lesion foreground probability
-> instance center heatmap
-> instance embedding / offset
-> connected component or clustering
```

可选结构：

1. **中心点热图分支**：预测每个 lesion 的中心，解决多个病灶粘连或漏分问题。
2. **embedding 分离分支**：同一 lesion 内 embedding 接近，不同 lesion embedding 分开。
3. **候选 objectness 分支**：预测每个连通域是真 lesion 的概率，减少假阳性。

### 论文和工具依据

- DeepLesion / Universal Lesion Detection 说明多类型病灶检测本身是成熟问题。
- nnDetection 说明医学目标检测需要显式候选和实例级评价。
- CenterNet/CenterNet-like 方法说明中心点热图可以用于目标实例定位。
- Panoptic/instance segmentation 中常用 embedding 或 center-offset 区分实例。

### 项目内实验设计

先不大改主干，只在已有预测头之后接轻量分支：

```text
冻结 BiomedParse 主干
训练 lesion foreground + center heatmap
再解冻 mask decoder 后几层
```

指标：

```text
lesion-level Recall, Precision, F1, DSC_TP, FP/case
```

## 工程方向 C：多 prompt 召回基线，不接 SAM3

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
