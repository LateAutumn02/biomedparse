# 问题 4：文本 prompt 和真实分割目标不对齐

## 结论先行

这是可以发论文的问题。当前模型可能不是完全不会分割，而是“自由文本 prompt、数据集标签、医学语义、模型训练语义”之间没有对齐。

推荐路线：

1. 工程上建立医学标签标准化和受控 prompt 生成。
2. 数学上做同义 prompt 一致性和文本原型校准。
3. 实验上报告 prompt 方差，而不是只报告一个 prompt 的 Dice。

## 本项目证据

- 逐器官报告里同一器官曾出现多个英文长句，需要靠 canonical mapping 合并。
- `organ_unique_summary.tsv` 显示同器官跨数据集和跨 prompt 表现差异明显。
- 项目书方向二强调 LLM 生成细粒度文本提示，但如果提示不稳定，后续 GLIP/SAM 框也会偏。

## 工程方向 A：医学标签词典和受控 JSON

### 方案

LLM 不直接输出自由 prompt，而是输出结构化目标：

```json
{
  "target": "left kidney",
  "chinese_name": "左肾",
  "organ": "kidney",
  "side": "left",
  "lesion_type": null,
  "modality": "CT",
  "region": "abdomen"
}
```

再由固定模板生成 prompt。

### 论文和工具依据

1. **RadLex / 医学影像术语体系**

医学影像任务中标准术语体系能减少自由文本歧义。

依据链接：

- https://radlex.org/

2. **UMLS**

UMLS 提供医学概念标准化资源，可作为标签同义词和概念对齐依据。

依据链接：

- https://www.nlm.nih.gov/research/umls/

3. **CLIP prompt templates**

CLIP zero-shot 分类中 prompt template 和 text ensemble 是常规技巧，说明 prompt 形式会影响模型输出。

依据链接：

- https://arxiv.org/abs/2103.00020

### 项目内实验设计

对 30 个器官，每个生成 5 个 prompt：

```text
dataset original prompt
standard English label
anatomical sentence
Chinese -> English normalized prompt
LLM detailed descriptor
```

指标：

```text
mean_dice, std_dice_across_prompts, best_prompt_gap
```

## 工程方向 B：Prompt ensemble 和失败回退

### 方案

对同一目标生成多个 prompt，同时推理，按一致性选择或融合。

融合：

```text
M_final = majority_vote(M_1, ..., M_k)
```

或召回优先：

```text
M_final = union(M_1, ..., M_k)
```

### 论文依据

- CLIP text ensemble 是基础依据。
- MedCLIP-SAM 把医学文本和 SAM 连接，可作为医学 text-to-segmentation 依据。
- DescriptorMedSAM 使用结构化描述 prompt 融合医学图像特征。

链接：

- https://openreview.net/pdf/83ce3093f750be10291afaa78539ad0cd0377baf.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/

## 数学方向 A：同义 prompt 一致性约束

### 方案

同一器官的不同 prompt 输出应一致。

```text
L_cons = mean_{i,j} DiceLoss(f(I, T_i), f(I, T_j))
```

其中 `T_i` 是同义 prompt。

如果不训练，可用于推理选择：

```text
score(T_i) = mean_j Dice(f(I,T_i), f(I,T_j))
```

选一致性最高的 prompt。

### 论文依据

- CLIP 证明文本 embedding 可作为视觉监督。
- DescriptorMedSAM / MedCLIP-SAM 证明医学文本进入分割链路有效。
- 半监督医学分割中 consistency regularization 是成熟思想，可迁移到 prompt 一致性。

## 数学方向 B：医学文本原型校准

### 方案

为每个目标构造文本原型：

```text
e_target = mean(e_prompt_1, ..., e_prompt_k)
```

加入权重：

```text
e_target = sum_i w_i e_prompt_i
```

其中 `w_i` 可由 prompt 在验证集上的历史 Dice 或文本规范性决定。

## 推荐优先级

1. 先做词典和受控 JSON，成本低。
2. 再做 prompt 方差实验，证明问题真实。
3. 如果方差大，再做 prompt ensemble 或文本原型。

## 可交付结果

- `prompt_canonicalization_map.json`
- `prompt_variance_eval.tsv`
- `prompt_ensemble_eval.tsv`
- 论文题目：

```text
Prompt Canonicalization for Text-Guided Universal Medical Image Segmentation
```

## 参考资料

- RadLex: https://radlex.org/
- UMLS: https://www.nlm.nih.gov/research/umls/
- CLIP: https://arxiv.org/abs/2103.00020
- MedCLIP-SAM: https://openreview.net/pdf/83ce3093f750be10291afaa78539ad0cd0377baf.pdf
- DescriptorMedSAM: https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/

