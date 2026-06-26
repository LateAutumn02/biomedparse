# BiomedParse Reference Prompt Progress Report

汇报主题：Reference 图像提示能否作为非微调捷径，提高 BiomedParse 医学分割准确度

汇报日期：2026-06-26

## 叙事主线

上次汇报完成了两个方向：

1. SAM3 分层分割 demo：工程上完成了前后端和分层交互，但学术含金量有限，主要是 demo 工程。
2. BiomedParse 全量评估和小微调：摸清了模型在不同 3D 数据集上的表现，但小规模微调没有带来稳定突破。

核心反思：

微软官方 BiomedParse 是投入大量人力物力做出的基础模型。仅靠个人小规模微调去显著超过它、并满足项目指标，现实上不成立。需要找非微调或轻微调的捷径。

## 新方向：Reference 图像提示

Reference prompt 的定义：

```text
reference image + reference mask
```

目标：

```text
在不大规模破坏 BiomedParse 原始能力的前提下，
给文本引导分割补充视觉提示，
提高低频 / 未见过病灶 / 小目标的 Dice 和 lesion-level F1。
```

这个方向可以包装成：

1. few-shot medical segmentation：提高未见过病灶或低样本目标的泛化。
2. visual prompt compensation：弥补 text prompt 缺少空间约束的问题。
3. text-guided reference correspondence：在端到端文本分割模型里加入参考图像对应关系。

## 为什么选择 BiomedParse 而不是 SAM

SAM / SAM2 / SAM3 的 box、point prompt 有强空间约束。即使模型没学过目标，也可以靠视觉能力和框点强行分割。

但问题是：

```text
box / point 很难从诊断报告或 LLM 自动生成。
临床全自动流程里，LLM 更自然输出 text prompt，而不是 box prompt。
```

BiomedParse 的优势：

```text
text prompt 端到端进入分割模型。
可以连接诊断报告、结构化文本、LLM 自动生成提示。
```

BiomedParse 的短板：

```text
文本提示没有 box prompt 那样的空间约束。
如果模型没学过某个病灶或低频目标，text-only 可能完全分不出来。
```

Reference prompt 的作用：

```text
保留 text prompt 的全自动优势，
同时引入 reference image + mask 的视觉和空间提示。
```

## few-shot 命名问题

如果 reference bank 很大，严格意义上不再是 few-shot。

更合理的表述：

```text
训练阶段 / 测试阶段控制可用 reference 数量。
每个目标类别只允许少量 support case。
检索只能在受限 reference bank 中进行。
```

如果未来使用大量 reference：

```text
它更像 retrieval-augmented segmentation 或 reference memory augmentation，
不应强行叫 few-shot。
```

因此论文表述可以分两层：

1. 主问题：reference-augmented text-guided medical segmentation。
2. 子设置：few-shot support bank 下的 reference prompt。

## 方法文档和问题对应关系

每个文档对应一个具体问题：

| 文档 | 解决的问题 |
|---|---|
| ref如何指导分割 | reference 最终以什么形式进入 BiomedParse |
| 热力图 | reference 如何生成 query 空间提示 |
| 多ref | 单个 reference 偏差大，如何聚合多个 reference |
| ref位置vs外观平衡 | 固定器官和移动病灶应该如何分配位置/外观权重 |
| wrong ref | 如何证明模型不是无条件提高 recall，而是真的用对 reference |
| ref提高召回 | reference 是否首先作为 recall booster |
| 提高dice | 如何从 recall 提升进一步变成 Dice 提升 |
| 设备差异的影响 | 检索是否匹配设备风格而不是目标语义 |

## 已做实验：Reference 如何指导分割

尝试了两条路线：

### 方法 A：输入级融合

```text
[z-1, z, z+1] -> [reference, z, z+1]
```

或者：

```text
[z-1, z, z+1] -> [alpha * reference + (1-alpha) * z-1, z, z+1]
```

结论：

```text
实现简单，但破坏 2.5D 空间假设。
整体不稳定，不能作为论文主方法，只适合作为 baseline。
```

### 方法 B：Dense Reference Attention

```text
reference image + mask -> reference feature / token
query dense feature ↔ reference token
fused feature -> BiomedParse decoder
```

结论：

```text
在 BraTS 低 Dice 任务上有正收益，
但 correct reference 与 wrong reference 差距仍然不够大。
说明它可能主要是 recall trigger，而不是可靠语义对齐。
```

## Dense Reference Attention 代表结果

BraTS positive-only top-1 设置：

| 任务 | text-only Dice | correct ref Dice | Dice 变化 |
|---|---:|---:|---:|
| brats_t2w_core | 0.2463 | 0.3811 | +0.1348 |
| brats_t1n_core | 0.3103 | 0.3603 | +0.0500 |
| brats_t2f_core | 0.3305 | 0.4381 | +0.1076 |
| brats_t2f_enhancing | 0.4181 | 0.5184 | +0.1003 |
| brats_t1n_enhancing | 0.3957 | 0.5590 | +0.1633 |

平均：

```text
Dice +0.1112
lesion F1 +0.0789
correct - wrong Dice +0.0167
```

解释：

```text
Reference attention 方向不是完全无效。
但语义对齐仍弱，不能只靠 cross-attention 无条件注入。
```

## 新方案：多 Reference + 热力图 + 位置/外观动态平衡

不再把 reference 直接塞进 encoder 或 decoder，而是先转成可解释的 spatial prompt：

```text
text prompt / class_id 过滤
query 整图 2.5D feature 检索 top-k reference
reference mask 提取 foreground/background/boundary prototype
prototype 扫描 query 全图 patch
生成 appearance heatmap
reference mask centroid / bank 统计生成 position heatmap
根据 fixedness/mobility 动态融合
logit-level fusion 或 decoder dense prompt
```

核心公式：

```text
S_final(x) =
    w_app(target) * S_app(x)
  + w_pos(target) * S_pos(x)
```

其中：

```text
fixed-position target: w_pos 高
mobile/variable lesion: w_app 高
mixed target: 两者接近，并加 reliability gate
```

## 关键修正：不能用 query GT

正式测试时：

```text
不能用 query GT 目标区域做检索。
coarse mask 也不能作为强检索依据，因为它可能把 text-only 的错误闭环放大。
```

正式方案：

```text
用 text/class 先过滤类别。
用 query 整张 2.5D 图像做 reference 检索。
reference mask 只用于 reference 侧特征和热力图生成。
query 侧 heatmap 必须在全图 patch 上计算。
```

## 多 Reference 检索可视化设置

输出目录：

```text
BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/
```

设置：

```text
25 个成功数据集。
每个数据集选择一个 test prompt。
同一 class_id 硬过滤 reference。
整张 query 2.5D feature 与训练 reference index 做 cosine。
从最相似到最不像按 rank 比例抽 10 张。
每页展示 query + 10 refs。
```

用途：

```text
1. 检查 reference 语义是否跑偏。
2. 观察全图检索从 top 到 bottom 的变化。
3. 为多 ref 聚合和位置/外观权重提供直观依据。
```

## 25 个多 Reference 可视化页

每个数据集一页，展示：

```text
query
ref 01: rank 最高
ref 02-09: 中间按比例采样
ref 10: 同类里最不像
```

页面下方标注：

```text
prompt
candidate count
cosine score range
fixedness / mobility
recommended prior weight
```

## Spatial Stability 分析

输出目录：

```text
BiomedParse_runtime/eval_outputs/reference_spatial_stability_20260626/
```

只使用训练 reference bank 的 mask，不使用 test/query GT。

定义：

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

## Spatial Stability 结论

最固定：

| Dataset | Type | Fixedness | Mobility |
|---|---|---:|---:|
| PET__autoPET | fixed-position | 0.800 | 0.200 |
| CT__CT_TotalSeg_muscles | fixed-position | 0.729 | 0.271 |
| CT__CT_HaN-Seg | mixed | 0.671 | 0.329 |
| MRI__MR_ProstateADC | mixed | 0.644 | 0.356 |
| CT__CT_AMOS | mixed | 0.640 | 0.360 |

最移动：

| Dataset | Type | Fixedness | Mobility |
|---|---|---:|---:|
| MRI__MR_BraTS-T2f | mobile/variable | 0.404 | 0.596 |
| MRI__MR_BraTS-T2w | mobile/variable | 0.419 | 0.581 |
| MRI__MR_BraTS-T1n | mobile/variable | 0.425 | 0.575 |
| MRI__MR_TotalSeg | mobile/variable | 0.427 | 0.573 |
| MRI__MR_BraTS-T1c | mobile/variable | 0.428 | 0.572 |

解释：

```text
BraTS 肿瘤类确实位置变化大，不能强用位置热力图。
多数器官类是 mixed，XY 位置有价值，但 Z 和尺寸变化明显。
```

## 下一步实验设计

第一版做不训练或轻训练的 logit-level heatmap fusion：

```text
1. text-only BiomedParse 得到 L_text
2. 整图检索 top-k reference
3. 每个 reference 生成 S_app 和 S_pos
4. fixedness/mobility 决定 w_app/w_pos
5. L_final = L_text + lambda * S_final
```

消融：

```text
text-only
appearance only
position only
fixed alpha/beta
spatial-stability adaptive alpha/beta
top-1 vs top-k weighted
wrong/random reference
```

指标：

```text
Dice
lesion-level F1 / recall / precision
FP/case
heatmap GT-in vs GT-out score gap
correct-wrong gap
```

## 当前判断

Reference prompt 这条线仍然有价值，但不能再做“无条件注入 reference feature”。

更合理的论文主线：

```text
Text-guided Reference Spatial Prompt for BiomedParse
```

贡献点：

```text
1. 在端到端 text-guided medical segmentation 中引入 reference visual prompt。
2. 用 text/class 约束解决 reference 语义跑偏。
3. 用多 reference reliability aggregation 解决单 ref 偏差。
4. 用 fixedness/mobility 动态平衡位置和外观先验。
5. 用 heatmap / logit-level fusion 保留 BiomedParse 原始能力。
```

