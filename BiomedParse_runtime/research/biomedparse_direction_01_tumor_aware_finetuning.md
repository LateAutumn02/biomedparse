# 方向 1：Tumor-aware Fine-tuning

目标：把 `BiomedParse` 从“通用医学分割 foundation model”往“更懂肿瘤”的方向做轻量专项适配，同时尽量不破坏其原有通用能力。

这份文档的重点不是泛泛总结，而是回答三个问题：

1. 为什么这个方向值得做？
2. 最近论文给了我们哪些可借鉴的方法？
3. 在你当前项目里，最值得先试哪几种实现？

## 1. 方向定义

`BiomedParse` 本质上更像一个通用 biomedical segmentation model，而不是专门为了肿瘤分割训练的单任务模型。

因此它迁移到肿瘤任务时，常见问题是：

- 对小病灶敏感性不足
- 容易受到大量背景和相似结构干扰
- 对某些肿瘤类别的语义表征不够稳定
- 通用知识很强，但肿瘤专项表征不够聚焦

所以这个方向的核心不是“重新设计一个大模型”，而是：

在尽量保留 foundation model 先验的前提下，做轻量的肿瘤专项适配。

## 2. 最近论文给出的启发

下面列的是对你当前课题最有帮助的几类近年论文，不是完整综述，而是“能直接转化为实验设计”的参考。

### 2.1 MedSAM

- 论文：`MedSAM, Segment Anything in Medical Images`
- 来源：Nature Communications, 2024
- 链接：https://www.nature.com/articles/s41467-024-44824-z

启发：

- 通用视觉 foundation model 迁移到医学分割是可行的
- 但医学场景需要专门数据和专项适配，不能指望原始通用模型直接最优
- 医学适配的关键不是纯粹堆更复杂结构，而是让模型与目标任务分布更对齐

对你的意义：

- 说明“基于强 foundation model 做医学专项适配”本身就是合理的论文路径
- 你不需要证明“foundation model 有用”，而是要证明“肿瘤专项适配为什么还必要”

### 2.2 EMedSAM

- 论文：`EMedSAM: Efficient Segment Anything Model for Medical Image Segmentation`
- 来源：Medical Image Analysis, 2024
- 链接：https://www.sciencedirect.com/science/article/pii/S1361841524000718

启发：

- 医学适配不一定要大规模重训
- 更高效的适配、蒸馏、结构裁剪和任务对齐也能带来实际收益
- “轻量但有效”的方法在医学图像领域更容易被接受

对你的意义：

- 很适合支持你后面的方法论：保守微调、冻结主干、只动少量参数或少量模块
- 审稿时也更容易说服别人：你的方法是在现实算力约束下做 task-specific adaptation

### 2.3 LeSAM

- 论文：`LeSAM: Adapt Segment Anything Model for Medical Lesion Segmentation`
- 来源：arXiv, 2024
- 链接：https://arxiv.org/abs/2401.16468

启发：

- lesion segmentation 和 organ segmentation 的难点不同
- 小病灶、边界模糊、低对比和类别不均衡会明显限制 foundation model 直接迁移
- 专门面向 lesion 的适配是一个独立且合理的问题

对你的意义：

- 这篇和你现在最像
- 它支持一个非常关键的叙事：肿瘤/病灶不是普通结构分割，单独建模是有必要的

### 2.4 DAFT

- 论文：`DAFT: A Data-Aware Fine-Tuning Recipe for Medical Image Segmentation Foundation Models`
- 来源：OpenReview / MIDL, 2025
- 链接：https://openreview.net/forum?id=YDYO5s3lWV

启发：

- fine-tuning 不只是“把模型拿来训一下”
- 数据采样、数据质量、类分布、微调配方都会显著影响最终表现
- “recipe” 本身就是 contribution，前提是有系统实验支撑

对你的意义：

- 你完全可以把论文写成“BiomedParse 在肿瘤任务上的专项适配 recipe”
- 重点可以放在：冻结策略、采样策略、loss reweighting 和 consistency 的组合

### 2.5 Parameter-efficient fine-tuning / few-shot volumetric adaptation

- 论文：`Towards Foundation Models and Few-Shot Parameter-Efficient Fine-Tuning for Volumetric Organ Segmentation`
- 来源：MIDL / OpenReview, 2024
- 链接：https://openreview.net/forum?id=nrd4lnuzjW

启发：

- volumetric segmentation 上，参数高效微调是有现实价值的
- 并不是所有层都应该放开训练
- 对小样本医学任务，冻结大部分 backbone 反而可能更稳

对你的意义：

- 非常贴合你现在的实验观察
- 你已有结果已经显示：激进训练会退化，保守冻结更稳
- 这篇可以作为你“为什么采用保守微调”的有力文献支持

## 3. 从这些论文里抽出来的可尝试方法

下面这些不是互斥关系，而是一组从低风险到高风险的实验路线。

## 方案 A：保守冻结微调

做法：

- 冻结 backbone
- 冻结 language encoder
- 只更新 decoder 或 task-relevant head
- 使用较小学习率
- 只在肿瘤相关类别子集上训练

优点：

- 风险最低
- 与你当前实验结果最一致
- 最适合先做一个稳定 baseline

缺点：

- 增益可能有限

适合程度：

- `最高`

## 方案 B：部分解冻微调

做法：

- backbone 只解冻后几层
- decoder 全部训练
- language encoder 继续冻结

优点：

- 比纯保守冻结更有表达能力
- 有机会提升肿瘤专项语义适配

缺点：

- 训练更不稳定
- 小数据下更容易过拟合或破坏原始能力

适合程度：

- `中高`

## 方案 C：LoRA / Adapter 风格参数高效微调

做法：

- 在 attention / decoder / cross-modal blocks 中插入 LoRA 或 adapter
- 仅训练少量新增参数
- 主体参数保持冻结

优点：

- 论文感更强
- 参数少，稳定性可能更好
- 也更容易写成“lightweight adaptation”

缺点：

- 代码改造量会更大
- 对当前项目来说，工程成本高于普通冻结微调

适合程度：

- `中`

## 方案 D：分阶段微调

做法：

1. 第一阶段只做 tumor-aware fine-tuning
2. 第二阶段再加 consistency / reweighting
3. 必要时第三阶段小学习率全局校准

优点：

- 逻辑清楚
- 容易做消融
- 更像论文方法，而不是一锅炖训练

缺点：

- 训练流程更长

适合程度：

- `很高`

## 方案 E：multi-domain tumor fine-tuning

做法：

- 同时混合多类肿瘤任务，例如 HCC、adrenal tumor、prostate lesion、BraTS、RESECT
- 用类别平衡采样控制训练
- 保留 tumor-shared knowledge

优点：

- 更符合 foundation model 适配思路
- 不会过度偏向单一肿瘤数据集

缺点：

- 不同模态和部位差异大
- 如果采样策略不当，容易互相干扰

适合程度：

- `高`

## 4. 最推荐你先做的 5 个实验版本

### v1. 保守冻结肿瘤专项微调

目标：

- 做出可靠 baseline

设置建议：

- freeze backbone
- freeze language encoder
- train decoder / task head
- lr 保持很小
- tumor-balanced volume sampling

这是最应该先稳住的一版。

### v2. 保守冻结 + tumor-balanced sampling

目标：

- 验证采样本身能否带来收益

核心问题：

- 当前提升不足，是模型不行，还是训练时肿瘤样本被稀释了？

### v3. 保守冻结 + small lesion reweighting

目标：

- 验证肿瘤专项微调是否因为小病灶弱而受限

这版非常重要，因为它和方向 2 会自然衔接。

### v4. 保守冻结 + consistency

目标：

- 验证 consistency 是否在肿瘤专项微调之后更有效

你现在已有结果说明 consistency 单独作用有限，但它在更好 baseline 上可能更稳。

### v5. 两阶段微调

目标：

- 第一阶段学肿瘤表征
- 第二阶段学稳定性和细节

这版更像最终论文候选方法。

## 5. 我作为研究生会怎么排期

### 第 1 周

- 固定当前最稳 baseline
- 统一数据子集
- 统一 prompt
- 统一评估指标

### 第 2 周

- 做保守冻结肿瘤专项微调
- 做 tumor-balanced sampling 对照

### 第 3 周

- 接入 small lesion reweighting
- 做分层结果分析

### 第 4 周

- 把 consistency 接到最优微调配置上
- 完成消融矩阵

## 6. 这个方向最容易被审稿人问什么

### 问题 1

为什么不直接做更强的 prompt engineering？

回答：

- 你已有实验已经说明 prompt 改写不稳定
- 主矛盾不是 wording，而是肿瘤任务本身的分布问题

### 问题 2

为什么不全量解冻，让模型自己适应？

回答：

- 小样本医学任务里，全量解冻容易破坏 foundation prior
- 你已有实验也显示激进训练会退化

### 问题 3

为什么这算创新，而不是普通微调？

回答：

- 关键不是“做没做微调”，而是是否识别出肿瘤任务的真实失败模式，并围绕它提出系统适配 recipe
- 如果后续把 reweighting、consistency 和 error analysis 做扎实，这个问题是能回答的

## 7. 当前建议的最终定位

这个方向最适合作为整篇论文的主骨架。

一句话版：

不是提出一个新的大模型，而是提出一套面向肿瘤场景的 `BiomedParse` 轻量专项适配策略。

## 8. 参考文献入口

1. MedSAM: https://www.nature.com/articles/s41467-024-44824-z
2. EMedSAM: https://www.sciencedirect.com/science/article/pii/S1361841524000718
3. LeSAM: https://arxiv.org/abs/2401.16468
4. DAFT: https://openreview.net/forum?id=YDYO5s3lWV
5. Few-shot parameter-efficient fine-tuning for volumetric organ segmentation: https://openreview.net/forum?id=nrd4lnuzjW

## 9. 结合当前方向 2 结果后的优先级修正

在 `small lesion / sparse slice` 分支完成一轮较系统探索后，这个方向的优先级进一步上升。

关键原因不是“方向 2 完全失败”，而是：

- 已经知道 `shorter z-window` 是稳定有效的
- 但 `weighting / robust loss / 当前 adapter` 都没有形成足够稳定的大样本增益
- 这说明下一步更值得下注的，是一个更干净、更像主方法的 `tumor-aware adaptation recipe`

也就是说：

- 方向 2 更适合写成分析与消融支撑
- 方向 1 更有希望形成论文主骨架

## 10. 进入方向 1 后最该先做的 3 个实验

### Exp-1：Conservative Tumor-aware Baseline

目的：

- 建一个真正属于方向 1 的干净 baseline
- 不叠加复杂 trick，只回答“肿瘤专项微调本身有没有价值”

建议配置：

- 训练子集：
  - 5 个肿瘤域平衡采样
  - 从 50 volume 起步
- 冻结策略：
  - `freeze_backbone`
  - `freeze_language_encoder`
- 训练范围：
  - 只训练 `predictor / decoder head`
- 数据策略：
  - 保留当前已证明有效的 `4-slice`
  - `boundary_sparse` 采样
- loss：
  - 先只用基础 `BCE`

### Exp-2：Staged Tumor-aware Fine-tuning

目的：

- 检查“先保守微调，再轻量专项强化”是否比一步到位更稳

建议做法：

1. 第一阶段：
   - 用上面的 conservative baseline
2. 第二阶段：
   - 保持冻结 backbone
   - 用更小学习率继续适配 decoder 侧参数
   - 只在第二阶段加轻量 regularization 或 sampling bias

### Exp-3：PEFT as Mainline Adaptation

目的：

- 把 `PEFT` 从方向 2 里的一个辅助尝试，升级为方向 1 的正式路线

注意：

- 这里不再把它当作 `small lesion trick`
- 而是把它当作 `foundation model tumor adaptation`

建议做法：

- 保留 `decoder adapter` 的轻量思想
- 但重新围绕：
  - 学习率
  - staged schedule
  - 训练范围
  - 50 / 100 volume 规模
  做成一个独立 recipe

## 11. 当前方向 1 的执行结论

如果现在继续推进主论文方向，我建议顺序是：

1. 先做 `Conservative Tumor-aware Baseline`
2. 再做 `Staged Fine-tuning`
3. 然后把 `PEFT / adapter` 作为增强分支接进去

这样最符合目前的证据强度，也最像一篇能投 `BSPC` 的主线方法。
