# 方向 3：Lightweight Cross-slice Consistency

目标：减少 `BiomedParse` 在 3D 肿瘤 volume 上的层间跳变、碎片化和 slice-wise jitter，让预测在相邻切片之间更连续、更符合体数据结构。

这个方向的定位不是“单独扛起整篇论文”，而是：

- 作为肿瘤专项适配的辅助项
- 在不显著增加复杂度的前提下提高 3D 稳定性

## 1. 为什么这个方向重要

你现在的模型虽然能处理 3D 数据，但核心推理和训练仍然带有明显的 slice-based / 2.5D 特征。

这会带来几个典型问题：

- 相邻切片预测面积忽大忽小
- 病灶在某一层突然消失又突然出现
- 边界切片不稳定
- 小病灶在跨层时容易断裂

这些问题未必总会显著拉低平均 Dice，但会：

- 伤害 3D 体级可用性
- 影响下游临床勾画和体积估计
- 让预测视觉上很不可信

## 2. 最近论文给出的启发

### 2.1 Bio2Vol

- 论文：`Bio2Vol: Bidirectional 2D to 3D Medical Image Segmentation with Volume-Aware Feature Generation`
- 来源：OpenReview / MICCAI 2025
- 链接：https://openreview.net/forum?id=2nJtwCRNx2

启发：

- 2D 到 3D 的桥接本身就是一个重要问题
- 如果直接把 2D 表示拿去做体数据，往往会丢掉 volumetric coherence
- volume-aware feature generation 是解决方向之一

对你的意义：

- 很适合支持你为什么要补“跨切片一致性”
- 即使你不做重结构，也能借它的叙事逻辑

### 2.2 SAT / 2.5D slice sequence modeling

- 论文：`SAT: 2.5D Self-Attention for Medical Image Segmentation`
- 来源：Medical Image Analysis, 2024
- 链接：https://www.sciencedirect.com/science/article/pii/S1361841524002055

启发：

- 2.5D 方法的关键，是如何在不过度增加成本的情况下引入邻近切片上下文
- self-attention 或相邻切片交互能比独立切片更稳

对你的意义：

- 说明你的方向非常合理
- 也提示你：不一定要上真正 3D 大模型，轻量 2.5D 增强也可以

### 2.3 Anisotropic / 2.5D volumetric segmentation papers

- 论文：`How to build the best medical image segmentation algorithm using foundation models: a comprehensive empirical study with Segment Anything Model`
- 来源：arXiv, 2024
- 链接：https://arxiv.org/abs/2404.09957

启发：

- 对体数据，纯 2D、2.5D 和 3D 各有 trade-off
- 医学图像里，轻量体上下文通常是非常高性价比的折中点

对你的意义：

- 这支持你把 consistency 写成“lightweight volumetric regularization”
- 不必为了论文感强行做很重的 3D 架构

### 2.4 BiomedParse / foundation model volumetric adaptation related works

- 论文：`Towards Foundation Models and Few-Shot Parameter-Efficient Fine-Tuning for Volumetric Organ Segmentation`
- 来源：OpenReview, 2024
- 链接：https://openreview.net/forum?id=nrd4lnuzjW

启发：

- volumetric adaptation 的关键之一就是怎么在有限数据里注入空间连续性
- 轻量约束通常比重结构更稳

对你的意义：

- 和你现在的项目约束更一致

### 2.5 连续性 / topology / smoothness 相关经验

- 论文：很多近年 3D 医学分割工作都反复说明，仅靠后处理无法替代训练期的空间约束
- 支持文献入口：
  - https://openreview.net/forum?id=2nJtwCRNx2
  - https://www.sciencedirect.com/science/article/pii/S1361841524002055

启发：

- 训练期 consistency 比测试期平滑更有可能改善真正的结构预测

这和你已有实验结论是吻合的：

- 无重训后处理只能改善 `F1`
- 对 `DSC_TP` 几乎没帮助

## 3. 这个方向可以怎么做

## 方案 A：loss-level cross-slice consistency

做法：

- 对相邻切片预测增加一致性 loss
- 例如约束 mask area、logit 分布或 feature 相似性

优点：

- 最容易接入你现有训练代码
- 不必大改模型结构

缺点：

- 太强时会过平滑
- 容易损伤检出能力

这是你已经做过的方向，但还可以更细化。

## 方案 B：boundary-aware consistency

做法：

- 不对所有切片一视同仁
- 重点约束病灶出现、消失和边界邻域的连续性

优点：

- 比全局 consistency 更精准
- 有机会减少过平滑

缺点：

- 实现上要先识别边界切片

## 方案 C：feature-level neighboring slice regularization

做法：

- 不是直接约束 mask
- 而是约束相邻切片的中间 feature 在合理范围内连续

优点：

- 可能比直接约束 mask 更稳定

缺点：

- 代码侵入性更高
- 需要更理解当前模型中间层

## 方案 D：2.5D slice fusion

做法：

- 输入当前切片时，融合前后邻居切片信息
- 可以是拼接、轻量 attention 或 gated fusion

优点：

- 直观
- 很适合医学图像

缺点：

- 改模型结构，工作量明显更大

## 方案 E：consistency schedule

做法：

- 训练早期 consistency 系数低
- 中后期逐渐增大

优点：

- 避免模型在早期就被强平滑带偏

缺点：

- 要多试 schedule

## 方案 F：confidence-aware consistency

做法：

- 只对高置信区域或高置信切片施加更强一致性
- 对本身不确定的区域少约束

优点：

- 有机会缓解“F1 降、DSC_TP 微升”的问题

缺点：

- 需要额外定义置信度

## 4. 我最建议你先试的 5 个版本

### v1. 弱 consistency + 冻结策略

做法：

- 保留你当前最稳的冻结策略
- consistency 系数保持很小

目标：

- 先证明 consistency 不是单独无效，而是需要合适训练底座

### v2. scheduled consistency

做法：

- 前期几乎不开 consistency
- 后期逐渐增强

目标：

- 降低早期过平滑风险

### v3. boundary-slice consistency

做法：

- 优先在病灶出现/消失邻域切片上施加一致性

目标：

- 把 consistency 用在最需要的地方

### v4. reweighting + consistency

做法：

- 先提升阳性切片和小病灶训练信号
- 再用 consistency 稳定跨层预测

这版我非常看好，因为：

- reweighting 负责“看见病灶”
- consistency 负责“跨层更稳”

### v5. feature-level consistency

做法：

- 只在最优 loss-level 版本没明显收益时再做

它更像第二阶段升级路线。

## 5. 为什么这个方向不能单独硬写成主线

你现在已有结果其实已经说明问题了：

- consistency 能带来一点 `DSC_TP` 提升
- 但目前提升很小
- 并且会损伤 `F1`

所以如果单独写这条线，审稿人会很自然地问：

- 你是不是只把结果平滑了？
- 你是不是牺牲了检出能力换取视觉连续性？
- 这是不是一个后处理式的小修补？

因此更合理的定位是：

- consistency 作为辅助模块
- 服务于更大的肿瘤专项适配主线

## 6. 最小实验矩阵

建议这样做，而不是直接疯狂堆结构：

1. `baseline fine-tuning`
2. `+ weak consistency`
3. `+ scheduled consistency`
4. `+ reweighting + weak consistency`
5. `+ reweighting + scheduled consistency`

如果到这一步还没有明显收益，再考虑 feature-level 或 2.5D fusion。

## 7. 评估时建议补充的指标

除了 `F1` 和 `DSC_TP`，建议补充：

- 体级连通域数量变化
- 切片面积波动统计
- 病灶沿 z 轴的连续长度误差
- 边界切片漏检率

因为这个方向最大的价值，不只是平均重叠率，而是：

让结果在 3D 上更像一个真实病灶，而不是一串抖动的 2D mask。

## 8. 这个方向最可能踩的坑

### 坑 1

过平滑，导致小病灶被抹掉。

### 坑 2

对所有切片统一加约束，反而压制真正复杂变化。

### 坑 3

训练集太小，consistency 学成“更保守地预测背景”。

所以建议：

- 系数从小到大
- 优先做 schedule
- 优先和 reweighting 配合，而不是单独推进

## 9. 当前推荐结论

这一方向最好的角色不是“论文的唯一亮点”，而是：

作为最终方法中的第三块拼图，帮助你的主方法在 3D 上更完整、更专业。

一句话版：

`cross-slice consistency` 值得做，但应该被定位成辅助增强，而不是孤立主线。

## 10. 参考文献入口

1. Bio2Vol: https://openreview.net/forum?id=2nJtwCRNx2
2. SAT 2.5D self-attention: https://www.sciencedirect.com/science/article/pii/S1361841524002055
3. Foundation-model empirical study: https://arxiv.org/abs/2404.09957
4. Few-shot volumetric adaptation: https://openreview.net/forum?id=nrd4lnuzjW
