# BiomedParse 肿瘤方向论文策划备忘录

目标：基于 `BiomedParse` 做一条适合 `BSPC` 的肿瘤分割论文主线。本文档不再只是记录“能做什么”，而是从专业审稿人的视角回答三个问题：

1. 当前真正的临床问题是什么？
2. 哪些方向看起来合理，但现阶段不适合做主线？
3. 哪一条方法线最有机会形成“问题清晰、方法克制、实验可信”的论文？

## 一句话总判断

如果投稿目标是 `BSPC`，当前最合理的论文形态不是“再发明一个很大的 foundation model”，而是：

- 以 `BiomedParse` 为强基线
- 面向肿瘤场景的真实失败模式做轻量而有针对性的改造
- 把创新点收敛到“肿瘤专项优化”而不是“泛泛而谈的 prompt engineering”

更具体地说，当前最值得推进的主线是：

- `tumor-aware fine-tuning` 作为主干
- `cross-slice consistency` 作为辅助约束
- `small lesion / sparse slice reweighting` 作为提升点

而不是把论文主线放在：

- prompt 改写
- 朴素 ROI refinement
- 纯后处理
- 单独 existence detection

## 1. 论文叙事应该怎样立住

### 1.1 临床问题要说清楚

如果面向术前评估、放疗计划或病灶随访，真实问题通常不是开放场景下的“图里有没有肿瘤”，而是：

- 已知存在病灶时，边界是否准确
- 小病灶和稀疏切片是否容易漏检
- 预测是否出现层间跳变、碎片化和不稳定
- 是否会把血管、囊肿、腔隙等相似结构误分成肿瘤

这意味着论文的 problem statement 应该聚焦为：

`Biomed foundation model` 在肿瘤场景下已经具备一定可迁移性，但仍存在小病灶弱、跨切片不稳定、对相似结构混淆严重的问题，因此需要一种面向肿瘤场景的轻量适配策略。

### 1.2 审稿人最关心的不是“想法多”，而是“主线是否收敛”

从审稿角度看，最危险的写法是把多个弱方向并列成创新点，例如：

- prompt 更专业
- existence detection 更准
- consistency 更稳
- ROI refinement 更细

这种写法的问题是：

- 每个点都像改一点点，但没有一个点足够站得住
- 审稿人会追问：到底核心贡献是什么？
- 如果整体增益不大，论文会显得像“工程堆叠”

因此当前必须主动收敛成一个主假设：

`BiomedParse` 在肿瘤任务上的主要短板不是语言表达不够丰富，而是模型仍偏向通用分割分布，缺乏对小病灶、稀疏阳性切片和跨切片连续性的专门建模。

## 2. 当前已有实验给出的关键信号

目前已有实验已经足够帮助我们排除几条不适合作为主线的路线。负结果不是坏事，关键是要把它们转化为论文选题收敛的证据。

### 2.1 Prompt 改写不是好主线

已有 `prompt sweep` 实验结论很明确：

- 原始 prompt 最稳
- `short generic prompt` 明显退化
- 手工写得更“临床化”的 prompt 也没有整体超过原始 prompt

当前 6 个单类肿瘤 volume 的平均结果：

| Prompt 类型 | mean F1 | mean DSC_TP |
|---|---:|---:|
| original | 0.44445 | 0.60433 |
| clinical_specific | 0.37500 | 0.59418 |
| short_generic | 0.13888 | 0.28273 |

这说明：

- BiomedParse 确实依赖 prompt
- 但它更像依赖“训练分布内的医学措辞风格”
- 而不是一个可以自由改写且稳定受益的开放文本空间

审稿人视角下，这个结果意味着：

- `prompt wording optimization` 不够稳，不适合做主方法
- 最多可以作为附加分析或辅助模块
- 如果把它写成主创新，论文容易被质疑“贡献不稳定、可复现性弱、过度依赖措辞技巧”

### 2.2 纯后处理只能修表面问题

已有无重训 `consistency baseline` 结果显示：

- `mean F1 = 0.4278 -> 0.5556`
- `mean DSC_TP = 0.60437 -> 0.60437`

这类 3D 连通域过滤和面积平滑可以减少碎片误检，提升实例层面的 `F1`，但对真正更关键的病灶重叠质量 `DSC_TP` 基本没有帮助。

这说明当前误差不是简单的小连通域噪声，而是更深层的：

- 病灶边界质量问题
- 病灶表示能力不足
- 切片间语义不一致

因此：

- 纯后处理可作为 baseline
- 不适合作为论文主线

### 2.3 朴素 ROI coarse-to-fine 在当前模型上是负收益

已有 ROI refinement 结果：

- `coarse_mean_f1 = 0.44445`
- `refined_mean_f1 = 0.22540`
- `coarse_mean_dsc_tp = 0.60433`
- `refined_mean_dsc_tp = 0.47718`

说明最直接的两阶段 ROI 重推理会明显破坏原预测。

这类负结果非常重要，因为它告诉我们：

- 不能直接照搬“顶刊常见 coarse-to-fine 套路”
- foundation model 的原始训练分布和推理分布不能被随意打破
- 一旦 ROI 来自不稳定粗分割，错误会被二次放大

这条路线目前应明确降级为：

- 已验证无效
- 可以在论文中作为失败尝试简述
- 不再投入主线时间

### 2.4 Cross-slice consistency 有信号，但还不足以独立成文

训练期 `3D consistency loss` 的几轮结果说明：

- 激进版会明显退化
- 保守冻结策略下，`DSC_TP` 有极小幅提升
- 当前最好一版约为 `0.60427 -> 0.60620`
- 但 `F1` 仍低于基线

这个信号的意义是：

- `consistency` 不是没用
- 但它更像“正确方向上的辅助项”
- 当前增益不足以单独撑起一篇论文

审稿人通常会问：

- 为什么提升这么小？
- 为什么 `F1` 变差？
- 这是否说明方法只是在平滑预测，而不是提升真实肿瘤识别？

所以更合理的定位是：

- 保留 `consistency`，但不要单独硬写成主创新
- 让它服务于更大的主线，即“肿瘤专项适配”

## 3. 现在最值得推进的主线

## 推荐主标题

建议最终论文主线收敛为：

`Tumor-aware adaptation of BiomedParse for volumetric lesion segmentation`

对应中文理解：

围绕 `BiomedParse` 做面向肿瘤任务的专项适配，而不是泛化地优化 foundation model。

### 3.1 核心主假设

当前最值得下注的主假设是：

> BiomedParse 在肿瘤任务上的主要瓶颈，不在于文本 prompt 还不够“专业”，而在于肿瘤样本稀疏、小病灶占比高、正负区域极不均衡，且 3D 推理缺乏足够稳定的跨切片约束。只要围绕这些真实失败模式做轻量专项适配，就能在不破坏 foundation model 通用能力的前提下，稳定提升肿瘤分割表现。

### 3.2 推荐的方法结构

最建议的论文结构是“三段式”，但只保留一个真正主贡献：

1. 主贡献：`tumor-aware fine-tuning`
2. 关键辅助：`small lesion / sparse slice reweighting`
3. 配套约束：`lightweight cross-slice consistency`

这样写的好处是：

- 主线清楚
- 各模块都服务于同一个问题
- 审稿人更容易接受“这是一个针对肿瘤场景的轻量适配框架”

而不是一堆互相不够相关的小技巧。

## 4. 具体创新点如何表述

### 4.1 创新点 1：肿瘤专项微调

这是最应该作为第一创新点的内容。

可表述为：

- 从通用 biomedical segmentation foundation model 出发
- 聚焦肿瘤相关类别做参数高效或保守冻结的专项微调
- 尽量保留原始通用知识，同时让模型对肿瘤表型更敏感

审稿价值在于：

- 任务明确
- 临床意义直接
- 与已有基础模型工作形成自然衔接

注意：

- 不建议宣称“提出新的大模型”
- 更适合强调“task-specific adaptation”

### 4.2 创新点 2：小病灶 / 稀疏阳性切片重加权

这是我最建议你尽快补做、也最有机会带来实质增益的一项。

原因：

- 肿瘤分割最常见失败模式之一就是小病灶和 sparse positive slices
- 这类问题比 prompt 改写更接近真实误差来源
- 相比复杂新模块，loss 或 sampling 级别的改造更容易解释，也更符合 `BSPC` 风格

可操作方向包括：

- 对小体积病灶提高 loss 权重
- 对阳性切片占比很低的 volume 做重采样
- 对边界区域或弱对比区域做更高权重

论文里可以把它表述为：

`tumor-aware imbalance handling`

这会比“我们又加了一个 fancy module”更稳。

### 4.3 创新点 3：轻量 cross-slice consistency

这项目前不能单独扛主线，但很适合作为第三点。

正确写法不是：

- 我们提出了一个很强的 3D 一致性方法

而是：

- 在肿瘤专项微调基础上，引入轻量跨切片约束，以缓解 slice-wise prediction jitter

这样更符合当前证据强度，也更不容易被审稿人追着打。

## 5. 当前不建议作为主线的方向

### 5.1 Prompt engineering

定位建议：

- 保留为附加实验
- 用于证明 baseline 选择合理
- 不要作为主方法

### 5.2 Existence detection 校准

这项不是没有价值，而是目前和你要讲的临床场景不完全同频。

如果目标是：

- 筛查
- 开放集检测
- 无病灶病例过滤

那它很重要。

但如果当前主打的是：

- 术前评估
- 放疗勾画
- 已知存在病灶患者的精确分割

那它就不是最核心的矛盾。

因此建议：

- 放入讨论或附加实验
- 不要作为主贡献

### 5.3 Hard negative suppression

这是一个潜力方向，但当前证据还不够。

它的问题不是不重要，而是：

- 需要较清楚地定义哪些结构是 hard negatives
- 需要额外构造数据或监督
- 如果没有扎实对照实验，很容易变成“概念上合理，但实验上没打透”

建议把它作为第二阶段储备方向，而不是当前第一投稿版本的核心。

### 5.4 器官先验与层级文本建模

这些方向看起来都“像论文”，但对当前阶段有两个问题：

- 实现链路会明显变复杂
- 一旦整体增益不大，论文会显得很重但不够值

对于 `BSPC`，更推荐：

- 先用最小可证实创新做出一篇扎实版本
- 后续再扩展到器官先验或层级语义

## 6. 建议的论文题目方向

下面这些题目比“prompt 更好”“foundation model 更强”更稳：

1. Tumor-aware adaptation of BiomedParse for volumetric lesion segmentation
2. Enhancing BiomedParse for tumor segmentation via lesion-aware fine-tuning and cross-slice consistency
3. A lightweight tumor-specific adaptation framework for BiomedParse in volumetric medical image segmentation
4. Improving foundation-model-based tumor segmentation with lesion-aware reweighting and cross-slice regularization

其中我最推荐第 2 或第 3 个，因为：

- 不夸张
- 问题导向明确
- 很符合 `BSPC` 的口味

## 7. 建议的论文贡献写法

如果后续实验能跑出比较稳定的结果，贡献点建议写成三条，不要再多：

1. 我们系统分析了 `BiomedParse` 在肿瘤场景下的迁移行为，发现其主要瓶颈不是 prompt wording，而是小病灶稀疏性与跨切片不稳定性。
2. 我们提出一种轻量的肿瘤专项适配框架，通过肿瘤感知微调与病灶不均衡重加权，提升 foundation model 对肿瘤区域的表征能力。
3. 我们进一步引入轻量 cross-slice consistency 约束，在不显著增加模型复杂度的情况下改善体数据预测稳定性，并在多类肿瘤数据上验证了有效性。

注意这三条的好处：

- 第 1 条是 insight
- 第 2 条是主方法
- 第 3 条是辅助增强

结构非常顺。

## 8. 建议的实验设计

### 8.1 必须回答的核心问题

论文实验必须围绕以下问题展开：

1. 相比原始 `BiomedParse`，肿瘤专项适配是否真的提升了肿瘤分割？
2. 提升主要来自哪一部分：微调、重加权还是 consistency？
3. 对不同肿瘤类型，提升是否一致，还是只对某一类有效？
4. 方法是否主要改善了小病灶、稀疏切片和边界稳定性？

### 8.2 消融实验建议

推荐最小消融矩阵：

1. `Baseline BiomedParse`
2. `Baseline + tumor-aware fine-tuning`
3. `Baseline + tumor-aware fine-tuning + reweighting`
4. `Baseline + tumor-aware fine-tuning + reweighting + consistency`

不要一开始放太多模块，否则：

- 结论会散
- 实验量暴涨
- 审稿人也更难抓住重点

### 8.3 指标解释要提前想好

你现在已经观察到一个很关键的问题：

- 有些方法会提高 `DSC_TP`
- 但 `F1` 下降

论文里必须正面处理这个现象，而不是回避。

建议写法是：

- `F1` 反映病灶实例检出与匹配情况
- `DSC_TP` 更反映命中阳性病灶后的分割重叠质量
- 两者共同表征“检出能力”和“边界质量”

然后在结果讨论里明确区分：

- 哪些方法提升了“找到病灶”的能力
- 哪些方法提升了“分得准”的能力
- 哪些方法只是做了平滑或保守预测

这会让讨论显得非常专业。

## 9. 建议立即补做的三件事

按优先级排序，我建议下一步只做这三件事：

1. 做 `tumor-aware reweighting` 或 `small lesion reweighting`
2. 在当前最稳冻结策略上，把 `reweighting + consistency` 结合起来
3. 按肿瘤类型和病灶大小做 error analysis，证明你的方法确实在解决真实失败模式

这三件事的共同优点是：

- 都服务于同一主线
- 都容易写成完整论文故事
- 都比继续折腾 prompt 更可能产出有效增益

## 10. 当前路线的最终排序

### A. 最推荐，适合冲主线

1. `tumor-aware fine-tuning`
2. `small lesion / sparse slice reweighting`
3. `lightweight cross-slice consistency`

### B. 可以保留为补充或附录

4. `prompt robustness / prompt ensemble`
5. `existence detection calibration`
6. `failure case analysis`

### C. 当前不建议继续投入主线时间

7. `naive ROI coarse-to-fine refinement`
8. `pure post-processing as main method`
9. `single-point prompt wording optimization`

## 11. 当前版本最适合的论文定位

如果现在就从审稿人的角度给一个结论，我会认为你最适合写成这样一篇文章：

这不是一篇“我们又提出了一个通用基础模型”的论文，而是一篇：

- 面向肿瘤场景
- 基于现有 foundation model
- 做轻量而针对性的任务适配
- 用系统实验说明哪些常见直觉无效、哪些真实误差值得修正

这样的定位有几个明显优点：

- 选题不虚
- 方法不贪大
- 证据链容易闭环
- 很符合 `BSPC` 对“有临床意义、方法清楚、实验扎实”的偏好

## 12. 最终建议

把主线正式收敛为：

`tumor-aware adaptation of BiomedParse`

把方法收敛为：

- 保守肿瘤专项微调
- 小病灶 / 稀疏切片重加权
- 轻量 cross-slice consistency

把其他方向的定位收敛为：

- prompt：用于证明不是主矛盾
- 后处理：作为轻量 baseline
- ROI refinement：作为排除项
- existence detection：作为场景相关的补充讨论

如果后续实验能够把这条线的增益做得更稳定，这会比“继续发散找新点子”更有机会形成一篇结构完整、审稿人也更容易接受的 `BSPC` 论文。
