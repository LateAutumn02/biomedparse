# 方向 2：Small Lesion / Sparse Positive Slice Reweighting

目标：专门解决肿瘤任务中最常见、也最容易被通用 foundation model 忽略的问题：

- 小病灶占比低
- 阳性体素极少
- 真正含肿瘤的切片很少
- 大量背景会把训练信号淹没

这个方向很适合做成论文中的核心技术点，因为它：

- 贴近真实误差来源
- 容易解释
- 更可能带来稳定收益
- 比起花哨模块，更符合医学图像论文的审稿口味

## 1. 什么叫 sparse positive slices

在一个 3D volume 里，肿瘤通常只出现在少数几张切片上。

例如：

- 一例 CT 有 120 张切片
- 肿瘤只出现在其中 6 张

那就是：

- 6 张阳性切片
- 114 张阴性切片

这会导致训练时模型大部分时间都在看“没有肿瘤”的数据，于是容易学成：

- 保守预测背景
- 小病灶不敢报
- 对稀疏病灶召回不足

所以 reweighting 的核心逻辑非常简单：

把那些真正带有肿瘤信息的样本、切片或区域，在训练中赋予更高权重。

## 2. 最近论文给出的启发

### 2.1 小目标 / 小病灶分割综述

- 论文：`Automatic Medical Image Segmentation of Small Target: A Benchmark and Review`
- 来源：IEEE Reviews in Biomedical Engineering, 2024
- 链接：https://pubmed.ncbi.nlm.nih.gov/38809720/

启发：

- small target segmentation 是独立难题，不是普通分割的轻微变体
- 主要困难包括类不平衡、尺寸不平衡、边界弱和上下文缺失
- 解决思路通常离不开采样、重加权、multi-scale 或 coarse-to-fine

对你的意义：

- 可以直接为“小病灶单独建模是合理的”提供文献依据
- 也支持你把 reweighting 当成论文主线的一部分

### 2.2 Loss function survey for medical segmentation

- 论文：`A Survey of Loss Functions for Semantic Segmentation`
- 来源：2024 更新版综述
- 链接：https://arxiv.org/abs/2006.14822

启发：

- 不平衡问题经常需要通过 loss 设计来解决
- Dice、Tversky、Focal、Top-k、Boundary-aware loss 都各有适用场景
- 小目标任务上，单一 loss 往往不够，需要针对具体偏差做任务感知加权

对你的意义：

- 你不一定非要发明新 loss
- 完全可以把创新写成“tumor-aware reweighting recipe”

### 2.3 小目标医学分割 benchmark 论文

- 论文：`Automatic Medical Image Segmentation of Small Target: Methods and Evaluation`
- 来源：相关 benchmark / review 体系，2024
- 链接：https://ieeexplore.ieee.org/document/10517132

启发：

- small target 上最常见的收益点，不是更大网络，而是更好的训练信号分配
- 数据不平衡处理常常决定上限

对你的意义：

- 这很贴合你现在的系统条件
- 你更应该先补训练分配策略，而不是上更重模块

### 2.4 lesion-aware SAM / lesion segmentation papers

- 论文：`LeSAM: Adapt Segment Anything Model for Medical Lesion Segmentation`
- 来源：arXiv, 2024
- 链接：https://arxiv.org/abs/2401.16468

启发：

- lesion segmentation 难点集中在病灶小、边界模糊和正负不均衡
- 通用预训练能力本身不能自动解决 lesion-specific imbalance

对你的意义：

- 进一步支持“病灶级重加权是合理问题，不是拍脑袋加 trick”

### 2.5 Data-aware fine-tuning

- 论文：`DAFT: A Data-Aware Fine-Tuning Recipe for Medical Image Segmentation Foundation Models`
- 来源：OpenReview, 2025
- 链接：https://openreview.net/forum?id=YDYO5s3lWV

启发：

- 数据配方和训练采样本身就会决定 foundation model 微调效果
- 不同任务上，不平衡处理往往比结构堆叠更重要

对你的意义：

- 你可以理直气壮地把 reweighting 当成方法主体之一

## 3. 这个方向可以拆成哪几类做法

## 方案 A：sample-level reweighting

定义：

- 给不同 volume 分配不同训练权重

可按什么加权：

- 病灶总体积越小，权重越高
- 阳性切片比例越低，权重越高
- 历史表现越差的 case，权重越高

优点：

- 实现最简单
- 不改模型
- 很适合作为第一版

缺点：

- 粒度比较粗

## 方案 B：slice-level reweighting

定义：

- 在一个 volume 内，对不同切片赋不同权重

可按什么加权：

- 含肿瘤切片权重更高
- 肿瘤面积较小的切片权重更高
- 边界切片权重更高

优点：

- 很贴合 `sparse positive slice` 这个问题
- 直接作用在你当前的 2.5D / slice-based 训练链路上

缺点：

- 需要在 dataloader 或 loss 里传递 slice weight

## 方案 C：pixel / voxel-level reweighting

定义：

- 在 loss 层面对不同像素或体素赋权

可按什么加权：

- tumor voxels 权重大于 background
- small connected component 区域权重更高
- boundary band 权重更高

优点：

- 最直接
- 对分割 loss 非常自然

缺点：

- 太激进时可能带来噪声放大

## 方案 D：hard-example mining

定义：

- 更关注困难样本，而不是平均训练

实现方式：

- 维护历史 loss
- 对困难 case 提高采样概率
- 对漏检病灶较多的样本重复训练

优点：

- 可能显著提升长尾 case

缺点：

- 训练流程更复杂
- 需要稳定记录样本级统计

## 方案 E：curriculum / staged reweighting

定义：

- 训练早期别太偏激，后期再提高对小病灶的关注度

做法：

1. 前期先学稳定基础表示
2. 中后期再逐步提高 lesion-aware 权重

优点：

- 更稳定
- 比一上来强加大权重更安全

缺点：

- 需要多试几个 schedule

## 4. 我最建议你先试的 6 种具体版本

### v1. Positive-slice boost

做法：

- 含肿瘤切片 loss 乘以更大权重
- 非肿瘤切片权重保持 1

这是最应该先做的一版，因为：

- 最贴合你当前问题
- 实现简单
- 很容易解释

### v2. Small-lesion inverse-size weighting

做法：

- 按病灶面积或体积的反比设置权重
- 病灶越小，权重越高

注意：

- 建议做截断，避免极小病灶权重过大

### v3. Boundary-slice boost

做法：

- 对肿瘤出现和消失附近的边界切片提高权重

动机：

- 这些切片最容易漏
- 也最影响 3D 连续性

### v4. Positive-volume resampling

做法：

- 对阳性切片比例低的 volume 提高采样概率

这版更适合作为 dataloader 级策略。

### v5. Hybrid weighting

做法：

- volume-level 和 slice-level 同时做

例如：

- 稀疏阳性 volume 更常被抽到
- 抽到后，阳性切片和小病灶切片再额外加权

这版很有希望成为最终方法的一部分。

### v6. Scheduled weighting

做法：

- 前几 epoch 权重较弱
- 后几 epoch 逐步增强 lesion-aware weighting

这版的价值在于：

- 兼顾稳定性和专项性

## 5. 在你当前项目里，最优先的实现顺序

### 第一优先级

- `positive-slice boost`

原因：

- 和当前 slice-based 训练最匹配
- 工程代价最低
- 理论上最对症

### 第二优先级

- `small-lesion inverse-size weighting`

原因：

- 能直接补小病灶问题
- 很可能是最有论文价值的那个点

### 第三优先级

- `hybrid weighting`

原因：

- 如果前两者分别有效，组合版最可能成为最终投稿版本

## 6. 最小实验矩阵

建议不要一口气试太多，先做下面这个最小矩阵：

1. `baseline fine-tuning`
2. `+ positive-slice boost`
3. `+ inverse-size weighting`
4. `+ hybrid weighting`
5. `+ hybrid weighting + consistency`

## 7. 评估时一定要额外看什么

除了平均 `F1` 和 `DSC_TP`，建议额外做：

- 按病灶体积分层
- 按阳性切片数量分层
- 按肿瘤类别分层
- 按是否边界模糊分层

因为这个方向的价值，恰恰在于：

它不一定让所有 case 都涨很多，但应该让“小、稀疏、难”的 case 明显更受益。

## 8. 这个方向最可能踩的坑

### 坑 1

权重过大，导致假阳性增加。

### 坑 2

只提升召回，不提升边界质量。

### 坑 3

不同肿瘤任务之间最优权重不一致。

### 坑 4

非常小的病灶标签本身更 noisy，过强加权会把噪声也放大。

所以建议：

- 所有权重都做裁剪
- 所有策略都先从温和版开始

## 9. 当前推荐结论

如果三条方向里只能优先押一个最可能带来明显收益的技术点，我会押这个方向。

一句话版：

`small lesion / sparse positive slice reweighting` 很可能是把你的论文从“想法合理”推进到“结果也站得住”的关键。

## 10. 参考文献入口

1. Small target benchmark/review: https://pubmed.ncbi.nlm.nih.gov/38809720/
2. IEEE entry: https://ieeexplore.ieee.org/document/10517132
3. Loss function survey: https://arxiv.org/abs/2006.14822
4. LeSAM: https://arxiv.org/abs/2401.16468
5. DAFT: https://openreview.net/forum?id=YDYO5s3lWV
