# 组会汇报报告：BiomedParse 项目方向二阶段进展

汇报日期：2026-06-04

## 1. 本阶段目标

本阶段围绕辽宁省科技计划项目可行性研究报告中的方向二展开，重点判断 BiomedParse 是否可以作为方向二的软件基础模型，并验证其对项目结项指标的支撑能力。

方向二的核心要求可以概括为：

- 利用医学文本信息引导分割目标识别。
- 支持 CT/MRI 等医学影像的器官、组织和肿瘤分割。
- 结项指标关注分割准确率，其中器官/结构目标需要达到 `Dice > 0.85`，肿瘤目标需要达到约 `Dice/DSC_TP > 0.75`。

因此，本阶段不是只看 BiomedParse 的整体平均分，而是重点拆解到逐器官、逐肿瘤、逐数据集的证据来源。

## 2. 已完成工作

### 2.1 全面测试结果整理

已经对 `BiomedParse_runtime/eval_outputs/full_survey` 和后续 `per_label_survey` 结果进行了整理，并生成逐标签报告：

```text
BiomedParse_runtime/eval_outputs/per_label_survey/PER_LABEL_REPORT.md
```

当前报告已经将原始英文标签映射到统一器官名称，并区分三类结果：

- 已达标器官/结构。
- 已评估但未达标器官/结构。
- 仍未完成逐标签补跑、准确率未知的器官/结构。

### 2.2 逐器官指标统计

截至 `prompt-chunk=2` 低显存补跑完成后，逐标签报告中的主要结论如下：

| 指标 | 数量 |
|---|---:|
| 去重后 `平均 Dice > 0.85` 的器官/结构 | 35 种 |
| 去重后已完成评估但 `平均 Dice <= 0.85` 的器官/结构 | 81 种 |
| 去重后 `平均 Dice >= 0.75` 的器官/结构 | 74 种 |
| 数据集-器官组合中 `平均 Dice > 0.85` | 62 个 |
| 数据集-器官组合中 `平均 Dice >= 0.75` | 129 个 |
| `DSC_TP >= 0.75` 的肿瘤/实例分割组 | 18 个 |
| 尚未完成逐标签补跑的多标签语义病例 | 0 例 |
| 分割准确度仍未知的器官/结构名称 | 0 个 |

目前直接按“器官去重、最佳数据集证据、Dice > 0.85”的口径统计，只有 35 种器官/结构达标，距离 60 种器官/结构仍有 25 种差距。

### 2.3 达标器官示例

当前已经达到 `Dice > 0.85` 的典型器官包括：

| 器官/结构 | 最佳证据数据集 | 平均 Dice |
|---|---|---:|
| 右肺 | CT_LungMasks | 0.9780 |
| 肝脏 | CT_AbdomenAtlas | 0.9764 |
| 左肺 | CT_TCIA-LCTSC | 0.9703 |
| 脾脏 | CT_AMOS | 0.9687 |
| 主动脉 | CT_AMOS | 0.9474 |
| 前列腺 | MR_ProstateT2 | 0.9445 |
| 左心室 | US_Cardiac | 0.9362 |
| 气道树 | CT_AirwayTree | 0.9351 |
| 左/右肾 | MR_CHAOS-T2 | 约 0.92 |
| 比目鱼肌 | US_Low-limb | 0.9193 |
| 腓肠肌内侧头 | US_Low-limb | 0.9106 |
| 心脏 | CT_TCIA-LCTSC | 0.9207 |

这说明 BiomedParse 对大器官、边界清晰器官和部分心肺腹部结构具有较好的可用性。

### 2.4 未达标问题

已完成评估但未达标的目标数量较多，主要集中在以下类型：

- 小器官：腺体、视神经、泪腺、耳蜗等。
- 细长结构：血管、椎间盘、脊柱相关结构。
- 边界不清结构：胰腺、胆囊、肠道、脑肿瘤相关区域。
- 肿瘤/病灶：多类 lesion 的召回和实例级 F1 不稳定。

代表性未达标目标包括：

| 器官/结构 | 最佳证据数据集 | 平均 Dice |
|---|---|---:|
| 胰腺 | CT_AMOS | 0.8450 |
| 颅骨 | CT_TotalSeg | 0.8453 |
| 食管 | CT_AMOS | 0.8335 |
| 脑干 | CT_HaN-Seg | 0.8148 |
| 甲状腺 | CT_TotalSeg | 0.8008 |
| 胆囊 | CT_AbdomenAtlas | 0.7504 |
| 结肠 | CT_TotalSeg | 0.7369 |
| 小肠 | CT_TotalSeg | 0.7307 |
| 强化组织 | MR_BraTS-T1c | 0.7141 |
| 非强化肿瘤核心 | MR_BraTS-T1c | 0.5253 |

这部分结果说明，仅依赖 BiomedParse 直接文本分割，很难直接满足全部 60 种器官达标要求。

## 3. 关于文本提示与框提示的合规性判断

项目书方向二强调文本信息融合、LLM 生成细粒度文本提示，以及 GLIP/SAM 等视觉提示模型参与分割。根据这一表述，项目并没有明确要求“最终只能使用文本提示”，但系统链路需要体现文本驱动。

因此，以下方式较为合规：

```text
病理/影像报告
-> LLM 提取目标器官/肿瘤
-> BiomedParse 文本提示粗分割
-> 粗分割结果自动生成 box/mask prompt
-> SAM3/SAM2/MedSAM 类模型精分割
```

关键点是：

- 框提示不能由人工逐例手工框选，否则很难说是文本信息融合系统。
- 框提示可以由文本驱动的粗分割结果自动生成。
- 最终软件应保留“报告文本到目标分割”的闭环，而不是退化成单纯交互式框提示分割工具。

## 4. BiomedParse + SAM3 论文可能性判断

公开工作中已经有大量相近方向：

- BiomedParse 已经作为文本提示医学图像解析模型，强调自然语言提示下的检测、识别和分割。
- SAM3 已经支持概念提示分割，能够通过文本、示例、点和框进行开放词汇目标分割。
- MedSAM、SAM-Med3D、MedSAM3、SAM2 医学 3D 分割等工作已经覆盖了 SAM 系列医学适配。
- “粗分割或 coarse mask 作为 SAM prompt 进行精修”也已有类似思路。

因此，简单写成“BiomedParse + SAM3 串联”创新性不足。

更有价值的论文方向应定义为：

```text
基于临床文本驱动的 3D 医学图像粗到细分割框架
```

具体贡献点可以包括：

1. 报告文本到分割目标的结构化抽取。
2. BiomedParse 文本粗分割到 3D box/mask prompt 的自动转换。
3. SAM3/SAM2 记忆机制用于跨切片一致性精修。
4. 面向肿瘤漏检的召回优先提示生成策略。
5. 面向项目验收指标的器官路由和模型组合策略。

## 5. 已形成的问题导向研究文档

当前已经将后续研究方向整理为问题导向文档，统一放在 `doc/` 目录。

| 编号 | 问题 | 文档 |
|---:|---|---|
| 1 | 模型推理显存占用过大 | `doc/problem_01_inference_memory.md` |
| 2 | 肿瘤 F1 低，总是检测不到 | `doc/problem_02_tumor_f1_low.md` |
| 3 | 项目书要求 CT/MRI 结合，当前融合不足 | `doc/problem_03_ct_mri_fusion.md` |
| 4 | 文本 prompt 和真实分割目标不对齐 | `doc/problem_04_prompt_target_alignment.md` |
| 5 | 3D 连续性差和跨切片抖动 | `doc/problem_05_3d_continuity.md` |
| 6 | CT/MRI 融合不是简单拼接，而是文本门控 | `doc/problem_06_text_gated_ct_mri_fusion.md` |
| 7 | 验收指标驱动的器官选择和模型组合 | `doc/problem_07_metric_driven_model_routing.md` |

其中最值得优先推进的是问题 1、问题 2、问题 4、问题 5 和问题 7。

## 6. 低显存推理阶段性结论

BiomedParse 3D 推理 OOM 的主要原因不只是 3D 体数据大，还包括多标签病例的 prompt 数过多。模型内部会按 prompt 数扩展部分图像特征，因此 `CT_TotalSeg`、`MR_totalseg` 等多器官病例更容易 OOM。

已经完成的低显存实验结论：

- 原始多 prompt 模式在 GPU0 空闲约 20GB 时，可以补跑部分 13-15 prompt 的病例。
- 仍有大量 `CT_TotalSeg`、`MR_totalseg`、`CT_totalseg-vertebrae`、`US_Low-limb` 病例 OOM。
- `prompt-chunk=2` 已经将剩余 30 个原始 OOM 多标签病例全部补跑完成。
- 在两个原始多 prompt 可跑通病例上，`prompt-chunk=2` 与原始模式的整体 Dice 差值小于 0.001。
- 补跑后 `missing_multi=0`，逐标签报告中“准确度未知”的器官/结构已经清零。

对照结果如下：

| 病例 | 标签数 | 原始多 prompt DSC | prompt-chunk DSC | 差值 |
|---|---:|---:|---:|---:|
| CT_AMOS_amos_0287 | 15 | 0.8150 | 0.8143 | -0.0007 |
| CT_AbdomenAtlas_BDMAP_00006548 | 13 | 0.9133 | 0.9130 | -0.0003 |

剩余 OOM 补跑结果：

| 数据集/类别 | 成功补跑病例数 |
|---|---:|
| CT_TotalSeg_cardiac | 9 |
| CT_TotalSeg_muscles | 6 |
| CT_TotalSeg_organs | 4 |
| CT_totalseg-vertebrae | 3 |
| MR_totalseg | 4 |
| US_Low-limb | 4 |
| 合计 | 30 |

## 7. 当前主要问题

### 7.1 验收指标仍未满足

当前去重后达标器官只有 35 种，距离 60 种仍有明显差距。即使 `Dice >= 0.75` 的器官达到 74 种，也不能直接等同于 `Dice > 0.85` 达标。

后续必须继续挖掘：

- 接近 0.85 的器官能否通过精修提升到 0.85 以上。
- 是否需要引入专家模型或 SAM3 精修来补位。

### 7.2 肿瘤任务主要是漏检问题

肿瘤/病灶不能只优化边界 Dice。很多病例的问题是模型没有检测到目标，一旦漏检，后续 SAM 精修没有意义。

后续应优先评价：

- lesion-level Recall。
- lesion-level F1。
- false positives per case。
- DSC_TP。

### 7.3 文本 prompt 不稳定

同一器官在不同数据集、不同英文描述和不同 prompt 下表现差异明显。项目书要求使用 LLM 生成细粒度文本提示，因此必须把 prompt 标准化作为核心模块。

建议使用：

```text
报告文本 -> 结构化 JSON 目标 -> 标准医学标签 -> 多 prompt ensemble -> 分割
```

### 7.4 CT/MRI 融合尚未真正完成

当前全面测试主要是单数据集、单模态评估，不能证明已经实现 CT/MRI 融合。没有同患者配对数据时，不建议强行做像素级融合。

更稳的路线是：

- 先做目标级、模型级、结果级融合。
- 用文本目标控制 CT/MRI 权重。
- 有配对数据后再做配准后双模态输入。

## 8. 下一步计划

### 8.1 固化低显存推理为 OOM fallback

当前剩余 OOM 多标签病例已经全部补跑完成。后续需要把 `prompt-chunk` 固化为工具链中的 OOM fallback：

```text
默认多 prompt 推理
-> OOM 时自动切换 prompt-chunk=4
-> 仍 OOM 时切换 prompt-chunk=2
-> 记录显存、耗时和 Dice 差异
```

目标是确认：

- 低显存模式不作为默认高性能路径。
- OOM 病例自动完成，不再阻塞逐器官统计。
- 后续报告可以稳定复现当前逐标签结果。

### 8.2 建立验收指标驱动路由表

根据当前逐器官结果，建立：

```text
target -> modality -> best_method -> expected_dice -> evidence_dataset
```

把器官分为：

- BiomedParse 直接达标。
- 接近达标，优先 SAM3 精修。
- BiomedParse 明显不达标，需要专家模型补位。
- 未知，优先补测。

### 8.3 开始 BiomedParse 到 SAM3 的粗到细实验

建议选择三类目标：

- 已达标大器官：验证 SAM3 不破坏原结果。
- 接近达标器官：验证是否能从 0.75-0.85 提升到 0.85 以上。
- 肿瘤/病灶：验证召回和边界是否改善。

对比实验：

```text
BiomedParse direct
BiomedParse coarse mask -> auto box -> SAM3
BiomedParse coarse mask -> key slices -> SAM3 memory propagation
```

### 8.4 肿瘤召回优先实验

肿瘤方向建议先做多 prompt 召回和候选框生成，不建议一开始训练大模型。

实验设计：

```text
single prompt
multi prompt union
organ-constrained multi prompt
multi prompt -> SAM3 refinement
```

指标：

```text
lesion recall, lesion F1, DSC_TP, FP/case
```

## 9. 阶段结论

本阶段已经完成了 BiomedParse 在项目方向二上的一次较系统摸底。结论是：

1. BiomedParse 对部分大器官和常见结构表现较好，已经有 35 种去重器官/结构达到 `Dice > 0.85`。
2. 单独依赖 BiomedParse 直接文本分割，目前不能满足 60 种器官达标的项目指标。
3. 多标签 3D 病例 OOM 已通过 `prompt-chunk=2` 完成补跑，当前逐标签报告中未知器官已经清零。
4. 肿瘤方向不能只做边界精修，应先解决漏检和召回。
5. BiomedParse + SAM3 有研究空间，但必须包装为“临床文本驱动的 3D 粗到细分割闭环”，不能只是工程串联。
6. 下一阶段应围绕指标驱动路由、SAM3 精修、肿瘤召回和 CT/MRI 文本门控融合推进。

## 10. 参考依据

- BiomedParse: https://github.com/microsoft/BiomedParse
- BiomedParse 官方介绍: https://www.microsoft.com/en-us/research/blog/biomedparse-a-foundation-model-for-smarter-all-in-one-biomedical-image-analysis/
- SAM3: https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- MedSAM: https://www.nature.com/articles/s41467-024-44824-z
- SAM-Med3D: https://arxiv.org/abs/2310.15161
- nnU-Net: https://www.nature.com/articles/s41592-020-01008-z
- TotalSegmentator: https://pubs.rsna.org/doi/10.1148/ryai.230024
- MONAI sliding window inference: https://monai.readthedocs.io/en/1.1.0/inferers.html
- clDice: https://arxiv.org/abs/2003.07311
