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

> **2026-06-11 统计修正：** 原逐标签脚本对多标签数据中的所有 prompt
> 都计算 Dice，即使该验证文件的 GT 并不包含对应标签。这产生了 396 条
> 结构性无效的 Dice 0，并错误压低 ACDC、TotalSeg、AbdomenAtlas 等结果。
> 修正后仅统计 GT 中真实存在的标签；真实目标存在但模型漏检产生的 133 条
> Dice 0 仍保留。当前权威结果见
> `BiomedParse_runtime/eval_outputs/per_label_survey/PER_LABEL_REPORT.md`。
> 修正后去重 `Dice > 0.85` 的器官/结构为 47 种，数据集-器官组合为
> 83 个；本文后续保留的旧数字仅代表 2026-06-04 当时的未修正统计。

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
| 8 | 补充外部数据集如何接入训练 | `doc/problem_08_external_dataset_integration.md` |

其中最值得优先推进的是问题 1、问题 2、问题 4、问题 5、问题 7 和问题 8。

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

## 9. 2026-06-05/06 补充实验：提高肿瘤 F1

在完成全面评估后，围绕“肿瘤/病灶 F1 低，总是检测不到”的问题继续做了几组实验。目标不是优化边界 Dice，而是先判断是否能提高 lesion-level F1。

### 9.1 外部数据集补充和格式转换

已下载并检查部分外部数据集：

| 数据集 | 本地状态 | 原始格式 | 用途 |
|---|---|---|---|
| Prostate158 | 已下载并转换 | `NIfTI/zip -> npz` | MR 前列腺癌病灶 |
| WORD | 已下载 | `NIfTI/jsonl` | 腹部器官，补 60 器官指标 |
| FLARE22 | 已下载 | `NIfTI/jsonl` | 腹部器官泛化补充 |
| NSCLC-Radiomics | 已下载 | `NIfTI/jsonl` | CT 肺癌 GTV |

其中 Prostate158 已转为项目可训练的 3D `npz`：

```text
dataset/3D_external_npz/Prostate158
```

转换结果：

| split | 病例数 |
|---|---:|
| train | 70 |
| valid/test | 31 |
| 合计 | 101 |

新增文档：

```text
doc/problem_08_external_dataset_integration.md
```

该文档明确了外部数据集接入流程：

```text
外部数据下载
-> NIfTI/DICOM/RTSTRUCT 转项目 npz
-> 标签映射和 prompt 标准化
-> adapter/LoRA/mask decoder 轻量训练
-> preserve set 检查旧任务是否退化
```

当前判断：外部数据集可以作为补充，但不能指望简单混入训练后直接解决低 F1。低 F1 的核心仍然是候选/召回问题。

### 9.2 Prostate158 adapter 微调实验

做了两轮 Prostate158 adapter 实验，均以 MR 前列腺病灶为目标。

第一轮是极小配置，主要验证流程能否跑通：

```text
train-mode: adapters
adapter-rank: 8
image-size: 256
max-slices: 1
steps: 40
```

第二轮提高了训练强度：

```text
train-mode: adapters_mask
adapter-rank: 16
image-size: 320
max-slices: 2
steps: 300
```

第二轮训练正常完成：

```text
train_loss = 1.2502
val_loss = 0.6637
```

评估结果：

| 实验 | 验证集 | 病例数 | baseline F1 | finetuned F1 | 结论 |
|---|---|---:|---:|---:|---|
| adapter r8/256/s1/40 | Prostate158 | 8 | 0.000 | 0.000 | 无提升 |
| adapter r8/256/s1/40 | 原 QIN 前列腺病灶 | 5 | 0.000 | 0.000 | 无提升 |
| adapters_mask r16/320/s2/300 | Prostate158 | 12 | 0.000 | 0.000 | 无提升 |
| adapters_mask r16/320/s2/300 | 原 QIN 前列腺病灶 | 5 | 0.000 | 0.000 | 无提升 |

低阈值诊断也已完成：

```text
threshold = 0
disable_nms = true
Prostate158 12 例
F1 = 0.000
DSC_TP = 0.000
```

这个结果说明失败不是由 objectness 阈值或 NMS 过滤导致的。即使完全放开阈值，模型仍然没有产生有效病灶 mask。

当前结论：

- 不能再继续简单堆 adapter 参数。
- 该问题不是“微调不足”这么简单，而是 BiomedParse 当前文本分割头对前列腺小病灶没有形成有效候选。
- 后续应转向候选生成、检测/中心点/objectness 结构，而不是继续只训练 mask decoder。

### 9.3 CT 肺病灶轻量 proposal 实验

为了绕开 BiomedParse 文本头，尝试了一个轻量 2D U-Net lesion proposal：

```text
训练集：CT_LungLesion
验证集：CT_LungLesions
目标：直接输出 lesion foreground mask，提高 lesion-level F1
```

训练配置：

```text
image-size: 256
batch-size: 8
width: 24
训练文件上限: 2500
正样本 slice 采样比例: 0.75
pos_weight: 8.0
```

第一版训练正常完成：

```text
step 150
loss 从 1.63 降到约 1.21
```

在 CT_LungLesions 验证集 16 例上评估多个阈值：

| threshold | mean F1 | mean DSC_TP | 现象 |
|---:|---:|---:|---|
| 0.20 | 0.000 | 0.000 | 预测体素巨大，假阳性过多 |
| 0.30 | 0.000 | 0.000 | 仍有大量假阳性 |
| 0.40 | 0.000 | 0.000 | 预测体素很少，但未命中 |
| 0.50 | 0.000 | 0.000 | 基本空预测 |

该实验说明普通全图 foreground U-Net 仍然不能解决小病灶 F1。模型在全图类别极不平衡条件下容易出现两种失败：

- 阈值低：到处预测，形成巨大假阳性区域。
- 阈值高：几乎不预测，形成空结果。

当前结论：

```text
不要继续做全图 lesion foreground segmentation。
更可能有效的是 patch/crop 级候选检测：
GT 周围裁剪小块训练 detector
-> 全图滑窗/候选搜索
-> 输出小连通域候选
-> 再交给后续分割模块精修
```

### 9.4 当前对“提高 F1”的判断

截至目前，已经排除或弱化的路线：

| 路线 | 当前证据 | 判断 |
|---|---|---|
| BiomedParse adapter 直接微调 | 两组 Prostate158 实验 F1 仍为 0 | 不作为主线 |
| 降低 objectness/NMS 阈值 | threshold=0 仍 F1=0 | 后处理阈值不是核心 |
| 全图轻量 U-Net foreground | CT 肺病灶 F1 仍为 0 | 不作为主线 |

当前最大可能有效的路线：

```text
patch/crop 级 lesion proposal / detector
-> 以 lesion-level Recall/F1 为主指标
-> 输出候选中心、候选框或小连通域
-> 后续再接 BiomedParse/SAM/MedSAM 精分割
```

下一步建议优先选择 `CT_LungLesions` 或 `CT_LNQ`，不要从前列腺病灶继续硬攻。原因是前列腺病灶在 BiomedParse 和 Prostate158 adapter 上连续全灭，难度最高；肺病灶和淋巴结更适合验证候选检测路线是否有效。

### 9.5 Patch/crop 候选分割实验

2026-06-06 完成四组 patch/crop 训练和全量验证：

| 任务 | 新方法最佳 F1 | BiomedParse F1 | 新方法 DSC_TP | BiomedParse DSC_TP | 判断 |
|---|---:|---:|---:|---:|---|
| CT 肺病灶，crop 160 | 0.0210 | 0.3910 | 0.3759 | 0.7050 | 明显退化，停止 |
| CT 肺病灶，crop 224 | 0.0243 | 0.3910 | 0.3252 | 0.7050 | 明显退化，停止 |
| CT 淋巴结，crop 160 | 0.0176 | 0.2940 | 0.4104 | 0.5760 | 明显退化，停止 |
| MR WMH，FLAIR+T1 | 0.2290 | 0.2540 | 0.6881 | 0.7320 | 混合平均未超过基线 |

进一步按 MRI 模态拆分后，发现混合平均掩盖了 FLAIR 上的正向结果：

| WMH 模态 | 新方法 F1 | BiomedParse F1 | F1 变化 | 新方法 DSC_TP | BiomedParse DSC_TP |
|---|---:|---:|---:|---:|---:|
| FLAIR，17 例 | **0.3541** | 0.3042 | **+0.0499** | **0.7635** | 0.7293 |
| T1，17 例 | 0.1038 | 0.2042 | -0.1003 | 0.6128 | 0.7344 |

因此不能笼统判断 patch 方法完全无效。准确结论是：

- CT 肺病灶和 CT 淋巴结上，该轻量 patch 网络远低于 BiomedParse，应停止。
- WMH FLAIR 上，patch 网络同时提高了 lesion-level F1 和 DSC_TP，是本轮第一个明确超过基线的子任务。
- T1 与 FLAIR 混合训练造成明显负迁移，后续必须按模态拆分。
- FLAIR 预测体素约为 GT 的 11.2 倍，主要剩余问题是假阳性过多，而不是完全检测不到。

下一轮实验只针对 WMH FLAIR，使用 2.5D 相邻切片上下文、增大网络容量，并用 Focal BCE 降低大量简单背景对梯度的支配。验证时联合搜索阈值和最小连通域体积，目标是在保持 `DSC_TP >= 0.75` 的同时继续提高 F1。

### 9.6 WMH FLAIR 2.5D 专项实验

专项训练和 20 组后处理参数搜索已于 2026-06-06 完成。训练使用 153 例 FLAIR 数据、3 张相邻切片输入、宽度 64、batch size 28 和 Focal BCE + Dice loss，共训练 6000 step，峰值显存 7.19 GiB。

最佳配置：

```text
threshold = 0.85
min_voxels = 16
F1 = 0.3667
DSC_TP = 0.8337
```

| 方法 | F1 | DSC_TP | 相对 BiomedParse F1 | 相对 BiomedParse DSC_TP |
|---|---:|---:|---:|---:|
| BiomedParse FLAIR 基线 | 0.3042 | 0.7293 | - | - |
| 第一轮 2D patch | 0.3541 | 0.7635 | +0.0499 | +0.0341 |
| 2.5D FLAIR 专项 | **0.3667** | **0.8337** | **+0.0625** | **+0.1044** |

结果表明，按模态拆分、加入相邻切片上下文并单独控制假阳性，能够同时提高实例检测 F1 和命中实例的分割精度。这是目前问题二中幅度最明确、且 F1 与 DSC_TP 同时改善的方法。最小连通域从 16 提高到 32 后 F1 降至约 0.30，说明 WMH 包含大量真实小病灶，不能采用过强的小连通域过滤。

结果目录：

```text
BiomedParse_runtime/train_outputs/wmh_flair_25d_20260606_105807
BiomedParse_runtime/eval_outputs/wmh_flair_25d_20260606_105807
```

### 9.7 BiomedParse WMH FLAIR 专项微调

为避免独立 2.5D 网络偏离项目主线，进一步在原 BiomedParse 上完成了真正的文本提示专项微调。实验保留原 backbone、语言编码器、文本 prompt 和 3D 推理链路，仅训练 Parse decoder adapter、object-existence 分类器和 mask embedding。

训练配置：

```text
训练集：原 WMH FLAIR 153 例
验证集：原 WMH FLAIR 17 例
文本提示：与原验证集一致
可训练参数：29,760,065，约占模型 7.99%
训练步数：1200
连续切片窗口：4
损失：positive-weighted BCE
```

五档阈值结果：

| 阈值 | 微调后 F1 | F1 变化 | 微调后 DSC_TP | DSC_TP 变化 |
|---:|---:|---:|---:|---:|
| 0.30 | 0.2103 | -0.0939 | 0.7018 | -0.0275 |
| 0.40 | **0.2180** | **-0.0862** | 0.7025 | -0.0268 |
| 0.50 | 0.2109 | -0.0933 | 0.7026 | -0.0268 |
| 0.60 | 0.2171 | -0.0871 | **0.7540** | **+0.0247** |
| 0.70 | 0.2157 | -0.0885 | 0.7025 | -0.0268 |

结论：

- 该实验确实使用了 BiomedParse 和文本提示，但没有提高 lesion-level F1。
- 阈值 0.60 时 DSC_TP 有所提高，说明微调能改善部分已命中病灶的边界。
- 17 例中最多仅 2 例 F1 改善，14 至 15 例退化，不能采用该权重。
- 仅靠 decoder adapter、mask embedding 和正样本加权 BCE，不能把独立 2.5D 网络的收益迁移到 Parse。
- 下一步若继续改 Parse，必须增加显式实例中心/objectness 或候选融合结构，而不是继续调整 adapter 参数和阈值。

结果目录：

```text
BiomedParse_runtime/train_outputs/wmh_flair_parse_20260606_113744
BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse_20260606_113744
```

### 9.8 冻结 Parse 的文本引导候选融合

由于直接微调 Parse decoder 导致 F1 明显退化，下一步不再改动预训练权重，而是冻结原始 BiomedParse，用其文本分割结果为 2.5D FLAIR 候选提供空间支持。

流程：

```text
文本提示
-> 原始 BiomedParse
-> 文本相关空间支持区域

FLAIR 三相邻切片
-> 2.5D 候选概率图

低阈值候选 + Parse 空间支持
-> 过滤无文本目标支持的假阳性
-> 保留高置信候选以补回 Parse 漏检
-> 最终 3D 实例分割
```

为了避免在同一批病例上调参并汇报，按采集中心划分：

| 划分 | 中心 | 病例数 | 用途 |
|---|---|---:|---|
| 参数选择集 | Amsterdam + Singapore | 9 | 选择融合规则 |
| 留出测试集 | Utrecht | 8 | 不参与参数选择 |

选出的融合参数：

```text
candidate low threshold = 0.55
candidate high threshold = 0.90
minimum component voxels = 8
Parse support dilation = 1
minimum Parse support ratio = 0.01
```

结果：

| 数据划分 | 方法 | F1 | DSC_TP |
|---|---|---:|---:|
| 参数选择集 | 原始 Parse | 0.3583 | 0.7966 |
| 参数选择集 | 融合 | **0.4741** | **0.8400** |
| 留出 Utrecht | 原始 Parse | 0.2360 | 0.6521 |
| 留出 Utrecht | 2.5D 候选单独使用 | 0.2795 | 0.8323 |
| 留出 Utrecht | Parse + 候选融合 | **0.3045** | **0.8451** |

留出测试集上的变化：

```text
F1:     0.2360 -> 0.3045，+0.0685
DSC_TP: 0.6521 -> 0.8451，+0.1931
```

结论：

- 这是当前第一条在保留 BiomedParse 文本提示链路的前提下，同时提高 F1 和 DSC_TP 的方案。
- 融合结果高于原始 Parse，也高于 2.5D 候选模型单独使用，说明两个模型存在真实互补，而不是简单替换 Parse。
- 该方法不修改 Parse 权重，降低了旧器官能力退化的风险。
- Utrecht 32 仍出现明显 F1 退化，后续需要加入病例级回退或候选数量异常检测，避免融合在少数病例上劣于原始 Parse。

结果目录：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/wmh_flair_parse_candidate_fusion
```

### 9.9 固定融合规则的跨数据集零调参验证

将 WMH FLAIR 上选出的融合参数原样迁移到 CT 肺病灶和 CT 淋巴结，不在 CT 验证集上重新调参，以检验方法是否具备直接跨任务通用性。

| 任务 | 留出集病例数 | Parse F1 | 融合 F1 | F1 变化 | Parse DSC_TP | 融合 DSC_TP |
|---|---:|---:|---:|---:|---:|---:|
| WMH FLAIR | 8 | 0.2360 | 0.3045 | **+0.0685** | 0.6521 | **0.8451** |
| CT 淋巴结 | 11 | 0.2853 | 0.0737 | **-0.2115** | 0.5311 | 0.3713 |
| CT 肺病灶 | 8 | 0.5843 | 0.0574 | **-0.5269** | 0.7300 | 0.5560 |

结论：

- 固定融合规则不是跨病种通用方法，目前只能认定为 WMH FLAIR 专项有效。
- 失败的主要原因不是 Parse，而是 CT 专项候选模型本身的 F1 极低；弱专家参与融合后覆盖了更强的 Parse 输出。
- “文本 Parse 空间支持 + 固定阈值候选融合”属于工程组合，本身不足以作为论文核心创新。
- 下一步不能继续手工为每个数据集调整阈值，而应学习“何时启用专家、启用哪个专家、融合后是否可能退化”。

跨数据集结果目录：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/cross_dataset_parse_candidate_fusion
```

### 9.10 下一论文方向：不确定性感知的保守专家路由

拟将当前专项融合升级为统一方法：

```text
文本提示 + 医学影像
-> 冻结的 BiomedParse 通用专家
-> 模态/病种专项候选专家
-> 不确定性与一致性特征
-> 学习型路由器
-> 保守残差融合
-> 风险过高时回退到原始 Parse
```

核心问题不再是“如何把两个 mask 合起来”，而是：

> 在没有测试标签的情况下，如何预测专项专家是否能改善当前病例，并在不能确认改善时保证回退到基础模型？

候选创新点：

1. **文本条件专家可靠性估计**：利用 Parse objectness、候选置信度、两者空间支持率、实例数量差异和文本-视觉一致性预测专家可靠性。
2. **保守残差融合**：专项专家只能添加或修正高置信残差，不能无条件覆盖 Parse；加入相对基线的退化惩罚。
3. **风险控制回退**：当预测收益低于阈值时直接输出 Parse，目标是减少跨任务负迁移。
4. **跨病种专家路由**：同一框架覆盖 MRI WMH、CT 肺病灶和 CT 淋巴结，而不是每个数据集手工设定融合参数。

论文成立条件：

- 至少两个不同模态或病种的留出测试集 F1 提升。
- 与 Parse、专项专家、固定融合、无回退路由进行完整消融。
- 报告平均提升之外的病例退化率和最坏退化，证明安全回退确实有效。
- 当前阶段只是方法定义和原型起点，尚不能宣称已形成可投稿结果。

### 9.11 不确定性感知保守专家路由原型

已实现第一版任务无关路由器。路由器不读取数据集名称、文件名、模态标签或测试标签，只使用推理阶段可获得的统计量：

```text
Parse 预测体积与实例数
候选预测体积与实例数
候选/Parse 体积比例
候选被 Parse 支持的比例
Parse 被候选覆盖的比例
两者 mask IoU
候选概率均值、P95、高置信体素比例与熵
```

路由目标不是直接预测分割 mask，而是预测：

```text
gain(x) = F1(expert_fusion, x) - F1(Parse, x)
```

使用校准集 bootstrap 重采样训练 500 个增益回归器，取预测增益的 5% 下分位数：

```text
lower_gain(x) = Quantile_0.05({gain_b(x)})

if lower_gain(x) > 0:
    使用专项专家融合结果
else:
    回退原始 Parse
```

这使路由条件从“预测平均会变好”变成“在模型不确定性下仍有较高把握变好”。

三任务联合留出结果：

| 方法 | 留出平均 F1 | 相对 Parse | DSC_TP 变化 | 退化病例 |
|---|---:|---:|---:|---:|
| 原始 Parse | 0.3593 | - | - | 0 |
| 始终使用专家融合 | 0.1373 | -0.2220 | 明显下降 | 多 |
| 单点增益路由 | 0.3722 | +0.0129 | +0.0584 | 2 |
| **Bootstrap 保守路由** | **0.3735** | **+0.0142** | **+0.0198** | **1** |
| Oracle 路由上限 | 0.3928 | +0.0336 | - | 0 |

分任务结果：

| 留出任务 | Parse F1 | 保守路由 F1 | F1 变化 | 专家启用数 | 退化数 |
|---|---:|---:|---:|---:|---:|
| WMH FLAIR，8例 | 0.2360 | **0.2841** | **+0.0481** | 5 | 1 |
| CT 肺病灶，8例 | 0.5843 | **0.5843** | 0 | 0 | 0 |
| CT 淋巴结，11例 | 0.2853 | **0.2853** | 0 | 0 | 0 |

当前意义：

- 路由器成功识别并拒绝了两个整体性能很差的 CT 专家，避免固定融合造成的大幅退化。
- 在不使用任务身份的情况下，保留了 WMH 的主要增益。
- 当前总体提升只有 0.0142，仍不足以形成强论文结果。
- Oracle 上限仅为 +0.0336，说明当前瓶颈主要是 CT 专家能力不足，而不是路由器本身。

与已有工作的区别和风险：

- SegMoTE 等工作已经研究动态医学分割专家，因此“MoE”本身不是创新。
- 多站点个性化 MoE 已研究样本级专家组合，因此“根据样本选专家”也不是创新。
- 可进一步主张的差异是“相对文本基础模型的增益建模 + bootstrap 下置信界 + 拒绝专家/安全回退”，重点指标应是负迁移率和最坏病例退化。
- 若后续不能在至少两个任务上取得正增益，该方法只能作为 WMH 专项安全路由，不能作为论文核心。

原型结果：

```text
BiomedParse_runtime/eval_outputs/tumor_f1_research/conservative_expert_router
```

### 9.12 CT 专项专家增强复验

为排除早期 CT 候选模型只是容量和训练强度不足，进一步将肺病灶和淋巴结专家升级到与 WMH 成功实验相近的配置：

```text
3 张相邻切片输入
网络宽度 64
crop size 192
训练 6000 step
Focal BCE + Dice
```

最佳结果：

| CT 专项专家 | 最佳阈值 | F1 | DSC_TP |
|---|---:|---:|---:|
| CT 肺病灶 2.5D | 0.85 | 0.0141 | 0.0974 |
| CT 淋巴结 2.5D | 0.75 | 0.0190 | 0.4306 |

结论：

- 增大模型、加入相邻切片并延长训练仍未改善 CT 实例 F1。
- 早期失败不能简单归因于显存限制或模型容量不足。
- 当前 patch 语义分割目标会生成大量粘连假阳性，不适合作为 CT 多实例专家。
- 下一版 CT 专家应改为显式中心点/框检测或实例 embedding，而不是继续扩展 foreground U-Net。

## 10. 2026-06-05/06 补充实验：Parse 与 SAM/MedSAM 联调

在直接微调和轻量 proposal 实验之外，进一步验证了“BiomedParse 文本粗分割 + SAM 类模型精修”的粗到细联调路线。该实验对应项目书中“文本信息引导目标识别 + 视觉提示模型参与分割”的技术表述，目标是判断是否可以通过 SAM 类模型把接近达标或低 Dice 的器官/肿瘤分割结果进一步提升。

### 10.1 实验流程

当前实现了三条联调链路：

```text
链路 A：BiomedParse -> Parse mask -> 连通域/box -> SAM3
链路 B：BiomedParse -> Parse mask -> 单 slice 合并 box -> MedSAM
链路 C：BiomedParse -> Parse mask -> 正负点/box+点 -> MedSAM
```

其中链路 A 最初采用 ROI crop 方式降低 SAM3 显存，即先根据 Parse mask 生成框，再裁剪 ROI 后送入 SAM3。后续根据实际观察，将 ROI 放回原图大小进行可视化和评估。

链路 B/C 是根据后续讨论新增的 MedSAM 方案：

```text
原始 3D npz
-> BiomedParse 文本粗分割
-> 每个 slice/类别将 Parse 粗 mask 合并为一个 box
-> 原图切片 + box/points 送入 MedSAM
-> 输出最终 mask 和 Dice
```

该版本不再分层、不裁剪 ROI、不按连通域拆多个框，目的是尽量贴近医生交互场景：系统先自动给出粗分割和建议框，医生也可以手动调整框或点后再触发 MedSAM。

### 10.2 工程实现

当前已实现的脚本和输出路径如下：

| 功能 | 脚本/目录 |
|---|---|
| Parse + SAM3 单病例推理 | `/media/data2/wujingming/sam3/scripts/auto_parse_sam3_3d.py` |
| Parse + SAM3 低 Dice 批量测试 | `/media/data2/wujingming/sam3/scripts/run_parse_sam3_low_dice_batch.py` |
| Parse + MedSAM 单病例推理 | `/media/data2/wujingming/sam3/scripts/auto_parse_medsam_3d.py` |
| MedCLIP-SAMv2 适配 npz 测试 | `/media/data2/wujingming/sam3/scripts/run_medclipsamv2_npz.py` |
| Parse/SAM/MedSAM 可视化 | `/media/data2/wujingming/sam3/scripts/visualize_parse_sam3_pipeline.py` |
| SAM3 批量结果 | `/media/data2/wujingming/sam3/outputs/parse_sam3_*` |
| MedSAM 批量结果 | `/media/data2/wujingming/sam3/outputs/parse_medsam_*` |
| 可视化结果 | `/media/data2/wujingming/sam3/outputs/visualizations/` |

显存方面采用 lazy loading：

```text
加载 BiomedParse
-> 完成粗分割
-> unload BiomedParse + empty_cache
-> 加载 SAM3 或 MedSAM
-> 完成精修
```

SAM3 还额外修改了 RoPE 相关源码，使其支持低于原始 1008 的输入分辨率，当前默认按 512 分辨率推理，以降低显存占用。

### 10.3 Parse + SAM3 批量实验结果

针对 `Dice < 0.9` 的病例做了三组测试：

| 批次 | 病例数 | 选择范围 | 提升 | 持平 | 下降 | 平均 delta | 最大提升 | 最大下降 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| low dice | 30 | 0.1-0.9，偏低 Dice 难例 | 6 | 12 | 12 | -0.00046 | +0.00658 | -0.01503 |
| mid dice | 20 | 0.5-0.9，中等 Dice 器官/结构 | 1 | 15 | 4 | -0.00146 | +0.00663 | -0.01745 |
| mid dice strict | 13 有效行 | 0.5-0.9，严格接收门限 | 1 | 11 | 1 | -0.00031 | +0.00015 | -0.00415 |

实验观察：

- 极低 Dice 病例中，很多 Parse 粗分割已经定位错误或漏检，SAM3 无法凭空恢复目标。
- 中等 Dice 病例中，SAM3 大多数情况下与 Parse 持平，少数轻微提升，也有少数退化。
- 严格接收门限可以减少退化，但同时也基本消除了提升。
- SAM3 在 2D slice 上逐层处理，缺少 3D 连续性约束；对于肿瘤和小结构，单层 box 提示不稳定。

结论：

```text
Parse -> box -> SAM3 可以作为粗到细工程链路展示，
但当前不能稳定提高 Dice，也不能直接补齐 60 器官指标。
```

### 10.4 MedCLIP-SAMv2 对照实验

同时检查了已有的 `MedCLIP-SAMv2` 项目。该项目流程不是 CLIP 直接给框，而是：

```text
BiomedCLIP + M2IB
-> saliency heatmap
-> postprocess 得到 coarse mask
-> coarse mask 转 box/point
-> SAM 分割
```

已将我们的 3D npz 切片导出为该项目可读取的 2D PNG，并在两个病例上测试：

| 病例 | prompt | coarse Dice | SAM boxes Dice | SAM both Dice |
|---|---|---:|---:|---:|
| CT_GTVpNCCT_segrap_0100 | head-neck cancer | 0.0814 | 0.0688 | 0.0710 |
| MR_BraTS-T1c_bratsgli_0559 | brain tumor FLAIR hyperintensity | 0.1441 | 0.0630 | 未继续作为主线 |

该结果说明 MedCLIP-SAMv2 的主要瓶颈在 CLIP saliency/coarse mask 定位不准。coarse mask 本身 Dice 很低，SAM 只是沿着错误区域继续分割。因此该路线暂不作为当前主线。

### 10.5 Parse + MedSAM 实验结果

随后改为 MedSAM，采用：

```text
原图切片 + Parse 粗分割生成的 box/points -> MedSAM
```

先测试 box prompt：

| 病例 | 目标 | Parse Dice | MedSAM Dice | delta |
|---|---|---:|---:|---:|
| CT_AMOS_amos_0079 | prostate/uterus | 0.4830 | 0.4640 | -0.0190 |
| CT_AMOS_amos_0364 | bladder | 0.4140 | 0.4543 | +0.0404 |
| MR_ProstateT2_NCI-Prostate3T-01-0018 | prostate | 0.8794 | 0.8066 | -0.0728 |

box prompt 的特点是：在 Parse 明显偏小的 CT 膀胱病例上可以扩出一部分目标，Dice 有提升；但在高质量 Parse 病例上容易过度替换，导致明显退化。

进一步测试 points prompt：

| 病例 | 目标 | Parse Dice | MedSAM Dice | delta |
|---|---|---:|---:|---:|
| CT_AMOS_amos_0079 | prostate/uterus | 0.4881 | 0.3714 | -0.1166 |
| CT_AMOS_amos_0364 | bladder | 0.4467 | 0.4467 | +0.0000 |
| MR_ProstateT2_NCI-Prostate3T-01-0018 | prostate | 0.8794 | 0.8706 | -0.0087 |

points prompt 的特点是更保守。对高 Dice 的 MR 前列腺，退化从 box 模式的 `-0.0728` 缩小到 `-0.0087`；但它没有带来明显提升。

最后测试 box + points：

| 病例 | 目标 | Parse Dice | MedSAM Dice | delta |
|---|---|---:|---:|---:|
| CT_AMOS_amos_0079 | prostate/uterus | 0.4860 | 0.1860 | -0.2999 |
| CT_AMOS_amos_0364 | bladder | 0.4564 | 0.3580 | -0.0984 |
| MR_ProstateT2_NCI-Prostate3T-01-0018 | prostate | 0.8792 | 0.8087 | -0.0705 |

box + points 在当前三例上表现最差，说明简单叠加提示并不会自然提升效果，点的采样策略和负点位置需要进一步设计。

### 10.6 可视化结果

已生成 Parse 中间结果和 SAM/MedSAM 最终结果可视化。每张图包含：

```text
原图 | GT | Parse 中间结果 | SAM/MedSAM 结果 | Final | Parse 叠加 | Final 叠加 | 对比图
```

主要目录：

| 内容 | 路径 |
|---|---|
| SAM3 代表病例可视化 | `/media/data2/wujingming/sam3/outputs/visualizations/parse_sam3/` |
| SAM3 从低 Dice 到 0.9 分段可视化 | `/media/data2/wujingming/sam3/outputs/visualizations/parse_sam3_dice_bins/` |
| MedSAM box 可视化 | `/media/data2/wujingming/sam3/outputs/visualizations/parse_medsam/` |
| MedSAM points 可视化 | `/media/data2/wujingming/sam3/outputs/visualizations/parse_medsam_points/` |
| MedSAM box+points 可视化 | `/media/data2/wujingming/sam3/outputs/visualizations/parse_medsam_both/` |

当前共生成 22 张流程可视化图，可以用于展示 Parse 粗分割和 SAM/MedSAM 精修前后的差异。

### 10.7 阶段判断

当前实验支持以下判断：

1. **全自动 Parse + SAM 精修暂不能稳定提升 Dice。** SAM3、MedSAM 都存在少量提升但总体不稳定的问题。
2. **低 Dice 病例的核心瓶颈是 Parse 粗定位。** 如果粗 mask 已经偏离目标，SAM 类模型无法自动恢复。
3. **高 Dice 病例不应强制替换。** 高质量 Parse mask 经过 box-only MedSAM 后可能明显退化。
4. **MedSAM 比 SAM3 更适合作为医学交互式精修模块。** 但应作为医生确认/修正工具，而不是无条件自动替换模块。
5. **医生手动画框/点选是合理方向。** 项目书没有明确要求必须全自动分割，方向二更强调文本引导、智能分割和临床应用闭环。系统可设计为“自动粗分割 + 医生交互式修正 + 最终确认保存”的人机协同模式。

建议后续将系统定位为：

```text
报告/文本提示
-> BiomedParse 自动粗分割
-> 系统生成建议框和候选 mask
-> 医生手动调整框/添加正负点
-> MedSAM 精修
-> 医生确认并保存最终分割
```

该定位比纯全自动更稳，也更贴近临床实际，因为肿瘤边界和小器官本身通常需要医生确认。

## 11. 阶段结论

本阶段已经完成了 BiomedParse 在项目方向二上的一次较系统摸底。结论是：

1. BiomedParse 对部分大器官和常见结构表现较好，已经有 35 种去重器官/结构达到 `Dice > 0.85`。
2. 单独依赖 BiomedParse 直接文本分割，目前不能满足 60 种器官达标的项目指标。
3. 多标签 3D 病例 OOM 已通过 `prompt-chunk=2` 完成补跑，当前逐标签报告中未知器官已经清零。
4. 肿瘤方向不能只做边界精修，应先解决漏检和召回；近期实验进一步说明，简单 adapter 和全图 foreground 分割均不能直接解决低 F1。
5. BiomedParse + SAM3 有研究空间，但必须包装为“临床文本驱动的 3D 粗到细分割闭环”，不能只是工程串联。
6. 下一阶段应围绕指标驱动路由、肿瘤候选检测、SAM3 精修和 CT/MRI 文本门控融合推进。

## 12. 参考依据

- BiomedParse: https://github.com/microsoft/BiomedParse
- BiomedParse 官方介绍: https://www.microsoft.com/en-us/research/blog/biomedparse-a-foundation-model-for-smarter-all-in-one-biomedical-image-analysis/
- SAM3: https://ai.meta.com/research/publications/sam-3-segment-anything-with-concepts/
- MedSAM: https://www.nature.com/articles/s41467-024-44824-z
- SAM-Med3D: https://arxiv.org/abs/2310.15161
- nnU-Net: https://www.nature.com/articles/s41592-020-01008-z
- TotalSegmentator: https://pubs.rsna.org/doi/10.1148/ryai.230024
- MONAI sliding window inference: https://monai.readthedocs.io/en/1.1.0/inferers.html
- clDice: https://arxiv.org/abs/2003.07311
