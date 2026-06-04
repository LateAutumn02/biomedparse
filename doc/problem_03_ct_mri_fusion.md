# 问题 3：项目书要求 CT/MRI 结合，当前融合不足

## 结论先行

CT/MRI 融合要谨慎做。没有同患者配对数据时，不要硬做像素级融合。更稳的论文问题是：

```text
如何利用文本目标，在 CT 解剖先验和 MRI 软组织信息之间动态选择或融合分割证据？
```

推荐路线：

1. 工程上先做 **单模态结果融合 / 跨模态粗分割互相提示**。
2. 如果有同患者 CT/MRI，再做 **配准后双模态输入融合**。
3. 数学上做 **文本门控的跨模态融合**，而不是简单 concat。

## 本项目证据

- 项目书方向二明确强调 CT 的解剖结构和 MRI 的软组织对比互补。
- 当前 `full_survey` 和 `per_label_survey` 主要是按单数据集单模态评估，尚不能证明 CT/MRI 融合。
- `organ_unique_summary.tsv` 显示同一器官在 CT 和 MRI 数据集上的表现不同，说明模态差异确实存在。

## 工程方向 A：配准后双模态输入融合

### 方案

如果有同患者 CT/MRI，先做配准，然后做双模态输入或双分支网络。

流程：

```text
CT, MRI
-> intensity normalization
-> rigid/affine/deformable registration
-> dual-channel or dual-branch segmentation
-> compare with CT-only and MRI-only
```

### 论文和工具依据

1. **ANTs / Advanced Normalization Tools**

ANTs 是医学图像配准常用工具，SyN deformable registration 被广泛使用，是工程配准的成熟起点。

依据链接：

- https://stnava.github.io/ANTs/
- ANTs paper: https://pubmed.ncbi.nlm.nih.gov/20851191/

2. **SimpleITK**

SimpleITK 是医学图像处理和配准常用工具，适合工程快速搭建 CT/MRI 配准 pipeline。

依据链接：

- https://simpleitk.org/

3. **nnU-Net multi-channel**

nnU-Net 支持多通道医学图像输入；如果 CT/MRI 已配准，可以用 multi-channel segmentation 作为强基线。

依据链接：

- https://www.nature.com/articles/s41592-020-01008-z

### 项目内实验设计

前提：

- 必须确认是否有同患者 CT/MRI 配对数据。

对比：

```text
CT-only
MRI-only
registered CT+MRI multi-channel
late fusion mask ensemble
```

指标：

```text
Dice, Boundary Dice, Hausdorff, registration_time, failed_registration_rate
```

判定：

- 如果配准后融合 Dice 没有超过最佳单模态，不作为主线。
- 如果只在肿瘤边界提升，可以定位为“肿瘤边界细化”而不是全器官融合。

## 工程方向 B：跨模态粗分割互相提示

### 方案

不强求端到端双模态输入，而是让一个模态的结果作为另一个模态的提示。

```text
CT -> 器官粗分割 -> 器官先验 / box
MRI -> 肿瘤粗分割 -> lesion candidate
CT organ prior + MRI lesion candidate -> SAM3 refinement
```

### 论文和工具依据

1. **Coarse-to-fine medical segmentation**

粗定位后局部高分辨率细化已有 3D 医学分割论文依据。

依据链接：

- https://arxiv.org/abs/1712.00201
- https://arxiv.org/abs/1803.05431

2. **MedSAM / SAM-Med3D prompt refinement**

SAM 系列医学模型证明 box/point/mask prompt 可以作为跨模型传递接口。

依据链接：

- https://www.nature.com/articles/s41467-024-44824-z
- https://arxiv.org/abs/2310.15161

3. **3DSAM-adapter**

3DSAM-adapter 说明把 SAM 从 2D 扩展到 3D 医学 promptable segmentation 是有效研究方向，尤其在肿瘤任务上有实验结果。

依据链接：

- https://arxiv.org/abs/2306.13465

### 项目内实验设计

如果没有配对 CT/MRI：

- 先做同器官跨模态“弱融合”实验：

```text
CT 上学到的器官先验
MRI 上的同器官/肿瘤分割
文本目标控制融合策略
```

如果有配对 CT/MRI：

- 做真正患者级 cross-modal prompt。

对比：

```text
MRI direct tumor segmentation
MRI tumor + CT organ prior
MRI tumor + CT organ prior + SAM3 refinement
```

## 数学方向 A：跨模态一致性约束

### 方案

同一结构在 CT 和 MRI 中应满足配准空间的一致性。

```text
M_ct = f(CT, T)
M_mri = f(MRI, T)
Phi = registration(MRI -> CT)
L_cons = DiceLoss(M_ct, Phi(M_mri))
```

无精配准时做弱一致性：

```text
L_weak = |Volume(M_ct) - Volume(M_mri)|
       + ||Centroid(M_ct) - Phi(Centroid(M_mri))||
```

### 论文依据

- 多模态医学分割常用跨模态一致性和共享语义空间。
- 医学图像配准领域有成熟的 inverse consistency / deformation consistency 概念。
- nnU-Net 和多模态网络实践证明多通道/多模态输入是可验证 baseline。

工程上必须先有配对数据，否则这个方向只能写成未来计划。

## 数学方向 B：文本语义门控 CT/MRI 融合

### 方案

不同目标依赖不同模态。文本目标决定融合权重。

```text
F(x) = G(T, x) * F_mri(x) + (1 - G(T, x)) * F_ct(x)
```

其中：

- `T` 是文本目标。
- `G(T, x)` 是文本和局部不确定性共同决定的门控。

目标级先验：

```text
bone/vessel/lung: CT weight high
brain/prostate/soft-tissue tumor: MRI weight high
uncertain boundary: choose higher confidence modality
```

### 论文依据

1. **DescriptorMedSAM**

文本描述进入医学分割模型并通过 cross-attention 融合，支持“文本控制分割特征”的思路。

依据链接：

- https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/

2. **Universal multi-modal medical segmentation**

多模态通用医学分割正在发展，说明 CT/MRI/PET/US 等模态统一建模是当前方向。

依据链接：

- https://www.nature.com/articles/s41467-025-64469-w

3. **CLIP-style text-image similarity**

文本嵌入可作为视觉任务的语义条件，文本门控不是凭空假设。

依据链接：

- https://arxiv.org/abs/2103.00020

## 推荐优先级

1. 先查是否有同患者 CT/MRI 配对数据。
2. 没配对数据：做文本门控的单模态结果选择/融合。
3. 有配对数据：做 ANTs/SimpleITK 配准 + multi-channel baseline。
4. 再考虑训练跨模态一致性模型。

## 两周最小计划

1. 统计现有数据中 CT/MRI 是否配对。
2. 从已测结果中整理同器官 CT vs MRI Dice 对比。
3. 设计 text-gated routing baseline。
4. 如果有配对数据，跑 5 例配准 demo。

## 可交付结果

- `ct_mri_pair_inventory.tsv`
- `ct_mri_same_organ_dice.tsv`
- `text_gated_fusion_baseline.tsv`
- 论文草案题目：

```text
Text-Gated CT-MRI Fusion for Universal Medical Image Segmentation
```

## 参考资料

- ANTs: https://stnava.github.io/ANTs/
- ANTs SyN paper: https://pubmed.ncbi.nlm.nih.gov/20851191/
- SimpleITK: https://simpleitk.org/
- nnU-Net: https://www.nature.com/articles/s41592-020-01008-z
- 3D coarse-to-fine segmentation: https://arxiv.org/abs/1712.00201
- Cascaded 3D FCN: https://arxiv.org/abs/1803.05431
- MedSAM: https://www.nature.com/articles/s41467-024-44824-z
- SAM-Med3D: https://arxiv.org/abs/2310.15161
- 3DSAM-adapter: https://arxiv.org/abs/2306.13465
- DescriptorMedSAM: https://pmc.ncbi.nlm.nih.gov/articles/PMC12852884/
- CLIP: https://arxiv.org/abs/2103.00020

