# 问题 1：模型推理显存占用过大

## 结论先行

这个问题值得做，但不能再空想。当前最靠谱的路线是：

1. 工程上优先做 **MONAI/nnU-Net 风格 sliding window inference**，这是医学 3D 分割里已经被大量使用的标准方案。
2. 同时做 **混合精度和 attention/activation 显存优化**，但要先确认 BiomedParse 的瓶颈是否在 Transformer attention、3D feature map，还是预测缓存。
3. 数学上不要凭空发明公式，应该围绕已有的 **coarse-to-fine 3D segmentation** 和 **memory-budgeted adaptive inference** 做一个可验证扩展。

本项目里的直接证据：

- `BiomedParse_runtime/eval_outputs/per_label_survey/missing_multilabel_cases.json` 仍有 33 个多标签病例无法完成逐标签 Dice。
- `remaining_background.log` 和 `remaining_gpu0_retry.log` 显示这 33 个病例均为 OOM。
- OOM 主要来自 `CT_TotalSeg`、`CT_totalseg-vertebrae`、`MR_totalseg`、`US_Low-limb` 等大体积或多标签 3D 病例。

## 目标

不是单纯让脚本“偶尔跑通”，而是形成一个可以写进项目书和软件系统的低显存 3D 推理模块：

```text
在有限 GPU 显存下，对大体积 CT/MRI 三维数据进行稳定推理，并尽量保持 Dice 不下降。
```

验收指标：

- OOM 病例完成率：剩余 33 例中成功补跑数量。
- 峰值显存：`nvidia-smi` 或 PyTorch peak memory。
- Dice 变化：在已能整图推理的病例上比较整图推理 vs 低显存推理。
- 时间开销：每例推理耗时。

---

## 工程方向 A：Sliding Window / Patch-based 3D 推理

### 方案

把完整 3D volume 切成空间 patch 或 Z 轴 chunk，逐块推理，再用重叠区域融合成完整 mask。

推荐先实现两种版本：

```text
版本 A1：Z 轴 chunk
版本 A2：3D sliding window with overlap
```

融合方式：

- 如果能拿到 logits：重叠区域做 Gaussian weighted average。
- 如果只能拿到 hard mask：重叠区域做 majority voting 或按中心区域优先。

### 论文和工具依据

1. **MONAI sliding window inference**

MONAI 官方推理接口提供 `sliding_window_inference`，参数包括 `roi_size`、`sw_batch_size`、`overlap`、`mode`、`roi_weight_map` 等，说明这是医学影像推理的成熟工程组件，不是临时想法。

依据链接：

- https://monai.readthedocs.io/en/1.1.0/inferers.html

2. **nnU-Net**

nnU-Net 是医学图像分割的强基线。其核心价值不是新网络，而是自动配置预处理、网络、训练和推理策略，并在多任务医学分割上验证过。对于本项目，nnU-Net 的意义在于：大体积 3D 医学图像不适合总是整图推理，patch/sliding-window 是被验证过的标准实践。

依据链接：

- Nature Methods: https://www.nature.com/articles/s41592-020-01008-z
- arXiv: https://arxiv.org/abs/1809.10486

3. **医学软件部署中的 sliding window**

近年的医学分割部署工具也直接采用 MONAI sliding window 进行 3D segmentation inference，说明它不是只用于训练论文，而是可进入软件部署流程。

依据链接：

- MONAI Deploy segmentation operator: https://docs.monai.io/projects/monai-deploy-app-sdk/en/0.5.1/modules/_autosummary/monai.deploy.operators.MonaiSegInferenceOperator.html

### 项目内实验设计

#### 实验 A1：已完成病例上的等价性验证

目的：

确认 sliding window 不明显损伤 Dice。

样本：

- 从已完成的多标签病例中选 20 例：
  - `CT_AMOS` 5 例
  - `CT_AbdomenAtlas` 5 例
  - `CT_TotalSeg` 5 例
  - `MR_totalseg` 5 例

对比：

```text
整图 BiomedParse 推理
Z-chunk 推理
3D sliding-window 推理
```

记录：

```text
case_id, method, peak_mem_mb, seconds, mean_dice, per_label_dice_delta
```

判定：

- 如果平均 Dice 下降 <= 0.02，且显存下降明显，可以进入 OOM 补跑。
- 如果小器官 Dice 大幅下降，需要增大 overlap 或改成粗定位后局部高分辨率。

#### 实验 A2：剩余 OOM 病例补跑

样本：

- 当前 33 个 OOM 病例。

判定：

- 成功补跑数量越多越好。
- 如果 33 个里至少补成功 20 个，就能显著减少报告里的“未知器官”。

### 风险

- patch 太小会丢全局语义，文本提示模型可能找不到目标。
- 多器官病例里，patch 输出的 label ID 可能不稳定。
- 如果 BiomedParse 内部必须看完整 volume，外部 sliding window 需要改模型接口。

### 最小可交付

```text
BiomedParse_runtime/tools/eval_low_memory_per_label.py
BiomedParse_runtime/eval_outputs/per_label_survey/low_memory_retry.tsv
```

---

## 工程方向 B：混合精度、缓存复用和 attention 显存优化

### 方案

在不改变分割算法的前提下降低常驻显存和中间激活显存。

具体做法：

1. `torch.inference_mode()` 包住推理。
2. `torch.autocast(device_type="cuda", dtype=torch.float16/bfloat16)`。
3. 文本 encoder 输出缓存到 CPU，避免每个病例重复编码。
4. 每例推理后显式 `del tensor` 和 `torch.cuda.empty_cache()`。
5. 检查 Transformer attention 是否可替换为 PyTorch SDPA / FlashAttention。

### 论文和工具依据

1. **FlashAttention**

FlashAttention 的核心是 IO-aware exact attention，通过 tiling 减少 HBM 与 SRAM 间读写，论文报告在长序列 Transformer 上有显著速度和显存收益。BiomedParse 若存在 ViT/Transformer attention 瓶颈，这个方向有依据。

依据链接：

- arXiv: https://arxiv.org/abs/2205.14135

注意：

这不是一定有效。只有当 OOM 主要来自 attention 矩阵或 Transformer 激活时才值得做。如果 OOM 主要来自 3D volume feature map，FlashAttention 作用有限。

2. **Activation checkpointing / recomputation**

Chen et al. 提出的 sublinear memory 方法证明可以用额外计算换显存。虽然论文主要面向训练，但思想可用于某些推理链路中的中间激活重算或分阶段执行。

依据链接：

- arXiv: https://arxiv.org/abs/1604.06174

注意：

纯推理通常不保存反向梯度，checkpointing 的收益不如训练阶段明显。因此这里不能直接承诺大幅降显存，只能作为检查模型内部缓存和分阶段执行的依据。

3. **低精度推理**

FP16/BF16 是深度学习推理常规优化。它对显存的理论收益来自 tensor 从 FP32 到 FP16/BF16 的元素字节数减半。但医学分割需要验证 Dice 是否下降，不能直接假设无损。

### 项目内实验设计

#### 实验 B1：FP16/BF16 对 Dice 的影响

样本：

- 30 个已完成病例，覆盖 CT、MR、US。

对比：

```text
FP32 baseline
FP16 autocast
BF16 autocast
```

记录：

```text
peak_mem_mb, seconds, semantic_dice, per_label_dice_delta
```

判定：

- 如果 Dice 下降 <= 0.01，优先用 BF16/FP16。
- 如果小病灶 Dice 明显下降，低精度只用于器官，不用于肿瘤。

#### 实验 B2：缓存复用

目的：

确认文本 prompt 编码是否重复占显存。

做法：

- 记录 load model 后显存。
- 记录单病例 text encoder 后显存。
- 记录 image encoder 后显存。
- 记录 mask decoder 后显存。

输出：

```text
stage, allocated_mb, reserved_mb, max_allocated_mb
```

判定：

- 如果 text encoder 占用明显，缓存 prompt embedding。
- 如果 image encoder 占用明显，优先 sliding window。

### 风险

- FP16 可能让小病灶概率更不稳定。
- FlashAttention 需要模型 attention 实现兼容，不一定能直接替换。
- 如果 OOM 是输入 volume 太大，低精度也可能不够。

---

## 数学方向 A：显存预算约束下的自适应分辨率推理

### 方案

把显存作为推理优化约束，不再固定 resolution/patch size。

定义：

```text
B = 当前可用显存
V = volume shape
c = 目标类别复杂度
r = 推理分辨率或 patch size

r* = argmax_r Q(r, c, V)
     subject to M(r, V) <= B
```

其中：

- `M(r, V)` 是显存预测函数。
- `Q(r, c, V)` 是精度代理函数。
- 大器官可用较低分辨率粗定位。
- 小器官/肿瘤需要更高分辨率或局部细化。

### 论文依据

1. **Coarse-to-fine 3D medical segmentation**

已有 3D coarse-to-fine 框架直接使用粗阶段定位候选区域，再由细阶段在局部区域高分辨率分割。这个思想支持我们“低分辨率全局定位 + 局部高分辨率细化”的数学路线。

依据链接：

- A 3D Coarse-to-Fine Framework for Volumetric Medical Image Segmentation: https://arxiv.org/abs/1712.00201

2. **Cascaded 3D FCN**

两阶段 coarse-to-fine 3D FCN 先粗定位 candidate region，再将候选区域作为第二阶段输入，说明“不要全图高分辨率推理”在 3D 医学分割中有实验传统。

依据链接：

- An application of cascaded 3D fully convolutional networks for medical image segmentation: https://arxiv.org/abs/1803.05431

3. **C2FNAS**

C2FNAS 在 CVPR 2020 中把 coarse-to-fine 用于 3D medical segmentation architecture search，说明 coarse-to-fine 不只是后处理策略，也可以作为网络和推理结构设计原则。

依据链接：

- CVF open access: https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_C2FNAS_Coarse-to-Fine_Neural_Architecture_Search_for_3D_Medical_Image_Segmentation_CVPR_2020_paper

### 项目内实验设计

#### 实验 A：显存预测函数拟合

用已完成病例统计：

```text
volume_shape, num_labels, modality, peak_mem_mb
```

拟合简单模型：

```text
M = a * voxel_count + b * num_labels + c * modality + d
```

不需要一开始就复杂。先用线性模型判断哪个因素导致 OOM。

#### 实验 B：自适应分辨率补跑

对 33 个 OOM 病例：

1. 先降采样到可运行分辨率。
2. 得到粗 mask。
3. 粗 mask 外扩得到 ROI。
4. ROI 内高分辨率二次推理。

判定：

- 如果低分辨率粗 mask 能覆盖 GT 的 90% 以上，说明该策略有希望。
- 如果粗 mask 召回低，不能直接进入细化。

### 创新点边界

可以写成创新，但要基于实验：

```text
显存预算感知的自适应三维分割推理策略。
```

不能写成：

```text
提出全新低显存大模型算法。
```

后者证据不足。

---

## 数学方向 B：不确定性驱动的局部细化

### 方案

低分辨率或低显存粗推理后，不对全图做第二次高分辨率推理，只对边界和不确定区域做局部细化。

定义不确定性：

```text
U(x) = H(p(x)) + lambda * B(x) + mu * A(x)
```

其中：

- `H(p(x))` 是预测概率熵。
- `B(x)` 是边界复杂度或边界距离权重。
- `A(x)` 是解剖先验冲突项，例如肿瘤是否在目标器官内。

选择细化区域：

```text
R = {x | U(x) > tau} dilated by k voxels
```

### 论文依据

1. **Coarse-to-fine refinement 在医学分割中常用**

近年医学分割工作持续采用 coarse mask 作为先验，再用 refinement 模块处理边界和冗余区域。虽然具体模型不同，但核心证据是：粗到细对医学图像模糊边界和尺度变化是合理策略。

依据示例：

- Multi-resolution liver/tumor segmentation with cascaded U-ADenseNet: https://pmc.ncbi.nlm.nih.gov/articles/PMC8541015/
- CCF-SAM coarse-to-fine SAM medical segmentation: https://www.sciencedirect.com/science/article/pii/S0925231225032758

2. **nnU-Net 和医学分割实践强调 dataset/hardware 自适应**

nnU-Net 的主要贡献之一就是按数据集和硬件条件自动配置，而不是固定一个网络和输入。我们的不确定性局部细化可以看作推理阶段的硬件自适应。

依据链接：

- https://www.nature.com/articles/s41592-020-01008-z

### 项目内实验设计

#### 实验 A：边界细化是否优于全 ROI 二次推理

对 20 个已完成病例：

```text
粗分割
粗分割 + 全 ROI 二次推理
粗分割 + 不确定边界局部二次推理
```

比较：

- Dice。
- Boundary Dice 或 Hausdorff distance。
- 峰值显存。
- 时间。

#### 实验 B：小器官和大器官分组

分组：

```text
大器官：liver, spleen, lung
细长结构：aorta, trachea, spinal cord
小器官：gallbladder, parotid gland, eyeball
肿瘤/病灶：BraTS, lung lesion, prostate lesion
```

判断不确定性细化到底对哪类有价值。

### 风险

- 如果粗分割完全漏检，不确定性细化无效。
- 如果拿不到概率图，只能用 hard mask 边界近似，数学空间会弱很多。
- 肿瘤任务可能更需要召回策略，而不是边界细化。

---

## 优先级

### 第一优先级：工程方向 A

原因：

- 有 MONAI/nnU-Net 依据。
- 能直接解决 OOM。
- 不需要训练。

### 第二优先级：工程方向 B

原因：

- 低成本。
- 可和 sliding window 叠加。
- 但要先 profile，避免无效改动。

### 第三优先级：数学方向 A

原因：

- 可写创新点。
- 必须建立在低分辨率粗 mask 召回足够的实验之上。

### 第四优先级：数学方向 B

原因：

- 对边界质量有价值。
- 但对 OOM 的直接帮助不如 sliding window。

## 最小两周计划

### 第 1-2 天：显存 profile

输出：

```text
memory_profile.tsv
```

记录：

```text
case_id, shape, modality, labels, stage, allocated_mb, peak_mb
```

### 第 3-5 天：实现 low-memory wrapper

输出：

```text
eval_low_memory_per_label.py
```

必须支持：

```text
--mode z_chunk
--mode sliding_window
--roi-size
--overlap
--amp fp16/bf16/off
```

### 第 6-8 天：等价性实验

用 20 个已完成病例验证 Dice 损失。

### 第 9-11 天：补跑 33 个 OOM

输出：

```text
low_memory_retry_results.tsv
```

### 第 12-14 天：整理项目报告

更新：

```text
PER_LABEL_REPORT.md
problem_01_inference_memory.md
```

## 可写进项目书/软件说明的表述

```text
针对大体积三维医学影像推理显存占用高的问题，系统引入基于 sliding-window 的低显存推理机制，并结合混合精度、文本编码缓存和显存预算感知的自适应分辨率策略，实现 CT/MRI 三维病例在有限 GPU 资源下的稳定分割。该方案参考 MONAI/nnU-Net 等医学图像分割工程实践，并通过本项目 OOM 病例补跑实验验证其有效性。
```

## 参考资料

- MONAI sliding window inference: https://monai.readthedocs.io/en/1.1.0/inferers.html
- MONAI Deploy segmentation operator: https://docs.monai.io/projects/monai-deploy-app-sdk/en/0.5.1/modules/_autosummary/monai.deploy.operators.MonaiSegInferenceOperator.html
- nnU-Net Nature Methods: https://www.nature.com/articles/s41592-020-01008-z
- nnU-Net arXiv: https://arxiv.org/abs/1809.10486
- FlashAttention: https://arxiv.org/abs/2205.14135
- Training Deep Nets with Sublinear Memory Cost: https://arxiv.org/abs/1604.06174
- A 3D Coarse-to-Fine Framework for Volumetric Medical Image Segmentation: https://arxiv.org/abs/1712.00201
- Cascaded 3D FCN for medical image segmentation: https://arxiv.org/abs/1803.05431
- C2FNAS: https://openaccess.thecvf.com/content_CVPR_2020/papers/Yu_C2FNAS_Coarse-to-Fine_Neural_Architecture_Search_for_3D_Medical_Image_Segmentation_CVPR_2020_paper
- Multi-resolution liver/tumor segmentation: https://pmc.ncbi.nlm.nih.gov/articles/PMC8541015/

