# 问题 9：图像示例提示如何进入 BiomedParse

## 结论先行

当前 BiomedParse 只有 query image 和 text prompt，缺少“这个目标长什么样”的视觉示例。

推荐把任务改成：

```text
query image + text prompt + reference image + reference mask -> query mask
```

首版采用参数高效微调：

1. 冻结原始 query image encoder。
2. 冻结原始 text encoder。
3. 新增轻量 reference encoder。
4. 用 cross-attention 把 reference token 融入 text token。
5. 只训练 reference 分支、融合层和 decoder adapter。

这样能保留 BiomedParse 原有医学知识，同时用少量同类标注提供视觉先验。

## 本项目证据

- `dataset/3D_train_npz_all` 已包含图像和 `gts`，可以自动构造 reference/query 对。
- `dataset/3D_val_npz` 和 `dataset/3D_val_gt/3D_val_gt_text` 可作为固定测试集。
- BiomedParse 的 BoltzFormer 已把文本 token 和 mask query 放入同一个 self-attention，适合插入 reference-conditioned text token。
- 项目已有 decoder adapter，实现 Stage 1 时不需要解冻完整 decoder。
- `CT_Lungs` 有 419 个训练病例，验证集有 46 个 `CT_LungMasks` 病例，适合做第一个单数据集实验。

## VLP-SAM 提供的结构参考

本项目已克隆：

```text
reference/VLP-SAM
```

VLP-SAM 的核心思想是：

```text
support image + support mask -> visual reference prompt
visual reference prompt + language prompt -> segmentation prompt
```

本项目不直接复制其 CLIP + SAM2 数据流，原因是 BiomedParse 已有 FocalNet、医学文本 encoder 和 BoltzFormer。可迁移的是三点：

1. reference image 和 mask 共同编码。
2. reference 特征与文本特征融合。
3. 冻结基础视觉编码器，只训练小型 prompt encoder。

参考仓库：

- https://github.com/kosukesakurai1/VLP-SAM
- https://arxiv.org/abs/2502.00719

## 当前实现

### Reference encoder

文件：

```text
BiomedParse/src/model/reference_prompt.py
```

输入：

```text
reference_image: [B, 1|3, H, W]
reference_mask:  [B, 1, H, W]
```

编码前先构造：

```text
X_ref = concat(reference_image * reference_mask, reference_mask)
```

随后用轻量 CNN 得到局部 token，并额外计算 mask 内的加权全局 token：

```text
R_local = GridPool(CNN(X_ref))
R_global = Sum(F_ref * M_ref) / Sum(M_ref)
R = concat(R_global, R_local)
```

默认得到 17 个 reference token：

```text
1 global token + 4 x 4 local tokens
```

### Text-reference fusion

BiomedParse 文本 token 为：

```text
T: [text_length, batch, 512]
```

以文本 token 为 query，reference token 为 key/value：

```text
A = CrossAttention(Q=T, K=R, V=R)
G = sigmoid(MLP(concat(T, mean(R))))
T_fused = T + G * Linear(A)
```

`T_fused` 继续进入原 BoltzFormer。没有传入 reference 输入时，模型完全沿用原路径。

### Reference 检索

早期版本采用：

```text
随机选择其他病例
-> 从同标签阳性切片随机选择 reference
```

该策略只能验证链路，不能保证 reference 与 query 中心切片的解剖层面匹配。

当前 ACDC 版本改为：

```text
query 前一层 + 中心层 + 后一层
-> 冻结 BiomedParse FocalNet
-> res5 global average pooling
-> 1536 维向量
-> L2 normalization
+ BiomedParse text encoder 编码 text prompt
+ 512 维文本向量并 L2 normalization
+ 排除同患者
+ 对 (slice, target class) 联合排序
```

索引中的候选不是只有切片，而是：

```text
(2.5D slice visual vector, class id, canonical text prompt, text vector)
```

查询同时包含中心图像和 text prompt，分别在各自特征空间计算余弦相似度：

```text
score = 0.7 * cosine(query_visual, reference_visual)
      + 0.3 * cosine(query_text, reference_text)
```

视觉向量为 1536 维，文本向量为 512 维，二者不在同一特征空间，因此不直接拼接后计算余弦。当前实现也不再用已知 `class_id` 做硬过滤；text prompt 负责语义匹配，视觉向量负责解剖层面和外观匹配。候选切片必须包含其候选类别，reference mask 按检索返回的 `class_id` 提取。

向量库文件：

```text
BiomedParse_runtime/reference_indices/MRI__MR_Heart_ACDC
```

当前 ACDC 索引：

```text
270 volumes
2384 center-slice vectors
1536 dimensions
3 canonical prompt vectors
512 text dimensions
float16
7.2 MB
```

构建工具：

```text
BiomedParse_runtime/tools/build_reference_vector_index.py
BiomedParse_runtime/tools/reference_vector_index.py
```

ACDC prompt 映射：

```text
BiomedParse_runtime/reference_prompt_maps/MRI__MR_Heart_ACDC.json
```

构建单个数据集：

```bash
CUDA_VISIBLE_DEVICES=1 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/build_reference_vector_index.py build \
  --dataset-dir dataset/3D_train_npz_all/MRI/MR_Heart_ACDC \
  --output-root BiomedParse_runtime/reference_indices \
  --image-size 224 \
  --batch-size 8
```

给已有视觉索引附加文本向量：

```bash
CUDA_VISIBLE_DEVICES=1 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/build_reference_vector_index.py attach-text \
  --index-dir BiomedParse_runtime/reference_indices/MRI__MR_Heart_ACDC \
  --prompt-map BiomedParse_runtime/reference_prompt_maps/MRI__MR_Heart_ACDC.json
```

按模态/数据集批量构建全部训练库：

```bash
CUDA_VISIBLE_DEVICES=1 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/build_reference_vector_index.py build \
  --all-root dataset/3D_train_npz_all \
  --output-root BiomedParse_runtime/reference_indices \
  --image-size 224 \
  --batch-size 8
```

全训练集有 44,710 个 volume、约 281 GB。批量构建会产生持续磁盘读取，因此应作为后台任务按数据集逐库执行。每个数据集还必须先建立“局部标签 ID -> canonical text prompt”映射；不能只生成视觉库后把类别 ID 当作 text prompt。检索限定在同一数据集内，避免直接比较 CT、MRI、显微图像等分布完全不同的视觉特征。

ACDC 检索示例：

```text
query: patient033, slice 5, right ventricle
reference: patient002, slice 7
visual cosine: 0.9774
text cosine: 1.0000
joint score: 0.9842
```

同一患者的不同 cardiac frame 会被作为同一个 case group 排除，避免数据泄漏。

### 相邻切片图像示例验证

使用摸底 Dice 约为 `0.7` 的 ACDC 心肌病例：

```text
MR_heart-ACDC_ACDC_patient091_frame01_myo
原摸底病例 Dice: 0.6792
```

固定 query 为以第 `z` 层为中心的 2.5D 输入，并使用：

```text
reference image = 第 z-1 层图像
reference mask  = 第 z-1 层 GT
```

对照条件只改变是否传入 reference，模型、text prompt、threshold 和 query
完全相同。当前 20-step ACDC reference checkpoint 的结果为：

| 条件 | 6 个相邻切片对平均 Dice |
|---|---:|
| text only | 0.5242 |
| previous slice + GT reference | 0.4931 |
| 差值 | -0.0310 |

6 对切片中 2 对轻微提升、4 对下降。最接近 Dice 0.7 的代表层：

```text
text only: 0.7077
with reference: 0.6677
gain: -0.0400
```

因此当前结论不是“图像示例已经有效”，而是：

1. 当前短训练 checkpoint 没有学会稳定利用相邻切片 reference。
2. reference 让预测区域收缩，减少部分假阳性，但引入更多漏分割。
3. 现有训练主要使用跨病例 reference，与相邻层传播的测试分布不一致。
4. 下一版训练必须加入 `(z-1 image, z-1 GT) -> z mask` 的同病例相邻层配对，
   并使用 identity 初始化或 reference gate regularization，保证初始输出不劣于
   text-only 基线。

结果与可视化：

```text
BiomedParse_runtime/eval_outputs/adjacent_reference_acdc/metrics.json
BiomedParse_runtime/eval_outputs/adjacent_reference_acdc/representative_dice_0.7_comparison.png
BiomedParse_runtime/eval_outputs/adjacent_reference_acdc/slice_dice_comparison.png
```

### 结构接入

已修改：

```text
BiomedParse/src/model/biomedparse.py
BiomedParse/src/model/biomedparse_3D.py
BiomedParse/configs/model/biomedparse.yaml
BiomedParse/configs/model/biomedparse_3D.yaml
```

新输入字段：

```python
{
    "image": query_volume,
    "text": ["left lung"],
    "reference_image": reference_slice,
    "reference_mask": reference_slice_mask,
}
```

## 冻结和微调策略

### Stage 1：当前推荐

冻结：

```text
BiomedParse backbone
BiomedParse language encoder
pixel decoder
BoltzFormer 原始 attention/FFN
```

训练：

```text
reference_prompt_encoder
decoder_adapters
classifier_adapters
classifier
mask_embed
```

优化器建议：

```text
AdamW
reference/fusion lr = 1e-4
decoder adapter lr = 1e-4 或 5e-5
weight decay = 1e-4
```

### Stage 2：数据量足够后

如果 Stage 1 在验证集稳定提升，再解冻：

```text
BoltzFormer 最后 1-2 层 cross-attention
最后的 mask output projection
```

学习率应降到：

```text
1e-5
```

### Stage 3：保持不动

不建议在当前小数据实验中解冻：

```text
query image encoder
text encoder
```

这是避免破坏原 BiomedParse 通用医学知识的关键约束。

## 链路冒烟实验：CT_Lungs

### 数据

训练：

```text
dataset/3D_train_npz_all/CT/CT_Lungs
```

验证：

```text
dataset/3D_val_npz/CT_LungMasks*.npz
dataset/3D_val_gt/3D_val_gt_text/CT_LungMasks*.npz
```

该数据集原始 Dice 已接近 0.95，只用于验证代码、梯度和显存，不作为方法有效性实验。

目标：

```text
class 1 -> left lung
class 2 -> right lung
```

每次从两个不同训练病例构造：

```text
query case != reference case
```

reference 从目标阳性切片中采样；query 使用目标附近的 2 个连续切片。

### 训练入口

数据冒烟测试：

```bash
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/train_reference_prompt_ct_lungs.py \
  --data-smoke-test
```

短训练：

```bash
CUDA_VISIBLE_DEVICES=0 \
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/train_reference_prompt_ct_lungs.py \
  --epochs 1 \
  --steps-per-epoch 200 \
  --max-val-cases 8 \
  --image-size 320 \
  --query-slices 2
```

输出：

```text
BiomedParse_runtime/train_outputs/reference_prompt_ct_lungs/
```

注意：

```text
RTX 5090 必须使用 biomedparse_repro 环境。
biomedparse_v2 的 PyTorch 2.6 + CUDA 12.4 不包含 sm_120 kernel，不能在 5090 上运行。
```

## GPU 1 链路实验结果

2026-06-07 在 GPU 1 上完成：

```text
image_size = 320
query_slices = 2
slice_batch_size = 1
prompt_count = 1
amp = BF16
trainable = reference encoder + decoder adapters
steps = 100
validation cases = 2
```

显存：

```text
peak allocated = 1826 MiB
peak reserved = 1850 MiB
```

因此当前单目标训练已经等价于：

```text
prompt_chunk_size = 1
```

原有 prompt chunk 研究主要解决一次推理包含多个文本 prompt 时的特征复制问题。当前每步只有一个 `left lung` 或 `right lung`，真正有效的低显存组合是：

```text
single prompt + slice_batch_size=1 + BF16 + sequential slices
```

首轮结果：

| 条件 | Mean Dice |
|---|---:|
| text only | 0.949390 |
| correct reference | 0.950245 |
| wrong reference | 0.950457 |

当前结论：

- 正确 reference 相比 text-only 提升 `+0.000855`。
- wrong reference 没有下降，反而比 correct reference 高 `0.000212`。
- 说明训练链路和显存方案已经跑通，但 100 step 尚不能证明模型真正使用了 reference 的左右语义。
- 下一轮应增加 reference-sensitive 目标或损失，而不是只延长相同训练。

## 正式首选实验：MR_heart-ACDC

2026-06-11 复核发现，旧逐标签统计把 GT 中不存在的类别作为 Dice 0
计入平均值。ACDC 的旧结果 `0.459` 无效；修正后只统计 GT 中真实存在的目标：

```text
right ventricle Dice = 0.9120
myocardium Dice = 0.8975
left ventricle Dice = 0.9440
训练病例 270
验证文件 60
```

因此 ACDC 是高 Dice 负面对照，不再作为低性能主实验。低 Dice 主实验改为：

```text
MR_BraTS-T1c
label 1: non-enhancing tumor core
corrected baseline Dice = 0.5745
positive validation cases = 64
```

该目标适合正式验证：

- 原模型表现明显偏低但不是完全失效。
- 训练集 1215 例，其中约 367 例包含目标。
- 验证集有 64 个目标阳性病例。
- 可使用标签 2/3/4 构造 hard negative reference。
- reference 只从训练集检索，不使用验证 GT。

20-step ACDC 冒烟结果：

| 条件 | Mean Dice |
|---|---:|
| text only | 0.765278 |
| correct reference | 0.792103 |
| wrong reference | 0.809193 |

短训练下 correct reference 相比 text-only 提升 `0.026825`，但 wrong reference 更高。这说明当前分割损失会使用 reference 信息，却没有强制其学习正确的类别对应关系。下一版训练应加入：

```text
reference-text alignment loss
correct-reference vs wrong-reference ranking loss
```

在这两个约束完成前，不应把 correct-reference 的短期提升解释为方法有效。

## 相关工作、开源代码与实验结论

截至 2026-06-10，已核实并放入 `reference/`：

| 工作 | 代码状态 | 本地目录 | 核心机制 |
|---|---|---|---|
| VLP-SAM | 官方开源 | `reference/VLP-SAM` | 视觉 reference prompt 与语言 prompt 融合 |
| UniverSeg | 官方开源 | `reference/UniverSeg` | support image + mask 集合与 query 的 CrossBlock 交互 |
| One-Prompt | 官方开源 | `reference/One-Prompt` | 单个可交互 prompt 样本驱动多医学任务分割 |
| CAT-Net | 官方开源 | `reference/CAT-Net` | support-query 双向 cross masked attention 与迭代细化 |
| Retrieval-Augmented Few-shot Medical Image Segmentation | 未找到作者官方代码 | 仅参考论文 | DINOv2 + FAISS 检索，reference image/mask 写入 SAM2 memory |

本地仓库版本：

```text
VLP-SAM   22047b3
UniverSeg 833a0c3
One-Prompt bcecd4f
CAT-Net   eddb04b
```

不同论文的数据、任务和指标并不相同，不能直接用最高绝对 Dice 判断方法
优劣。下面只比较每篇论文内部相同协议下的提升。

| 工作 | 主要实验 | 论文结果 | 相对提升 |
|---|---|---:|---:|
| VLP-SAM | PASCAL-5i / COCO-20i，1-shot mIoU | 77.01 / 59.92 | 比同为 CLIP Surgery ViT-B/16 的 VRP-SAM 提升 `+8.65 / +11.03` |
| UniverSeg | 6 个 held-out 医学数据集，平均 Dice | 71.8 | 比最强 few-shot baseline SENet 50.1 提升 `+21.7` |
| One-Prompt | 14 个 held-out 医学数据集，平均 Dice | 73.98 | 比 UniverSeg 64.66 提升 `+9.32`，距全监督 TransUNet 77.21 仅 `-3.23` |
| CAT-Net | Abd-CT、Abd-MRI、Card-MRI，Dice | 66.59-79.36 | setting I 比当时 SOTA 提升 `+0.45` 到 `+1.76`；setting II 提升 `+1.32` 到 `+2.56` |
| Retrieval-Augmented | ACDC、CMR T1-Map、Fluoroscopy，Dice | 五个目标平均约 0.7645 | 相比各目标最好的 SAM2 point-prompt，平均约 `+0.277`；在 Abd-MRI 上比 CAT-Net 提升 `+0.0667` |

具体判断：

1. **同论文内提升最大的是 Retrieval-Augmented。** 它在五个目标上的提升约为
   `+0.152` 到 `+0.376 Dice`，而且不需要在目标数据上重新训练。但其 point-prompt
   baseline 较弱，不能把全部提升归因于检索本身。
2. **跨任务泛化证据最强的是 UniverSeg 和 One-Prompt。** UniverSeg 在多个完全
   held-out 数据集上比最强 few-shot baseline 高 21.7 Dice；One-Prompt 又比论文
   复现的 UniverSeg 高 9.32 Dice，并显著降低用户标注成本。
3. **与当前工程最接近的是 Retrieval-Augmented。** 它已经证明“检索已标注相似
   切片，再将 image + mask 作为 memory”有效，但只使用 DINOv2 图像向量和 L2
   距离，没有联合 text prompt，也没有解决 wrong reference 可靠性。
4. **对融合模块最直接的结构参考是 CAT-Net。** 它的总提升没有前两者大，但
   双向 support-query cross-attention 和 foreground masking 可以直接用于当前
   reference encoder。其消融中双向交互比单向高 1.90 Dice，迭代细化再提高
   2.26 Dice。
5. **VLP-SAM 证明视觉示例与语言提示融合本身有价值。** 但它主要是自然图像
   few-shot segmentation，不能直接作为医学 2.5D 实验的有效性证据。

## 后续研究计划

目标不是重复上述任一方法，而是验证以下组合是否形成新的、稳定的医学分割能力：

```text
BiomedParse text prompt
+ 2.5D query anatomy
+ image-text joint retrieval
+ reference image/mask set
+ reliability-aware dense fusion
```

### 1. 建立严格 baseline

在 ACDC 正式实验中固定训练集、验证集、文本和 query 2.5D 输入，比较：

```text
text only
random reference
image-only retrieval
text-only class retrieval
joint image-text retrieval
oracle same-class reference
wrong-class hard negative reference
```

同时报告 reference top-1、top-4、top-8。检索库只能来自训练集，验证 GT
不得进入检索库。

### 2. 将检索从 top-1 扩展为可靠的 reference set

当前 joint score 保留为第一版：

```text
score = alpha * visual_similarity + (1 - alpha) * text_similarity
```

后续增加：

- 以 query 中心切片的 BiomedParse image embedding 为视觉查询。
- text prompt 用于类别和语义约束，不再依赖已知 `class_id` 硬过滤。
- 同病例近邻切片不是默认 reference；可作为单独的 propagation baseline。
- 对 top-k reference 做相似度加权聚合，并加入病例去重。
- 建立 reference quality gate；低置信度时退化到原始 text-only BiomedParse。

### 3. 替换过弱的 token-only 融合

参考 CAT-Net 和 UniverSeg，增加两级融合：

```text
level 1: reference token <-> text token
level 2: foreground-masked reference feature <-> query dense feature
```

第一层负责“分什么”，第二层负责“在 query 哪里”。双向 cross-attention 使用
残差门控并做 identity 初始化，保证训练开始时不破坏原模型输出。先只在最低
分辨率 feature map 上融合，确认有效后再增加多尺度融合。

### 4. 强制模型区分正确和错误 reference

当前 ACDC 冒烟实验中 wrong reference 高于 correct reference，说明只使用分割
损失不够。正式训练加入：

```text
L = L_mask
  + lambda_rank * max(0, margin - score_correct + score_wrong)
  + lambda_align * L_reference_text_alignment
  + lambda_gate * L_reference_reliability
```

训练样本同时包含 correct、semantically similar hard negative 和 wrong-class
reference。验收不仅看 correct reference 是否提升，还要求：

```text
Dice(correct) > Dice(text-only) > Dice(wrong)
```

若 wrong reference 仍不降，说明模型没有学到 reference 语义，或 quality gate
完全关闭，不能作为论文正结果。

### 5. 保持参数高效微调

第一阶段继续冻结：

```text
BiomedParse query image encoder
BiomedParse text encoder
decoder 主体参数
```

只训练 reference encoder、joint retrieval projection、fusion/gate、decoder
adapter 和 mask output layer。第二阶段仅在第一阶段确认 reference-sensitive
之后，解冻 decoder 最后 1-2 层。不要通过解冻原始 image/text encoder 换取短期
分数，以免无法证明提升来自 reference prompting。

### 6. 从 ACDC 扩展到多种失败模式

ACDC 用于开发和消融；最终至少覆盖：

- 中等 Dice 的规则器官，验证稳定增益。
- 低召回小病灶，验证 reference 是否改善召回。
- 多类别或左右器官，验证 text-reference 对齐。
- 跨病例形态差异大的任务，验证检索和 quality gate。

除平均 Dice 外，报告 Recall、HD95、小目标 Dice、检索 Recall@K、错误 reference
敏感度，以及 text-only 能力保持率。

### 7. 论文级最小证据

只有同时满足以下条件，才足以把该方向作为核心方法：

1. 至少 3 个数据集上 joint retrieval + reference fusion 稳定优于 text-only。
2. 优于 random、image-only retrieval、相邻层传播和不带 dense fusion 的版本。
3. correct reference 显著优于 wrong reference。
4. 无 reference 或低置信度 reference 时不降低原 BiomedParse 能力。
5. 提升不能仅由增加可训练 decoder 参数解释。

## 实验对照

必须至少比较：

```text
A. 原始 BiomedParse：text only
B. BiomedParse + reference encoder：不训练，仅随机初始化
C. Stage 1：reference encoder + fusion
D. Stage 1：reference encoder + fusion + decoder adapter
E. 错误 reference：左右肺交换
```

其中 B 用于证明提升不是输入格式或额外参数造成；E 用于证明模型确实利用了 reference 语义。

## 指标

主指标：

```text
mean Dice
left lung Dice
right lung Dice
```

保护原模型能力：

```text
text-only Dice before/after
错误 reference 下的 Dice 下降
无 reference 输入时输出差异
```

建议验收条件：

```text
正确 reference 的平均 Dice 高于 text-only baseline
无 reference 时与原模型数值一致
错误 reference 明显弱于正确 reference
```

## 风险

1. 同一数据集病例外观过于相似，模型可能只学到类别先验。
2. reference mask 过完整，训练时可能忽略 text prompt。
3. 左右器官需要确认图像方向一致，否则 reference 会引入错误侧别。
4. 单切片 reference 对 3D 病灶覆盖有限，后续可扩展为 3-5 个 support slices。
5. 验证时不能从验证 GT 构造 reference，必须只使用训练集 reference。

## 推荐优先级

1. 完成 ACDC 5 epoch 正式训练及 text-only/correct/wrong 对照。
2. 接入 image-only、text-only 和 joint retrieval 三组检索消融。
3. 加入 ranking/alignment loss，先解决 wrong reference 高于 correct 的问题。
4. 接入 top-k reference set、quality gate 和低分辨率 dense cross-attention。
5. 在至少两个其他低于 0.85 Dice 的数据集上验证泛化。

## 可交付结果

- `BiomedParse/src/model/reference_prompt.py`
- `BiomedParse_runtime/tools/train_reference_prompt_ct_lungs.py`
- `BiomedParse/tests/test_reference_prompt.py`
- `reference_prompt_ct_lungs/best.pt`
- `reference_prompt_ct_lungs/train_metrics.jsonl`
- 论文方向：

```text
Parameter-Efficient Visual Reference Prompting for Universal Medical Image Segmentation
```

## 2026-06-18 更新：低 Dice 数据集重新实验结论

完整记录见：

```text
doc/reference_prompt_low_dice_experiment_2026-06-18.md
```

本轮重新测试了两类 reference prompt 方法：

```text
1. 输入级融合：把 reference image 当作 2.5D 输入通道的一部分。
2. Dense reference attention：reference image + mask 编码后与 query dense feature 融合。
```

测试数据为：

```text
dataset/3D_val_npz
dataset/3D_val_gt
```

这里按 held-out test set 使用，不称为验证集。所有 reference 只从训练集索引检索，
不从测试 GT 构造。

当前最强结果来自：

```text
positive-only top-1 dense reference attention
BiomedParse_runtime/train_outputs/reference_retrain_5profiles_dense_20260617_positive_top1_long
```

BraTS 低 Dice 5 个任务：

| 任务 | text-only Dice | correct ref Dice | Dice 变化 |
|---|---:|---:|---:|
| `brats_t2w_core` | 0.2463 | 0.3811 | +0.1348 |
| `brats_t1n_core` | 0.3103 | 0.3603 | +0.0500 |
| `brats_t2f_core` | 0.3305 | 0.4381 | +0.1076 |
| `brats_t2f_enhancing` | 0.4181 | 0.5184 | +0.1003 |
| `brats_t1n_enhancing` | 0.3957 | 0.5590 | +0.1633 |

平均：

```text
Dice: +0.1112
lesion F1: +0.0789
correct - wrong Dice: +0.0167
```

非 BraTS 低 Dice 5 个任务的 positive top-1 结果：

| 任务 | text-only Dice | correct ref Dice | Dice 变化 | F1 变化 |
|---|---:|---:|---:|---:|
| `ct_lung_lesion` | 0.5297 | 0.3968 | -0.1329 | -0.0727 |
| `ct_lymph_node` | 0.4605 | 0.5234 | +0.0629 | +0.1123 |
| `mr_isles_dwi_stroke` | 0.6833 | 0.6818 | -0.0015 | -0.0015 |
| `mr_wmh_flair` | 0.4378 | 0.5182 | +0.0805 | +0.0805 |
| `pet_autopet_lesion` | 0.6492 | 0.7268 | +0.0776 | +0.0776 |

平均：

```text
Dice: +0.0173
lesion F1: +0.0392
correct - wrong Dice: +0.0067
```

最新判断：

1. 输入级融合不稳定，容易破坏 2.5D 空间假设，只适合作为 baseline。
2. Dense reference attention 在 BraTS 低 Dice 任务上有明确正收益。
3. 非 BraTS 上不是稳定全胜：PET、WMH、lymph node 提升，ISLES 基本持平，CT lung lesion 明显下降。
4. top-1 reference 当前优于 top-3；top-k 在检索质量不足时会引入噪声。
5. 当前还不能说模型已经可靠理解 reference 语义，因为 correct-wrong 差距仍小。
6. 下一步重点不是继续堆训练，而是做 target-aware retrieval、reference quality gate 和 correct/wrong 对比训练。

## 2026-06-16 更新：reference attention 阶段性结论

本轮实验已经完成两组多数据集 full finetune：

```text
ratio_025: reference residual = 25% query feature RMS
ratio_050: reference residual = 50% query feature RMS
训练数据: 56 个 indexed train datasets
每组: 5 epochs, 71,680 samples
冻结: image encoder + language encoder
解冻: reference dense attention + pixel decoder + transformer mask decoder + mask/existence heads
```

评估协议：

```text
验证集: dataset/3D_val_npz
GT: dataset/3D_val_gt/3D_val_gt_text
reference: 仅从训练集 compact vector index 检索
任务筛选: 原摸底 Dice <= 0.85
任务数: 17 个验证数据集，170 个 dataset x label
采样: 每个验证数据集最多 5 个病例
batch size: 16
条件: text-only / correct reference / wrong reference
指标: Dice + lesion F1
```

`ratio_025` sample5 评估完整结果：

| 指标 | correct - text-only 平均变化 | 中位数变化 | 提升任务数 | 下降任务数 | correct > wrong |
|---|---:|---:|---:|---:|---:|
| Dice | -0.0063 | -0.0019 | 66 | 95 | 89 |
| lesion F1 | -0.0127 | 0.0000 | 27 | 37 | 35 |

`ratio_050` 截至 2026-06-16 10:30 的阶段性结果，84 个任务已完成：

| 指标 | correct - text-only 平均变化 | 中位数变化 | 提升任务数 | 下降任务数 | correct > wrong |
|---|---:|---:|---:|---:|---:|
| Dice | -0.0041 | -0.0013 | 34 | 45 | 48 |
| lesion F1 | -0.0179 | 0.0000 | 16 | 11 | 14 |

当前结论：

```text
reference image + mask dense attention 在当前实现下没有形成稳定正收益。
```

不能把该结果包装成“方法有效”。更准确的解释是：

1. reference 分支可以影响输出，但影响方向不稳定。
2. correct reference 相比 wrong reference 没有形成足够强的优势。
3. 多数据集平均 Dice 和 lesion F1 均为小幅负收益。
4. 个别任务存在明显提升，说明方向并非完全无信号，但缺少可靠使用 reference 的机制。
5. 后续若继续，应把重点从“继续训练”转向 `reference quality gate`、`top-k support set`、`wrong-reference suppression` 和 `decoder-adapter-only baseline`。

因此该方向目前只能作为失败分析和后续方法设计依据，不能作为论文核心正结果。
