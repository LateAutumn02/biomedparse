# 问题 8：补充数据集如何接入训练

## 结论先行

补充数据集有价值，但不要直接把新旧数据全量混在一起做全量微调。当前最稳妥的路线是：

```text
外部数据下载
-> 统一转成项目 3D npz
-> 建立标签/文本 prompt 映射
-> 先训练 adapter / LoRA / mask decoder
-> 用 preserve set 验证旧任务不退化
-> 有稳定收益后再解冻后层或做分任务专家模型
```

当前不建议一开始做全量微调，原因是：

- BiomedParse 原模型是通用医学基础模型，全量更新容易破坏已有器官分割能力。
- 新数据集标签体系和现有标签不完全一致，直接混训会引入标签冲突。
- 现有实验已经说明单纯调 loss/阈值提升很小，下一步重点应验证“补数据是否改善低 F1 类别”，而不是一次性改动整个模型。
- 当前显存经常不足，全量微调成本高，失败后也不容易定位原因。

优先方案是 **轻量微调 + 数据重采样 + 保持集约束**。全量微调只作为第三阶段实验。

## 当前下载状态

下载目录：

```text
external_datasets/raw
```

当前已完成的无授权下载：

| 数据集 | 本地目录 | 当前文件形态 | 初步状态 | 主要用途 |
|---|---|---|---|---|
| `Prostate158` | `external_datasets/raw/Prostate158_hf` | `data.zip` | 已下载，待解压检查 | MR 前列腺癌病灶 |
| `WORD` | `external_datasets/raw/WORD` | `.nii.gz` + `jsonl` | 已下载 | 腹部 16 器官 |
| `FLARE22` | `external_datasets/raw/FLARE22` | `.nii.gz` + `jsonl` | 已下载 | 腹部 13 器官 |
| `NSCLC-Radiomics` | `external_datasets/raw/NSCLC-Radiomics` | `.nii.gz` + `jsonl` | 已下载 | CT 肺癌 GTV |

当前需要账号、token 或专用下载器的数据集：

| 数据集 | 原因 | 价值 |
|---|---|---|
| `PI-CAI` | Grand Challenge 账号/API token | MR 前列腺癌病灶，补 `MR_QIN-PROSTATE-Lesion` |
| `HECKTOR` | Grand Challenge 账号/API token | PET/CT 头颈 GTVp/GTVn，补肿瘤靶区和淋巴结 |
| `LIDC-IDRI` | TCIA/IDC manifest 或 Data Retriever | CT 肺结节，多实例小病灶 |
| `UCSF-BMSR` | controlled access，匿名 S3 返回 403 | MR 脑转移瘤，多实例小肿瘤 |

这些数据目前还不能直接参与训练。它们不是项目现有的 `npz` 格式，需要先转换。

## 数据格式接入

项目当前训练/评估主要使用：

```text
dataset/3D_train_npz
dataset/3D_test_npz
dataset/3D_val_npz
```

外部数据集常见格式是：

```text
.nii.gz
.mha
DICOM
RTSTRUCT
DICOM-SEG
zip
jsonl metadata
```

因此接入流程应分两步。

第一步：原始数据标准化。

```text
raw image
-> 读取 spacing / affine / modality
-> image 和 mask 对齐
-> 多标签 mask 拆成 label_id
-> 生成 prompt / name / dataset / modality 元数据
```

第二步：转成项目 npz。

建议目标目录：

```text
dataset/3D_train_npz_external
dataset/3D_val_npz_external
```

不要直接混进原来的 `dataset/3D_train_npz`。先放独立目录，便于统计、回滚和做消融实验。

建议每个 npz 至少包含：

```text
imgs: 3D image volume
gts: 3D mask
spacing: voxel spacing
modality: CT/MR/PET
dataset: external dataset name
name: English target name
prompt: text prompt used by BiomedParse
label_id: original label id
task: semantic / instance
```

如果现有项目 npz 字段不完全一致，以现有 loader 为准，但必须保留 `dataset/name/prompt/label_id/task`，否则后面无法按数据集和器官归因。

## 标签映射

外部数据不能只按英文名硬接。必须先做标签映射表。

建议新增：

```text
external_datasets/metadata/external_label_map.tsv
```

字段：

```text
source_dataset
source_label_id
source_label_name
canonical_name
canonical_zh
task
modality
project_target
prompt
notes
```

示例：

| source_dataset | source_label_name | canonical_name | task | prompt |
|---|---|---|---|---|
| `WORD` | `pancreas` | `pancreas` | semantic | `pancreas` |
| `WORD` | `duodenum` | `duodenum` | semantic | `duodenum` |
| `FLARE22` | `gallbladder` | `gallbladder` | semantic | `gallbladder` |
| `Prostate158` | `cancer` | `prostate cancer lesion` | instance | `prostate cancer lesion on prostate MRI` |
| `NSCLC-Radiomics` | `GTV-1` | `lung cancer gross tumor volume` | instance | `gross tumor volume of lung cancer on chest CT` |

注意：

- `kidney` 这类标签要区分 `left kidney`、`right kidney` 和合并 `kidney`。
- `head of femur` 要和已有 `left femur/right femur` 区分，不能直接当同一个器官。
- `GTV` 是肿瘤靶区，不应和普通 `tumor` 混成一个标签。
- 外部数据的 `organ` 和项目书指标里的“器官”要分开统计，论文实验可以报细类，结项统计要按项目口径去重。

## 训练策略

### 阶段 A：只训练轻量模块

第一阶段推荐：

```text
freeze image encoder
freeze text encoder
train mask decoder / adapter / LoRA
```

适用目标：

- 验证新数据集是否真的补齐低 F1 部位。
- 避免破坏现有器官 Dice。
- 控制显存。

建议训练组成：

```text
50% external hard target
30% internal hard_train
20% preserve_train
```

其中：

- `external hard target`：Prostate158、NSCLC、WORD/FLARE 中针对低表现类别的样本。
- `internal hard_train`：现有 `tumor_hard_train_manifest.tsv`。
- `preserve_train`：现有高 Dice / 高 DSC_TP 样本，用来防止退化。

推荐实验：

```text
exp_ext_adapter_prostate
exp_ext_adapter_lung_gtv
exp_ext_adapter_abdomen_organs
```

### 阶段 B：解冻后层

如果阶段 A 有稳定收益，再做：

```text
freeze text encoder
freeze image encoder early blocks
unfreeze late image-text fusion
unfreeze mask decoder
```

适用目标：

- 新数据分布和现有模型差距较大，例如 MR 前列腺病灶、PET/CT GTV。
- adapter 提升有限，但没有造成明显退化。

必须加退化检查：

```text
旧器官 Dice 下降不能超过 0.02
旧肿瘤 DSC_TP 下降不能超过 0.03
低 F1 集 F1 至少提升 0.03 才值得继续
```

### 阶段 C：全量微调

全量微调只建议在以下条件满足后再做：

- 数据转换和标签映射已经稳定。
- 至少一个 adapter 实验证明外部数据有效。
- preserve set 能覆盖现有强项：肺、肝、脾、前列腺、头颈 GTV。
- 有足够显存和时间做多组对照。

全量微调的风险：

- 可能提高某个肿瘤 F1，但降低大量器官 Dice。
- 文本提示能力可能被窄域数据污染。
- 多数据集标签冲突会被模型学进去，后面很难排查。

所以阶段 C 不是当前主线。

## 各数据集用途

### Prostate158

目标：

```text
MR 前列腺癌病灶
```

对应当前短板：

```text
MR_QIN-PROSTATE-Lesion: F1=0.111, DSC_TP=0.135
```

优先实验：

```text
adapter + prostate lesion prompts
```

训练时不要只用癌灶 mask。要同时保留前列腺区域或分区信息，用于减少假阳性。

### NSCLC-Radiomics

目标：

```text
CT 肺癌 GTV
```

对应当前短板：

```text
CT_LungLesions: F1=0.391, DSC_TP=0.705
```

优先实验：

```text
adapter + lung cancer GTV prompt
```

NSCLC 更接近“靶区”而不是小结节。它适合补项目肿瘤靶区 Dice，但不一定直接解决 LIDC 那种小结节检测。

### WORD

目标：

```text
腹部 16 器官
```

对应当前接近达标但未达标类别：

```text
pancreas
duodenum
colon
gallbladder
adrenal gland
rectum
femoral head
```

优先实验：

```text
adapter + abdomen organ prompts
```

WORD 适合补 60 器官指标，尤其是 `0.75-0.85` 区间的器官。

### FLARE22

目标：

```text
腹部 13 器官
```

用途和 WORD 接近，但可以作为独立域增强。它不应和 WORD 简单重复计数，更适合作为同类器官的泛化补充。

### PI-CAI / HECKTOR / LIDC / UCSF-BMSR

这些暂时还没下载成功，但价值高。

接入优先级：

```text
PI-CAI > HECKTOR > LIDC-IDRI > UCSF-BMSR
```

原因：

- `PI-CAI` 直接补最差的 MR 前列腺病灶。
- `HECKTOR` 可补头颈 GTVn 和 PET/CT 融合。
- `LIDC-IDRI` 可补肺结节多实例检测。
- `UCSF-BMSR` 可补脑转移瘤多实例检测，但授权和下载更麻烦。

## 实验设计

新增数据不能只看训练集 loss。每个外部数据实验至少做三组评估。

第一组：目标提升。

```text
MR_QIN-PROSTATE-Lesion
CT_LungLesions
MR_Head
PET_autoPET
CT_LNQ
```

第二组：项目指标。

```text
器官 Dice > 0.85 数量
肿瘤 DSC_TP > 0.75 数量
低 F1 集 lesion-level F1
```

第三组：退化检查。

```text
CT_AMOS
CT_AbdomenAtlas
CT_LungMasks
CT_TCIA-LCTSC
CT_GTVpEnhance
CT_GTVpNCCT
MR_ProstateT2
```

建议实验矩阵：

| 实验 | 新数据 | 训练方式 | 目的 |
|---|---|---|---|
| `ext_adapter_prostate158` | Prostate158 | adapter / decoder only | 提高前列腺病灶 F1 |
| `ext_adapter_nsclc` | NSCLC-Radiomics | adapter / decoder only | 提高肺部 GTV/靶区 Dice |
| `ext_adapter_word_flare` | WORD + FLARE22 | adapter / decoder only | 提高腹部未达标器官 |
| `ext_adapter_mixed_hard` | Prostate158 + NSCLC + internal hard | adapter / decoder only | 验证外部肿瘤数据组合 |
| `ext_late_unfreeze_best` | 最有效数据组合 | 解冻后层 | 放大有效信号 |

暂不做：

```text
ext_full_finetune_all
```

除非上述实验已经证明稳定有效。

## 成功判定

肿瘤方向：

```text
低 F1 集平均 F1 提升 >= 0.03
目标数据集 F1 提升 >= 0.05
DSC_TP 不下降
FP/case 不明显增加
```

器官方向：

```text
Dice > 0.85 的唯一器官数增加
0.75-0.85 区间器官向 0.85 靠近
已有达标器官 Dice 下降不超过 0.02
```

如果只提升外部验证集、不提升本项目测试集，不算有效。

## 下一步

1. 解压并检查 `Prostate158_hf/data.zip`。
2. 写 `scripts/convert_external_nii_to_npz.py`，先支持 `.nii.gz`。
3. 建立 `external_label_map.tsv`。
4. 先转 `WORD` 和 `FLARE22`，验证 3D npz loader 能读。
5. 再转 `Prostate158` 和 `NSCLC-Radiomics`，开始 adapter 实验。
6. 拿到 Grand Challenge / TCIA 权限后，再补 `PI-CAI`、`HECKTOR`、`LIDC-IDRI`。
