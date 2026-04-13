# Medical-SAM3 在 sam3-main 2D 测试集上的评测报告

## 评测设置

- 模型权重：`Medical-SAM3_runtime/checkpoints/checkpoint.pt`
- 运行设备：`GPU1`
- 数据目录：`/media/data2/wujingming/sam3-main/dataset`
- 评测划分：各数据集 `dataset.json` 中的 `test` 集
- GT 处理方式：解码 `label/*.npz` 中的稀疏标签，并将所有前景类别合并为一个二值前景掩码
- `box prompt`：由合并后的前景掩码自动生成外接框
- `text prompt`：单前景类别使用真实类别名；多类别数据集使用泛化前景提示词

## 结果汇总

| 数据集 | 测试样本数 | 文本提示 | Box Dice | Box IoU | Text Dice | Text IoU |
|---|---:|---|---:|---:|---:|---:|
| ADAM2020 | 73 | aneurysm, treated aneurysm | 0.7968 | 0.6923 | 0.2647 | 0.2115 |
| AMOS2022_CT | 2774 | all annotated anatomical structures | 0.7154 | 0.6108 | 0.0057 | 0.0031 |
| AMOS2022_MR | 422 | all annotated anatomical structures | 0.5553 | 0.4555 | 0.0197 | 0.0106 |
| ATLAS2023 | 284 | liver, liver tumor | 0.8876 | 0.8128 | 0.0655 | 0.0479 |
| BraTS2021 | 7441 | necrotic tumor core, peritumoral edema, enhancing tumor | 0.7988 | 0.6891 | 0.6664 | 0.5488 |
| Colorectal_Liver_Metastases | 1596 | liver, liver tumor | 0.9371 | 0.8874 | 0.0000 | 0.0000 |
| FLARE22 | 426 | all annotated anatomical structures | 0.6597 | 0.5310 | 0.0044 | 0.0023 |
| HCC-TACE-Seg | 1507 | liver, liver tumor, portal vein, aorta | 0.8282 | 0.7509 | 0.0061 | 0.0038 |
| KiTS2023 | 3858 | kidney, kidney tumor, kidney cyst | 0.9156 | 0.8538 | 0.6876 | 0.5848 |
| MSD_Liver | 6357 | liver, liver tumor | 0.9466 | 0.9033 | 0.0508 | 0.0442 |
| MSD_Prostate | 53 | prostate peripheral zone, prostate transition zone | 0.9002 | 0.8225 | 0.0455 | 0.0251 |
| PROMISE12 | 66 | prostate | 0.9104 | 0.8379 | 0.5495 | 0.4658 |
| PROSTATEx-Seg-HiRes | 88 | prostate | 0.8784 | 0.7972 | 0.6077 | 0.5000 |
| PROSTATEx-Seg-Zones | 164 | prostate peripheral zone, prostate transition zone, prostatic urethra, prostate anterior fibromuscular stroma | 0.8971 | 0.8193 | 0.0137 | 0.0072 |
| SegRap2023_ct | 1435 | all annotated anatomical structures | 0.5568 | 0.4466 | 0.0597 | 0.0369 |
| TDSC-ABUS2023 | 254 | breast tumor | 0.8891 | 0.8100 | 0.4405 | 0.3983 |
| VESSEL2012 | 2082 | lung vessel | 0.9703 | 0.9458 | 0.7883 | 0.6819 |
| WORD | 1668 | all annotated anatomical structures | 0.6801 | 0.5499 | 0.0840 | 0.0535 |
| finding-lungs-in-ct-data_2d | 54 | lung | 0.8699 | 0.7751 | 0.3434 | 0.2817 |
| isic2016_task1 | 379 | skin lesion | 0.9191 | 0.8569 | 0.9088 | 0.8435 |
| kvasir_seg_aliyun | 200 | polyp | 0.8580 | 0.8115 | 0.8889 | 0.8253 |

## 简要分析

- `box prompt` 整体表现稳定，绝大多数数据集都能达到较高 Dice，说明模型在已知前景空间范围下的分割能力较强。
- `text prompt` 表现分化明显。在 `isic2016_task1`、`kvasir_seg_aliyun`、`VESSEL2012`、`KiTS2023`、`BraTS2021` 等数据集上效果较好，说明模型在部分 2D 单类或相对清晰的前景任务上具备较强文本引导能力。
- 对腹部 CT 多器官数据集，例如 `AMOS2022_CT`、`FLARE22`、`WORD`，以及部分复杂多类结构数据集，`text prompt` 表现明显偏弱，说明该模型的文本引导能力并不适合直接视为通用多类器官分割能力。

## 说明

- 这是一份统一的“前景 vs 背景”评测结果，不是逐类别语义分割结果。
- 对多类别数据集，这里的分数应理解为切片级前景覆盖能力，而不是逐器官或逐类别的语义理解能力。
j