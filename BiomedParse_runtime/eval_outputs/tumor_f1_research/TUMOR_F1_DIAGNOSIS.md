# 问题 2 研究进度：肿瘤 F1 诊断

## 当前结论

本阶段先不接入 SAM3，优先诊断 BiomedParse 直接文本分割的肿瘤/实例 F1 失败来源。

现有结果显示，肿瘤任务的首要问题是检测/实例匹配 F1，而不是单纯边界 Dice。

## 总览

| 指标 | 数量 |
|---|---:|
| 肿瘤/实例病例数 | 686 |
| F1 = 0 的病例 | 108 |
| F1 < 0.5 的病例 | 396 |
| F1 >= 0.5 的病例 | 290 |
| DSC_TP >= 0.75 的病例 | 445 |

## 最差数据集

| 数据集 | 病例数 | 平均 F1 | F1<0.5 比例 | F1=0 比例 | 平均 DSC_TP |
|---|---:|---:|---:|---:|---:|
| MR_QIN-PROSTATE-Prostate | 8 | 0.0000 | 1.00 | 1.00 | 0.0000 |
| MR_QIN-PROSTATE-Lesion | 6 | 0.1111 | 0.83 | 0.83 | 0.1355 |
| Microscopy_SELMA3D | 83 | 0.1982 | 0.84 | 0.10 | 0.6650 |
| CT_COVID19-CT-Seg-Bench | 1 | 0.2500 | 1.00 | 0.00 | 0.8958 |
| MR_WMH | 34 | 0.2542 | 0.94 | 0.06 | 0.7319 |
| CT_LNQ | 27 | 0.2940 | 0.70 | 0.30 | 0.5765 |
| PET_autoPET | 69 | 0.3044 | 0.83 | 0.09 | 0.7064 |
| MR_ISLES2022 | 46 | 0.3264 | 0.72 | 0.30 | 0.5383 |
| CT_COVID-19-20-CT-SegChallenge | 20 | 0.3542 | 0.70 | 0.15 | 0.6928 |
| CT_LungLesions | 16 | 0.3915 | 0.69 | 0.12 | 0.7050 |
| MR_Head | 29 | 0.4792 | 0.45 | 0.17 | 0.7021 |
| CT_AbdTumor | 191 | 0.5046 | 0.46 | 0.21 | 0.6586 |

## 最差目标类别

| 目标 | 病例数 | 平均 F1 | F1<0.5 比例 | F1=0 比例 | 平均 DSC_TP |
|---|---:|---:|---:|---:|---:|
| Detection of lesion via whole body CT | 6 | 0.0194 | 1.00 | 0.67 | 0.2575 |
| Lesion in whole body CT | 6 | 0.0261 | 1.00 | 0.67 | 0.2436 |
| Lesion delineation in whole body CT imaging | 7 | 0.0326 | 1.00 | 0.43 | 0.4141 |
| Lesion observed in whole body CT imaging | 2 | 0.0461 | 1.00 | 0.00 | 0.7337 |
| CT imaging of the lesion in the whole body region | 8 | 0.0465 | 1.00 | 0.38 | 0.4575 |
| prostate lesion | 14 | 0.0476 | 0.93 | 0.93 | 0.0581 |
| Visualization of the lesion in whole body CT scans | 6 | 0.0646 | 1.00 | 0.33 | 0.4940 |
| CT-based localization of the lesion in the whole body | 5 | 0.0820 | 1.00 | 0.40 | 0.4610 |
| neural activity marker | 16 | 0.1305 | 1.00 | 0.19 | 0.5806 |
| Adrenocortical carcinoma features in abdominal CT studies | 1 | 0.1333 | 1.00 | 0.00 | 0.6812 |
| Lesion observed in whole body PET imaging | 9 | 0.1989 | 1.00 | 0.11 | 0.6617 |
| vertebrae | 44 | 0.2314 | 0.95 | 0.16 | 0.7290 |
| Detection of lesion metabolic activity via whole body PET | 7 | 0.2433 | 1.00 | 0.00 | 0.7736 |
| brain | 90 | 0.2442 | 0.78 | 0.16 | 0.6273 |
| PET-based localization of the lesion in the whole body | 8 | 0.2495 | 0.88 | 0.25 | 0.5775 |
| Lesion  identification in whole body CT imaging | 2 | 0.2500 | 0.50 | 0.50 | 0.4021 |
| white matter hyperintensities | 34 | 0.2542 | 0.94 | 0.06 | 0.7319 |
| PET imaging of the lesion in the whole body region | 9 | 0.2867 | 0.78 | 0.11 | 0.7082 |
| Lesion segmentation in whole body PET | 7 | 0.2917 | 0.71 | 0.14 | 0.6815 |
| lymph node | 27 | 0.2940 | 0.70 | 0.30 | 0.5765 |

## 优先处理病例

| 病例 | 数据集 | 目标 | F1 | DSC_TP | 风险类型 | 原始 prompt |
|---|---|---|---:|---:|---|---|
| CT_AbdTumor_HCC_086.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Liver lesions documented in CT studies of the abdominal region |
| CT_AbdTumor_PETCT_0f44cec2e6.npz | CT_AbdTumor | Visualization of the lesion in whole body CT scans | 0.0000 | 0.0000 | 漏检 | Visualization of the lesion in whole body CT scans |
| CT_AbdTumor_PETCT_0f4ee9e078.npz | CT_AbdTumor | CT-based localization of the lesion in the whole body | 0.0000 | 0.0000 | 漏检 | CT-based localization of the lesion in the whole body |
| CT_AbdTumor_PETCT_1b199d094d.npz | CT_AbdTumor | Detection of lesion via whole body CT | 0.0000 | 0.0000 | 漏检 | Detection of lesion via whole body CT |
| CT_AbdTumor_PETCT_223f70f0b0.npz | CT_AbdTumor | CT-based localization of the lesion in the whole body | 0.0000 | 0.0000 | 漏检 | CT-based localization of the lesion in the whole body |
| CT_AbdTumor_PETCT_2dc17aaeaf.npz | CT_AbdTumor | Detection of lesion via whole body CT | 0.0000 | 0.0000 | 漏检 | Detection of lesion via whole body CT |
| CT_AbdTumor_PETCT_3b1c9155f5.npz | CT_AbdTumor | Lesion  identification in whole body CT imaging | 0.0000 | 0.0000 | 漏检 | Lesion  identification in whole body CT imaging |
| CT_AbdTumor_PETCT_3fd361ec14.npz | CT_AbdTumor | Lesion in whole body CT | 0.0000 | 0.0000 | 漏检 | Lesion in whole body CT |
| CT_AbdTumor_PETCT_42e9f16c09.npz | CT_AbdTumor | Detection of lesion via whole body CT | 0.0000 | 0.0000 | 漏检 | Detection of lesion via whole body CT |
| CT_AbdTumor_PETCT_4c9e7be363.npz | CT_AbdTumor | Lesion delineation in whole body CT imaging | 0.0000 | 0.0000 | 漏检 | Lesion delineation in whole body CT imaging |
| CT_AbdTumor_PETCT_661ddc60e0.npz | CT_AbdTumor | CT imaging of the lesion in the whole body region | 0.0000 | 0.0000 | 漏检 | CT imaging of the lesion in the whole body region |
| CT_AbdTumor_PETCT_6d62e15c29.npz | CT_AbdTumor | CT imaging of the lesion in the whole body region | 0.0000 | 0.0000 | 漏检 | CT imaging of the lesion in the whole body region |
| CT_AbdTumor_PETCT_77bceab232.npz | CT_AbdTumor | Lesion in whole body CT | 0.0000 | 0.0000 | 漏检 | Lesion in whole body CT |
| CT_AbdTumor_PETCT_7ed037687a.npz | CT_AbdTumor | CT imaging of the lesion in the whole body region | 0.0000 | 0.0000 | 漏检 | CT imaging of the lesion in the whole body region |
| CT_AbdTumor_PETCT_b04be2846e.npz | CT_AbdTumor | Detection of lesion via whole body CT | 0.0000 | 0.0000 | 漏检 | Detection of lesion via whole body CT |
| CT_AbdTumor_PETCT_b41bc7c1e5.npz | CT_AbdTumor | Lesion in whole body CT | 0.0000 | 0.0000 | 漏检 | Lesion in whole body CT |
| CT_AbdTumor_PETCT_be3e55a32f.npz | CT_AbdTumor | Lesion delineation in whole body CT imaging | 0.0000 | 0.0000 | 漏检 | Lesion delineation in whole body CT imaging |
| CT_AbdTumor_PETCT_d8d9e52cd5.npz | CT_AbdTumor | Lesion in whole body CT | 0.0000 | 0.0000 | 漏检 | Lesion in whole body CT |
| CT_AbdTumor_PETCT_da6161d7eb.npz | CT_AbdTumor | Visualization of the lesion in whole body CT scans | 0.0000 | 0.0000 | 漏检 | Visualization of the lesion in whole body CT scans |
| CT_AbdTumor_PETCT_f1ca0f7c4c.npz | CT_AbdTumor | Lesion delineation in whole body CT imaging | 0.0000 | 0.0000 | 漏检 | Lesion delineation in whole body CT imaging |
| CT_AbdTumor_case_00517.npz | CT_AbdTumor | kidney | 0.0000 | 0.0000 | 漏检 | Lesions within the renal parenchyma characterized by abdominal CT |
| CT_AbdTumor_colon_141.npz | CT_AbdTumor | colon | 0.0000 | 0.0000 | 漏检 | Visualization of colon cancer primaries in abdominal CT imaging |
| CT_AbdTumor_colon_181.npz | CT_AbdTumor | colon | 0.0000 | 0.0000 | 漏检 | Presence of colon cancer primaries detected in abdominal CT images |
| CT_AbdTumor_hepaticvessel_053.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Intra-abdominal hepatic neoplasms assessed with multiphase CT protocols |
| CT_AbdTumor_hepaticvessel_123.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Liver tumors detected in abdominal CT imaging |
| CT_AbdTumor_hepaticvessel_379.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Intra-abdominal hepatic neoplasms assessed with multiphase CT protocols |
| CT_AbdTumor_hepaticvessel_393.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Hepatic neoplasms identified via computed tomography of the abdomen |
| CT_AbdTumor_liver_127.npz | CT_AbdTumor | liver | 0.0000 | 0.0000 | 漏检 | Pathological hepatic foci localized in abdominal tomographic imaging |
| CT_AbdTumor_pancreas_010.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic masses mapped through tomographic imaging of the abdominal cavity |
| CT_AbdTumor_pancreas_051.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic lesions observed in volumetric abdominal CT acquisitions |
| CT_AbdTumor_pancreas_056.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreas tumors detected in abdominal CT imaging |
| CT_AbdTumor_pancreas_210.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic neoplasms identified via computed tomography of the abdomen |
| CT_AbdTumor_pancreas_225.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreas tumors characterized by contrast-enhanced CT of the abdomen |
| CT_AbdTumor_pancreas_261.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreas tumors detected in abdominal CT imaging |
| CT_AbdTumor_pancreas_321.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic lesions observed in volumetric abdominal CT acquisitions |
| CT_AbdTumor_pancreas_334.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreas tumors characterized by contrast-enhanced CT of the abdomen |
| CT_AbdTumor_pancreas_345.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreas tumors characterized by contrast-enhanced CT of the abdomen |
| CT_AbdTumor_pancreas_356.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pathological pancreatic foci localized in abdominal tomographic imaging |
| CT_AbdTumor_pancreas_402.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic masses mapped through tomographic imaging of the abdominal cavity |
| CT_AbdTumor_pancreas_404.npz | CT_AbdTumor | pancreas | 0.0000 | 0.0000 | 漏检 | Pancreatic lesions observed in volumetric abdominal CT acquisitions |

## 下一步实验

1. 先做 prompt ensemble，不接入 SAM3。
2. 优先选择 `F1=0` 或 `F1<0.5 且 DSC_TP>=0.75` 的病例。
3. 比较原始 prompt、器官+lesion prompt、疾病名称 prompt、通用 lesion prompt 的 union 结果。
4. 指标只看 `F1`、`Recall`、`Precision`、`DSC_TP`，其中 F1 和 Recall 优先。
