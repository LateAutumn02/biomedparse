# BiomedParse full_survey 逐标签评估报告

本报告复用 full_survey 已有指标；对多标签语义分割病例，在已有预测或补跑预测的基础上逐标签计算 Dice。

## 总览

- 平均 Dice > 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：28 种
- 已完成评估但平均 Dice <= 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：67 种
- 平均 Dice >= 0.75 的器官/结构（器官名称去重，按最佳数据集证据）：59 种
- 平均 Dice > 0.85 的器官/结构（器官名称去重，跨数据集合并均值）：11 种
- 平均 Dice >= 0.75 的器官/结构（器官名称去重，跨数据集合并均值）：45 种
- 平均 Dice > 0.85 的数据集-器官/结构组合：49 个
- 平均 Dice >= 0.75 的数据集-器官/结构组合：104 个
- 平均 DSC_TP >= 0.75 的肿瘤/实例分割组：18 个
- 尚未完成逐标签补跑的多标签语义病例：33 例
- 尚未完成逐标签补跑的数据集：9 个
- 分割准确度仍未知的器官/结构名称：86 个
- 分割准确度仍未知的数据集-器官/结构组合：159 个

## 分割准确度达标的器官/结构（去重）

达标标准采用项目指标口径：平均 Dice > 0.85。同一个器官在多个数据集中出现时，只保留平均 Dice 最高的数据集作为依据，同时保留跨数据集合并均值供审阅。

| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |
|---|---|---:|---:|---:|---:|---|---|
| 右肺 | right lung | CT_LungMasks | 46 | 0.9780 | 0.8576 | CT_LungMasks,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 肝脏 | liver | CT_AbdomenAtlas | 88 | 0.9763 | 0.9603 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 左肺 | left lung | CT_TCIA-LCTSC | 6 | 0.9703 | 0.8902 | CT_LungMasks,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 脾脏 | spleen | CT_AMOS | 28 | 0.9687 | 0.8633 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 主动脉 | aorta | CT_AMOS | 28 | 0.9472 | 0.8729 | CT_AMOS,CT_AbdomenAtlas,CT_Aorta,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 前列腺 | prostate | MR_ProstateT2 | 34 | 0.9445 | 0.8582 | CT_TotalSeg,MR_ProstateT2,MR_totalseg | 复用 full_survey 单标签病例指标 |
| 前列腺移行区 | prostate transition zone | MR_ProstateADC | 28 | 0.9376 | 0.9376 | MR_ProstateADC | 复用 full_survey 单标签病例指标 |
| 左心室 | left ventricle | US_Cardiac | 100 | 0.9362 | 0.7621 | MR_heart-ACDC,US_Cardiac | 重跑预测后逐标签计算 |
| 气道树 | airway tree | CT_AirwayTree | 19 | 0.9351 | 0.9351 | CT_AirwayTree | 复用 full_survey 单标签病例指标 |
| 右肾 | right kidney | MR_CHAOS-T2 | 2 | 0.9245 | 0.7598 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 心脏 | heart | CT_TCIA-LCTSC | 6 | 0.9207 | 0.8029 | CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg,US_Cardiac | 重跑预测后逐标签计算 |
| 左肾 | left kidney | MR_CHAOS-T2 | 2 | 0.9203 | 0.7711 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 左心房 | left atrium | US_Cardiac | 73 | 0.9160 | 0.9156 | MR_Heart,US_Cardiac | 重跑预测后逐标签计算 |
| 右股骨 | right femur | CT_TotalSeg | 5 | 0.9130 | 0.5294 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 脑 | brain | CT_TotalSeg | 16 | 0.9061 | 0.7723 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 胃 | stomach | CT_AMOS | 28 | 0.9045 | 0.8392 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 脊髓 | spinal cord | CT_TCIA-LCTSC | 6 | 0.9042 | 0.8258 | CT_HaN-Seg,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 下腔静脉 | inferior vena cava | CT_AMOS | 28 | 0.9013 | 0.8042 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 膀胱 | urinary bladder | CT_AMOS | 27 | 0.8957 | 0.7877 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左臀中肌 | left gluteus medius | CT_TotalSeg | 7 | 0.8865 | 0.6658 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右侧椎旁固有肌 | right autochthon | CT_TotalSeg | 29 | 0.8751 | 0.7761 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 心肌 | myocardium | US_Cardiac | 100 | 0.8716 | 0.7130 | MR_heart-ACDC,US_Cardiac | 重跑预测后逐标签计算 |
| 右髂腰肌 | right iliopsoas | CT_TotalSeg | 14 | 0.8669 | 0.8279 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右臀小肌 | right gluteus minimus | MR_totalseg | 1 | 0.8659 | 0.8328 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左髂腰肌 | left iliopsoas | CT_TotalSeg | 14 | 0.8648 | 0.7864 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 气管 | trachea | CT_TotalSeg | 19 | 0.8609 | 0.8609 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 口腔 | oral cavity | CT_HaN-Seg | 4 | 0.8600 | 0.8600 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右臀中肌 | right gluteus medius | CT_TotalSeg | 8 | 0.8504 | 0.7186 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |

## 已评估但未达标的器官/结构（去重）

未达标标准：按最佳数据集证据统计，平均 Dice <= 0.85。该表只列已经有逐标签 Dice 的器官/结构；仍缺补跑的放在后面的“分割准确度仍未知”部分。

| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |
|---|---|---:|---:|---:|---:|---|---|
| 右臀大肌 | right gluteus maximus | CT_TotalSeg | 6 | 0.8476 | 0.6716 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 颅骨 | skull | CT_TotalSeg | 17 | 0.8448 | 0.8448 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 胰腺 | pancreas | CT_AMOS | 28 | 0.8415 | 0.7143 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 左侧椎旁固有肌 | left autochthon | CT_TotalSeg | 29 | 0.8407 | 0.7563 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| FLAIR 高信号区 | FLAIR hyperintensity | MR_BraTS-T2f | 135 | 0.8395 | 0.8061 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| 食管 | esophagus | CT_AMOS | 28 | 0.8391 | 0.7812 | CT_AMOS,CT_AbdomenAtlas,CT_HaN-Seg,CT_TCIA-LCTSC,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 右髋骨 | right hip | CT_TotalSeg | 10 | 0.8198 | 0.6737 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左臀小肌 | left gluteus minimus | CT_TotalSeg | 6 | 0.8148 | 0.7216 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 脑干 | brainstem | CT_HaN-Seg | 4 | 0.8148 | 0.8148 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 上腔静脉 | superior vena cava | CT_TotalSeg | 39 | 0.8131 | 0.8131 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右髂静脉 | right iliac vein | CT_TotalSeg | 15 | 0.8075 | 0.6416 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右腮腺 | right parotid gland | CT_HaN-Seg | 4 | 0.8044 | 0.8044 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| prostate/uterus | prostate/uterus | CT_AMOS | 27 | 0.8017 | 0.8017 | CT_AMOS | 重跑预测后逐标签计算 |
| 甲状腺 | thyroid | CT_TotalSeg | 17 | 0.8008 | 0.7925 | CT_HaN-Seg,CT_TotalSeg | 重跑预测后逐标签计算 |
| 右眼球 | right eyeball | CT_HaN-Seg | 8 | 0.7938 | 0.7938 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左腮腺 | left parotid gland | CT_HaN-Seg | 4 | 0.7867 | 0.7867 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 前庭神经鞘瘤 | vestibular schwannoma | MR_crossmoda | 44 | 0.7863 | 0.7863 | MR_crossmoda | 重跑预测后逐标签计算 |
| 左髋骨 | left hip | CT_TotalSeg | 10 | 0.7785 | 0.6765 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左眼球 | left eyeball | CT_HaN-Seg | 8 | 0.7687 | 0.7687 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左髂静脉 | left iliac vein | CT_TotalSeg | 17 | 0.7672 | 0.6257 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 头臂干 | brachiocephalic trunk | CT_TotalSeg | 33 | 0.7670 | 0.7670 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左头臂静脉 | left brachiocephalic vein | CT_TotalSeg | 33 | 0.7666 | 0.7666 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左心耳 | left atrial appendage | CT_TotalSeg | 25 | 0.7655 | 0.7655 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右头臂静脉 | right brachiocephalic vein | CT_TotalSeg | 33 | 0.7653 | 0.7653 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左股骨 | left femur | CT_TotalSeg | 6 | 0.7600 | 0.4560 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右锁骨下动脉 | right subclavian artery | CT_TotalSeg | 34 | 0.7598 | 0.7598 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 椎骨 | vertebrae | MR_totalseg | 14 | 0.7594 | 0.7594 | MR_totalseg | 重跑预测后逐标签计算 |
| 胆囊 | gallbladder | CT_AbdomenAtlas | 87 | 0.7590 | 0.7133 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 右锁骨 | right clavicle | CT_TotalSeg | 15 | 0.7548 | 0.7548 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左锁骨下动脉 | left subclavian artery | CT_TotalSeg | 35 | 0.7534 | 0.7534 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 十二指肠 | duodenum | CT_AMOS | 28 | 0.7529 | 0.6238 | CT_AMOS,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 术后切除腔 | resection cavity | MR_BraTS-T1n | 119 | 0.7418 | 0.7191 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| 结肠 | colon | CT_TotalSeg | 18 | 0.7369 | 0.6030 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 小肠 | small bowel | CT_TotalSeg | 15 | 0.7307 | 0.6420 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右下颌下腺 | right submandibular gland | CT_HaN-Seg | 4 | 0.7266 | 0.7266 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左下颌下腺 | left submandibular gland | CT_HaN-Seg | 4 | 0.7253 | 0.7253 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左锁骨 | left clavicle | CT_TotalSeg | 17 | 0.7218 | 0.7218 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 肺静脉 | pulmonary vein | CT_TotalSeg | 32 | 0.7194 | 0.7194 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左肩胛骨 | left scapula | CT_TotalSeg | 19 | 0.7172 | 0.7172 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 强化组织 | enhancing tissue | MR_BraTS-T1c | 104 | 0.7141 | 0.5562 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| 左颈总动脉 | left common carotid artery | CT_TotalSeg | 34 | 0.7120 | 0.7120 | CT_TotalSeg | 重跑预测后逐标签计算 |
| right carotid artery | right carotid artery | CT_HaN-Seg | 4 | 0.6946 | 0.6946 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右肩胛骨 | right scapula | CT_TotalSeg | 16 | 0.6897 | 0.6897 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右髂动脉 | right iliac artery | CT_TotalSeg | 17 | 0.6764 | 0.5943 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左臀大肌 | left gluteus maximus | CT_TotalSeg | 8 | 0.6424 | 0.5521 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右颈总动脉 | right common carotid artery | CT_TotalSeg | 32 | 0.6316 | 0.6316 | CT_TotalSeg | 重跑预测后逐标签计算 |
| left carotid artery | left carotid artery | CT_HaN-Seg | 4 | 0.6162 | 0.6162 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| lips | lips | CT_HaN-Seg | 4 | 0.6034 | 0.6034 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左髂动脉 | left iliac artery | CT_TotalSeg | 21 | 0.5879 | 0.5478 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| right lacrimal gland | right lacrimal gland | CT_HaN-Seg | 4 | 0.5852 | 0.5852 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| larynx glottis | larynx glottis | CT_HaN-Seg | 8 | 0.5850 | 0.5850 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右肱骨 | right humerus | CT_TotalSeg | 8 | 0.5811 | 0.5634 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 骶骨 | sacrum | MR_totalseg | 3 | 0.5671 | 0.5671 | MR_totalseg | 重跑预测后逐标签计算 |
| cricopharyngeal inlet | cricopharyngeal inlet | CT_HaN-Seg | 4 | 0.5587 | 0.5587 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左肱骨 | left humerus | CT_TotalSeg | 8 | 0.5442 | 0.5217 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| left cochlea | left cochlea | MR_crossmoda | 22 | 0.5439 | 0.5171 | CT_HaN-Seg,MR_crossmoda | 重跑预测后逐标签计算 |
| pituitary gland | pituitary gland | CT_HaN-Seg | 4 | 0.5323 | 0.5323 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| right cochlea | right cochlea | MR_crossmoda | 22 | 0.5299 | 0.4910 | CT_HaN-Seg,MR_crossmoda | 重跑预测后逐标签计算 |
| 非强化肿瘤核心 | non-enhancing tumor core | MR_BraTS-T1c | 70 | 0.5253 | 0.3691 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| right optic nerve | right optic nerve | CT_HaN-Seg | 4 | 0.5169 | 0.5169 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 椎间盘 | intervertebral disc | MR_totalseg | 14 | 0.5039 | 0.5039 | MR_totalseg | 重跑预测后逐标签计算 |
| buccal mucosa | buccal mucosa | CT_HaN-Seg | 4 | 0.4975 | 0.4975 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| left optic nerve | left optic nerve | CT_HaN-Seg | 4 | 0.4631 | 0.4631 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右心室 | right ventricle | MR_heart-ACDC | 60 | 0.4560 | 0.4560 | MR_heart-ACDC | 重跑预测后逐标签计算 |
| left lacrimal gland | left lacrimal gland | CT_HaN-Seg | 4 | 0.3703 | 0.3703 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| optic chiasm | optic chiasm | CT_HaN-Seg | 4 | 0.2903 | 0.2903 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| arytenoids | arytenoids | CT_HaN-Seg | 4 | 0.2481 | 0.2481 | CT_HaN-Seg | 重跑预测后逐标签计算 |

## Dice > 0.85 的数据集-器官/结构组合

这一节保留每条结论的数据集来源；因此同一器官可能在不同数据集中重复出现。

| 器官/结构 | 数据集 | 病例数 | 平均 Dice | 最低 Dice | 指标来源 |
|---|---:|---:|---:|---:|---|
| right lung | CT_LungMasks | 46 | 0.9780 | 0.9638 | 重跑预测后逐标签计算 |
| liver | CT_AbdomenAtlas | 88 | 0.9763 | 0.8187 | 重跑预测后逐标签计算 |
| left lung | CT_TCIA-LCTSC | 6 | 0.9703 | 0.9418 | 重跑预测后逐标签计算 |
| left lung | CT_LungMasks | 46 | 0.9695 | 0.8050 | 重跑预测后逐标签计算 |
| liver | CT_AMOS | 28 | 0.9695 | 0.8921 | 重跑预测后逐标签计算 |
| spleen | CT_AMOS | 28 | 0.9687 | 0.8787 | 重跑预测后逐标签计算 |
| right lung | CT_TCIA-LCTSC | 6 | 0.9650 | 0.9363 | 重跑预测后逐标签计算 |
| spleen | CT_AbdomenAtlas | 88 | 0.9609 | 0.8536 | 重跑预测后逐标签计算 |
| liver | MR_AMOSMR | 6 | 0.9572 | 0.9267 | 重跑预测后逐标签计算 |
| liver | MR_CHAOS-T1 | 2 | 0.9548 | 0.9468 | 重跑预测后逐标签计算 |
| spleen | MR_CHAOS-T2 | 2 | 0.9510 | 0.9405 | 重跑预测后逐标签计算 |
| aorta | CT_AMOS | 28 | 0.9472 | 0.8970 | 重跑预测后逐标签计算 |
| liver | MR_CHAOS-T2 | 2 | 0.9463 | 0.9300 | 重跑预测后逐标签计算 |
| prostate | MR_ProstateT2 | 34 | 0.9445 | 0.8791 | 复用 full_survey 单标签病例指标 |
| liver | CT_TotalSeg | 15 | 0.9418 | 0.7432 | 重跑预测后逐标签计算 |
| spleen | MR_AMOSMR | 6 | 0.9400 | 0.9061 | 重跑预测后逐标签计算 |
| spleen | MR_CHAOS-T1 | 2 | 0.9379 | 0.9242 | 重跑预测后逐标签计算 |
| prostate transition zone | MR_ProstateADC | 28 | 0.9376 | 0.8676 | 复用 full_survey 单标签病例指标 |
| left ventricle | US_Cardiac | 100 | 0.9362 | 0.8453 | 重跑预测后逐标签计算 |
| airway tree | CT_AirwayTree | 19 | 0.9351 | 0.8992 | 复用 full_survey 单标签病例指标 |
| right kidney | MR_CHAOS-T2 | 2 | 0.9245 | 0.8972 | 重跑预测后逐标签计算 |
| heart | CT_TCIA-LCTSC | 6 | 0.9207 | 0.8710 | 重跑预测后逐标签计算 |
| left kidney | MR_CHAOS-T2 | 2 | 0.9203 | 0.8961 | 重跑预测后逐标签计算 |
| left atrium | US_Cardiac | 73 | 0.9160 | 0.6750 | 重跑预测后逐标签计算 |
| right kidney | MR_CHAOS-T1 | 2 | 0.9136 | 0.9132 | 重跑预测后逐标签计算 |
| right femur | CT_TotalSeg | 5 | 0.9130 | 0.8176 | 重跑预测后逐标签计算 |
| left kidney | MR_CHAOS-T1 | 2 | 0.9120 | 0.9013 | 重跑预测后逐标签计算 |
| heart | US_Cardiac | 27 | 0.9100 | 0.7026 | 重跑预测后逐标签计算 |
| left lung | MR_totalseg | 7 | 0.9076 | 0.6988 | 重跑预测后逐标签计算 |
| brain | CT_TotalSeg | 16 | 0.9061 | 0.7302 | 重跑预测后逐标签计算 |
| stomach | CT_AMOS | 28 | 0.9045 | 0.3333 | 重跑预测后逐标签计算 |
| spinal cord | CT_TCIA-LCTSC | 6 | 0.9042 | 0.8664 | 重跑预测后逐标签计算 |
| left atrium | MR_Heart | 2 | 0.9027 | 0.8831 | 复用 full_survey 单标签病例指标 |
| inferior vena cava | CT_AMOS | 28 | 0.9013 | 0.7027 | 重跑预测后逐标签计算 |
| aorta | CT_TotalSeg | 56 | 0.8994 | 0.5372 | 重跑预测后逐标签计算 |
| urinary bladder | CT_AMOS | 27 | 0.8957 | 0.4042 | 重跑预测后逐标签计算 |
| left gluteus medius | CT_TotalSeg | 7 | 0.8865 | 0.8641 | 重跑预测后逐标签计算 |
| aorta | CT_AbdomenAtlas | 89 | 0.8792 | 0.0000 | 重跑预测后逐标签计算 |
| right autochthon | CT_TotalSeg | 29 | 0.8751 | 0.5909 | 重跑预测后逐标签计算 |
| myocardium | US_Cardiac | 100 | 0.8716 | 0.7589 | 重跑预测后逐标签计算 |
| stomach | MR_AMOSMR | 6 | 0.8676 | 0.7724 | 重跑预测后逐标签计算 |
| right iliopsoas | CT_TotalSeg | 14 | 0.8669 | 0.7174 | 重跑预测后逐标签计算 |
| right gluteus minimus | MR_totalseg | 1 | 0.8659 | 0.8659 | 重跑预测后逐标签计算 |
| left iliopsoas | CT_TotalSeg | 14 | 0.8648 | 0.7453 | 重跑预测后逐标签计算 |
| aorta | MR_AMOSMR | 6 | 0.8648 | 0.8156 | 重跑预测后逐标签计算 |
| trachea | CT_TotalSeg | 19 | 0.8609 | 0.7227 | 重跑预测后逐标签计算 |
| oral cavity | CT_HaN-Seg | 4 | 0.8600 | 0.7831 | 重跑预测后逐标签计算 |
| stomach | CT_AbdomenAtlas | 88 | 0.8597 | 0.0000 | 重跑预测后逐标签计算 |
| right gluteus medius | CT_TotalSeg | 8 | 0.8504 | 0.7265 | 重跑预测后逐标签计算 |

## 肿瘤/实例分割结果

| 肿瘤/实例类别 | 数据集 | 病例数 | 平均 DSC_TP | 指标来源 |
|---|---:|---:|---:|---|
| Adrenocortical carcinoma in abdominal CT imaging | CT_AbdTumor | 1 | 0.9689 | 复用 full_survey 实例病例指标 |
| Abdominal CT depiction of adrenocortical carcinoma | CT_AbdTumor | 2 | 0.9406 | 复用 full_survey 实例病例指标 |
| head-neck cancer | CT_GTVpEnhance | 14 | 0.9343 | 复用 full_survey 实例病例指标 |
| Canal delineation in spinal MR imaging | MR_Spider | 5 | 0.9179 | 复用 full_survey 实例病例指标 |
| head-neck cancer | CT_GTVpNCCT | 10 | 0.9175 | 复用 full_survey 实例病例指标 |
| COVID-19 infection | CT_COVID19-CT-Seg-Bench | 1 | 0.8958 | 复用 full_survey 实例病例指标 |
| spinal canal | MR_Spider | 39 | 0.8915 | 复用 full_survey 实例病例指标 |
| Spine MR showing IVD structures | MR_Spider | 3 | 0.8764 | 复用 full_survey 实例病例指标 |
| intervertebral disc | MR_Spider | 32 | 0.8730 | 复用 full_survey 实例病例指标 |
| IVD delineation in spinal MR imaging | MR_Spider | 9 | 0.8607 | 复用 full_survey 实例病例指标 |
| kidney | CT_AbdTumor | 48 | 0.8572 | 复用 full_survey 实例病例指标 |
| lung lesion | CT_LungLesions | 6 | 0.8086 | 复用 full_survey 实例病例指标 |
| lung | CT_COVID-19-20-CT-SegChallenge | 4 | 0.8063 | 复用 full_survey 实例病例指标 |
| Lesion segmentation in whole body CT | CT_AbdTumor | 3 | 0.7964 | 复用 full_survey 实例病例指标 |
| Detection of lesion metabolic activity via whole body PET | PET_autoPET | 7 | 0.7736 | 复用 full_survey 实例病例指标 |
| Lesion in whole body PET | PET_autoPET | 6 | 0.7702 | 复用 full_survey 实例病例指标 |
| Quantitative analysis of lesion FDG uptake in whole body PET. | PET_autoPET | 9 | 0.7687 | 复用 full_survey 实例病例指标 |
| Visualization of the lesion in whole body PET scans | PET_autoPET | 5 | 0.7518 | 复用 full_survey 实例病例指标 |
| Lesion observed in whole body CT imaging | CT_AbdTumor | 2 | 0.7337 | 复用 full_survey 实例病例指标 |
| white matter hyperintensities | MR_WMH | 34 | 0.7319 | 复用 full_survey 实例病例指标 |
| liver | CT_AbdTumor | 48 | 0.7317 | 复用 full_survey 实例病例指标 |
| vertebrae | MR_Spider | 44 | 0.7290 | 复用 full_survey 实例病例指标 |
| PET imaging of the lesion in the whole body region | PET_autoPET | 9 | 0.7082 | 复用 full_survey 实例病例指标 |
| head/brain tumor | MR_Head | 29 | 0.7021 | 复用 full_survey 实例病例指标 |
| PET lesion | PET_autoPET | 9 | 0.7010 | 复用 full_survey 实例病例指标 |
| brain | Microscopy_SELMA3D | 67 | 0.6851 | 复用 full_survey 实例病例指标 |
| Lesion segmentation in whole body PET | PET_autoPET | 7 | 0.6815 | 复用 full_survey 实例病例指标 |
| Adrenocortical carcinoma features in abdominal CT studies | CT_AbdTumor | 1 | 0.6812 | 复用 full_survey 实例病例指标 |
| colon | CT_AbdTumor | 12 | 0.6774 | 复用 full_survey 实例病例指标 |
| COVID-19 infection | CT_COVID-19-20-CT-SegChallenge | 16 | 0.6644 | 复用 full_survey 实例病例指标 |
| Lesion observed in whole body PET imaging | PET_autoPET | 9 | 0.6617 | 复用 full_survey 实例病例指标 |
| lung | CT_LungLesions | 10 | 0.6429 | 复用 full_survey 实例病例指标 |
| stroke lesion | MR_ISLES2022 | 23 | 0.6177 | 复用 full_survey 实例病例指标 |
| neural activity marker | Microscopy_SELMA3D | 16 | 0.5806 | 复用 full_survey 实例病例指标 |
| PET-based localization of the lesion in the whole body | PET_autoPET | 8 | 0.5775 | 复用 full_survey 实例病例指标 |
| lymph node | CT_LNQ | 27 | 0.5765 | 复用 full_survey 实例病例指标 |
| pancreas | CT_AbdTumor | 34 | 0.5403 | 复用 full_survey 实例病例指标 |
| Visualization of the lesion in whole body CT scans | CT_AbdTumor | 6 | 0.4940 | 复用 full_survey 实例病例指标 |
| CT-based localization of the lesion in the whole body | CT_AbdTumor | 5 | 0.4610 | 复用 full_survey 实例病例指标 |
| brain | MR_ISLES2022 | 23 | 0.4589 | 复用 full_survey 实例病例指标 |
| CT imaging of the lesion in the whole body region | CT_AbdTumor | 8 | 0.4575 | 复用 full_survey 实例病例指标 |
| Lesion delineation in whole body CT imaging | CT_AbdTumor | 7 | 0.4141 | 复用 full_survey 实例病例指标 |
| Lesion  identification in whole body CT imaging | CT_AbdTumor | 2 | 0.4021 | 复用 full_survey 实例病例指标 |
| Detection of lesion via whole body CT | CT_AbdTumor | 6 | 0.2575 | 复用 full_survey 实例病例指标 |
| Lesion in whole body CT | CT_AbdTumor | 6 | 0.2436 | 复用 full_survey 实例病例指标 |
| prostate lesion | MR_QIN-PROSTATE-Lesion | 6 | 0.1355 | 复用 full_survey 实例病例指标 |
| prostate lesion | MR_QIN-PROSTATE-Prostate | 8 | 0.0000 | 复用 full_survey 实例病例指标 |

## 尚未完成逐标签补跑的数据集

| 数据集 | 未完成病例数 |
|---|---:|
| CT_TotalSeg | 19 |
| MR_totalseg | 4 |
| CT_totalseg-vertebrae | 3 |
| CT_AMOS | 2 |
| CT_AbdomenAtlas | 1 |
| US_Low-limb-Leg15 | 1 |
| US_Low-limb-Leg16 | 1 |
| US_Low-limb-Leg35 | 1 |
| US_Low-limb-Leg40 | 1 |

## 分割准确度仍未知的器官/结构

以下为仍缺逐标签 Dice 的数据集-器官/结构组合；同一器官在不同数据集或模态中单独计数。

| 数据集 | 器官/结构 | 涉及病例数 |
|---|---|---:|
| CT_TotalSeg | spleen | 13 |
| CT_TotalSeg | left kidney | 12 |
| CT_TotalSeg | right kidney | 12 |
| CT_TotalSeg | right lung | 12 |
| CT_totalseg-vertebrae | vertebra T1 | 12 |
| CT_TotalSeg | aorta | 9 |
| CT_TotalSeg | brachiocephalic trunk | 9 |
| CT_TotalSeg | heart | 9 |
| CT_TotalSeg | inferior vena cava | 9 |
| CT_TotalSeg | left atrial appendage | 9 |
| CT_TotalSeg | left brachiocephalic vein | 9 |
| CT_TotalSeg | left common carotid artery | 9 |
| CT_TotalSeg | left iliac artery | 9 |
| CT_TotalSeg | left iliac vein | 9 |
| CT_TotalSeg | left subclavian artery | 9 |
| CT_TotalSeg | pulmonary vein | 9 |
| CT_TotalSeg | right brachiocephalic vein | 9 |
| CT_TotalSeg | right common carotid artery | 9 |
| CT_TotalSeg | right iliac artery | 9 |
| CT_TotalSeg | right iliac vein | 9 |
| CT_TotalSeg | right subclavian artery | 9 |
| CT_TotalSeg | superior vena cava | 9 |
| CT_TotalSeg | left lung | 8 |
| MR_totalseg | left kidney | 8 |
| MR_totalseg | right kidney | 8 |
| MR_totalseg | spleen | 8 |
| CT_TotalSeg | brain | 6 |
| CT_TotalSeg | left autochthon | 6 |
| CT_TotalSeg | left clavicle | 6 |
| CT_TotalSeg | left femur | 6 |
| CT_TotalSeg | left gluteus maximus | 6 |
| CT_TotalSeg | left gluteus medius | 6 |
| CT_TotalSeg | left gluteus minimus | 6 |
| CT_TotalSeg | left hip | 6 |
| CT_TotalSeg | left humerus | 6 |
| CT_TotalSeg | left iliopsoas | 6 |
| CT_TotalSeg | left scapula | 6 |
| CT_TotalSeg | right autochthon | 6 |
| CT_TotalSeg | right clavicle | 6 |
| CT_TotalSeg | right femur | 6 |
| CT_TotalSeg | right gluteus maximus | 6 |
| CT_TotalSeg | right gluteus medius | 6 |
| CT_TotalSeg | right gluteus minimus | 6 |
| CT_TotalSeg | right hip | 6 |
| CT_TotalSeg | right humerus | 6 |
| CT_TotalSeg | right iliopsoas | 6 |
| CT_TotalSeg | right scapula | 6 |
| CT_TotalSeg | skull | 6 |
| CT_TotalSeg | spinal cord | 6 |
| CT_AMOS | left kidney | 4 |
| CT_AMOS | right kidney | 4 |
| CT_TotalSeg | colon | 4 |
| CT_TotalSeg | duodenum | 4 |
| CT_TotalSeg | esophagus | 4 |
| CT_TotalSeg | gallbladder | 4 |
| CT_TotalSeg | liver | 4 |
| CT_TotalSeg | pancreas | 4 |
| CT_TotalSeg | prostate | 4 |
| CT_TotalSeg | small bowel | 4 |
| CT_TotalSeg | stomach | 4 |
| CT_TotalSeg | thyroid | 4 |
| CT_TotalSeg | trachea | 4 |
| CT_TotalSeg | urinary bladder | 4 |
| MR_totalseg | aorta | 4 |
| MR_totalseg | brain | 4 |
| MR_totalseg | colon | 4 |
| MR_totalseg | duodenum | 4 |
| MR_totalseg | esophagus | 4 |
| MR_totalseg | gallbladder | 4 |
| MR_totalseg | heart | 4 |
| MR_totalseg | inferior vena cava | 4 |
| MR_totalseg | intervertebral disc | 4 |
| MR_totalseg | left autochthon | 4 |
| MR_totalseg | left femur | 4 |
| MR_totalseg | left gluteus maximus | 4 |
| MR_totalseg | left gluteus medius | 4 |
| MR_totalseg | left gluteus minimus | 4 |
| MR_totalseg | left hip | 4 |
| MR_totalseg | left humerus | 4 |
| MR_totalseg | left iliac artery | 4 |
| MR_totalseg | left iliac vein | 4 |
| MR_totalseg | left iliopsoas | 4 |
| MR_totalseg | left lung | 4 |
| MR_totalseg | liver | 4 |
| MR_totalseg | pancreas | 4 |
| MR_totalseg | prostate | 4 |
| MR_totalseg | right autochthon | 4 |
| MR_totalseg | right femur | 4 |
| MR_totalseg | right gluteus maximus | 4 |
| MR_totalseg | right gluteus medius | 4 |
| MR_totalseg | right gluteus minimus | 4 |
| MR_totalseg | right hip | 4 |
| MR_totalseg | right humerus | 4 |
| MR_totalseg | right iliac artery | 4 |
| MR_totalseg | right iliac vein | 4 |
| MR_totalseg | right iliopsoas | 4 |
| MR_totalseg | right lung | 4 |
| MR_totalseg | sacrum | 4 |
| MR_totalseg | small bowel | 4 |
| MR_totalseg | spinal cord | 4 |
| MR_totalseg | stomach | 4 |
| MR_totalseg | urinary bladder | 4 |
| MR_totalseg | vertebrae | 4 |
| CT_totalseg-vertebrae | sacrum | 3 |
| CT_totalseg-vertebrae | vertebra C1 | 3 |
| CT_totalseg-vertebrae | vertebra C2 | 3 |
| CT_totalseg-vertebrae | vertebra C3 | 3 |
| CT_totalseg-vertebrae | vertebra C4 | 3 |
| CT_totalseg-vertebrae | vertebra C5 | 3 |
| CT_totalseg-vertebrae | vertebra C6 | 3 |
| CT_totalseg-vertebrae | vertebra C7 | 3 |
| CT_totalseg-vertebrae | vertebra L1 | 3 |
| CT_totalseg-vertebrae | vertebra L2 | 3 |
| CT_totalseg-vertebrae | vertebra L3 | 3 |
| CT_totalseg-vertebrae | vertebra L4 | 3 |
| CT_totalseg-vertebrae | vertebra L5 | 3 |
| CT_totalseg-vertebrae | vertebra S1 | 3 |
| CT_totalseg-vertebrae | vertebra T2 | 3 |
| CT_totalseg-vertebrae | vertebra T3 | 3 |
| CT_totalseg-vertebrae | vertebra T4 | 3 |
| CT_totalseg-vertebrae | vertebra T5 | 3 |
| CT_totalseg-vertebrae | vertebra T6 | 3 |
| CT_totalseg-vertebrae | vertebra T7 | 3 |
| CT_totalseg-vertebrae | vertebra T8 | 3 |
| CT_totalseg-vertebrae | vertebra T9 | 3 |
| CT_AMOS | aorta | 2 |
| CT_AMOS | duodenum | 2 |
| CT_AMOS | esophagus | 2 |
| CT_AMOS | gallbladder | 2 |
| CT_AMOS | inferior vena cava | 2 |
| CT_AMOS | liver | 2 |
| CT_AMOS | pancreas | 2 |
| CT_AMOS | prostate/uterus | 2 |
| CT_AMOS | spleen | 2 |
| CT_AMOS | stomach | 2 |
| CT_AMOS | urinary bladder | 2 |
| CT_AbdomenAtlas | left kidney | 2 |
| CT_AbdomenAtlas | right kidney | 2 |
| CT_AbdomenAtlas | aorta | 1 |
| CT_AbdomenAtlas | esophagus | 1 |
| CT_AbdomenAtlas | gallbladder | 1 |
| CT_AbdomenAtlas | inferior vena cava | 1 |
| CT_AbdomenAtlas | liver | 1 |
| CT_AbdomenAtlas | pancreas | 1 |
| CT_AbdomenAtlas | spleen | 1 |
| CT_AbdomenAtlas | stomach | 1 |
| CT_AbdomenAtlas | urinary bladder | 1 |
| US_Low-limb-Leg15 | gastrocnemius lateralis | 1 |
| US_Low-limb-Leg15 | gastrocnemius medialis | 1 |
| US_Low-limb-Leg15 | soleus | 1 |
| US_Low-limb-Leg16 | gastrocnemius lateralis | 1 |
| US_Low-limb-Leg16 | gastrocnemius medialis | 1 |
| US_Low-limb-Leg16 | soleus | 1 |
| US_Low-limb-Leg35 | gastrocnemius lateralis | 1 |
| US_Low-limb-Leg35 | gastrocnemius medialis | 1 |
| US_Low-limb-Leg35 | soleus | 1 |
| US_Low-limb-Leg40 | gastrocnemius lateralis | 1 |
| US_Low-limb-Leg40 | gastrocnemius medialis | 1 |
| US_Low-limb-Leg40 | soleus | 1 |

## 尚未完成逐标签补跑的病例

这些多标签语义分割病例还需要补跑预测后，才能给出严格的逐器官 Dice 结论。

- CT_AMOS_amos_0214.npz
- CT_AMOS_amos_0287.npz
- CT_AbdomenAtlas_BDMAP_00006548.npz
- CT_TotalSeg_cardiac_s0089.npz
- CT_TotalSeg_cardiac_s0230.npz
- CT_TotalSeg_cardiac_s0365.npz
- CT_TotalSeg_cardiac_s0407.npz
- CT_TotalSeg_cardiac_s0457.npz
- CT_TotalSeg_cardiac_s0485.npz
- CT_TotalSeg_cardiac_s1039.npz
- CT_TotalSeg_cardiac_s1132.npz
- CT_TotalSeg_cardiac_s1278.npz
- CT_TotalSeg_muscles_s0313.npz
- CT_TotalSeg_muscles_s0645.npz
- CT_TotalSeg_muscles_s0898.npz
- CT_TotalSeg_muscles_s1115.npz
- CT_TotalSeg_muscles_s1195.npz
- CT_TotalSeg_muscles_s1427.npz
- CT_TotalSeg_organs_s0380.npz
- CT_TotalSeg_organs_s0753.npz
- CT_TotalSeg_organs_s1257.npz
- CT_TotalSeg_organs_s1427.npz
- CT_totalseg-vertebrae_s0102.npz
- CT_totalseg-vertebrae_s0590.npz
- CT_totalseg-vertebrae_s1256.npz
- MR_totalseg_mr_s0001.npz
- MR_totalseg_mr_s0147.npz
- MR_totalseg_mr_s0226.npz
- MR_totalseg_mr_s0288.npz
- US_Low-limb-Leg15.npz
- US_Low-limb-Leg16.npz
- US_Low-limb-Leg35.npz
- US_Low-limb-Leg40.npz
