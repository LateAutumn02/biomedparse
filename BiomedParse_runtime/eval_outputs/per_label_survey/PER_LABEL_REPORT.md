# BiomedParse full_survey 逐标签评估报告

本报告复用 full_survey 已有指标；对多标签语义分割病例，在已有预测或补跑预测的基础上逐标签计算 Dice。

## 总览

- 平均 Dice > 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：47 种
- 已完成评估但平均 Dice <= 0.85 的器官/结构（器官名称去重，按最佳数据集证据）：68 种
- 平均 Dice >= 0.75 的器官/结构（器官名称去重，按最佳数据集证据）：86 种
- 平均 Dice > 0.85 的器官/结构（器官名称去重，跨数据集合并均值）：32 种
- 平均 Dice >= 0.75 的器官/结构（器官名称去重，跨数据集合并均值）：78 种
- 平均 Dice > 0.85 的数据集-器官/结构组合：83 个
- 平均 Dice >= 0.75 的数据集-器官/结构组合：158 个
- 平均 DSC_TP >= 0.75 的肿瘤/实例分割组：18 个
- 尚未完成逐标签补跑的多标签语义病例：0 例
- 尚未完成逐标签补跑的数据集：0 个
- 分割准确度仍未知的器官/结构名称：0 个
- 分割准确度仍未知的数据集-器官/结构组合：0 个

## 分割准确度达标的器官/结构（去重）

达标标准采用项目指标口径：平均 Dice > 0.85。同一个器官在多个数据集中出现时，只保留平均 Dice 最高的数据集作为依据，同时保留跨数据集合并均值供审阅。

| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |
|---|---|---:|---:|---:|---:|---|---|
| 右肺 | right lung | CT_LungMasks | 46 | 0.9780 | 0.8956 | CT_LungMasks,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 肝脏 | liver | CT_AbdomenAtlas | 89 | 0.9764 | 0.9661 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 左肺 | left lung | CT_TCIA-LCTSC | 6 | 0.9703 | 0.9282 | CT_LungMasks,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 脾脏 | spleen | CT_AMOS | 30 | 0.9687 | 0.8674 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 右臀大肌 | right gluteus maximus | MR_totalseg | 1 | 0.9589 | 0.8705 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 脑 | brain | MR_totalseg | 1 | 0.9489 | 0.9120 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 主动脉 | aorta | CT_AMOS | 30 | 0.9474 | 0.9012 | CT_AMOS,CT_AbdomenAtlas,CT_Aorta,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 前列腺 | prostate | MR_ProstateT2 | 34 | 0.9445 | 0.9034 | CT_TotalSeg,MR_ProstateT2,MR_totalseg | 复用 full_survey 单标签病例指标 |
| 左心室 | left ventricle | MR_heart-ACDC | 30 | 0.9440 | 0.9380 | MR_heart-ACDC,US_Cardiac | 重跑预测后逐标签计算 |
| 前列腺移行区 | prostate transition zone | MR_ProstateADC | 28 | 0.9376 | 0.9376 | MR_ProstateADC | 复用 full_survey 单标签病例指标 |
| 气道树 | airway tree | CT_AirwayTree | 19 | 0.9351 | 0.9351 | CT_AirwayTree | 复用 full_survey 单标签病例指标 |
| 左臀大肌 | left gluteus maximus | MR_totalseg | 1 | 0.9347 | 0.8753 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 胃 | stomach | CT_AbdomenAtlas | 82 | 0.9343 | 0.9018 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 右肾 | right kidney | MR_CHAOS-T2 | 2 | 0.9245 | 0.8417 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 心脏 | heart | CT_TCIA-LCTSC | 6 | 0.9207 | 0.8670 | CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg,US_Cardiac | 重跑预测后逐标签计算 |
| 左肾 | left kidney | MR_CHAOS-T2 | 2 | 0.9203 | 0.8514 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_CHAOS-T1,MR_CHAOS-T2,MR_totalseg | 重跑预测后逐标签计算 |
| 比目鱼肌 | soleus | US_Low-limb-Leg35 | 1 | 0.9193 | 0.8705 | US_Low-limb-Leg15,US_Low-limb-Leg16,US_Low-limb-Leg35,US_Low-limb-Leg40 | 重跑预测后逐标签计算 |
| 右髋骨 | right hip | CT_TotalSeg | 11 | 0.9180 | 0.7854 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左心房 | left atrium | US_Cardiac | 73 | 0.9160 | 0.9156 | MR_Heart,US_Cardiac | 重跑预测后逐标签计算 |
| 右股骨 | right femur | CT_TotalSeg | 5 | 0.9130 | 0.5955 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左股骨 | left femur | CT_TotalSeg | 5 | 0.9120 | 0.9120 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右心室 | right ventricle | MR_heart-ACDC | 30 | 0.9120 | 0.9120 | MR_heart-ACDC | 重跑预测后逐标签计算 |
| 腓肠肌内侧头 | gastrocnemius medialis | US_Low-limb-Leg35 | 1 | 0.9106 | 0.8769 | US_Low-limb-Leg15,US_Low-limb-Leg16,US_Low-limb-Leg35,US_Low-limb-Leg40 | 重跑预测后逐标签计算 |
| 脊髓 | spinal cord | CT_TCIA-LCTSC | 6 | 0.9042 | 0.8258 | CT_HaN-Seg,CT_TCIA-LCTSC,CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 下腔静脉 | inferior vena cava | CT_AMOS | 30 | 0.9022 | 0.8365 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 膀胱 | urinary bladder | CT_AMOS | 29 | 0.8993 | 0.8466 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg | 重跑预测后逐标签计算 |
| 心肌 | myocardium | MR_heart-ACDC | 30 | 0.8975 | 0.8776 | MR_heart-ACDC,US_Cardiac | 重跑预测后逐标签计算 |
| 腓肠肌外侧头 | gastrocnemius lateralis | US_Low-limb-Leg35 | 1 | 0.8922 | 0.8656 | US_Low-limb-Leg15,US_Low-limb-Leg16,US_Low-limb-Leg35,US_Low-limb-Leg40 | 重跑预测后逐标签计算 |
| 颅骨 | skull | CT_TotalSeg | 19 | 0.8898 | 0.8898 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左臀小肌 | left gluteus minimus | MR_totalseg | 1 | 0.8837 | 0.8247 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右侧椎旁固有肌 | right autochthon | CT_TotalSeg | 35 | 0.8822 | 0.8321 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左臀中肌 | left gluteus medius | CT_TotalSeg | 9 | 0.8816 | 0.7989 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 胰腺 | pancreas | CT_AbdomenAtlas | 70 | 0.8807 | 0.8348 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 左锁骨 | left clavicle | CT_TotalSeg | 18 | 0.8805 | 0.8805 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 胆囊 | gallbladder | CT_AbdomenAtlas | 75 | 0.8804 | 0.8120 | CT_AMOS,CT_AbdomenAtlas,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 左侧椎旁固有肌 | left autochthon | CT_TotalSeg | 34 | 0.8797 | 0.8331 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右髂腰肌 | right iliopsoas | CT_TotalSeg | 16 | 0.8749 | 0.8087 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左髋骨 | left hip | CT_TotalSeg | 11 | 0.8704 | 0.7007 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右锁骨 | right clavicle | CT_TotalSeg | 17 | 0.8700 | 0.8700 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右臀小肌 | right gluteus minimus | MR_totalseg | 1 | 0.8659 | 0.8328 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| vertebra T7 | vertebra T7 | CT_totalseg-vertebrae | 1 | 0.8640 | 0.8640 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 气管 | trachea | CT_TotalSeg | 21 | 0.8624 | 0.8624 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右肩胛骨 | right scapula | CT_TotalSeg | 17 | 0.8624 | 0.8624 | CT_TotalSeg | 重跑预测后逐标签计算 |
| vertebra T6 | vertebra T6 | CT_totalseg-vertebrae | 1 | 0.8605 | 0.8605 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 口腔 | oral cavity | CT_HaN-Seg | 4 | 0.8600 | 0.8600 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| vertebra S1 | vertebra S1 | CT_totalseg-vertebrae | 2 | 0.8592 | 0.8592 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| vertebra T3 | vertebra T3 | CT_totalseg-vertebrae | 1 | 0.8527 | 0.8527 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |

## 已评估但未达标的器官/结构（去重）

未达标标准：按最佳数据集证据统计，平均 Dice <= 0.85。该表只列已经有逐标签 Dice 的器官/结构；仍缺补跑的放在后面的“分割准确度仍未知”部分。

| 中文名称 | 原始英文标签 | 最佳证据数据集 | 病例数 | 最佳平均 Dice | 跨数据集合并平均 Dice | 覆盖数据集 | 指标来源 |
|---|---|---:|---:|---:|---:|---|---|
| 右臀中肌 | right gluteus medius | CT_TotalSeg | 10 | 0.8497 | 0.7936 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 上腔静脉 | superior vena cava | CT_TotalSeg | 46 | 0.8434 | 0.8434 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左头臂静脉 | left brachiocephalic vein | CT_TotalSeg | 38 | 0.8433 | 0.8433 | CT_TotalSeg | 重跑预测后逐标签计算 |
| vertebra T4 | vertebra T4 | CT_totalseg-vertebrae | 1 | 0.8421 | 0.8421 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| vertebra T1 | vertebra T1 | CT_totalseg-vertebrae | 7 | 0.8397 | 0.8397 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| FLAIR 高信号区 | FLAIR hyperintensity | MR_BraTS-T2f | 135 | 0.8395 | 0.8061 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| vertebra T5 | vertebra T5 | CT_totalseg-vertebrae | 1 | 0.8377 | 0.8377 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 骶骨 | sacrum | CT_totalseg-vertebrae | 2 | 0.8341 | 0.6739 | CT_totalseg-vertebrae,MR_totalseg | 重跑预测后逐标签计算 |
| 食管 | esophagus | CT_AMOS | 30 | 0.8335 | 0.7912 | CT_AMOS,CT_AbdomenAtlas,CT_HaN-Seg,CT_TCIA-LCTSC,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| vertebra T2 | vertebra T2 | CT_totalseg-vertebrae | 1 | 0.8276 | 0.8276 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| prostate/uterus | prostate/uterus | CT_AMOS | 28 | 0.8273 | 0.8273 | CT_AMOS | 重跑预测后逐标签计算 |
| vertebra T8 | vertebra T8 | CT_totalseg-vertebrae | 1 | 0.8227 | 0.8227 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 左髂腰肌 | left iliopsoas | CT_TotalSeg | 17 | 0.8223 | 0.7740 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| vertebra L1 | vertebra L1 | CT_totalseg-vertebrae | 2 | 0.8174 | 0.8174 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 脑干 | brainstem | CT_HaN-Seg | 4 | 0.8148 | 0.8148 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右肱骨 | right humerus | CT_TotalSeg | 8 | 0.8129 | 0.7457 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右髂静脉 | right iliac vein | CT_TotalSeg | 16 | 0.8091 | 0.6211 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 前庭神经鞘瘤 | vestibular schwannoma | MR_crossmoda | 43 | 0.8046 | 0.8046 | MR_crossmoda | 重跑预测后逐标签计算 |
| 右腮腺 | right parotid gland | CT_HaN-Seg | 4 | 0.8044 | 0.8044 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左肱骨 | left humerus | MR_totalseg | 4 | 0.8012 | 0.7714 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 左心耳 | left atrial appendage | CT_TotalSeg | 32 | 0.7986 | 0.7986 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 术后切除腔 | resection cavity | MR_BraTS-T1n | 111 | 0.7952 | 0.7659 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| 右眼球 | right eyeball | CT_HaN-Seg | 8 | 0.7938 | 0.7938 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 右头臂静脉 | right brachiocephalic vein | CT_TotalSeg | 40 | 0.7928 | 0.7928 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 结肠 | colon | CT_TotalSeg | 21 | 0.7903 | 0.7699 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| vertebra L2 | vertebra L2 | CT_totalseg-vertebrae | 2 | 0.7897 | 0.7897 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 左腮腺 | left parotid gland | CT_HaN-Seg | 4 | 0.7867 | 0.7867 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 甲状腺 | thyroid | CT_TotalSeg | 19 | 0.7863 | 0.7813 | CT_HaN-Seg,CT_TotalSeg | 重跑预测后逐标签计算 |
| 肺静脉 | pulmonary vein | CT_TotalSeg | 38 | 0.7820 | 0.7820 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 头臂干 | brachiocephalic trunk | CT_TotalSeg | 41 | 0.7762 | 0.7762 | CT_TotalSeg | 重跑预测后逐标签计算 |
| vertebra T9 | vertebra T9 | CT_totalseg-vertebrae | 1 | 0.7742 | 0.7742 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 左髂静脉 | left iliac vein | CT_TotalSeg | 18 | 0.7714 | 0.6087 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| vertebra L5 | vertebra L5 | CT_totalseg-vertebrae | 2 | 0.7713 | 0.7713 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| 左眼球 | left eyeball | CT_HaN-Seg | 8 | 0.7687 | 0.7687 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左肩胛骨 | left scapula | CT_TotalSeg | 22 | 0.7660 | 0.7660 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 右锁骨下动脉 | right subclavian artery | CT_TotalSeg | 42 | 0.7657 | 0.7657 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 左锁骨下动脉 | left subclavian artery | CT_TotalSeg | 43 | 0.7635 | 0.7635 | CT_TotalSeg | 重跑预测后逐标签计算 |
| 小肠 | small bowel | CT_TotalSeg | 16 | 0.7563 | 0.6910 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 十二指肠 | duodenum | CT_AMOS | 30 | 0.7557 | 0.6870 | CT_AMOS,CT_TotalSeg,MR_AMOSMR,MR_totalseg | 重跑预测后逐标签计算 |
| 强化组织 | enhancing tissue | MR_BraTS-T1c | 100 | 0.7426 | 0.5854 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| 椎骨 | vertebrae | MR_totalseg | 18 | 0.7413 | 0.7413 | MR_totalseg | 重跑预测后逐标签计算 |
| 右下颌下腺 | right submandibular gland | CT_HaN-Seg | 4 | 0.7266 | 0.7266 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左下颌下腺 | left submandibular gland | CT_HaN-Seg | 4 | 0.7253 | 0.7253 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左颈总动脉 | left common carotid artery | CT_TotalSeg | 42 | 0.7177 | 0.7177 | CT_TotalSeg | 重跑预测后逐标签计算 |
| right carotid artery | right carotid artery | CT_HaN-Seg | 4 | 0.6946 | 0.6946 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 左髂动脉 | left iliac artery | CT_TotalSeg | 19 | 0.6923 | 0.6240 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右髂动脉 | right iliac artery | CT_TotalSeg | 18 | 0.6843 | 0.6116 | CT_TotalSeg,MR_totalseg | 重跑预测后逐标签计算 |
| 右颈总动脉 | right common carotid artery | CT_TotalSeg | 39 | 0.6619 | 0.6619 | CT_TotalSeg | 重跑预测后逐标签计算 |
| vertebra C7 | vertebra C7 | CT_totalseg-vertebrae | 1 | 0.6412 | 0.6412 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| left carotid artery | left carotid artery | CT_HaN-Seg | 4 | 0.6162 | 0.6162 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| lips | lips | CT_HaN-Seg | 4 | 0.6034 | 0.6034 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| right lacrimal gland | right lacrimal gland | CT_HaN-Seg | 4 | 0.5852 | 0.5852 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| larynx glottis | larynx glottis | CT_HaN-Seg | 8 | 0.5850 | 0.5850 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 非强化肿瘤核心 | non-enhancing tumor core | MR_BraTS-T1c | 64 | 0.5745 | 0.4046 | MR_BraTS-T1c,MR_BraTS-T1n,MR_BraTS-T2f,MR_BraTS-T2w | 重跑预测后逐标签计算 |
| left cochlea | left cochlea | MR_crossmoda | 21 | 0.5698 | 0.5378 | CT_HaN-Seg,MR_crossmoda | 重跑预测后逐标签计算 |
| cricopharyngeal inlet | cricopharyngeal inlet | CT_HaN-Seg | 4 | 0.5587 | 0.5587 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| pituitary gland | pituitary gland | CT_HaN-Seg | 4 | 0.5323 | 0.5323 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| right cochlea | right cochlea | MR_crossmoda | 22 | 0.5299 | 0.4910 | CT_HaN-Seg,MR_crossmoda | 重跑预测后逐标签计算 |
| right optic nerve | right optic nerve | CT_HaN-Seg | 4 | 0.5169 | 0.5169 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| buccal mucosa | buccal mucosa | CT_HaN-Seg | 4 | 0.4975 | 0.4975 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| 椎间盘 | intervertebral disc | MR_totalseg | 18 | 0.4860 | 0.4860 | MR_totalseg | 重跑预测后逐标签计算 |
| left optic nerve | left optic nerve | CT_HaN-Seg | 4 | 0.4631 | 0.4631 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| left lacrimal gland | left lacrimal gland | CT_HaN-Seg | 4 | 0.3703 | 0.3703 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| optic chiasm | optic chiasm | CT_HaN-Seg | 4 | 0.2903 | 0.2903 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| vertebra L4 | vertebra L4 | CT_totalseg-vertebrae | 2 | 0.2781 | 0.2781 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| vertebra C6 | vertebra C6 | CT_totalseg-vertebrae | 1 | 0.2510 | 0.2510 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |
| arytenoids | arytenoids | CT_HaN-Seg | 4 | 0.2481 | 0.2481 | CT_HaN-Seg | 重跑预测后逐标签计算 |
| vertebra L3 | vertebra L3 | CT_totalseg-vertebrae | 3 | 0.2447 | 0.2447 | CT_totalseg-vertebrae | 重跑预测后逐标签计算 |

## Dice > 0.85 的数据集-器官/结构组合

这一节保留每条结论的数据集来源；因此同一器官可能在不同数据集中重复出现。

| 器官/结构 | 数据集 | 病例数 | 平均 Dice | 最低 Dice | 指标来源 |
|---|---:|---:|---:|---:|---|
| right lung | CT_LungMasks | 46 | 0.9780 | 0.9638 | 重跑预测后逐标签计算 |
| liver | CT_AbdomenAtlas | 89 | 0.9764 | 0.8187 | 重跑预测后逐标签计算 |
| left lung | CT_TCIA-LCTSC | 6 | 0.9703 | 0.9418 | 重跑预测后逐标签计算 |
| liver | CT_AMOS | 30 | 0.9699 | 0.8921 | 重跑预测后逐标签计算 |
| left lung | CT_LungMasks | 46 | 0.9695 | 0.8050 | 重跑预测后逐标签计算 |
| spleen | CT_AMOS | 30 | 0.9687 | 0.8787 | 重跑预测后逐标签计算 |
| right lung | CT_TCIA-LCTSC | 6 | 0.9650 | 0.9363 | 重跑预测后逐标签计算 |
| spleen | CT_AbdomenAtlas | 89 | 0.9611 | 0.8536 | 重跑预测后逐标签计算 |
| right gluteus maximus | MR_totalseg | 1 | 0.9589 | 0.9589 | 重跑预测后逐标签计算 |
| liver | MR_AMOSMR | 6 | 0.9572 | 0.9267 | 重跑预测后逐标签计算 |
| liver | MR_CHAOS-T1 | 2 | 0.9548 | 0.9468 | 重跑预测后逐标签计算 |
| spleen | MR_CHAOS-T2 | 2 | 0.9510 | 0.9405 | 重跑预测后逐标签计算 |
| brain | MR_totalseg | 1 | 0.9489 | 0.9489 | 重跑预测后逐标签计算 |
| liver | CT_TotalSeg | 19 | 0.9479 | 0.7432 | 重跑预测后逐标签计算 |
| aorta | CT_AMOS | 30 | 0.9474 | 0.8970 | 重跑预测后逐标签计算 |
| liver | MR_CHAOS-T2 | 2 | 0.9463 | 0.9300 | 重跑预测后逐标签计算 |
| prostate | MR_ProstateT2 | 34 | 0.9445 | 0.8791 | 复用 full_survey 单标签病例指标 |
| left ventricle | MR_heart-ACDC | 30 | 0.9440 | 0.8230 | 重跑预测后逐标签计算 |
| spleen | MR_AMOSMR | 6 | 0.9400 | 0.9061 | 重跑预测后逐标签计算 |
| spleen | MR_CHAOS-T1 | 2 | 0.9379 | 0.9242 | 重跑预测后逐标签计算 |
| prostate transition zone | MR_ProstateADC | 28 | 0.9376 | 0.8676 | 复用 full_survey 单标签病例指标 |
| left ventricle | US_Cardiac | 100 | 0.9362 | 0.8453 | 重跑预测后逐标签计算 |
| airway tree | CT_AirwayTree | 19 | 0.9351 | 0.8992 | 复用 full_survey 单标签病例指标 |
| left gluteus maximus | MR_totalseg | 1 | 0.9347 | 0.9347 | 重跑预测后逐标签计算 |
| stomach | CT_AbdomenAtlas | 82 | 0.9343 | 0.4913 | 重跑预测后逐标签计算 |
| left lung | MR_totalseg | 11 | 0.9262 | 0.6988 | 重跑预测后逐标签计算 |
| right kidney | MR_CHAOS-T2 | 2 | 0.9245 | 0.8972 | 重跑预测后逐标签计算 |
| liver | MR_totalseg | 13 | 0.9224 | 0.8585 | 重跑预测后逐标签计算 |
| heart | CT_TCIA-LCTSC | 6 | 0.9207 | 0.8710 | 重跑预测后逐标签计算 |
| left kidney | MR_CHAOS-T2 | 2 | 0.9203 | 0.8961 | 重跑预测后逐标签计算 |
| soleus | US_Low-limb-Leg35 | 1 | 0.9193 | 0.9193 | 重跑预测后逐标签计算 |
| right hip | CT_TotalSeg | 11 | 0.9180 | 0.8116 | 重跑预测后逐标签计算 |
| left atrium | US_Cardiac | 73 | 0.9160 | 0.6750 | 重跑预测后逐标签计算 |
| right kidney | MR_CHAOS-T1 | 2 | 0.9136 | 0.9132 | 重跑预测后逐标签计算 |
| right femur | CT_TotalSeg | 5 | 0.9130 | 0.8176 | 重跑预测后逐标签计算 |
| left femur | CT_TotalSeg | 5 | 0.9120 | 0.8411 | 重跑预测后逐标签计算 |
| left kidney | MR_CHAOS-T1 | 2 | 0.9120 | 0.9013 | 重跑预测后逐标签计算 |
| right ventricle | MR_heart-ACDC | 30 | 0.9120 | 0.7591 | 重跑预测后逐标签计算 |
| gastrocnemius medialis | US_Low-limb-Leg35 | 1 | 0.9106 | 0.9106 | 重跑预测后逐标签计算 |
| brain | CT_TotalSeg | 18 | 0.9100 | 0.7302 | 重跑预测后逐标签计算 |
| heart | US_Cardiac | 27 | 0.9100 | 0.7026 | 重跑预测后逐标签计算 |
| aorta | CT_AbdomenAtlas | 87 | 0.9082 | 0.7154 | 重跑预测后逐标签计算 |
| stomach | CT_AMOS | 30 | 0.9077 | 0.3333 | 重跑预测后逐标签计算 |
| aorta | CT_TotalSeg | 65 | 0.9044 | 0.5372 | 重跑预测后逐标签计算 |
| spinal cord | CT_TCIA-LCTSC | 6 | 0.9042 | 0.8664 | 重跑预测后逐标签计算 |
| left atrium | MR_Heart | 2 | 0.9027 | 0.8831 | 复用 full_survey 单标签病例指标 |
| inferior vena cava | CT_AMOS | 30 | 0.9022 | 0.7027 | 重跑预测后逐标签计算 |
| urinary bladder | CT_AMOS | 29 | 0.8993 | 0.4042 | 重跑预测后逐标签计算 |
| myocardium | MR_heart-ACDC | 30 | 0.8975 | 0.6792 | 重跑预测后逐标签计算 |
| gastrocnemius lateralis | US_Low-limb-Leg35 | 1 | 0.8922 | 0.8922 | 重跑预测后逐标签计算 |
| soleus | US_Low-limb-Leg15 | 1 | 0.8908 | 0.8908 | 重跑预测后逐标签计算 |
| skull | CT_TotalSeg | 19 | 0.8898 | 0.7260 | 重跑预测后逐标签计算 |
| left kidney | CT_AbdomenAtlas | 156 | 0.8845 | 0.3161 | 重跑预测后逐标签计算 |
| left gluteus minimus | MR_totalseg | 1 | 0.8837 | 0.8837 | 重跑预测后逐标签计算 |
| left lung | CT_TotalSeg | 47 | 0.8828 | 0.0000 | 重跑预测后逐标签计算 |
| right autochthon | CT_TotalSeg | 35 | 0.8822 | 0.5909 | 重跑预测后逐标签计算 |
| left gluteus medius | CT_TotalSeg | 9 | 0.8816 | 0.8539 | 重跑预测后逐标签计算 |
| pancreas | CT_AbdomenAtlas | 70 | 0.8807 | 0.5275 | 重跑预测后逐标签计算 |
| left clavicle | CT_TotalSeg | 18 | 0.8805 | 0.7209 | 重跑预测后逐标签计算 |
| gallbladder | CT_AbdomenAtlas | 75 | 0.8804 | 0.4803 | 重跑预测后逐标签计算 |
| right kidney | CT_AbdomenAtlas | 152 | 0.8799 | 0.1398 | 重跑预测后逐标签计算 |
| left autochthon | CT_TotalSeg | 34 | 0.8797 | 0.0000 | 重跑预测后逐标签计算 |
| inferior vena cava | CT_AbdomenAtlas | 85 | 0.8751 | 0.6056 | 重跑预测后逐标签计算 |
| right iliopsoas | CT_TotalSeg | 16 | 0.8749 | 0.7174 | 重跑预测后逐标签计算 |
| gastrocnemius medialis | US_Low-limb-Leg15 | 1 | 0.8747 | 0.8747 | 重跑预测后逐标签计算 |
| gastrocnemius medialis | US_Low-limb-Leg16 | 1 | 0.8729 | 0.8729 | 重跑预测后逐标签计算 |
| myocardium | US_Cardiac | 100 | 0.8716 | 0.7589 | 重跑预测后逐标签计算 |
| left hip | CT_TotalSeg | 11 | 0.8704 | 0.8011 | 重跑预测后逐标签计算 |
| right clavicle | CT_TotalSeg | 17 | 0.8700 | 0.7836 | 重跑预测后逐标签计算 |
| stomach | MR_AMOSMR | 6 | 0.8676 | 0.7724 | 重跑预测后逐标签计算 |
| left gluteus maximus | CT_TotalSeg | 7 | 0.8669 | 0.7115 | 重跑预测后逐标签计算 |
| right gluteus minimus | MR_totalseg | 1 | 0.8659 | 0.8659 | 重跑预测后逐标签计算 |
| gastrocnemius lateralis | US_Low-limb-Leg40 | 1 | 0.8650 | 0.8650 | 重跑预测后逐标签计算 |
| aorta | MR_AMOSMR | 6 | 0.8648 | 0.8156 | 重跑预测后逐标签计算 |
| vertebra T7 | CT_totalseg-vertebrae | 1 | 0.8640 | 0.8640 | 重跑预测后逐标签计算 |
| trachea | CT_TotalSeg | 21 | 0.8624 | 0.7227 | 重跑预测后逐标签计算 |
| right scapula | CT_TotalSeg | 17 | 0.8624 | 0.5610 | 重跑预测后逐标签计算 |
| gastrocnemius lateralis | US_Low-limb-Leg16 | 1 | 0.8623 | 0.8623 | 重跑预测后逐标签计算 |
| vertebra T6 | CT_totalseg-vertebrae | 1 | 0.8605 | 0.8605 | 重跑预测后逐标签计算 |
| oral cavity | CT_HaN-Seg | 4 | 0.8600 | 0.7831 | 重跑预测后逐标签计算 |
| vertebra S1 | CT_totalseg-vertebrae | 2 | 0.8592 | 0.8247 | 重跑预测后逐标签计算 |
| right gluteus maximus | CT_TotalSeg | 7 | 0.8579 | 0.6699 | 重跑预测后逐标签计算 |
| vertebra T3 | CT_totalseg-vertebrae | 1 | 0.8527 | 0.8527 | 重跑预测后逐标签计算 |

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
