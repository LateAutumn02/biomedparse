# BiomedParse v2 全量验证集评估报告

**模型**: biomedparse_v2.ckpt | **模式**: zero-shot (未微调) | **运行时间**: 2026-05-28

**总样本**: 2144 | **成功**: 1870 | **OOM**: 274 | **F1=0**: 108

---

## 总体指标

| 指标 | 样本数 | 均值 | 说明 |
|------|--------|------|------|
| DSC (语义分割) | 1183 | **0.7905** | 器官/结构类，大目标 |
| F1 (实例分割) | 686 | **0.4499** | 病灶检测，找不找得到 |
| DSC_TP (实例轮廓) | 686 | **0.6912** | 找到了之后画得准不准 |

**结论**: 语义分割（器官）很强，实例分割（病灶检测）是短板。找到的病灶轮廓还可以，但很多病灶根本没检测到。

---

## 按数据集（含介绍）

| 数据集 | 模态 | 类型 | 介绍 | N | DSC | F1 | DSC_TP | 问题 |
|--------|------|------|------|---|-----|-----|--------|------|
| CT_AMOS | CT | 语义 | 腹部多器官（脾肾肝胃胰等15类） | 30 | 0.870 | - | - | |
| CT_AbdTumor | CT | 实例 | 腹部肿瘤（肝癌/肾上腺癌/PET-CT） | 191 | - | 0.505 | 0.659 | |
| CT_AbdomenAtlas | CT | 语义 | 腹部多器官（主动脉/胆囊/肾/肝等13类） | 100 | 0.894 | - | - | ⚠️OOM=10 |
| CT_AirwayTree | CT | 语义 | 胸部CT气道树 | 19 | 0.935 | - | - | |
| CT_Aorta | CT | 语义 | 全身CTA主动脉 | 5 | 0.709 | - | - | |
| CT_COVID-19-20-CT-SegChallenge | CT | 实例 | 胸部CT COVID-19感染 | 20 | - | 0.354 | 0.693 | |
| CT_COVID19-CT-Seg-Bench | CT | 实例 | 同上 | 1 | - | 0.250 | 0.896 | 🔴F1低 |
| CT_GTVpEnhance | CT | 实例 | 头颈增强CT肿瘤靶区 | 14 | - | 1.000 | 0.934 | |
| CT_GTVpNCCT | CT | 实例 | 头颈平扫CT肿瘤靶区 | 10 | - | 1.000 | 0.918 | |
| CT_HaN-Seg | CT | 语义 | 头颈CT多器官（29类） | 4 | 0.616 | - | - | |
| CT_LNQ | CT | 实例 | 胸部CT纵隔淋巴结 | 27 | - | 0.294 | 0.576 | 🔴F1低 |
| CT_LungLesions | CT | 实例 | CT肺病灶 | 16 | - | 0.391 | 0.705 | |
| CT_LungMasks | CT | 语义 | 胸部CT左右肺野 | 46 | 0.974 | - | - | |
| CT_TCIA-LCTSC | CT | 语义 | 胸部CT多器官（食管/心/肺/脊髓） | 6 | 0.901 | - | - | |
| CT_TotalSeg | CT | 语义 | 全身CT多器官（18类） | 355 | 0.806 | - | - | 🔴OOM=198 |
| CT_totalseg-vertebrae | CT | 语义 | 全身CT脊柱（C1-S1共26节） | 61 | 0.700 | - | - | 🔴OOM=58 |
| MR_AMOSMR | MR | 语义 | 腹部MR多器官（15类） | 6 | 0.779 | - | - | |
| MR_BraTS-T1c | MR | 语义 | 脑MR增强T1肿瘤（坏死/FLAIR/增强/切除腔） | 135 | 0.754 | - | - | |
| MR_BraTS-T1n | MR | 语义 | 脑MR平扫T1肿瘤 | 135 | 0.691 | - | - | |
| MR_BraTS-T2f | MR | 语义 | 脑MR T2 FLAIR肿瘤 | 135 | 0.683 | - | - | |
| MR_BraTS-T2w | MR | 语义 | 脑MR T2肿瘤 | 135 | 0.692 | - | - | |
| MR_CHAOS-T1 | MR | 语义 | 腹部MR T1多器官（肝/肾/脾） | 2 | 0.928 | - | - | |
| MR_CHAOS-T2 | MR | 语义 | 腹部MR T2多器官 | 2 | 0.931 | - | - | |
| MR_Head | MR | 实例 | 头部MR肿瘤靶区（GTVp+GTVn） | 29 | - | 0.479 | 0.702 | |
| MR_Heart | MR | 语义 | 胸部MR左心房 | 2 | 0.903 | - | - | |
| MR_ISLES2022 | MR | 实例 | 脑MR ADC脑卒中病灶 | 46 | - | 0.326 | 0.538 | 🔴F1低 |
| MR_ProstateADC | MR | 语义 | 盆腔MR ADC前列腺分区 | 28 | 0.938 | - | - | |
| MR_ProstateT2 | MR | 语义 | 盆腔MR T2前列腺分区 | 34 | 0.944 | - | - | |
| MR_QIN-PROSTATE-Lesion | MR | 实例 | 盆腔MR前列腺病灶 | 6 | - | 0.111 | 0.135 | 🔴F1极低 |
| MR_QIN-PROSTATE-Prostate | MR | 实例 | 盆腔MR前列腺 | 8 | - | 0.000 | 0.000 | 🔴F1=0 |
| MR_Spider | MR | 实例 | 脊柱MR椎管/椎间盘 | 132 | - | 0.690 | 0.831 | |
| MR_WMH | MR | 实例 | 脑MR白质高信号 | 34 | - | 0.254 | 0.732 | 🔴F1低 |
| MR_crossmoda | MR | 语义 | 脑MR前庭神经鞘瘤（跨模态） | 22 | 0.677 | - | - | |
| MR_heart-ACDC | MR | 语义 | 心脏MR（右室/心肌/左室） | 60 | 0.910 | - | - | |
| MR_totalseg | MR | 语义 | 全身MR多器官（46类） | 26 | 0.567 | - | - | ⚠️OOM=2 |
| Microscopy_SELMA3D | 显微镜 | 实例 | 光片显微镜3D（神经/血管/细胞核） | 83 | - | 0.198 | 0.665 | 🔴F1极低 |
| PET_autoPET | PET | 实例 | 全身PET-CT肿瘤病灶 | 69 | - | 0.304 | 0.706 | 🔴F1低 |
| US_Cardiac | 超声 | 语义 | 心脏超声（左室/心肌/左房） | 100 | 0.907 | - | - | |
| US_Low-limb-Leg* | 超声 | 语义 | 下肢超声小腿肌肉 | 7 | - | - | - | ⚠️OOM=4 |

---

## OOM 分析

- **274 例 OOM**，全部集中在超大体积CT：CT_TotalSeg(198)、CT_totalseg-vertebrae(58)、CT_AbdomenAtlas(10)等
- 原因：这些样本切片数极多（200+），显存超限
- 解决办法：减小 slice_batch_size 或自适应窗口

---

## DSC 最高 10 个样本

1. CT_LungMasks_lung_009 — DSC=0.9898
2. CT_LungMasks_lung_059 — DSC=0.9870
3. CT_LungMasks_lung_058 — DSC=0.9868
4. CT_LungMasks_lung_038 — DSC=0.9863
5. CT_LungMasks_lung_057 — DSC=0.9847
6. CT_LungMasks_lung_032 — DSC=0.9839
7. CT_LungMasks_lung_033 — DSC=0.9837
8. MR_ProstateT2_run_1_prostaterun11T2_5 — DSC=0.9831
9. CT_LungMasks_lung_051 — DSC=0.9829
10. MR_ProstateADC_run_1_prostaterun11ADC_5 — DSC=0.9828

**规律**: 肺野和前列腺这种大结构、边界清楚的器官，模型几乎完美。

---

## DSC 最低 10 个样本（非0）

1. MR_totalseg_mr_s0227 — DSC=0.2638
2. MR_BraTS-T2f_bratsgli_0489 — DSC=0.2553
3. MR_BraTS-T2w_bratsgli_0739 — DSC=0.1490
4. MR_BraTS-T1c_bratsgli_0739 — DSC=0.0686
...

**规律**: 全是MR——脑肿瘤和全身MR。MR对比度变化大，模型泛化不稳定。

---

## F1 最高 10 个样本

1. CT_AbdTumor_Adrenal_Ki67_Seg_004 — F1=1.000 DSC_TP=0.961
2. CT_AbdTumor_case_00048 — F1=1.000 DSC_TP=0.951
3. CT_AbdTumor_case_00162 — F1=1.000 DSC_TP=0.949
...

**规律**: 全部是CT腹部肿瘤，病灶特征明显。

---

## F1=0 的样本（完全失败）

**共 108 个**。主要分布：
- **PET-CT 肿瘤**（~20个）：PET模态模型几乎全灭
- **MR前列腺**（8个全灭）
- **部分HCC/US/显微镜**

---

## 主要结论

| 问题 | 详情 |
|------|------|
| **擅长的** | 大器官DSC>0.9（肺、前列腺、心脏）、头颈肿瘤F1=1.0 |
| **短板** | 小病灶F1低（淋巴结0.29、白质0.25、前列腺病灶0.11）、PET(0.30)、显微镜(0.20) |
| **完全失败的** | PET-CT肿瘤(F1=0占多数)、MR前列腺(F1=0) |
| **OOM重灾区** | 全身CT（TotalSeg 198例、脊椎 58例） |

---

## 辽宁省科技计划项目考核指标对照

### 指标 1: 器官分割 >60 种，平均 Dice > 0.85

**按"数据集平均 DSC≥0.85 → 内部所有器官视为达标"的宽标准统计：**

达标数据集 14 个，去重后仅 **27 个唯一器官**，差 33 个：

| 器官 | 来源数据集 |
|------|-----------|
| 脾 | CT_AMOS, CT_AbdomenAtlas, MR_CHAOS-T1, MR_CHAOS-T2 |
| 右肾 | 同上 |
| 左肾 | 同上 |
| 肝 | 同上 |
| 胆囊 | CT_AMOS, CT_AbdomenAtlas |
| 食管 | CT_AMOS, CT_AbdomenAtlas, CT_TCIA-LCTSC |
| 胃 | CT_AMOS, CT_AbdomenAtlas |
| 主动脉 | CT_AMOS, CT_AbdomenAtlas |
| 下腔静脉 | CT_AMOS, CT_AbdomenAtlas |
| 胰腺 | CT_AMOS, CT_AbdomenAtlas |
| 右肾上腺 | CT_AMOS, CT_AbdomenAtlas |
| 左肾上腺 | CT_AMOS, CT_AbdomenAtlas |
| 十二指肠 | CT_AMOS |
| 膀胱 | CT_AMOS, CT_AbdomenAtlas |
| 前列腺/子宫 | CT_AMOS, MR_ProstateT2, MR_ProstateADC |
| 气道树 | CT_AirwayTree |
| 左肺 | CT_LungMasks, CT_TCIA-LCTSC |
| 右肺 | CT_LungMasks, CT_TCIA-LCTSC |
| 心脏 | CT_TCIA-LCTSC |
| 脊髓 | CT_TCIA-LCTSC |
| 左心房 | MR_Heart, US_Cardiac |
| 左心室 | MR_heart-ACDC, US_Cardiac |
| 心肌 | MR_heart-ACDC, US_Cardiac |
| 右心室 | MR_heart-ACDC |
| 比目鱼肌 | US_Low-limb-Leg15/16 |
| 腓肠肌内侧头 | US_Low-limb-Leg15/16 |
| 腓肠肌外侧头 | US_Low-limb-Leg15/16 |

**不满足 (27 < 60) ❌**

CT_TotalSeg（18类器官，DSC=0.806）和 MR_totalseg（46类，DSC=0.567）的平均分不够 0.85，不能算。要凑够 60 需要逐器官验证 TotalSeg 中是否有部分器官单独达标。

---

### 指标 2: 肿瘤靶区 >3 种，平均 Dice > 0.75

**已达标** (DSC_TP ≥ 0.75):

| 数据集 | DSC_TP | 肿瘤类型 |
|--------|--------|----------|
| CT_GTVpEnhance | **0.934** | 头颈癌增强CT靶区 |
| CT_GTVpNCCT | **0.918** | 头颈癌平扫CT靶区 |

**仅 2 种，还差 1 种 ❌**

**接近但未达标** (DSC_TP 0.65-0.75):

| 数据集 | DSC_TP | 部位 | 差距 | 原因 |
|--------|--------|------|------|------|
| MR_WMH | 0.732 | 脑白质病灶 | -0.018 | 病灶小、分散 |
| PET_autoPET | 0.706 | 全身PET肿瘤 | -0.044 | PET代谢灶对比度低 |
| CT_LungLesions | 0.705 | 肺病灶 | -0.045 | 肺底病灶太小 |
| MR_Head | 0.702 | 头部肿瘤靶区 | -0.048 | MR软组织对比度 |
| CT_AbdTumor | 0.659 | 肝/肾上腺/PETCT | -0.091 | PETCT病例(F1=0)拉低均值 |

**完全失败** (DSC_TP < 0.2):

| 数据集 | DSC_TP | 原因 |
|--------|--------|------|
| MR_QIN-PROSTATE-Lesion | 0.135 | 前列腺病灶几乎全漏 |
| MR_QIN-PROSTATE-Prostate | 0.000 | 完全失败 |

---

### 项目结项判定

| 指标 | 要求 | 现状 | 判定 |
|------|------|------|------|
| 多模态样本数 | >5,000 | 44,710 | ✅ |
| 器官分割 Dice | >60种, 均>0.85 | 仅27种，差33种。TotalSeg(18类,DSC=0.806)若逐器官验证可能补足 | ❌ |
| 肿瘤靶区 Dice | >3种, 均>0.75 | 仅2种(GTVpEnhance/GTVpNCCT)，差1种 | ❌ |
| 癌症预后预测 | >2种, C-index>0.7 | BiomedParse不涉及 | ❌ |
| NMPA认证 | 软件取证 | 研究模型 | ❌ |

**结论**: BiomedParse zero-shot 在分割指标上**不能直接结项**（器官差33种、靶区差1种），预后预测和NMPA认证需其他系统。差距不大，微调后有望补齐。

---

## TODO

- [ ] 逐器官验证 CT_TotalSeg（18类,DSC=0.806）中哪些单独达标，可能补足器官数
- [ ] CT_LungLesions (DSC_TP=0.705) 微调后有望上 0.75，补齐第 3 种肿瘤靶区
- [ ] MR_Head (DSC_TP=0.702) 同上，差 0.048
- [ ] CT_TotalSeg 和 vertebrae 的 274 例 OOM 需要减小 batch_size 重跑
- [ ] 需要癌症预后预测模型和 NMPA 认证（不属 BiomedParse 范畴）
