# Reference Spatial Stability Analysis

This analyzes the prompt/class used in the 10-reference visualization run.
Scores are computed from training reference masks only, not from test/query GT.

| Dataset | Prompt | Type | Fixedness | Mobility | Masks | XY IQR | Z IQR |
|---|---|---:|---:|---:|---:|---:|---:|
| PET__autoPET | Lesion segmentation in whole body PET | fixed-position | 0.800 | 0.200 | 12 | 0.024 | 0.143 |
| CT__CT_TotalSeg_muscles | Left femur delineation in whole body CT imaging | fixed-position | 0.729 | 0.271 | 956 | 0.054 | 0.113 |
| CT__CT_HaN-Seg | CT scan of the head and neck showing the left carotid... | mixed | 0.671 | 0.329 | 396 | 0.013 | 0.463 |
| MRI__MR_ProstateADC | Transition zone analysis in ADC-weighted pelvis MR scans | mixed | 0.644 | 0.356 | 902 | 0.026 | 0.500 |
| CT__CT_AMOS | CT imaging of the spleen within the abdomen | mixed | 0.640 | 0.360 | 949 | 0.051 | 0.240 |
| MRI__MR_ProstateT2 | Zonal characterization of the prostate using pelvis T... | mixed | 0.630 | 0.370 | 915 | 0.029 | 0.500 |
| CT__CT_ThoracicOrgans-TCIA-LCTSC | Esophageal structure identified via thoracic computed... | mixed | 0.622 | 0.378 | 588 | 0.034 | 0.354 |
| MRI__MR_AMOS | Splenic parenchyma characterized by abdominal MRI | mixed | 0.618 | 0.382 | 540 | 0.062 | 0.211 |
| CT__CT_TotalSeg-vertebrae | Sacrum segmentation in whole body CT | mixed | 0.614 | 0.386 | 943 | 0.068 | 0.164 |
| MRI__MR_CHAOS-T1 | Liver mapped through magnetic resonance T1 imaging of... | mixed | 0.592 | 0.408 | 216 | 0.039 | 0.448 |
| CT__CT_Lungs | Left pulmonary structure identified via thoracic comp... | mixed | 0.588 | 0.412 | 960 | 0.040 | 0.490 |
| MRI__MR_CHAOS-T2 | Liver mapped through magnetic resonance imaging of th... | mixed | 0.587 | 0.413 | 192 | 0.041 | 0.426 |
| US3D__US_Cardiac | Cardiac Ultrasound depicting left ventricular chamber | mixed | 0.586 | 0.414 | 952 | 0.051 | 0.490 |
| CT__CT_TotalSeg_organs | Spleen delineation in whole body CT imaging | mixed | 0.524 | 0.476 | 956 | 0.059 | 0.497 |
| MRI__MR_Heart_ACDC | Right ventricle cavity mapping in chest MR acquisitions | mixed | 0.524 | 0.476 | 595 | 0.065 | 0.444 |
| CT__CT_Aorta | Presence of aortic vessel trees detected in whole-bod... | mixed | 0.524 | 0.476 | 516 | 0.049 | 0.498 |
| CT__CT_AirwayTree | Delineation of bronchial branches within the chest CT | mixed | 0.518 | 0.482 | 960 | 0.060 | 0.502 |
| US3D__US_Low-limb-Leg | Ultrasound-based localization of the Soleus in the lo... | mixed | 0.509 | 0.491 | 324 | 0.069 | 0.453 |
| CT__CT_TotalSeg_cardiac | Aorta in whole body CT | mixed | 0.496 | 0.504 | 935 | 0.059 | 0.457 |
| CT__CT_AbdomenAtlas | Aorta in abdominal CT | mixed | 0.470 | 0.530 | 960 | 0.069 | 0.359 |
| MRI__MR_BraTS-T1c | Visualization of non-enhancing tumor core in head pos... | mobile/variable | 0.428 | 0.572 | 807 | 0.098 | 0.303 |
| MRI__MR_TotalSeg | MR imaging of the spleen in the whole body region | mobile/variable | 0.427 | 0.573 | 943 | 0.106 | 0.325 |
| MRI__MR_BraTS-T1n | Non-enhancing tumor core observed in head MR naive T1 | mobile/variable | 0.425 | 0.575 | 837 | 0.102 | 0.292 |
| MRI__MR_BraTS-T2w | Identification of surrounding non-enhancing FLAIR hyp... | mobile/variable | 0.419 | 0.581 | 960 | 0.095 | 0.488 |
| MRI__MR_BraTS-T2f | Surrounding non-enhancing FLAIR hyperintensity in hea... | mobile/variable | 0.404 | 0.596 | 955 | 0.096 | 0.486 |

Interpretation:

- fixedness close to 1: spatial prior can be weighted higher.
- mobility close to 1: rely more on reference appearance/prototype; position prior should be weak.
- mixed: use a moderate spatial prior with reliability gating.
