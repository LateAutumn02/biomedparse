# Multi-reference Retrieval Quantile Visualization

Date: 2026-06-26

## Purpose

For each indexed dataset with a matching held-out test case, select one positive query slice and retrieve same-class reference slices from the training index. Instead of only visualizing top-1, sample 10 references evenly from the ranked list, from most similar to least similar.

The class filter is strict: the selected text prompt class_id must be present in every retrieved reference slice. This prevents a lung prompt from retrieving a liver reference as the least similar sample.

## Output

- Output root: `BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626`
- Summary JSON: `BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626/summary.json`
- Successful datasets: 25
- Skipped datasets: 53

Each successful dataset contains:

- `multi_ref_quantile_grid.png`: query panel + 10 same-class references sampled by rank quantile.
- `metadata.json`: prompt, query slice, candidate count, selected ranks, scores, file paths.

## Successful Datasets

| Dataset | Class | Prompt | Candidates | Score range | Grid |
|---|---:|---|---:|---:|---|
| `CT__CT_AMOS` | 1 | CT imaging of the spleen within the abdomen | 6506 | 0.9874 -> 0.8526 | [CT__CT_AMOS/multi_ref_quantile_grid.png](CT__CT_AMOS/multi_ref_quantile_grid.png) |
| `CT__CT_AbdomenAtlas` | 1 | Aorta in abdominal CT | 1026414 | 0.9858 -> 0.7041 | [CT__CT_AbdomenAtlas/multi_ref_quantile_grid.png](CT__CT_AbdomenAtlas/multi_ref_quantile_grid.png) |
| `CT__CT_AirwayTree` | 2 | Delineation of bronchial branches within the chest CT | 102890 | 0.9911 -> 0.8280 | [CT__CT_AirwayTree/multi_ref_quantile_grid.png](CT__CT_AirwayTree/multi_ref_quantile_grid.png) |
| `CT__CT_Aorta` | 1 | Presence of aortic vessel trees detected in whole-body CTA imaging | 16599 | 0.9650 -> 0.7730 | [CT__CT_Aorta/multi_ref_quantile_grid.png](CT__CT_Aorta/multi_ref_quantile_grid.png) |
| `CT__CT_HaN-Seg` | 1 | CT scan of the head and neck showing the left carotid artery | 3118 | 0.9952 -> 0.8826 | [CT__CT_HaN-Seg/multi_ref_quantile_grid.png](CT__CT_HaN-Seg/multi_ref_quantile_grid.png) |
| `CT__CT_Lungs` | 1 | Left pulmonary structure identified via thoracic computed tomography | 37817 | 0.9885 -> 0.8441 | [CT__CT_Lungs/multi_ref_quantile_grid.png](CT__CT_Lungs/multi_ref_quantile_grid.png) |
| `CT__CT_ThoracicOrgans-TCIA-LCTSC` | 1 | Esophageal structure identified via thoracic computed tomography | 4213 | 0.9856 -> 0.8594 | [CT__CT_ThoracicOrgans-TCIA-LCTSC/multi_ref_quantile_grid.png](CT__CT_ThoracicOrgans-TCIA-LCTSC/multi_ref_quantile_grid.png) |
| `CT__CT_TotalSeg-vertebrae` | 1 | Sacrum segmentation in whole body CT | 34159 | 0.9880 -> 0.7999 | [CT__CT_TotalSeg-vertebrae/multi_ref_quantile_grid.png](CT__CT_TotalSeg-vertebrae/multi_ref_quantile_grid.png) |
| `CT__CT_TotalSeg_cardiac` | 2 | Aorta in whole body CT | 130904 | 0.9620 -> 0.6987 | [CT__CT_TotalSeg_cardiac/multi_ref_quantile_grid.png](CT__CT_TotalSeg_cardiac/multi_ref_quantile_grid.png) |
| `CT__CT_TotalSeg_muscles` | 7 | Left femur delineation in whole body CT imaging | 35763 | 0.9898 -> 0.7768 | [CT__CT_TotalSeg_muscles/multi_ref_quantile_grid.png](CT__CT_TotalSeg_muscles/multi_ref_quantile_grid.png) |
| `CT__CT_TotalSeg_organs` | 1 | Spleen delineation in whole body CT imaging | 37910 | 0.9703 -> 0.6884 | [CT__CT_TotalSeg_organs/multi_ref_quantile_grid.png](CT__CT_TotalSeg_organs/multi_ref_quantile_grid.png) |
| `MRI__MR_AMOS` | 1 | Splenic parenchyma characterized by abdominal MRI | 2697 | 0.9477 -> 0.7561 | [MRI__MR_AMOS/multi_ref_quantile_grid.png](MRI__MR_AMOS/multi_ref_quantile_grid.png) |
| `MRI__MR_BraTS-T1c` | 1 | Visualization of non-enhancing tumor core in head post-contrast T1-weighted MR | 9472 | 0.9786 -> 0.8890 | [MRI__MR_BraTS-T1c/multi_ref_quantile_grid.png](MRI__MR_BraTS-T1c/multi_ref_quantile_grid.png) |
| `MRI__MR_BraTS-T1n` | 1 | Non-enhancing tumor core observed in head MR naive T1 | 9615 | 0.9867 -> 0.8683 | [MRI__MR_BraTS-T1n/multi_ref_quantile_grid.png](MRI__MR_BraTS-T1n/multi_ref_quantile_grid.png) |
| `MRI__MR_BraTS-T2f` | 2 | Surrounding non-enhancing FLAIR hyperintensity in head MR T2 FLAIR | 70183 | 0.9964 -> 0.8527 | [MRI__MR_BraTS-T2f/multi_ref_quantile_grid.png](MRI__MR_BraTS-T2f/multi_ref_quantile_grid.png) |
| `MRI__MR_BraTS-T2w` | 2 | Identification of surrounding non-enhancing FLAIR hyperintensity in head T2 w... | 71578 | 0.9952 -> 0.8510 | [MRI__MR_BraTS-T2w/multi_ref_quantile_grid.png](MRI__MR_BraTS-T2w/multi_ref_quantile_grid.png) |
| `MRI__MR_CHAOS-T1` | 1 | Liver mapped through magnetic resonance T1 imaging of the abdomen | 377 | 0.9775 -> 0.8499 | [MRI__MR_CHAOS-T1/multi_ref_quantile_grid.png](MRI__MR_CHAOS-T1/multi_ref_quantile_grid.png) |
| `MRI__MR_CHAOS-T2` | 1 | Liver mapped through magnetic resonance imaging of the abdomen | 309 | 0.9865 -> 0.9007 | [MRI__MR_CHAOS-T2/multi_ref_quantile_grid.png](MRI__MR_CHAOS-T2/multi_ref_quantile_grid.png) |
| `MRI__MR_Heart_ACDC` | 1 | Right ventricle cavity mapping in chest MR acquisitions | 1837 | 0.9986 -> 0.8006 | [MRI__MR_Heart_ACDC/multi_ref_quantile_grid.png](MRI__MR_Heart_ACDC/multi_ref_quantile_grid.png) |
| `MRI__MR_ProstateADC` | 1 | Transition zone analysis in ADC-weighted pelvis MR scans | 2927 | 0.9482 -> 0.6864 | [MRI__MR_ProstateADC/multi_ref_quantile_grid.png](MRI__MR_ProstateADC/multi_ref_quantile_grid.png) |
| `MRI__MR_ProstateT2` | 1 | Zonal characterization of the prostate using pelvis T2 MRI protocols | 4649 | 0.9773 -> 0.7915 | [MRI__MR_ProstateT2/multi_ref_quantile_grid.png](MRI__MR_ProstateT2/multi_ref_quantile_grid.png) |
| `MRI__MR_TotalSeg` | 1 | MR imaging of the spleen in the whole body region | 3691 | 0.9484 -> 0.6751 | [MRI__MR_TotalSeg/multi_ref_quantile_grid.png](MRI__MR_TotalSeg/multi_ref_quantile_grid.png) |
| `PET__autoPET` | 1 | Lesion segmentation in whole body PET | 12 | 0.9468 -> 0.9271 | [PET__autoPET/multi_ref_quantile_grid.png](PET__autoPET/multi_ref_quantile_grid.png) |
| `US3D__US_Cardiac` | 1 | Cardiac Ultrasound depicting left ventricular chamber | 14638 | 0.9807 -> 0.8933 | [US3D__US_Cardiac/multi_ref_quantile_grid.png](US3D__US_Cardiac/multi_ref_quantile_grid.png) |
| `US3D__US_Low-limb-Leg` | 1 | Ultrasound-based localization of the Soleus in the low-limb leg | 28468 | 0.9866 -> 0.8929 | [US3D__US_Low-limb-Leg/multi_ref_quantile_grid.png](US3D__US_Low-limb-Leg/multi_ref_quantile_grid.png) |

## Skipped Datasets

- 47: no matching test files
- 6: no positive query class also present in index

## Script

```bash
/media/data2/wujingming/conda/envs/biomedparse_repro/bin/python \
  BiomedParse_runtime/tools/visualize_multi_ref_retrieval.py \
  --output-dir BiomedParse_runtime/eval_outputs/multi_ref_retrieval_20260626 \
  --batch-size 2 \
  --device cuda \
  --refs-per-dataset 10
```
