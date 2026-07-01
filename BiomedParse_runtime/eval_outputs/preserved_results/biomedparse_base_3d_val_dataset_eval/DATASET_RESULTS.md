# BiomedParse Base Model Validation Dataset Results

This is the final merged evaluation of the original BiomedParse checkpoint on the held-out validation/test data. The first pass used normal multi-prompt inference. OOM cases were completed with prompt chunking.

## Evaluation Setup

- Checkpoint: `BiomedParse_runtime/biomedparse_v2.ckpt`
- Images: `/media/data2/wujingming/biomedsegfm_challenge/dataset/3D_val_npz`
- GT: `/media/data2/wujingming/biomedsegfm_challenge/dataset/3D_val_gt/3D_val_gt_text`
- Normal inference: `slice_batch_size=4`
- OOM retry: `slice_batch_size=1`, `prompt_chunk_size=2`
- Metric convention: semantic datasets report DSC; instance/lesion datasets report F1 and DSC_TP.

## Overall

- Completed cases: 2144 / 2144
- Missing/error cases after retry: 0
- Datasets: 48
- Normal inference cases: 1957
- Prompt-chunk OOM retry cases: 187
- Mean semantic DSC: 0.799709
- Mean instance F1: 0.449314
- Mean instance DSC_TP: 0.690674

## All Datasets

| Dataset | Type | Cases | Chunk Retry | Mean DSC | Median DSC | Min DSC | Max DSC | Mean F1 | Mean DSC_TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CT_AMOS | semantic | 30 | 0 | 0.8691 | 0.8847 | 0.6992 | 0.9409 | NA | NA |
| CT_AbdTumor | instance | 191 | 0 | NA | NA | NA | NA | 0.5044 | 0.6594 |
| CT_AbdomenAtlas | semantic | 100 | 5 | 0.8940 | 0.9013 | 0.7173 | 0.9625 | NA | NA |
| CT_AirwayTree | semantic | 19 | 0 | 0.9351 | 0.9317 | 0.8992 | 0.9598 | NA | NA |
| CT_Aorta | semantic | 5 | 0 | 0.7086 | 0.6063 | 0.5217 | 0.9336 | NA | NA |
| CT_COVID-19-20-CT-SegChallenge | instance | 20 | 0 | NA | NA | NA | NA | 0.3579 | 0.6937 |
| CT_COVID19-CT-Seg-Bench | instance | 1 | 0 | NA | NA | NA | NA | 0.2222 | 0.8959 |
| CT_GTVpEnhance | instance | 14 | 0 | NA | NA | NA | NA | 1.0000 | 0.9342 |
| CT_GTVpNCCT | instance | 10 | 0 | NA | NA | NA | NA | 1.0000 | 0.9176 |
| CT_HaN-Seg | semantic | 4 | 0 | 0.6163 | 0.6068 | 0.5870 | 0.6648 | NA | NA |
| CT_LNQ | instance | 27 | 0 | NA | NA | NA | NA | 0.2736 | 0.5565 |
| CT_LungLesions | instance | 16 | 0 | NA | NA | NA | NA | 0.3942 | 0.7051 |
| CT_LungMasks | semantic | 46 | 0 | 0.9736 | 0.9757 | 0.8857 | 0.9898 | NA | NA |
| CT_TCIA-LCTSC | semantic | 6 | 0 | 0.9018 | 0.9109 | 0.8585 | 0.9400 | NA | NA |
| CT_TotalSeg | semantic | 355 | 130 | 0.8358 | 0.8461 | 0.3646 | 0.9350 | NA | NA |
| CT_totalseg-vertebrae | semantic | 61 | 50 | 0.7651 | 0.8133 | 0.3989 | 0.8932 | NA | NA |
| MR_AMOSMR | semantic | 6 | 0 | 0.7798 | 0.7710 | 0.7070 | 0.8687 | NA | NA |
| MR_BraTS-T1c | semantic | 135 | 0 | 0.7546 | 0.7781 | 0.0680 | 0.9171 | NA | NA |
| MR_BraTS-T1n | semantic | 135 | 0 | 0.6909 | 0.7043 | 0.3505 | 0.9157 | NA | NA |
| MR_BraTS-T2f | semantic | 135 | 0 | 0.6833 | 0.6813 | 0.2541 | 0.9379 | NA | NA |
| MR_BraTS-T2w | semantic | 135 | 0 | 0.6916 | 0.7126 | 0.1453 | 0.9142 | NA | NA |
| MR_CHAOS-T1 | semantic | 2 | 0 | 0.9308 | 0.9308 | 0.9217 | 0.9400 | NA | NA |
| MR_CHAOS-T2 | semantic | 2 | 0 | 0.9351 | 0.9351 | 0.9208 | 0.9495 | NA | NA |
| MR_Head | instance | 29 | 0 | NA | NA | NA | NA | 0.4717 | 0.7018 |
| MR_Heart | semantic | 2 | 0 | 0.9028 | 0.9028 | 0.8833 | 0.9223 | NA | NA |
| MR_ISLES2022 | instance | 46 | 0 | NA | NA | NA | NA | 0.3309 | 0.5409 |
| MR_ProstateADC | semantic | 28 | 0 | 0.9377 | 0.9411 | 0.8674 | 0.9605 | NA | NA |
| MR_ProstateT2 | semantic | 34 | 0 | 0.9445 | 0.9505 | 0.8785 | 0.9731 | NA | NA |
| MR_QIN-PROSTATE-Lesion | instance | 6 | 0 | NA | NA | NA | NA | 0.1111 | 0.1355 |
| MR_QIN-PROSTATE-Prostate | instance | 8 | 0 | NA | NA | NA | NA | 0.0000 | 0.0000 |
| MR_Spider | instance | 132 | 0 | NA | NA | NA | NA | 0.6901 | 0.8314 |
| MR_WMH | instance | 34 | 0 | NA | NA | NA | NA | 0.2562 | 0.7306 |
| MR_crossmoda | semantic | 22 | 0 | 0.6742 | 0.7183 | 0.4412 | 0.8188 | NA | NA |
| MR_heart-ACDC | semantic | 60 | 0 | 0.9069 | 0.9160 | 0.6807 | 0.9736 | NA | NA |
| MR_totalseg | semantic | 26 | 1 | 0.5679 | 0.6352 | 0.0000 | 0.8235 | NA | NA |
| Microscopy_SELMA3D | instance | 83 | 0 | NA | NA | NA | NA | 0.1976 | 0.6733 |
| PET_autoPET | instance | 69 | 0 | NA | NA | NA | NA | 0.3049 | 0.6958 |
| US_Cardiac | semantic | 100 | 0 | 0.9074 | 0.9111 | 0.7864 | 0.9459 | NA | NA |
| US_Low-limb-Leg10 | semantic | 1 | 0 | 0.8967 | 0.8967 | 0.8967 | 0.8967 | NA | NA |
| US_Low-limb-Leg11 | semantic | 1 | 1 | 0.9016 | 0.9016 | 0.9016 | 0.9016 | NA | NA |
| US_Low-limb-Leg12 | semantic | 1 | 0 | 0.8717 | 0.8717 | 0.8717 | 0.8717 | NA | NA |
| US_Low-limb-Leg15 | semantic | 1 | 0 | 0.8695 | 0.8695 | 0.8695 | 0.8695 | NA | NA |
| US_Low-limb-Leg16 | semantic | 1 | 0 | 0.8569 | 0.8569 | 0.8569 | 0.8569 | NA | NA |
| US_Low-limb-Leg19 | semantic | 1 | 0 | 0.8735 | 0.8735 | 0.8735 | 0.8735 | NA | NA |
| US_Low-limb-Leg28 | semantic | 1 | 0 | 0.8793 | 0.8793 | 0.8793 | 0.8793 | NA | NA |
| US_Low-limb-Leg35 | semantic | 1 | 0 | 0.9074 | 0.9074 | 0.9074 | 0.9074 | NA | NA |
| US_Low-limb-Leg40 | semantic | 1 | 0 | 0.8505 | 0.8505 | 0.8505 | 0.8505 | NA | NA |
| US_Low-limb-Leg44 | semantic | 1 | 0 | 0.9005 | 0.9005 | 0.9005 | 0.9005 | NA | NA |

## Semantic Datasets Ranked by Mean DSC

| Rank | Dataset | Cases | Chunk Retry | Mean DSC | Median DSC | Min DSC | Max DSC |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | CT_LungMasks | 46 | 0 | 0.9736 | 0.9757 | 0.8857 | 0.9898 |
| 2 | MR_ProstateT2 | 34 | 0 | 0.9445 | 0.9505 | 0.8785 | 0.9731 |
| 3 | MR_ProstateADC | 28 | 0 | 0.9377 | 0.9411 | 0.8674 | 0.9605 |
| 4 | MR_CHAOS-T2 | 2 | 0 | 0.9351 | 0.9351 | 0.9208 | 0.9495 |
| 5 | CT_AirwayTree | 19 | 0 | 0.9351 | 0.9317 | 0.8992 | 0.9598 |
| 6 | MR_CHAOS-T1 | 2 | 0 | 0.9308 | 0.9308 | 0.9217 | 0.9400 |
| 7 | US_Cardiac | 100 | 0 | 0.9074 | 0.9111 | 0.7864 | 0.9459 |
| 8 | US_Low-limb-Leg35 | 1 | 0 | 0.9074 | 0.9074 | 0.9074 | 0.9074 |
| 9 | MR_heart-ACDC | 60 | 0 | 0.9069 | 0.9160 | 0.6807 | 0.9736 |
| 10 | MR_Heart | 2 | 0 | 0.9028 | 0.9028 | 0.8833 | 0.9223 |
| 11 | CT_TCIA-LCTSC | 6 | 0 | 0.9018 | 0.9109 | 0.8585 | 0.9400 |
| 12 | US_Low-limb-Leg11 | 1 | 1 | 0.9016 | 0.9016 | 0.9016 | 0.9016 |
| 13 | US_Low-limb-Leg44 | 1 | 0 | 0.9005 | 0.9005 | 0.9005 | 0.9005 |
| 14 | US_Low-limb-Leg10 | 1 | 0 | 0.8967 | 0.8967 | 0.8967 | 0.8967 |
| 15 | CT_AbdomenAtlas | 100 | 5 | 0.8940 | 0.9013 | 0.7173 | 0.9625 |
| 16 | US_Low-limb-Leg28 | 1 | 0 | 0.8793 | 0.8793 | 0.8793 | 0.8793 |
| 17 | US_Low-limb-Leg19 | 1 | 0 | 0.8735 | 0.8735 | 0.8735 | 0.8735 |
| 18 | US_Low-limb-Leg12 | 1 | 0 | 0.8717 | 0.8717 | 0.8717 | 0.8717 |
| 19 | US_Low-limb-Leg15 | 1 | 0 | 0.8695 | 0.8695 | 0.8695 | 0.8695 |
| 20 | CT_AMOS | 30 | 0 | 0.8691 | 0.8847 | 0.6992 | 0.9409 |
| 21 | US_Low-limb-Leg16 | 1 | 0 | 0.8569 | 0.8569 | 0.8569 | 0.8569 |
| 22 | US_Low-limb-Leg40 | 1 | 0 | 0.8505 | 0.8505 | 0.8505 | 0.8505 |
| 23 | CT_TotalSeg | 355 | 130 | 0.8358 | 0.8461 | 0.3646 | 0.9350 |
| 24 | MR_AMOSMR | 6 | 0 | 0.7798 | 0.7710 | 0.7070 | 0.8687 |
| 25 | CT_totalseg-vertebrae | 61 | 50 | 0.7651 | 0.8133 | 0.3989 | 0.8932 |
| 26 | MR_BraTS-T1c | 135 | 0 | 0.7546 | 0.7781 | 0.0680 | 0.9171 |
| 27 | CT_Aorta | 5 | 0 | 0.7086 | 0.6063 | 0.5217 | 0.9336 |
| 28 | MR_BraTS-T2w | 135 | 0 | 0.6916 | 0.7126 | 0.1453 | 0.9142 |
| 29 | MR_BraTS-T1n | 135 | 0 | 0.6909 | 0.7043 | 0.3505 | 0.9157 |
| 30 | MR_BraTS-T2f | 135 | 0 | 0.6833 | 0.6813 | 0.2541 | 0.9379 |
| 31 | MR_crossmoda | 22 | 0 | 0.6742 | 0.7183 | 0.4412 | 0.8188 |
| 32 | CT_HaN-Seg | 4 | 0 | 0.6163 | 0.6068 | 0.5870 | 0.6648 |
| 33 | MR_totalseg | 26 | 1 | 0.5679 | 0.6352 | 0.0000 | 0.8235 |

## Instance / Lesion Datasets Ranked by Mean F1

| Rank | Dataset | Cases | Mean F1 | Median F1 | Min F1 | Max F1 | Mean DSC_TP |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | CT_GTVpEnhance | 14 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9342 |
| 2 | CT_GTVpNCCT | 10 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9176 |
| 3 | MR_Spider | 132 | 0.6901 | 0.9412 | 0.0000 | 1.0000 | 0.8314 |
| 4 | CT_AbdTumor | 191 | 0.5044 | 0.5000 | 0.0000 | 1.0000 | 0.6594 |
| 5 | MR_Head | 29 | 0.4717 | 0.5714 | 0.0000 | 1.0000 | 0.7018 |
| 6 | CT_LungLesions | 16 | 0.3942 | 0.3246 | 0.0000 | 1.0000 | 0.7051 |
| 7 | CT_COVID-19-20-CT-SegChallenge | 20 | 0.3579 | 0.3440 | 0.0000 | 0.8000 | 0.6937 |
| 8 | MR_ISLES2022 | 46 | 0.3309 | 0.2222 | 0.0000 | 1.0000 | 0.5409 |
| 9 | PET_autoPET | 69 | 0.3049 | 0.2857 | 0.0000 | 1.0000 | 0.6958 |
| 10 | CT_LNQ | 27 | 0.2736 | 0.2857 | 0.0000 | 0.8000 | 0.5565 |
| 11 | MR_WMH | 34 | 0.2562 | 0.2638 | 0.0000 | 0.5714 | 0.7306 |
| 12 | CT_COVID19-CT-Seg-Bench | 1 | 0.2222 | 0.2222 | 0.2222 | 0.2222 | 0.8959 |
| 13 | Microscopy_SELMA3D | 83 | 0.1976 | 0.1124 | 0.0000 | 0.6822 | 0.6733 |
| 14 | MR_QIN-PROSTATE-Lesion | 6 | 0.1111 | 0.0000 | 0.0000 | 0.6667 | 0.1355 |
| 15 | MR_QIN-PROSTATE-Prostate | 8 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
