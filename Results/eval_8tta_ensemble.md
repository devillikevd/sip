# 8x D4 TTA & Specialist Ensemble Evaluation

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ |
|---|---|---|---:|---:|---:|---:|
| L_RST_Syn_Raw_8TTA | lolv2_syn (100) | standard | 25.66 | 0.9404 | 0.0507 | 7.31 |
| L_RST_Syn_Raw_8TTA | lolv2_syn (100) | gt_mean | 29.11 | 0.9495 | 0.0472 | 5.10 |
| L_RST_Day3_EMA_8TTA | lolv2_real_gt_dedup (94) | standard | 29.25 | 0.9036 | 0.0967 | 5.11 |
| L_RST_Day3_EMA_8TTA | lolv2_real_gt_dedup (94) | gt_mean | 31.49 | 0.9078 | 0.0955 | 4.24 |
| L_RST_Day3_EMA_8TTA | lolv2_real_strict_dedup (14) | standard | 25.92 | 0.8781 | 0.1463 | 8.59 |
| L_RST_Day3_EMA_8TTA | lolv2_real_strict_dedup (14) | gt_mean | 30.63 | 0.8965 | 0.1430 | 5.86 |
| L_RST_Day3_EMA_8TTA | eval15 (15) | standard | 22.39 | 0.8410 | 0.1347 | 11.66 |
| L_RST_Day3_EMA_8TTA | eval15 (15) | gt_mean | 26.70 | 0.8619 | 0.1288 | 8.40 |
| Ensemble_LRST_LMIR_8TTA | eval15 (15) | standard | 22.33 | 0.8434 | 0.1324 | 11.45 |
| Ensemble_LRST_LMIR_8TTA | eval15 (15) | gt_mean | 26.41 | 0.8626 | 0.1276 | 8.61 |
| Ensemble_LRST_LMIR_8TTA | lolv2_real_gt_dedup (94) | standard | 28.04 | 0.9020 | 0.0958 | 5.59 |
| Ensemble_LRST_LMIR_8TTA | lolv2_real_gt_dedup (94) | gt_mean | 31.17 | 0.9080 | 0.0942 | 4.29 |
