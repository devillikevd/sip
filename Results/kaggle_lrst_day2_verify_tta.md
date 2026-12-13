# Unified Evaluation Report (`git:e3445e7`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_RST_Day2_BestRaw_EMA_TTA | eval15 (15) | standard | 22.57 | 0.8365 | 0.1399 | 11.74 | +0.0099 | 0.0617 |
| L_RST_Day2_BestRaw_EMA_TTA | eval15 (15) | gt_mean | 26.11 | 0.8563 | 0.1348 | 8.77 | -0.0004 | 0.0004 |
| L_RST_Day2_BestRaw_EMA_TTA | lolv2_real_gt_dedup (94) | standard | 28.02 | 0.8964 | 0.1041 | 5.85 | +0.0116 | 0.0246 |
| L_RST_Day2_BestRaw_EMA_TTA | lolv2_real_gt_dedup (94) | gt_mean | 30.72 | 0.9022 | 0.1023 | 4.61 | -0.0001 | 0.0001 |
| L_RST_Day2_BestRaw_EMA_TTA | lolv2_real_strict_dedup (14) | standard | 25.05 | 0.8664 | 0.1564 | 9.55 | +0.0338 | 0.0510 |
| L_RST_Day2_BestRaw_EMA_TTA | lolv2_real_strict_dedup (14) | gt_mean | 30.09 | 0.8908 | 0.1507 | 6.23 | -0.0001 | 0.0001 |
