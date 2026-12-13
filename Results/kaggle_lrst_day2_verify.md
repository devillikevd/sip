# Unified Evaluation Report (`git:e3445e7`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_RST_Day2_BestRaw_EMAweights | eval15 (15) | standard | 22.47 | 0.8318 | 0.1389 | 11.87 | +0.0095 | 0.0632 |
| L_RST_Day2_BestRaw_EMAweights | eval15 (15) | gt_mean | 26.05 | 0.8519 | 0.1336 | 8.85 | -0.0004 | 0.0004 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_real_gt_dedup (94) | standard | 27.83 | 0.8912 | 0.1034 | 6.00 | +0.0104 | 0.0253 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_real_gt_dedup (94) | gt_mean | 30.56 | 0.8972 | 0.1015 | 4.75 | -0.0001 | 0.0001 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_real_strict_dedup (14) | standard | 24.87 | 0.8603 | 0.1533 | 9.58 | +0.0326 | 0.0520 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_real_strict_dedup (14) | gt_mean | 30.01 | 0.8850 | 0.1478 | 6.26 | -0.0001 | 0.0001 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_syn (100) | standard | 17.03 | 0.8015 | 0.2326 | 18.69 | -0.0005 | 0.0998 |
| L_RST_Day2_BestRaw_EMAweights | lolv2_syn (100) | gt_mean | 20.36 | 0.8317 | 0.2235 | 14.93 | -0.0132 | 0.0132 |
