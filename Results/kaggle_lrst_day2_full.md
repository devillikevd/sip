# Unified Evaluation Report (`git:e3445e7`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_RST_Day2_Raw | val35 (35) | standard | 25.85 | 0.8932 | 0.1108 | 6.89 | -0.0200 | 0.0349 |
| L_RST_Day2_Raw | val35 (35) | gt_mean | 28.60 | 0.8971 | 0.1080 | 5.39 | -0.0006 | 0.0006 |
| L_RST_Day2_Raw | eval15 (15) | standard | 20.86 | 0.8272 | 0.1431 | 13.23 | -0.0172 | 0.0838 |
| L_RST_Day2_Raw | eval15 (15) | gt_mean | 25.87 | 0.8505 | 0.1329 | 8.99 | -0.0010 | 0.0010 |
| L_RST_Day2_Raw | lolv2_real_gt_dedup (94) | standard | 27.97 | 0.8901 | 0.1040 | 6.03 | +0.0050 | 0.0254 |
| L_RST_Day2_Raw | lolv2_real_gt_dedup (94) | gt_mean | 30.50 | 0.8965 | 0.1020 | 4.79 | -0.0002 | 0.0002 |
| L_RST_Day2_Raw | lolv2_real_strict_dedup (14) | standard | 24.47 | 0.8558 | 0.1562 | 9.99 | +0.0422 | 0.0557 |
| L_RST_Day2_Raw | lolv2_real_strict_dedup (14) | gt_mean | 30.03 | 0.8851 | 0.1489 | 6.18 | -0.0001 | 0.0001 |
| L_RST_Day2_Raw | lolv2_syn (100) | standard | 16.95 | 0.7966 | 0.2366 | 18.89 | -0.0147 | 0.0995 |
| L_RST_Day2_Raw | lolv2_syn (100) | gt_mean | 20.04 | 0.8266 | 0.2285 | 15.33 | -0.0157 | 0.0157 |
