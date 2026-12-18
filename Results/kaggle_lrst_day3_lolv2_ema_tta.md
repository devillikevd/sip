# Unified Evaluation Report (`git:25f4dca`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_RST_Day3_EMA_TTA | lolv2_real_gt_dedup (94) | standard | 29.22 | 0.9024 | 0.0975 | 5.16 | +0.0101 | 0.0199 |
| L_RST_Day3_EMA_TTA | lolv2_real_gt_dedup (94) | gt_mean | 31.42 | 0.9067 | 0.0963 | 4.27 | -0.0001 | 0.0001 |
| L_RST_Day3_EMA_TTA | lolv2_real_strict_dedup (14) | standard | 25.87 | 0.8765 | 0.1463 | 8.66 | +0.0224 | 0.0451 |
| L_RST_Day3_EMA_TTA | lolv2_real_strict_dedup (14) | gt_mean | 30.54 | 0.8953 | 0.1430 | 5.91 | -0.0001 | 0.0001 |
| L_RST_Day3_EMA_TTA | lolv2_syn (100) | standard | 17.11 | 0.8090 | 0.2302 | 18.54 | +0.0092 | 0.0956 |
| L_RST_Day3_EMA_TTA | lolv2_syn (100) | gt_mean | 20.44 | 0.8364 | 0.2218 | 15.11 | -0.0118 | 0.0118 |
