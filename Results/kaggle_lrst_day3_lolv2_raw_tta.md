# Unified Evaluation Report (`git:25f4dca`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| L_RST_Day3_Raw_TTA | lolv2_real_gt_dedup (94) | standard | 28.07 | 0.8998 | 0.0966 | 5.84 | +0.0207 | 0.0273 |
| L_RST_Day3_Raw_TTA | lolv2_real_gt_dedup (94) | gt_mean | 31.07 | 0.9058 | 0.0949 | 4.47 | -0.0001 | 0.0001 |
| L_RST_Day3_Raw_TTA | lolv2_real_strict_dedup (14) | standard | 25.05 | 0.8713 | 0.1426 | 9.64 | +0.0307 | 0.0525 |
| L_RST_Day3_Raw_TTA | lolv2_real_strict_dedup (14) | gt_mean | 30.08 | 0.8940 | 0.1378 | 6.43 | -0.0000 | 0.0000 |
| L_RST_Day3_Raw_TTA | lolv2_syn (100) | standard | 17.13 | 0.8127 | 0.2277 | 18.37 | +0.0199 | 0.0949 |
| L_RST_Day3_Raw_TTA | lolv2_syn (100) | gt_mean | 20.60 | 0.8403 | 0.2180 | 14.84 | -0.0101 | 0.0101 |
