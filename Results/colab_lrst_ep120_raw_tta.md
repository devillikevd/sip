# Unified Evaluation Report (`git:25f4dca`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Colab_Ep120_Raw_TTA | eval15 (15) | standard | 21.81 | 0.8383 | 0.1384 | 12.03 | -0.0137 | 0.0725 |
| Colab_Ep120_Raw_TTA | eval15 (15) | gt_mean | 26.55 | 0.8595 | 0.1300 | 8.32 | -0.0012 | 0.0012 |
| Colab_Ep120_Raw_TTA | lolv2_real_gt_dedup (94) | standard | 29.21 | 0.9015 | 0.1028 | 5.24 | +0.0009 | 0.0207 |
| Colab_Ep120_Raw_TTA | lolv2_real_gt_dedup (94) | gt_mean | 31.27 | 0.9054 | 0.1014 | 4.39 | -0.0001 | 0.0001 |
