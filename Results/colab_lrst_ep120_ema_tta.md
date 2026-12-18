# Unified Evaluation Report (`git:25f4dca`)

| Model | Split (N) | Protocol | PSNR ↑ | SSIM ↑ | LPIPS ↓ | DeltaE76 ↓ | BrightErr | |BrightErr| ↓ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Colab_Ep120_EMA_TTA | eval15 (15) | standard | 22.55 | 0.8391 | 0.1390 | 11.70 | +0.0068 | 0.0636 |
| Colab_Ep120_EMA_TTA | eval15 (15) | gt_mean | 26.31 | 0.8583 | 0.1339 | 8.69 | -0.0005 | 0.0005 |
| Colab_Ep120_EMA_TTA | lolv2_real_gt_dedup (94) | standard | 27.98 | 0.8964 | 0.1045 | 5.86 | +0.0135 | 0.0249 |
| Colab_Ep120_EMA_TTA | lolv2_real_gt_dedup (94) | gt_mean | 30.73 | 0.9024 | 0.1025 | 4.59 | -0.0001 | 0.0001 |
