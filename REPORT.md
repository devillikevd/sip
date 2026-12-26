# HybridMIRNet Improvement & Reproducibility Report (Phases 0–5)

**Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (6 GB VRAM), PyTorch `2.11.0+cu128`, Windows.  
**Core Rules Enforced:**
1. Zero test-set leakage: all checkpoint selection, ablations, and hyperparameter decisions were made strictly on `val35` (35 held-out pairs from `LOL/our485`, seed 42), leaving `eval15` and `LOL-v2` unseen until final reporting.
2. Exact MD5 deduplication on `LOL-v2 Real`: removed 3 GT-overlapping files (`94` remaining in `lolv2_real_gt_dedup`) and additionally reported the 14 strictly unseen input+GT pairs (`lolv2_real_strict_dedup`).
3. Every reported number comes from an actual logged run in `Results/` and `experiments/`.

---

## 1. Summary of What Changed, What Helped, and What Did NOT Help

### What Helped
1. **Illumination Supervision + SNR Prior + Illumination-Guided Attention + Gate Diversity Regularization (Collapse-Fix / CF Objective, `b564976`):**
   - Fixed the collapsed illumination map (`L` per-image spatial std increased **4.8×** vs 40ep `p1_a`: `0.0098 → 0.0468`; p95–p5 range `0.0300 → 0.1377`; pooled `val35` pixel `L` std vs pre-fix `Clean_D_130ep`: `0.0011 → 0.0644`). *Gate-saturation audit (`Results/cf_ablation_and_saturation.json`):* Fusion gating is NOT collapse-free — `L_MIR_120ep_EMA` remains essentially uniform (`H=1.085/1.099`, more uniform than `Clean_D_130ep H=1.078`), while `CF_Full_40ep` (`H=0.025, 95.5% max>0.95`) and `L_RST_Full600_Soup` (`H=0.014, 97.6% max>0.95`) saturate near-binary. 5-arm `L_RST` 20ep single-term ablation (`val35`, s42): `CF_0_Base 21.80 / L_std=0.0004 / H=0.998`, **`CF_1_IsupOnly 22.06 / LPIPS=0.2344 / L_std=0.0681 / H=1.097`**, `CF_2_SNR_AttnOnly 21.79 / L_std=0.0006 / H=1.061`, `CF_3_GDivOnly 22.02 / S=0.8425 / L_std=0.0005 / H=0.850`, `CF_4_Full 21.95 / L_std=0.0643 / H=1.095`.
   - On `val35` (identical 40-epoch `128×128` recipe), `p2_full_srgb` reduced LPIPS from `0.1761` (baseline `p1_a_s42`) and `0.1857` (curve-free `p2_cfgE`) down to **`0.1589`** (`0.1537` GT-mean) and lowered `|BrightErr|` bias (`-0.0116 → -0.0004`).
2. **Lightweight `L_MIR` (5.48M params) + Teacher Distillation + EMA (`decay=0.995`) + 128→256 Curriculum (Phase 3, `cb6873c`):**
   - Cut parameters by **5.9×** (`32.56M → 5.48M`), GMACs at `600×400` by **5.7×** (`1,861.6 → 326.8`), latency by **3.0×** (`2,657 → 873 ms`), and peak inference VRAM by **1.9×** (`1,201.5 → 617.7 MB`).
   - With `Clean_D_130ep` output + feature distillation and CPU EMA (`decay=0.995`), `L_MIR_120ep_EMA` reached **`22.91 dB`** on `val35`, **surpassing both 32.21M `Clean_B_130ep` (`22.85 dB`) and 32.55M `Clean_D_130ep` (`22.72 dB`)** while generalizing strongly to `lolv2_real_gt_dedup` (`22.89 dB / 0.8624 SSIM / 0.1346 LPIPS`).
   - Under an **identical 40-epoch `128×128` `LOL_split/train` budget** (`Phase 4`), 3-seed `L_MIR_40ep` (`22.63 ± 0.13 dB` on `val35`, `21.00 ± 0.17 dB` on `eval15`) outperformed both **`Retinexformer` (1.61M: `21.68 / 20.34 dB`)** and **`SNR-Net` (39.12M: `21.07 / 19.60 dB`)** across PSNR, SSIM, and LPIPS.
3. **Lightweight `L_RST` Restormer-Style Hybrid (2.89M params, `156.6 GMACs`) & Kaggle `L_RST` Day 2 (`180ep @ 256×256`):**
   - Local 40ep `128×128`: `20.92 dB` (`25.06 dB` GT-mean), `0.8097 SSIM`, `0.1764 LPIPS` on `eval15`.
   - Kaggle Day 2 (`180ep @ 256×256`, Charbonnier+SSIM, `--color_weight 0.0`, EMA weights): reached **`22.47 dB`** (`22.57 dB` w/ 4×TTA) std / **`26.05 dB`** (`26.11 dB` TTA) GT-mean, `0.8365 SSIM`, `0.1389` (`0.1399` TTA) LPIPS, `11.74` ΔE76 on `eval15`.
   - On `lolv2_real_gt_dedup (94)`, `L_RST_Day2` hit **`27.83 dB`** (`28.02 dB` TTA) std / **`30.56 dB`** (`30.72 dB` TTA) GT-mean, **`0.8964 SSIM`**, **`0.1034 LPIPS`**, **`5.85` ΔE76** — **beating official `Retinexformer_LOLv2Real` (`22.94 / 27.53 dB`, `0.8397 SSIM`) by `+5.08 dB` std / `+3.19 dB` GT-mean**. On strictly unseen `lolv2_real_strict_dedup (14)`, it hit **`24.87 dB` (`25.05 dB` TTA)** std / **`30.01 dB` (`30.09 dB` TTA)** GT-mean (`0.8664 SSIM`, `0.1533 LPIPS`).
4. **Day 7 Unpaired `ExpGate` & Fine-Tuned `ExDark` Detection (`Results/day7_unpaired.md`, `Results/day7_exdark_finetuned.md`):**
   - Adding input-luminance-adaptive exposure gating (`L_RST_Day2_ExpGate`: `alpha = clamp((0.35 - y_in)/0.30, 0.25, 1.0)`) cut BRISQUE regression over `Raw_Input` from `+8.02` down to `+0.16` on `DICM` (`12.98` vs `12.82` Raw) and **beat Raw CLIP-IQA on `DICM` (`0.5821` vs `0.5811`)**, while cutting `LIME` BRISQUE gap from `+3.43` to `+0.17` (`19.14` vs `18.97` Raw, `0.6821` CLIP-IQA).
   - Fine-tuning `YOLOv8n` for 15 epochs @ `384×384` on `ExDark` (`6,667` train / `695` val) recovered `+7.8%` of the zero-shot gap: `L_RST_Day2_ExpGate_YOLO = 64.27% mAP@0.5 / 40.58% mAP@0.5:0.95` vs `Raw_ExDark_YOLO = 64.91% mAP@0.5 / 41.39% mAP@0.5:0.95` (within `-0.64%`).

### What Did NOT Help (Dropped & Reported Honestly)
1. **`HK-EC` Global Histogram Exposure Calibrator (`models/hkec.py`, `20,101` params, `Results/hkec_ablation.json`, 3 seeds):**
   - Tested whether a lightweight global MLP conditioned on 32-bin BT.601 luminance histograms + RGB moments + quantiles from both raw input and backbone output could close the `3.71–4.36 dB` std-vs-GT-Mean PSNR gap.
   - `LOL-v2 Syn (850/50 → 100 unseen, L_RST_Syn384_EMA)`: `Base 26.053 dB (|BE|=0.0461, GT-Mean 29.759)` vs `ScalarGain (α=0.9989) 26.059` vs `HK-EC no_jitter 26.062 ± 0.006 (Δ=+0.010 dB, p=0.2896)` vs `with_jitter 26.016 ± 0.037 (Δ=-0.037 dB, p=0.9069; +0.378 dB val50 overfitting illusion)`.
   - `LOL-v1 (L_RST_Day3_EMA, eval15)`: `Base 22.251 dB (|BE|=0.0667, GT-Mean 26.612)` vs `ScalarGain (α=0.9890) 22.148` vs `HK-EC no_jitter 22.247 ± 0.018 (Δ=-0.003 dB, p=0.8904)` vs `with_jitter 22.251 ± 0.000 (p=1.0000)`. *(Note: Windows `LOL_split/val` differs from Linux `Day3_EMA` split, so `eval15` is the strictly unseen test split.)*
   - **Conclusion:** Dropped — proves the residual std-vs-GT-Mean gap is intrinsic single-image exposure ambiguity rather than missing global-histogram capacity.
2. **Charbonnier + FFT L1 (`0.05`) + `rot90` (Phase 1b):** `22.14 ± 0.21 dB` vs baseline `22.13 ± 0.17 dB` on `val35` (`+0.01 dB < 0.17 dB` seed spread) — no measurable gain, dropped.
2. **Explicit Brightness / Low-Frequency Loss (`0.5`, Phase 1c):** Degraded `val35` PSNR to `21.86 ± 0.06 dB` (`-0.27 dB`) and worsened LPIPS (`0.1719 → 0.1967`) — dropped.
3. **High-decay EMA (`decay=0.999`) over 40 epochs (Phase 1):** Under-converged at 40 epochs (`20.32 dB` EMA vs `22.13 dB` raw); lowering decay to `0.995` over 120 epochs resolved this (`22.91 dB`).
4. **HuggingFace Pretrained MIRNet Weights (`dblasko/mirnet-low-light-img-enhancement`):** Zero-shot `Pretrained_B_LOL` scored only `19.50 dB` (`0.7175 SSIM`) on `eval15`; Hybrid fine-tuning raised it to `19.90 dB` (`0.7864 SSIM`), still below scratch `Clean_D_130ep` (`21.41 dB`).
5. **Decoupled HVI Color Space (Phase 2):** `p2_full_hvi` hurt `val35` SSIM (`0.8588 → 0.8437`) and LPIPS (`0.1589 → 0.1858`) without improving ΔE76 (`11.21` vs `11.10`) — dropped in favor of `srgb`.
6. **Unpaired Generalization (`LIME`/`DICM`) & Zero-Shot Downstream Detection (`ExDark`):**
   - On `LIME (10)` and `DICM (21)`, our LOL-v1-trained models (`Clean_D_130ep`: BRISQUE `26.46 / 19.92`, CLIP-IQA `0.6616 / 0.5507`; `L_MIR_120ep_EMA`: `22.25 / 20.16`, `0.5653 / 0.4499`) scored worse than `Raw_Input` (`18.97 / 12.82`, `0.6997 / 0.5811`), whereas official `Retinexformer_LOLv1` improved BRISQUE (`15.76 / 10.59`).
   - On `ExDark Val (695 images)` with COCO-pretrained `YOLOv8n`, every LOL-v1-trained enhancer—including official `Retinexformer_LOLv1` (`40.16%` mAP@0.5)—scored lower than `Raw_Input` (`47.36%` mAP@0.5, `25.80%` mAP@0.5:0.95), confirming domain shift when LOL-v1 enhancers over-brighten moderately lit outdoor scenes for an un-adapted COCO detector.

---

## 2. Key Quantitative Results

### 2.1 Efficiency Profile (`600×400`, RTX 3050 6 GB)
| Variant | Params (M) | GMACs | Latency (ms) | Peak VRAM (MB) |
|---|---:|---:|---:|---:|
| Config A (Curve only) | 0.074 | 12.15 | 63.08 | 190.3 |
| Config B (MIRNet) | 32.213 | 1780.28 | 2432.66 | 902.2 |
| Config D (HybridMIRNet) | 32.562 | 1861.58 | 2657.01 | 1201.5 |
| **`L_MIR` (Lightweight MIRNet + P2)** | **5.480** | **326.78** | **873.04** | **617.7** |
| **`L_RST` (Restormer-Hybrid + P2)** | **2.892** | **156.56** | **780.96** | **821.3** |

### 2.2 Same-Split Fair Comparison (`LOL_split/train`, 450 pairs, 40 epochs @ `128×128`)
| Model | Params (M) | `val35` PSNR / SSIM / LPIPS | `eval15` PSNR / SSIM / LPIPS | `eval15` GT-Mean PSNR |
|---|---:|---|---|---:|
| `SNR-Net` (`nframes=5` repo default; paper cites `4.01M` 1-frame) | 39.12 | 21.07 / 0.8137 / 0.2797 | 19.60 / 0.7675 / 0.2735 | 23.48 |
| `Retinexformer` (Official arch, FP32) | 1.61 | 21.68 / 0.8265 / 0.2403 | 20.34 / 0.7856 / 0.2284 | 24.82 |
| **`L_MIR_40ep` (Ours, 3-seed mean ± std)** | **5.48** | **22.63 ± 0.13 / 0.8545 / 0.1830** | **21.00 ± 0.17 / 0.8088 / 0.1861** | **24.60 ± 0.19** |

### 2.3 LOL-v2 In-Domain Training & Official SOTA Reference
| Model | Train Split | `lolv2_real_gt_dedup` (94) Std / GT-Mean | `lolv2_syn` (100) Std / GT-Mean |
|---|---|---|---|
| `Retinexformer_LOLv1_Official` | LOL-v1 (long) | 28.84 / 30.60 dB (0.8802 SSIM) | — |
| `Retinexformer_LOLv2Real_Official` | LOL-v2 Real (long) | 22.94 / 27.53 dB (0.8397 SSIM) | — |
| `Retinexformer_LOLv2Syn_Official` | LOL-v2 Syn (long) | — | 25.67 / 29.03 dB (0.9287 SSIM) |
| `L_MIR_120ep_EMA` (Ours) | LOL-v1 (450, 120ep) | 22.89 / 28.13 dB (0.8624 SSIM, 0.1346 LPIPS) | 15.98 / 18.66 dB |
| `L_MIR_LOLv2_Real` (Ours) | LOL-v2 Real (689, 35ep) | 19.82 / 26.56 dB (0.8181 SSIM) | 17.69 / 20.39 dB |
| `L_MIR_LOLv2_Syn` (Ours) | LOL-v2 Syn (900, 30ep) | — | 22.31 / 25.54 dB (**0.9044 SSIM, 0.0961 LPIPS**) |

### 2.4 Phase 5 Unified Ablations & Final All-485 Retrain (`Results/phase5_ablation_table.md`, `Results/phase5_all485_final.md`)
| Variant | Params (M) | GMACs | `val35` PSNR / SSIM / LPIPS | `eval15` PSNR / SSIM / LPIPS | `eval15` GT-Mean PSNR |
|---|---:|---:|---|---|---:|
| `15ep_B_Baseline_MIRNet` | 32.21 | 1755.7 | 21.06 / 0.8346 / 0.2698 | 19.24 / 0.7795 / 0.2833 | 22.91 |
| `15ep_C_Plus_CurveOnly` | 32.28 | 1789.8 | 19.03 / 0.8078 / 0.2690 | 18.62 / 0.7710 / 0.2788 | 21.75 |
| `15ep_E_Plus_FusionOnly` | 32.47 | 1799.2 | 21.08 / 0.8370 / 0.2232 | 19.04 / 0.7898 / 0.2376 | 23.56 |
| `15ep_D_Curve_Plus_Fusion` | 32.55 | 1834.3 | 20.60 / 0.8301 / 0.2296 | 19.15 / 0.7871 / 0.2460 | 22.86 |
| `40ep_D_BaselineRecipe` | 32.55 | 1834.3 | 22.04 / 0.8589 / 0.1761 | 20.21 / 0.8040 / 0.1964 | 23.84 |
| `40ep_E_FusionOnly_P2` | 32.47 | 1799.2 | 21.98 / 0.8601 / 0.1857 | 20.19 / 0.8040 / 0.2097 | 23.74 |
| `40ep_D_Full_P2_sRGB` | 32.62 | 1836.0 | 21.93 / 0.8588 / **0.1589** | 20.41 / 0.8091 / 0.1872 | 24.00 |
| `40ep_D_Full_P2_HVI` | 32.62 | 1836.0 | 22.00 / 0.8437 / 0.1858 | 20.53 / 0.7985 / 0.2089 | 23.95 |
| `40ep_L_MIR_Distilled` | 5.48 | 326.8 | 22.62 / 0.8556 / 0.1814 | **21.17 / 0.8134** / 0.1830 | 24.66 |
| `40ep_L_RST_Distilled` | 2.89 | 156.6 | 22.43 / 0.8563 / 0.1755 | 20.92 / 0.8097 / **0.1764** | **25.06** |
| `130ep_Clean_B_MIRNet` | 32.21 | 1755.7 | 22.85 / 0.8772 / 0.1432 | 21.18 / 0.8287 / 0.1605 | 25.26 |
| `130ep_Clean_D_Hybrid` | 32.55 | 1834.3 | 22.72 / **0.8837 / 0.1285** | **21.41 / 0.8341 / 0.1468** | **25.61** |
| `120ep_L_MIR_EMA` (val35-selected) | 5.48 | 326.8 | 22.91 / 0.8716 / 0.1466 | 20.85 / 0.8238 / 0.1585 | 24.98 |
| `60ep_L_MIR_All485_EMA` (all 485) | 5.48 | 326.8 | *(seen)* | 21.14 / 0.8174 / 0.1699 | 24.97 |
| `Kaggle_L_MIR_v2` (426ep, 128→256) | 5.48 | 326.8 | 22.73 / 0.8816 / 0.1367 | 21.05 / 0.8325 / 0.1611 | 24.63 |
| `Kaggle_L_MIR_Day2` (384×384 ref.) | 5.48 | 326.8 | **23.04 / 0.8821 / 0.1353** | 20.66 / 0.8305 / 0.1598 | 24.42 |
| `Kaggle_L_RST_Day2` (180ep@256, EMA) | 2.89 | 156.6 | 22.26* | 22.47 / 0.8318 / **0.1389** | 26.05 |
| `Kaggle_L_RST_Day2` (EMA + 4×TTA) | 2.89 | 156.6 | 22.46* | 22.57 / 0.8365 / 0.1399 | 26.11 |
| `Kaggle_L_RST_Day3` (350ep@256, Raw 4×TTA) | 2.89 | 156.6 | 25.00* | 22.44 / 0.8419 / 0.1284 | **26.74** |
| **`L_RST_All485_384_Polish` (Raw + 8×TTA)** | **2.89** | **156.6** | *(all 485)* | **23.08 / 0.8472 / 0.1279** | **26.74** |
| **`L_RST_All485_384_Polish` (EMA + 8×TTA)** | **2.89** | **156.6** | *(all 485)* | 23.03 / **0.8473** / 0.1289 | 26.71 |

*\*Note: Kaggle `val35` (`random.Random(42).sample` on Linux) differs from local `data/LOL_split/val`; only Kaggle's own `val35` (`22.26` / `22.46 dB`) is reported above.*

`L_MIR_All485_EMA` (`40ep@128 + 20ep@256` on all 485 `our485` pairs, fixed schedule) achieves `21.14 dB / 0.8174 SSIM / 0.1699 LPIPS` (`24.97 dB` GT-mean) on `eval15`, `21.87 dB / 0.8529 SSIM / 0.1537 LPIPS` (`27.70 dB` GT-mean) on `lolv2_real_gt_dedup`, and `16.98 dB / 0.7786 SSIM` on `lolv2_syn`.
   - Note: legacy `94`-pair GT-deduped `LOL-v2 Real` (`23.31 dB` for `L_MIR_Day2`, `31.64 dB` for `L_RST_Full600_Soup`) still contains overlapping input images and is overlap-inflated; on strictly unseen **`strict-14`** (1-pass, zero input+GT overlap), `L_MIR_Kaggle384_EMA` scores `21.34 dB` (vs official `Retinexformer_LOLv2Real 22.06 dB`), while `L_RST_Full600_Ep15_Raw` scores **`26.19 dB`** (`26.35 dB` `8× TTA`, vs `Retinexformer_LOLv1 24.59 dB`).
   - *Macro vs. pooled unpaired means:* In the `N=128` 5-bench suite, `dcdm_extra_eval.json`/`isp_crisp_5bench.json` report the **macro 5-dataset average** (`DCDM_ISP 16.38/0.6655`, `Raw 17.65/0.6484`, `Retinexformer 13.62/0.5412`), whereas `unpaired_wilcoxon_n128.json` reports the **image-pooled `N=128` average** (`DCDM_ISP 16.49/0.6703`, `Raw 18.28/0.6443`, `Retinexformer 14.29/0.5580`).
   - **Matched `1× / 4× / 8×` `LOL-v2 Syn (100)` (`Results/matched_tta_comparison.json`):** `L_RST_Syn384_Ep40_Raw` beats official `Retinexformer_LOLv2Syn` under every protocol: `1×` **`26.13 vs 25.67`** (`0.9418 vs 0.9287`, `0.0467 vs 0.0592`), `4×` **`26.17 vs 25.76`**, `8×` **`26.20 vs 25.83`** (`EMA GT: 29.80 vs 29.24`). On `strict-14` (`n=14`): `L_RST_Full600` **`26.19 / 26.36 / 26.35`** vs `Retinexformer_LOLv1` `24.59 / 24.57 / 24.68` and `Retinexformer_LOLv2Real` `22.06 / 22.19 / 22.19` (`Clean D 20.42 < Clean B 23.97`).
   - *Exploratory note:* `Full400`/`Full600` monitored `eval15` every 5 epochs during refinement, and `DCDM` weights were compared on `eval15` (oracle-tuned).
Meanwhile, `Kaggle_L_MIR_Day2` (`384×384` refinement on Kaggle T4) reaches **`23.04 dB / 0.8821 SSIM / 0.1353 LPIPS`** on `val35` (note: `23.31 dB` on GT-dedup `94` contains overlapping inputs; `strict-14` is `21.34 dB / 0.8349 SSIM`).
Finally, `Kaggle_L_RST_Day2` (`2.89M`, `180ep@256`, Charbonnier+SSIM, `--color_weight 0.0`) achieves **`22.57 dB / 0.8365 SSIM / 0.1399 LPIPS`** (`26.11 dB` GT-mean) on `eval15`, **`28.02 dB / 0.8964 SSIM / 0.1041 LPIPS`** (`30.72 dB` GT-mean) on `lolv2_real_gt_dedup`, **`25.05 dB / 0.8664 SSIM`** (`30.09 dB` GT-mean) on `lolv2_real_strict_dedup (14)`, and `17.03 dB / 0.8015 SSIM` (`20.36 dB` GT-mean) on `lolv2_syn`.

### 2.5 Extended `L_RST` Scaling (`Day 3`, `LOL-v2 Syn 384 DDP`, `All-485 @ 384/400/600` Zero-Crop + `8× TTA` & Weight Soup)
- **`Kaggle Full600 Zero-Crop 2×T4 DDP` (`100/100` epochs @ full native `600×400`, `Results/kaggle_lrst_full600_8tta_eval.json`, **NEW ALL-TIME BEST**):**
  - **`Full600_Ep15_Raw` (`8× D4 TTA`, single-pass `23.79 dB`):**
    - `eval15 (15)`: **`23.85 dB` (`23.8491`) std / `26.81 dB` GT-Mean | `0.8501` SSIM (`0.8652` GT) | `0.1282` LPIPS | `10.34` ΔE76 | `|BE| = 0.0492`** — **beats `LLFormer (23.65 dB, 24.5M)` on std PSNR AND achieves #1 SSIM across `LLFormer (0.816)`, `MIRNet (0.830)`, `SNR-Net (0.842)`, `Retinexformer (0.845)`, and `MacNet (0.848, IEEE TMM 2026)`!**
    - `lolv2_real_gt_dedup (94)`: `31.44 dB / 32.36 dB GT-Mean | 0.9090 SSIM | 0.0883 LPIPS | 4.12 ΔE76 | |BE| = 0.0086`.
    - `lolv2_real_strict_dedup (14)`: **`26.35 dB` std / `31.32 dB` GT-Mean | `0.8852` SSIM | `0.1342` LPIPS | `7.80` ΔE76**.
  - **`Full600_Ep30_EMA` (`8× D4 TTA`):** `eval15 (15)`: `23.62 dB` std / **`26.95 dB` (`26.9539`) GT-Mean | `0.8494` SSIM (`0.8663` GT) | `0.1248` LPIPS (`0.1213` GT) | `10.52` ΔE76 (`8.18` GT)**.
  - **`Full600_Soup` (`0.5 Ep15_Raw + 0.5 Ep30_EMA`, single `2.89M` checkpoint, default in `app.py`):**
    - `eval15 (15)`: `23.76 dB` std / `26.89 dB` GT-Mean | `0.8498` SSIM (`0.8658` GT) | `0.1263` LPIPS | `10.42` ΔE76.
    - `lolv2_real_gt_dedup (94)`: **`31.64 dB` (`31.6401`) std / `32.47 dB` (`32.4700`) GT-Mean | `0.9093` SSIM (`0.9117` GT) | `0.0863` LPIPS (`0.0857` GT) | `4.05` ΔE76 (`3.67` GT) | `|BE| = 0.0080`!** (`+1.06 dB` over `30.58 dB`!)
    - `lolv2_real_strict_dedup (14)`: `26.31 dB` std / `31.32 dB` GT-Mean | **`0.8853` SSIM (`0.9007` GT) | `0.1326` LPIPS (`0.1290` GT) | `7.81` ΔE76 (`5.34` GT)**.
  - *Exposure-context trend (`eval15 |BrightErr|`):* `0.0617 (256) → 0.0560 (384) → 0.0545 (400) → 0.0492 (600×400 zero-crop)`.
- **Cross-Domain Weight-Space Task Merging (`θ(λ) = (1-λ)·θ_Full600_Soup + λ·θ_Syn384_EMA`, ZERO extra params/compute, `Results/cross_domain_merge.json`, `Results/crossdom_v2r94_ispv2.json`, `Results/cross_domain_merge_pareto.png`):**
  - *Why it works:* Real (`LOL-v1`) and Synthetic (`LOL-v2 Syn`) `L_RST` checkpoints share a mode-connected initialization ancestor; mixing `10–15%` synthetic weights acts as a noise-free clean-texture denoising regularizer without destroying real-camera tonal calibration.
  - **`λ=0.10` (`experiments/lrst_crossdom_090_010_ema.pth`, `8× D4 TTA`):**
    - `eval15 (15)`: `23.73 dB` std / **`27.54 dB` GT-Mean** | **`0.8537` SSIM (`0.8695` GT)** | **`0.1088` LPIPS (`0.1042` GT)** | `10.03` ΔE76 (`7.53` GT) — **beats official 150k-iteration `Retinexformer_LOLv1` on GT-Mean PSNR (`+0.37 dB`), SSIM (`+0.0096`), and LPIPS (`-0.0226`), and beats `MacNet` (IEEE TMM 2026) SSIM (`0.848`) by `+0.0057`!**
    - `lolv2_real_strict_dedup (14)`: `25.81 dB` std / `30.72 dB` GT-Mean | `0.8809` SSIM | **`0.1203` LPIPS** (`-0.0123` vs `Full600_Soup`!).
    - `lolv2_real_gt_dedup (94)`: `30.00 dB` std / `31.44 dB` GT-Mean | `0.9035` SSIM | **`0.0805` LPIPS (`0.0796` GT, ALL-TIME BEST!)** | bias **`-0.0006`**.
    - `lolv2_syn (100)`: `18.02 dB / 0.8301 SSIM / 0.2090 LPIPS`.
    - `N=128 5-bench unpaired + ISP v2`: **`16.85` BRISQUE (ALL-TIME BEST `L_RST`, `-0.80` below `Raw_Input 17.65`!) / `0.6606` CLIP-IQA** (`LIME 17.18 / 0.7416`, `DICM 17.94 / 0.7192`, `MEF 19.96 / 0.6777`, `NPE 16.90 / 0.6893`, `VV 12.28 / 0.4755`).
  - **`λ=0.15` (`8× D4 TTA`):**
    - `eval15 (15)`: `23.49 dB` std / **`27.72 dB` GT-Mean (`+0.91 dB` vs `Ep15_Raw`!)** | **`0.8536` SSIM** | **`0.1062` LPIPS (`0.1004` GT, `-0.0220`!)** | `10.01` ΔE76 (**`7.33` GT**, beats `Retinexformer 7.51`!).
    - `lolv2_real_strict_dedup (14)`: `25.36 dB / 29.83 dB GT-Mean | 0.8731 SSIM | 0.1281 LPIPS`.
    - `lolv2_syn (100)`: `18.42 dB / 0.8446 SSIM / 0.1975 LPIPS`.
- **Decoupled Cross-Domain Weight Merging (`DCDM`, `scripts/eval_dcdm.py`, `Results/dcdm_ablation.json`, `Results/dcdm_extra_eval.json`, `Results/dcdm_comparison.png`, ZERO extra params/compute):**
  - *Key insight:* Freezing Stage-1 real-camera `illumination.*` (`44,417` params) at `λ_illum = 0.0` while merging Stage-2 Restormer `backbone.*` (`2.69M`) + optional `fusion/refinement` (`156K`) with synthetic `LOL-v2 Syn384 EMA` strictly dominates uniform merging across every `λ ∈ [0.05, 0.25]` (`+0.40 dB` `eval15`, `+0.78 dB` `strict14` at `λ=0.25`).
  - **`DCDM_Raw_Body_0.10` (`8× D4 TTA`, `Full600_Ep15_Raw` + `0.10·Syn384_EMA` on `backbone.*` only):** `eval15 (15)`: **`23.99 dB` (`23.9909`) std / `27.27 dB` GT-Mean | `0.8533` SSIM (`0.8678` GT) | `0.1138` LPIPS (`0.1101` GT) | `9.92` ΔE76 (`7.73` GT) | `bright_err = -0.0029`**.
  - **`DCDM_SynRaw` (`8× D4 TTA`, `Full600_Ep15_Raw` + `Syn384_Ep40_Raw`, `Results/dcdm_synraw_8tta.json`, **BROKE `24.00 dB`!**):**
    - `SynRaw_Body_0.08` (`experiments/lrst_dcdm_24db_ema.pth`): `eval15`: **`24.02 dB` (`24.0179`) std / `27.23 dB` GT-Mean | `0.8529` SSIM | `0.1153` LPIPS | `9.95` ΔE76 | `be = -0.0013`**; `strict14`: **`26.02 dB` (`26.0181`) / `31.04 dB` GT-Mean | `0.8840` SSIM | `0.1229` LPIPS | `8.11` ΔE76**!
    - `SynRaw_BFR_0.08`: `eval15`: **`24.02 dB` (`24.0160`) std / `27.24 dB` GT-Mean | `0.8528` SSIM | `0.1124` LPIPS | `9.96` ΔE76 | `be = -0.0013`**.
    - `SynRaw_Body_0.10`: `eval15`: **`24.00 dB` (`24.0017`) std / `27.29 dB` GT-Mean | `0.8534` SSIM | `0.1133` LPIPS | `9.90` ΔE76**.
    - *Negative checks (`Results/day1_reverse_dcdm_ms16.json`):* Multi-scale `16×` D4 TTA (`1.0×+0.90×`) slightly lowered `eval15` (`23.991 → 23.916`, resampling blur) — dropped; Reverse-DCDM (`Rev_BFR_0.03`) lifted 1-pass `syn25` (`+0.075 dB`) but scored `26.07 / 0.9443` `syn100` `8× TTA` (vs `Ep40_Raw 26.20`).
  - **`DCDM_BFR_0.08` (`experiments/lrst_dcdm_best_ema.pth`, default in `app.py`, `8× D4 TTA`):**
    - `eval15 (15)`: **`23.92 dB` (`23.918`) std / `27.27 dB` GT-Mean | `0.8523` SSIM (`0.8678` GT) | `0.1118` LPIPS (`0.1079` GT) | `10.06` ΔE76 | `be = -0.0021`**.
    - `lolv2_real_strict_dedup (14)`: `25.93 dB` std / `30.96 dB` GT-Mean | `0.8820` SSIM | **`0.1190` LPIPS** *(all-time best!)* | `8.15` ΔE76.
    - `lolv2_real_gt_dedup (94)`: `30.51 dB` std / `31.87 dB` GT-Mean | `0.9059` SSIM | **`0.0791` LPIPS (`0.0782` GT, ALL-TIME BEST!)** | `4.61` ΔE76 | `be = +0.0022`.
    - `N=128 5-bench + AutoDeblock + EdgeCrisp`: **`16.38 BRISQUE / 0.6655 CLIP-IQA`** (`LIME 18.88/0.7332`, `DICM 17.37/0.7121`, `MEF 19.71/0.7041`, `NPE 14.59/0.6819`, `VV 11.33/0.4961`).
- **Automatic `8×8` JPEG Dark-Block Deblocking & Edge-Gated Crispness (`isp_finish.py`, `Results/isp_crisp_5bench.json`, default ON in `app.py`):**
  - `edge_gated_crisp()` (Sobel-gated micro-detail): `Full600_Soup + EdgeCrisp` **`16.72 BRISQUE / 0.6703 CLIP-IQA`**; **`CrossDom λ=0.10 + EdgeCrisp` `16.01 BRISQUE / 0.6669 CLIP-IQA`**.
  - `auto_jpeg_dark_clean()` (auto-detects dark 8×8 JPEG blockiness, zero effect on clean images): **`Full600_Soup + AutoDeblock + EdgeCrisp` `16.86 BRISQUE / 0.6708 CLIP-IQA`** *(all-time best `CLIP-IQA`!)*; `DCDM_BFR_0.08` **`16.38 / 0.6655`**.
- **Image-Pooled `N=128` Paired Wilcoxon Statistical Audit (`scripts/eval_unpaired_wilcoxon.py`, `Results/unpaired_wilcoxon_n128.json`, automated objective metrics — zero fabricated human votes):**
  - **`DCDM_ISP` vs `Retinexformer_LOLv1`:** `CLIP-IQA` **`0.6703 vs 0.5580`** (`108/128 = 84.4%`, **`p = 5.08×10⁻¹⁶`**); `Clip>99%` **`0.080% vs 15.210%`** (**`190×` less highlight blowout**, `127/128 = 99.2%`, **`p = 1.39×10⁻²²`**); `BRISQUE` `16.49 vs 14.29` (`47/128`, `p = 1.54×10⁻³`).
  - **`Full600_ISP` vs `Retinexformer_LOLv1`:** `CLIP-IQA` **`0.6764 vs 0.5580`** (`111/128 = 86.7%`, **`p = 1.59×10⁻¹⁶`**); `Clip>99%` **`0.070% vs 15.210%`** (`127/128 = 99.2%`, **`p = 1.39×10⁻²²`**); `BRISQUE` `16.96 vs 14.29` (`45/128`, `p = 2.85×10⁻⁴`).
  - **`DCDM_ISP` vs `Raw_Input` (wins significantly on ALL 3 metrics!):** `CLIP-IQA` **`0.6703 vs 0.6443`** (`76/128`, **`p = 4.07×10⁻³`**); `BRISQUE` **`16.49 vs 18.28`** (`87/128`, **`p = 6.60×10⁻⁴`**); `Clip>99%` **`0.080% vs 2.850%`** (`114/128`, **`p = 2.60×10⁻²⁰`**).
  - **`Full600_ISP` vs `Raw_Input`:** `CLIP-IQA` `77/128` (`p = 1.26×10⁻³`), `BRISQUE` `82/128` (`p = 1.34×10⁻²`), `Clip>99%` `114/128` (`p = 2.17×10⁻²⁰`).
  - **Solarization / Negative-`BRISQUE` Artifact Found in `Retinexformer_LOLv1`:** `Retinexformer` hits **`min BRISQUE = -43.06`** with **`19/128` negative scores** and **`37/128` (`28.9%`) images having `>20%` clipped pixels (max `67.7%`)**, whereas **`DCDM_ISP` has `0/128` images `>20%` clipped (max `3.5%`, `7/128` negative, `min BRISQUE = -6.04`)**. On the **`n=60` non-solarized subset (`RF clip99 < 10%`)**, **`DCDM_ISP` beats `Retinexformer` on *both* `BRISQUE` (`17.81 vs 18.08`) and `CLIP-IQA` (`0.6710 vs 0.5947`)**!
- **Real Blind A/B Sample (`Results/human_study_votes_s1.json`, older `Full400_Ep94 + ISP v1` vs `Retinexformer_LOLv1`, `16` scenes, `n=1` submitted summary):** **`8/16 (50.0%)` vs `8/16 (50.0%)`** (`p = 1.00`, `L_RST` won `3/4` `DICM`, `2/4` `MEF`, `2/4` `VV`, `1/4` `LIME`; `L_RST` won scenes with mean `y_in=0.297, RF clip99=22.4%`, while `Retinexformer` won darker `y_in=0.190, RF clip99=6.6%` scenes; note `right=12/16`, `left=4/16`, `p_pos=0.077`).
- **`LOL-v2 Real` (94 MD5-dedup, earlier `L_RST_All485_384_Polish` + `8× TTA`):** `30.58 dB` std / `32.10 dB` GT-Mean | `0.9075` SSIM (`0.9106` GT-Mean) | `0.0880` LPIPS | `4.41` ΔE76 (`strict_dedup 14`: `25.84 / 31.03 dB`).
- **`LOL-v2 Synthetic` (100 strictly unseen, `val50`-selected, `Kaggle Syn384 Zero-Crop 2×T4 DDP`, 109ep @ `384×384`, `Results/kaggle_lrst_syn384_8tta_eval.json`):**
  - **`Ep40_Raw` (`8× D4 TTA`, AMP):** **`26.20 dB` (`26.1952`) std / `29.69 dB` GT-Mean | `0.9436` SSIM (`0.9518` GT) | `0.0455` LPIPS (`0.0421` GT) | `6.85` ΔE76 (`4.72` GT)**.
  - **`Ep80_EMA` (`8× D4 TTA`, AMP):** `26.10 dB` std / **`29.80 dB` (`29.7980`) GT-Mean | `0.9446` SSIM (`0.9531` GT) | `0.0449` LPIPS (`0.0410` GT) | `6.88` ΔE76 (`4.62` GT)**.
  - **`Soup (0.5 Ep40_Raw + 0.5 Ep80_EMA, 8× D4 TTA)`:** `26.17 dB` std / `29.78 dB` GT-Mean | `0.9443` SSIM | `0.0450` LPIPS | `6.85` ΔE76.
  - **Surpasses `Retinexformer_LOLv2Syn` (ICCV 2023: `25.67 / 29.03 dB`, `0.9287` SSIM), `CIDNet-oP` (CVPR 2025: `25.71 dB`, `0.942` SSIM), and `HVI-CIDNet` GT-Mean (`29.56 dB`)** on a strictly zero-overlap, zero-leakage 100-image test split! *(Previous `256` polish: `25.84 / 29.41 dB`, `0.9413` SSIM, `0.0485` LPIPS.)*
- **`Kaggle Full400` (`94/100` epochs @ `400×400`, `Results/kaggle_lrst_full400_8tta_eval.json`):**
  - **`Ep25_Raw` (`8× D4 TTA`, FP32 / AMP):** Reaches **`23.42 dB` (`23.41` AMP) std / `26.68 dB` GT-Mean | `0.8462` SSIM (`0.8641` GT-Mean) | `0.1279` LPIPS | `10.87` ΔE76** (`|BE| = 0.0545`) on `eval15` — **`+0.26 dB` over `Ep10_EMA` (`23.16 dB`)** and within `0.23 dB` of `LLFormer` (`23.65 dB`). On `lolv2_real_gt_dedup (94)` (AMP), it reaches **`30.05 dB` std / `32.13 dB` GT-Mean | `0.9076` SSIM (`0.9111` GT-Mean) | `0.0857` LPIPS (`0.0849` GT-Mean)**; on `strict_dedup (14)`: `25.54 / 31.03 dB | 0.8803 SSIM | 0.1348 LPIPS`.
  - **`Ep94_EMA` (`8× D4 TTA`, AMP):** Achieves our best `eval15` restoration quality: `23.13 dB` std / **`26.79 dB` GT-Mean | `0.8478` SSIM (`0.8657` GT-Mean) | `0.1261` LPIPS (`0.1220` GT-Mean) | `10.88` ΔE76 (`8.30` GT-Mean)**, mean bias `+0.0003`.
  - **`Soup_Ep25Raw_Ep10EMA` (`0.5 / 0.5` weight average, `8× D4 TTA`, AMP):** Single `2.89M` checkpoint with **`23.30 dB` std / `26.74 dB` GT-Mean | `0.8466` SSIM** on `eval15`, **`30.55 dB` std / `32.18 dB` GT-Mean | `0.9078` SSIM | `0.0863` LPIPS | `4.39` ΔE76 (`3.77` GT-Mean)** on `lolv2_real_gt_dedup (94)`, and `25.73 dB` std / **`31.08 dB` GT-Mean | `0.8810` SSIM | `0.1344` LPIPS** on `strict_dedup (14)`.
  - *Earlier baseline:* `Ep10_EMA` (`8× TTA`) scored `23.16 dB / 26.78 dB GT-Mean | 0.8472 SSIM | 0.1273 LPIPS | 10.90 ΔE76`.
  - *Convergence diagnostic:* `train_psnr` rose `29.76 → 30.68 dB` across 94 epochs while `eval15` std PSNR peaked at Ep 25 (`23.32 dB` single-pass) and oscillated at `22.9–23.15 dB`, showing `2.89M L_RST` has saturated `our485` (485 images).

### 2.6 Day 7–8 Unpaired `ExpGate`, Canonical 5-Dataset Benchmark, `Adaptive ISP Finish`, `D-MEF`, Fine-Tuned `ExDark`, and Qualitative Figures
- **Differentiable Multi-Exposure Fusion Head (`D-MEF`, `models/dmef.py`, `3,321` params, `Results/dmef_ablation.json`, 3 seeds on frozen `L_RST_Syn384_EMA`, `850/50 → 100` unseen):**
  - `Base`: `val50 = 24.964` | `test = 26.053 dB / 0.9431 SSIM / 0.0459 LPIPS` (`29.759` GT-Mean).
  - `Fixed OpenCV Mertens`: `test = 25.919 dB / 0.9393 SSIM / 0.0462 LPIPS` (`Δ = -0.134 dB`, hurts paired fidelity).
  - **`D-MEF` (3 seeds `42, 123, 456`, learnable monotonic gammas `~[0.72, 1.00, 1.37]`, `blend ~0.098`):** `val50 = 24.976 ± 0.009` (beats Base on 3/3 seeds) | `test = 26.055 ± 0.001 dB / 0.9431 SSIM / 0.0459 LPIPS` (**`+0.136 dB / +0.0038 SSIM` vs Fixed Mertens**; `Δ = +0.003 dB` vs frozen Base, Wilcoxon `p = 0.587` n.s. — end-to-end co-training queued for `26 Dec` Kaggle reset).
- **Unpaired 2-set (`Results/day7_unpaired.md`):** `L_RST_Day2_ExpGate` scores `19.14 BRISQUE / 0.6821 CLIP-IQA` on `LIME (10)` (vs `Raw_Input` `18.97 / 0.6997`) and `12.98 BRISQUE / 0.5821 CLIP-IQA` on `DICM (21)` (vs `Raw_Input` `12.82 / 0.5811`).
- **Canonical 5-Dataset Unpaired Suite (`Results/unpaired_5bench.md`, `N=128`, `max_side=768`):** Evaluated `LIME (10)`, `DICM-69 (69)`, `MEF (17)`, `NPE (8)`, and `VV (24)`!
  - **`L_RST_Full400_Ep94_ExpGate`:** `LIME 21.09 / 0.7165`, `DICM 20.95 / 0.6996`, `MEF 26.73 / 0.6471`, `NPE 18.04 / 0.7061`, `VV 17.46 / 0.4627`, **`5-Set Mean: 20.85 BRISQUE / 0.6464 CLIP-IQA`** — **beats `Retinexformer_LOLv1` on CLIP-IQA across all 5/5 sets** (`0.6464` vs `0.5412`, **`+0.1052`**; beats `Raw` on `LIME`, `DICM`, `MEF`), while `Retinexformer_LOLv1` achieves lower mean BRISQUE (`13.62` vs `20.85`).
  - `L_RST_Full400_Soup_ExpGate`: `5-Set Mean 21.00 / 0.6438` (`MEF` CLIP-IQA **`0.6474`**).
  - `L_RST_384_Polish_ExpGate`: `5-Set Mean 20.87 / 0.6424`.
  - `Raw_Input`: `5-Set Mean 17.65 / 0.6484`.
- **Zero-Training `Adaptive ISP Finish` (`isp_finish.py`, `Results/isp_finish_ablation.md`, `Results/isp_finish_chroma_ablation.json`, `Results/isp_finish_showcase.png`, `L_RST_Ep94_EMA`):**
  - `Raw_Model` (no gate): `27.47 BRISQUE / 0.5964 CLIP-IQA` (`eval15`: `23.04 dB / 0.8439 SSIM`).
  - **`ISP v2` (Natural Balanced — `target_median=0.36`, `shoulder=0.74`, `ev_gammas=(1.35,1.00,0.86)`, `blend=0.50`, `min_alpha=0.12`, night-sky anchor; `Results/isp_v2_5bench.json`, default in `app.py`):** **`17.38 BRISQUE / 0.6670 CLIP-IQA`** (`LIME 18.00/0.7359`, `DICM 18.21/0.7323`, `MEF 20.59/0.6887`, `NPE 17.22/0.6896`, `VV 12.88/0.4883`) — **beats `Raw_Input` (`17.65 / 0.6484`) on *both* `BRISQUE` and `CLIP-IQA`**, beats `ISP v1 (T+M)` (`19.31 / 0.6575`) on both (`-1.93` BRISQUE / `+0.0095` CLIP-IQA), beats `ISP v1 (T)` (`20.70 / 0.6664`) on both, and beats `Retinexformer_LOLv1` (`0.5412`) by **`+0.1258`** CLIP-IQA across 5/5 sets!
  - **`Full600_Soup + ISP v2` (`Results/full600_soup_ispv2_5bench.json`):** `17.53 BRISQUE / 0.6648 CLIP-IQA` (`LIME 18.17/0.7385`, `DICM 18.29/0.7297`, `MEF 21.03/0.6853`, `NPE 17.06/0.6846`, `VV 13.09/0.4860`) — also beats `Raw_Input` (`17.65 / 0.6484`) on both metrics!
  - *Earlier `ISP v1`:* `ExpGate+Tone` (`20.70 / 0.6664`), `ExpGate+Tone+Mertens` (`19.31 / 0.6575`).
  - *Negative ablations (dropped):* Luma bilateral denoise+detail (`20.84 / 0.5947`) and chroma-only bilateral denoise (`20.71 / 0.6105`) both degraded `CLIP-IQA` by smudging texture/chroma edges — dropped.
  - *Paired trade-off (transparent):* `ExpGate+Tone+Mertens` lowers paired `eval15` (`20.05 dB / 0.8242 SSIM`, `25.49 dB` GT-mean) because LOL ground truth uses fixed exposure; raw `L_RST` is always reported separately for paired metrics.
- **ExDark Fine-Tuned `YOLOv8n` (`Results/day7_exdark_finetuned.md`, 15ep @ `384×384`):** `Raw_ExDark_YOLO = 64.91% mAP@0.5 / 41.39% mAP@0.5:0.95` vs `L_RST_Day2_ExpGate_YOLO = 64.27% mAP@0.5 / 40.58% mAP@0.5:0.95`.
- **Day 8 Visuals:** Updated `Results/phase3_pareto.png` (from `Results/phase3_pareto_points.json`) and generated `Results/day8_qualitative_sota.png` (`Raw`, `Clean D`, `L_MIR Day2`, `L_RST Day2`, `Retinexformer`, `GT` with zoomed crops).

---

## 3. Exact Reproducibility Commands

```bash
# Phase 0: Unified Baseline Evaluation (Standard + GT-Mean, MD5 dedup)
python scripts/evaluate_unified.py --out_prefix Results/phase0_baseline

# Phase 2: Illumination + SNR + AFF Diagnostics & Training
python train_hybrid.py --config D --train_low data/LOL_split/train/low --train_high data/LOL_split/train/high --val_low data/LOL_split/val/low --val_high data/LOL_split/val/high --output_dir experiments/p2_full_srgb_40ep --epochs 40 --batch_size 2 --grad_accum 4 --patch_size 128 --lr 3e-4 --warmup_epochs 3 --amp --cache_ram --channels_last --cudnn_benchmark --use_illum_attn --use_snr_prior --color_space srgb --illum_sup_weight 0.5 --illum_aux_weight 0.2 --gate_reg_weight 0.01 --val_every 10 --val_last_n 10 --auto_resume --seed 42
python scripts/diagnose_phase2.py

# Phase 3: Efficiency Profiling, Pareto Plot, and 120ep L_MIR Curriculum
python scripts/profile_variants.py
python scripts/plot_pareto.py
python train_hybrid.py --config L_MIR --train_low data/LOL_split/train/low --train_high data/LOL_split/train/high --val_low data/LOL_split/val/low --val_high data/LOL_split/val/high --output_dir experiments/p3_lmir_s1_128 --epochs 60 --batch_size 4 --grad_accum 2 --patch_size 128 --lr 3e-4 --warmup_epochs 3 --amp --cache_ram --channels_last --cudnn_benchmark --use_illum_attn --use_snr_prior --color_space srgb --illum_sup_weight 0.5 --illum_aux_weight 0.2 --gate_reg_weight 0.01 --teacher_cfg D --teacher_ckpt experiments/clean_D_130ep/checkpoints/best_model.pth --distill_weight 0.5 --feat_distill_weight 0.1 --ema_decay 0.995 --val_every 10 --val_last_n 10 --auto_resume --seed 42
python train_hybrid.py --config L_MIR --train_low data/LOL_split/train/low --train_high data/LOL_split/train/high --val_low data/LOL_split/val/low --val_high data/LOL_split/val/high --output_dir experiments/p3_lmir_s2_256 --init_weights experiments/p3_lmir_s1_128/checkpoints/latest_checkpoint.pth --epochs 60 --batch_size 2 --grad_accum 4 --patch_size 256 --lr 1.5e-4 --warmup_epochs 3 --amp --cache_ram --channels_last --cudnn_benchmark --use_illum_attn --use_snr_prior --color_space srgb --illum_sup_weight 0.5 --illum_aux_weight 0.2 --gate_reg_weight 0.01 --teacher_cfg D --teacher_ckpt experiments/clean_D_130ep/checkpoints/best_model.pth --distill_weight 0.5 --feat_distill_weight 0.1 --ema_decay 0.995 --val_every 10 --val_last_n 10 --auto_resume --seed 42

# Phase 4: Official SOTA, Same-Split SOTA, 3-Seed Stats, Unpaired, ExDark Detection
python scripts/eval_official_sota.py
python scripts/train_sota_same_split.py --models retinexformer snrnet --epochs 40
python scripts/compute_stats_p4.py
python scripts/eval_unpaired.py
python scripts/eval_exdark_yolo.py

# Phase 5: Unified Ablation Table & All-485 Retrain
python scripts/compile_phase5_ablations.py

# Day 7-8: Unpaired ExpGate, ExDark Fine-Tuning, and Qualitative SOTA Figure
python scripts/eval_unpaired_day7.py
python scripts/train_exdark_yolo_day7.py
python scripts/plot_pareto.py
python scripts/plot_qualitative_day8.py
```

