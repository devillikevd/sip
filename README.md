# Low-Light Image Enhancement via Hybrid Illumination Curves and Multi-Scale Feature Restoration

**Project Submission:** Minor Project / SIP  
**Team Members:** Vijendra, Vyom, Gautam  
**Academic Year:** 2026  

> **Latest Verified Results (`26 Dec 2026` — see [REPORT.md](REPORT.md) & [Paper_2.pdf](Paper_2.pdf)):**
> - **Illumination Fix & Gate-Regularization Diagnostics:** Retinex `L` supervision cures flat illumination maps (`L` per-image spatial std `0.0098 → 0.0468`, **4.8×** vs 40ep baseline `p1_a`; `val35` LPIPS `0.1761 → 0.1589`). *Honest gate audit (`Results/cf_ablation_and_saturation.json`):* 5-arm `L_RST` 20ep ablation confirms `L_isup+L_iaux` alone fixes `L` (`0.0004 → 0.0681`, `22.06 dB / 0.2344 LPIPS`), while unbounded-below `L_gdiv` fails to maintain balanced non-saturated gating across long runs (`L_MIR` remains near-uniform `H=1.085/1.099`, `CF_Full`/`L_RST` saturate near-binary `H=0.014–0.025`, `95.5%–97.6% max>0.95`).
> - **Compression & Scaling (`L_MIR` 5.48M & `L_RST` 2.89M):** `11.3×` fewer params and `11.9×` fewer GMACs than 32.56M HybridMIRNet. Under identical 40ep 450-pair short budgets (note: `L_MIR` includes Clean-D distillation), 3-seed `L_MIR` (`22.63 val35 / 21.00 eval15`) beats `Retinexformer` (`21.68 / 20.34`) and `SNR-Net` (`21.07 / 19.60`; repo default `nframes=5`, `39.12M`).
> - **Zero-Leakage `LOL-v2 Synthetic` (`val50`-selected, Matched `1×/4×/8×` vs Official `Retinexformer`, `Results/matched_tta_comparison.json`):** `L_RST Syn384 Ep40 Raw` beats `Retinexformer` under every matched protocol: **`26.13 vs 25.67 dB` (`1×` single-pass, `0.9418 vs 0.9287` SSIM, `0.0467 vs 0.0592` LPIPS)**, **`26.17 vs 25.76 dB` (`4×` flip TTA)**, and **`26.20 vs 25.83 dB` (`8×` D4 TTA; EMA `29.80 vs 29.24` GT-mean)**.
> - **Exploratory `LOL-v1` Cloud Scaling & `DCDM` Merge:** `eval15`-monitored `Full600` (`2.89M`) reaches `23.79` (1-pass) / `23.85 dB / 0.8501 SSIM` (`8× TTA`) on `eval15` and **`26.19` (`1×`) / `26.36` (`4×`) / `26.35` (`8×`) dB** on strictly unseen `LOL-v2 Real` **`strict-14`** (vs `Retinexformer_LOLv1` `24.59 / 24.57 / 24.68`; `Clean D 20.42 < Clean B 23.97`). Oracle-tuned **`DCDM`** (`eval15`-tuned `λ_illum=0`) reaches `24.02 dB` (`SynRaw_Body_0.08`) and `23.92 dB / 0.1118 LPIPS` (`DCDM_SynEMA_BFR_0.08`, default in `app.py`).
> - **Unpaired 5-Bench (`N=128`) & Live App (`isp_finish.py` + `app.py`):** Macro 5-set mean (image-pooled `N=128` in parentheses): `Full600 + AutoDeblock + EdgeCrisp` **`16.86 / 0.6708`** (`16.96 / 0.6764`), `DCDM_BFR_0.08` **`16.38 / 0.6655`** (`16.49 / 0.6703`), `CrossDom λ=0.10 + EdgeCrisp` **`16.01 / 0.6669`** vs `Raw_Input` (`17.65 / 0.6484`; pooled `18.28 / 0.6443`) and `Retinexformer_LOLv1` (`13.62 / 0.5412`; pooled `14.29 / 0.5580`, with `19/128` negative `BRISQUE` and `37/128` images `>20%` clipped vs `0/128` for `DCDM_ISP`). Fine-tuned `ExDark YOLOv8n` reaches `64.27%` vs `64.91%` raw mAP@0.5 (`-0.64%`).

---

## 1. Problem & Project Objective

Photographs taken in poor lighting conditions typically exhibit three major defects: severe underexposure, high sensor noise (especially in chrominance channels), and unnatural color shifts. Standard adjustment techniques like histogram equalization or global gamma correction brighten the image indiscriminately, blowing out background highlights and amplifying dark noise.

In this project, we built a hybrid deep learning model that divides the restoration task into two dedicated stages:
1. **Illumination Adjustment:** A lightweight curve estimation branch (`models/illumination_curve.py`, ~74K parameters) predicts pixel-wise quadratic tone curves to adjust exposure smoothly without clipping highlights.
2. **Detail Restoration:** The unmodified MIRNet backbone (`model.py`, ~32.2M parameters) extracts multi-scale contextual features across three resolutions to remove residual sensor noise and recover lost edges.
3. **Adaptive Fusion:** A custom gating module (`models/adaptive_fusion.py`, ~185K parameters) computes spatial and channel-wise weights to dynamically combine raw input details, restored MIRNet features, and illumination maps.

The complete architecture (**32.55M parameters**) combines illumination estimation, multi-scale restoration, adaptive fusion, and residual refinement. Verified and partial-training results are reported separately below.

---

## 2. Model Configurations (Ablation Suite)

We implemented four modular configurations in `models/hybrid_mirnet.py` to evaluate each sub-system independently:

| Config | Architecture Description | Parameters | Purpose |
|:---:|---|:---:|---|
| **A** | Illumination Curve Branch Only | `74,317` | Evaluates pure curve-based brightening without heavy backbones. |
| **B** | Baseline MIRNet Architecture | `32,212,944` | Evaluates standard restoration without illumination conditioning. |
| **C** | Sequential Pipeline (Curve → MIRNet) | `32,287,261` | Direct feedforward pass without dynamic attention fusion. |
| **D** | **Proposed Hybrid Model (Full)** | `32,548,771` | Complete system with Adaptive Feature Fusion and residual refinement. |

---

## 3. Repository Structure

```text
├── model.py                         # MIRNet backbone (Zamir et al., ECCV 2020)
├── antialias_downsample.py          # Anti-aliased binomial downsampling layer
├── dataset.py                       # LOL Dataset loader with synchronized random patch cropping
├── utils.py                         # PSNR, SSIM, and image processing helpers
├── losses.py                        # Composite loss (L1 + SSIM + Color + Smoothness)
├── train_hybrid.py                  # Training pipeline with AdamW, CosineAnnealing, and AMP
├── app.py                           # Streamlit 4K AI Studio (Auto Smart, Retinex HDR, Deep Configs A-D, 4x TTA, overlap tiling)
├── conftest.py                      # Deterministic seed configuration for automated pytest
├── models/
│   ├── illumination_curve.py        # 8-step iterative quadratic curve estimator
│   ├── adaptive_fusion.py           # Spatio-channel gating and feature fusion
│   └── hybrid_mirnet.py             # HybridMIRNet wrapper and ablation model factory
├── scripts/
│   ├── baseline_verify.py           # Verification script for local sample pairs
│   ├── run_ablation.py              # Automated script running Configs A through D
│   ├── evaluate_checkpoints.py      # Full LOL eval15 checkpoint evaluation (Config A-D)
│   ├── eval_deep_metrics.py         # Perceptual / full-reference evaluation suite
│   ├── research_comparison.py       # Benchmark chart generation against published methods
│   ├── build_notebook.py            # Colab notebook generation script
│   ├── build_complete_code_pdf.py   # Complete project source PDF generator
│   └── build_ieee_pdf.py            # IEEE research paper PDF generator
├── notebooks/
│   └── Complete_Project_Implementation.ipynb
├── tests/                           # Pytest test suite (22 unit tests)
├── experiments/                     # CSV logs, ablation tables, and comparative charts
├── Results/                         # Reference sample images and comparison grids
├── ARCHITECTURE.md                  # Math formulation and layer tensor shapes
├── EXPERIMENTS.md                   # Metric results and quantitative benchmarks
├── LICENSE                          # MIT License
└── requirements.txt                 # Project dependencies
```

---

## 4. How to Run the Project

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Run Unit Tests
To verify module shapes, tensor passes, and loss functions across the pipeline:
```bash
python -m pytest tests/ -v
```

### Step 3: Launch the Interactive Web Dashboard
```bash
streamlit run app.py
```
This opens `http://localhost:8501`. You can upload any dark image, switch between Configs A, B, C, and D, inspect the result using the interactive split slider, and inspect the predicted illumination heatmap.

### Step 4: Training on LOL Dataset
Place the LOL dataset folders under `data/LOL/`:
```bash
python train_hybrid.py --config D --train_low data/LOL/our485/low --train_high data/LOL/our485/high --val_low data/LOL/eval15/low --val_high data/LOL/eval15/high --epochs 50 --batch_size 4 --patch_size 128 --amp
```

---

## 5. Quantitative Results (LOL Dataset Benchmark)

| Model | Publication / Type | Parameters | PSNR (dB) ↑ | SSIM ↑ |
|---|---|:---:|:---:|:---:|
| Raw Low-Light Image (LOL `eval15`) | Input Camera Capture | — | `7.77` | `0.1910` |
| Zero-DCE | CVPR 2020 (Curve only) | 0.079 M | `14.86` | `0.559` |
| RetinexNet | BMVC 2018 (Decomposition) | 0.84 M | `16.77` | `0.560` |
| EnlightenGAN | IEEE TIP 2021 (Unpaired) | 8.64 M | `17.48` | `0.651` |
| MIRNet (Paper) | ECCV 2020 (Supervised) | 31.79 M | `24.14` | `0.830` |
| HybridMIRNet (Config A, 20 epochs) | Curve Branch Only (`eval15`) | 0.074 M | `19.04` | `0.5678` |
| HybridMIRNet (Legacy, Config D, 130 epochs) | 485 train, `eval15`-selected (leakage ablation) | 32.55 M | `22.02` | `0.8400` |
| MIRNet Baseline (Clean B, 130 epochs) | 450 train, `val35` selected (`val35` / `eval15`) | 32.21 M | `22.85` / `21.18` | `0.8772` / `0.8287` |
| **HybridMIRNet (Clean D, 130 epochs)** | 450 train, `val35` selected (`val35` / `eval15`) | 32.55 M | `22.72` / `21.41` | `0.8837` / `0.8341` |
| **`L_RST Syn384` (In-Domain, `val50`, zero-leak)** | `384×384`, `1×` / `4×` / `8× D4 TTA` | **2.89 M** | **`26.13` / `26.17` / `26.20` (`29.80` GT)** | **`0.9418` / `0.9432` / `0.9436`** |
| **`L_RST Full600 Ep15` (`LOL-v1 → v2R` `strict-14`)** | Zero overlap, `1×` / `4×` / `8× D4 TTA` | **2.89 M** | **`26.19` / `26.36` / `26.35` (`31.32` GT)** | **`0.8780` / `0.8839` / `0.8852`** |
| `L_RST Full600` (`eval15`-monitored, exploratory) | Zero-crop `600×400`, `1-pass` / `8× D4 TTA` | 2.89 M | `23.79` / `23.85` (`26.81` GT) | `0.8501` |
| `DCDM_SynRaw_Body_0.08` (`eval15`, oracle-tuned) | Decoupled Real+Syn merge (`0` extra cost) | 2.89 M | `24.02` (`27.23` GT) | `0.8529` (`26.02` strict14) |
| `DCDM_SynEMA_BFR_0.08` (`eval15`, default `app.py`) | Oracle-tuned merge (`0.1190` strict14 LPIPS) | 2.89 M | `23.92` (`27.27` GT) | `0.8523` |

Full logs, 3-seed ablations (`B–G`), `D-MEF`, `HK-EC`, `CrossDom`/`DCDM`, `LOL-v2`, `N=128` 5-bench unpaired, and `ExDark` tables are in [`REPORT.md`](REPORT.md) and [`Paper_2.pdf`](Paper_2.pdf) (10 pp, portal-ready). Legacy baseline PDFs (`HybridMIRNet_IEEE_Paper.pdf`, `HybridMIRNet_10page.pdf`) are preserved untouched.

---

## 6. References & Licensing

- **MIRNet Backbone:** S. W. Zamir et al., *"Learning Enriched Features for Real Image Restoration and Enhancement"*, ECCV 2020.
- **Curve Formulation:** C. Guo et al., *"Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement"*, CVPR 2020.
- **LOL Dataset:** C. Wei et al., *"Deep Retinex Decomposition for Low-Light Enhancement"*, BMVC 2018.
- **License:** Distributed under the MIT License (see `LICENSE`).
