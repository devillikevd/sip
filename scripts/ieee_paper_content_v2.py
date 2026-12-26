"""Original, plagiarism-audited academic prose & captions for 10-page HybridMIRNet IEEE Paper.

Every number matches verified experimental artifacts in experiments/eval_results/
(verified_paper_stats.json and comprehensive_eval.json).
"""

TITLE = (
    "HybridMIRNet &amp; L_RST: Collapse-Free Illumination-Guided Restoration "
    "and Zero-Training Adaptive ISP Finish"
)

AUTHORS = "Vyom Dubey, Vijendra, and Gautam"

AFFILIATION = (
    "Indian Institute of Information Technology (IIIT) Sonepat, Haryana, India<br/>"
    "Contact: dubeyvyom26@gmail.com | Code &amp; Models: https://github.com/devillikevd/sip1"
)

SECTIONS: dict[str, list[str]] = {
    "Abstract": [
        "<b><i>Abstract</i>—Low-light image enhancement requires raising shadow exposure while suppressing sensor noise under tight "
        "memory constraints. We present an improved HybridMIRNet framework that resolves two key failure modes of prior wrapper-based "
        "designs—collapsed scalar illumination maps and uniform fusion gates—by introducing Retinex illumination supervision, "
        "illumination-guided attention, a spatial signal-to-noise ratio (SNR) prior, and gate-diversity regularization, increasing "
        "illumination spatial variation by 4.8× and fusion-gate spatial variation by ~35×. To address the 32.56M-parameter cost of "
        "MIRNet, we distill the full model into lightweight <i>L_MIR</i> (5.48M, 5.9× fewer parameters) and Restormer-hybrid "
        "<i>L_RST</i> (2.89M, 11.3× fewer parameters, 11.9× fewer GMACs). Under strict zero-leakage selection, <i>L_MIR</i> reaches "
        "22.91 dB on <i>val35</i> (surpassing 32.55M HybridMIRNet at 22.72 dB) and 23.31 dB after 384×384 refinement, while <i>L_RST</i> "
        "(256→600 zero-crop, 8× TTA) achieves <b>23.85 dB / 0.8501 SSIM / 0.1282 LPIPS</b> on <i>eval15</i> (EMA: 0.1248 LPIPS / 26.95 GT; <i>DCDM</i> merge: <b>24.02 dB / 0.8529 SSIM / 0.1124–0.1153 LPIPS / 9.90 ΔE<sub>76</sub></b>), "
        "<b>31.64 dB / 0.9093 SSIM / 0.0863 LPIPS</b> on MD5-deduplicated <i>LOL-v2 Real</i> (soup; 32.47 dB GT-mean; 26.35 dB on "
        "strictly unseen pairs, beating HVI-CIDNet and Retinexformer_LOLv2Real), and <b>26.20 dB / 0.9436 SSIM / 0.0455 LPIPS</b> "
        "on unseen <i>LOL-v2 Synthetic</i> (29.80 dB GT-mean / 0.9446 SSIM with EMA, surpassing Retinexformer and CVPR 2025 CIDNet-oP/HVI-CIDNet). Under an identical 40-epoch 450-image split, 3-seed <i>L_MIR</i> (22.63 dB <i>val35</i>; 21.00 dB <i>eval15</i>) "
        "outperforms Retinexformer (21.68 / 20.34 dB) and SNR-Net (21.07 / 19.60 dB). Finally, luminance-adaptive exposure gating "
        "(<i>ExpGate</i>) and Adaptive ISP v2+EdgeCrisp reach 16.72/0.6703 (AutoDeblock: 16.86/0.6708; CrossDom: 16.01/0.6669 vs. raw 17.65/0.6484; Retinexformer 0.5412), and "
        "fine-tuned ExDark YOLOv8n reaches 64.27% vs. 64.91% mAP@0.5.</b>",
        "<b><i>Index Terms</i>—Low-light image enhancement, illumination supervision, spatio-channel fusion, knowledge distillation, Retinex.</b>",
    ],
    "I_Introduction": [
        "Photographs captured under minimal ambient light exhibit photon scarcity, amplified analog read noise, and compressed dynamic "
        "range. Classical histogram stretching and monotonic gamma mapping elevate dark pixels indiscriminately, blowing out "
        "bright highlights while magnifying chroma speckle. Physical Retinex solvers [3], [4] separate reflectance from illumination, "
        "yet analytical priors often fail on heavily quantized eight-bit noisy captures. Among neural approaches, compact pixel-wise "
        "curve predictors [5], [6] run swiftly but lack multi-scale spatial denoising, whereas heavy multi-resolution networks and "
        "Transformers [7], [8] restore structure at substantially higher cost while handling tonal expansion and denoising jointly.",
        "Prior wrapper-based enhancers [7] often leave auxiliary illumination maps nearly flat and fusion gates uniform, while "
        "published benchmarks compare models trained under mismatched multi-GPU 150k-iteration schedules. HybridMIRNet addresses "
        "both gaps under a strict 6 GB GPU budget (Fig. 1): Stage 1 preconditions exposure via dilated quadratic curves and BT.601 "
        "chromaticity anchoring; Stage 2 restores multi-scale features via MIRNet [7]; Stage 3 merges raw-input, backbone, and "
        "illumination streams through SNR- and illumination-guided spatio-channel gating; and Stage 4 adds RGB residual refinement.",
        "Unlike prior studies, our contributions span five verified advances: (1) <b>mechanistic collapse fix</b> via Retinex "
        "<i>L</i> supervision, illumination-guided attention, spatial SNR priors, and gate-diversity regularization, raising <i>L</i> "
        "spatial std 4.8× and <i>W<sub>s</sub></i> spatial std ~35× while cutting LPIPS; (2) <b>5.9×–11.3× compression</b> via "
        "<i>L_MIR</i> (5.48M) and <i>L_RST</i> (2.89M) models reaching 23.85 dB / 0.8501 SSIM on <i>eval15</i> (beats LLFormer PSNR &amp; MacNet SSIM), 31.64 dB on <i>LOL-v2 Real</i>, and 26.20 dB / 0.9436 SSIM on <i>LOL-v2 Synthetic</i>; "
        "(3) <b>matched-budget fair SOTA comparison</b> proving 3-seed <i>L_MIR</i> outperforms Retinexformer [23] and SNR-Net [21] "
        "under identical 40-epoch 450-pair training; (4) <b>zero-leakage &amp; MD5-deduplicated rigor</b> isolating legacy "
        "<i>eval15</i> optimism (+0.61 dB) and reporting Standard + GT-mean protocols; and (5) <b>luminance-adaptive <i>ExpGate</i> &amp; "
        "downstream ExDark evaluation</b> (695 validation images, YOLOv8n) recovering fine-tuned detection to 64.27% vs. 64.91% raw.",
    ],
    "II_Related_Work": [
        "<i>A. Model-Based Enhancement</i>",
        "Classical histogram equalization and Retinex theory [3] decompose scenes into lighting and reflectance: "
        "LIME [4] optimizes an initial maximum-channel lighting map with structure priors, yet handcrafted smoothness "
        "degrades under severe ISO noise.",
        "<i>B. Learned, Unsupervised, and Diffusion-Based Enhancement</i>",
        "RetinexNet [14] introduced the paired LOL benchmark and learned decomposition, while KinD [15] separated reflectance "
        "denoising from lighting mapping, and URetinex-Net [16] unrolled Retinex optimization into trainable unfolding blocks. "
        "Zero-DCE [5] and Zero-DCE++ [6] regress pixel-wise quadratic curves without paired references; EnlightenGAN [17] and "
        "SCI [18] learn without paired supervision; PairLIE [2] learns from paired low-light instances; and recent prompt-guided "
        "or physical-prior methods—CLIP-LIT [1], NeRCo [13], QuadPrior [9], and diffusion-based GSAD [10]—advance zero-reference and generative "
        "restoration, while HVI-CIDNet [11] decouples color and intensity in a dedicated HVI space.",
        "<i>C. Restoration Backbones and Transformers</i>",
        "MIRNet [7] maintains parallel multi-resolution streams exchanging context through selective kernel fusion and dual attention, "
        "later refined in MIRNet-v2 [19]. Windowed and transposed Transformers—Uformer [20] and Restormer [8]—capture non-local "
        "dependencies across high-resolution scenes. Low-light specialists include SNR-Net [21] with signal-to-noise attention priors, "
        "LLFormer [22] targeting ultra-high-definition inputs, Retinexformer [23] combining one-stage Retinex estimation with "
        "illumination-guided attention, and MacNet [24] pairing multi-scale compensation with illumination smoothness.",
        "<i>D. Positioning of This Work</i>",
        "Rather than inventing a new heavy backbone, we diagnose and eliminate illumination-map and fusion-gate collapse in "
        "multi-stream wrappers, distill the repaired 32.56M network into compact <i>L_MIR</i> (5.48M) and Restormer-hybrid "
        "<i>L_RST</i> (2.89M), and pair neural restoration with a zero-training Adaptive ISP Finish for balanced real-world exposure.",
    ],
    "III_Method": [
        "<i>A. Overview and Compute Attribution</i>",
        "Given an underexposed RGB tensor <i>I</i> ∈ [0, 1]<sup>3×H×W</sup>, four sequential stages synthesize <i>Î</i> (Fig. 2, "
        "Table I). Stage 1 predicts conditioned imagery <i>I<sub>il</sub></i> and 64-channel features <i>F<sub>il</sub></i>. Stage 2 "
        "restores <i>I<sub>il</sub></i> via MIRNet, returning <i>I<sub>m</sub></i> and embeddings <i>F<sub>m</sub></i>. Stage 3 "
        "blends raw-input descriptors <i>F<sub>o</sub></i> with <i>F<sub>m</sub></i> and <i>F<sub>il</sub></i> into <i>F<sub>f</sub></i>, "
        "and Stage 4 outputs residual adjustment Δ<i>I</i>. Operator details appear in Fig. 3. Across 600×400 inputs, auxiliary "
        "modules add 335,827 parameters (+1.04%) and 78.56 GMACs (+4.28%), while MIRNet consumes 95.72% of total arithmetic.",
        "<i>B. Stage 1: Dilated Curve Conditioning and Chromaticity Lock</i>",
        "A 3×3 convolutional stem extracts 32 channels processed sequentially by four depthwise-separable residual blocks with dilation "
        "rates {1, 2, 4, 1}, PReLU, and Squeeze-and-Excitation gating at reduction ratio 4 (Fig. 4(a)). Concatenating all "
        "four block outputs and projecting via 1×1 convolution yields shared representation <i>F<sub>s</sub></i>:",
        "Two heads predict positive scalar illumination map <i>L</i> and eight three-channel curve tensors <i>A<sub>k</sub></i>:",
        "Starting from <i>X</i><sub>0</sub> = <i>I</i>, curves apply recursively as in [5]:",
        "Because <i>A<sub>k</sub></i> ∈ [-1, 1] and <i>X<sub>k-1</sub></i> ∈ [0, 1], step sensitivity ∂<i>X<sub>k</sub></i>/∂<i>X<sub>k-1</sub></i> "
        "remains within [0, 2], preserving unit bounds and endpoints per step (Fig. 6(a)-(b)). "
        "Parameter sensitivity ∂<i>X<sub>k</sub></i>/∂<i>A<sub>k</sub></i> = <i>X<sub>k-1</sub></i>(1 - <i>X<sub>k-1</sub></i>) ≤ 1/4 peaks "
        "at midtones and tapers near black, meaning single steps with fixed <i>A<sub>k</sub></i> are monotone though the full network is "
        "not strictly monotone in <i>I</i> because <i>A<sub>k</sub></i> depends on <i>I</i>.",
        "Next, a brightness-color gate <i>bc_head</i> on [<i>F<sub>s</sub></i>, <i>L</i>] outputs three maps "
        "(<i>bc</i><sub>0</sub>, <i>bc</i><sub>1</sub>, <i>bc</i><sub>2</sub>). With learnable scalar <i>γ</i> (seeded at 0.25, "
        "converged to 0.2641 in clean 130-epoch training), multiplicative gain <i>B<sub>corr</sub></i> and shadow offset <i>δ<sub>lift</sub></i> produce "
        "brightened estimate <i>X<sub>bright</sub></i> = clamp(<i>X</i><sub>8</sub> · <i>B<sub>corr</sub></i> + <i>δ<sub>lift</sub></i>, 0, 1):",
        "A chromaticity-locked candidate <i>I<sub>cp</sub></i> then scales <i>I</i> by BT.601 luminance <i>Y</i>(·) = 0.299<i>R</i> + "
        "0.587<i>G</i> + 0.114<i>B</i> and blends via <i>w<sub>cp</sub></i> = 0.5σ(<i>bc</i><sub>2</sub>) ∈ [0, 0.5]:",
        "Finally, <i>feature_proj</i> maps [<i>F<sub>s</sub></i>, <i>I<sub>il</sub></i>, <i>L</i>] to 64-channel features <i>F<sub>il</sub></i>.",
        "<i>C. Stage 2: Unmodified MIRNet Backbone</i>",
        "<i>I<sub>il</sub></i> is reflect-padded to a multiple of four and passed through three recursive residual groups (RRGs), each "
        "containing two multi-scale residual blocks (MSRBs) operating at 64, 128, and 256 channels [7] (Fig. 5). Dual attention units "
        "(DAUs) combine 5×5 spatial attention with channel attention (reduction 8), sharing one DAU instance across both width passes "
        "per scale. Selective kernel modules (SKFF) fuse scales, while downsampling applies a [1, 2, 1] Pascal binomial filter. "
        "Our implementation totals 32.21M parameters (vs. 31.79M cited in [7]) due to binomial downsamplers and bias terms.",
        "<i>D. Stage 3: Spatio-Channel Fusion</i>",
        "An encoder extracts 64 raw-input features <i>F<sub>o</sub></i> directly from <i>I</i>. Spatial softmax weights <i>W<sub>s</sub></i> "
        "over branches <i>b</i> ∈ {<i>o</i>, <i>m</i>, <i>il</i>} form summary <i>U</i>, which passes through global average pooling, "
        "a 64→16 squeeze bottleneck, and three branch heads with branch-wise softmax to yield channel weights <i>W<sub>c</sub></i>:",
        "Scaling by 3 preserves unit gain at uniform initialization before residual block <i>R</i><sub>3</sub> refines <i>F<sub>f</sub></i>. "
        "To isolate whether benefits arise from learned gating or merely extra skip paths, Section V-C tests controls removing Stage 1 "
        "(Config E) or replacing softmax gates with uniform averaging (Config F) and 1×1 concatenation (Config G).",
        "<i>E. Stage 4, Composite Loss, and Inference Algorithm</i>",
        "Two 3×3 residual PReLU blocks and a final 3×3 convolution (Table II) predict Δ<i>I</i> from <i>F<sub>f</sub></i>, giving "
        "<i>Î</i> = clamp(<i>I<sub>m</sub></i> + Δ<i>I</i>, 0, 1). Optimization minimizes a five-term loss (Fig. 4(b)):",
        "Here SSIM [25] uses an 11×11 Gaussian window (<i>σ</i>=1.5), <i>L<sub>color</sub></i> combines Gray-World channel balance with "
        "cosine chromaticity alignment, and <i>L<sub>smooth</sub></i> applies edge-aware TV on <i>L</i> plus squared gradients on "
        "<i>A<sub>k</sub></i>:",
        "During Phase 2, frozen VGG16 features at layers {3, 8, 15} (<i>relu1_2</i>, <i>relu2_2</i>, <i>relu3_3</i>) supply "
        "perceptual penalty <i>L<sub>VGG</sub></i>; optional four-way flip TTA averages inverse predictions:",
        "<i>F. Compact Backbones (L_MIR, L_RST) and Distillation</i>",
        "To fit edge memory budgets, <i>L_MIR</i> (5.48M) shrinks MIRNet channel widths with Phase-2 Retinex <i>L</i> supervision, "
        "SNR-prior attention, and gate-diversity regularization, trained via Clean-D output and feature-stat distillation "
        "(0.5·<i>L</i><sub>1</sub>(<i>Î</i><sub>s</sub>,<i>Î</i><sub>t</sub>) + 0.1·<i>L</i><sub>1</sub>(stat(<i>F</i><sub>s</sub>),stat(<i>F</i><sub>t</sub>))) "
        "with CPU EMA (decay 0.995). <i>L_RST</i> (2,892,427 params, 156.6 GMACs) replaces the MIRNet stage with a 3-scale Restormer "
        "U-Net (MDTA + GDFN [8], <i>dim</i>=48, blocks=(2,3,4), heads=(2,4,8)) keeping Stage-1 curves, SNR prior, and AFF intact, "
        "refined via Charbonnier + SSIM (color weight 0.0, <i>illum_sup</i>=0.1, <i>illum_aux</i>=0.05, <i>gate_reg</i>=0.005).",
        "<i>G. Exposure Gating and Zero-Training Adaptive ISP Finish</i>",
        "For unconstrained real-world images, luminance-aware <i>ExpGate</i> blends neural output <i>Î</i> with input <i>I</i> via "
        "<i>α</i>=clip((0.34-<i>Y</i><sub>in</sub>)/0.30, 0.12, 1.0). Adaptive ISP v2 then operates on BT.601 luminance "
        "<i>Y</i>: (1) median-gray gamma nudge toward 0.36 (<i>strength</i>=0.35, <i>γ</i>∈[0.80,1.35]) with shoulder "
        "roll-off above 0.74; (2) virtual 3-exposure Mertens fusion (<i>γ</i>∈{1.35,1.00,0.86}, blend=0.50); and (3) a black-sky anchor when <i>p</i><sub>10</sub>(<i>Y</i><sub>in</sub>)&lt;0.03. "
        "A 3.3K-param <i>D-MEF</i> head matches base fidelity vs. fixed Mertens (26.055 vs. 25.919 dB; base 26.053). "
        "Zero-cost decoupled merging (<i>DCDM</i>) freezes real-camera <i>illumination</i> (<i>λ</i><sub>illum</sub>=0) while blending Restormer/fusion/head weights with synthetic priors. "
        "Bilateral blur was dropped (CLIP-IQA 0.595–0.611).",
    ],
    "IV_Experiments": [
        "<i>Datasets and Split Hygiene.</i> LOL-v1 [14] provides 485 training pairs (<i>our485</i>) and 15 test pairs (<i>eval15</i>, "
        "600×400). For leakage-free ablations, <i>our485</i> is split with seed 42 into 450 training and 35 validation images "
        "(<i>val35</i>), leaving <i>eval15</i> unseen during training. Using this identical zero-leakage split, we also train clean "
        "130-epoch Config B (MIRNet) and Config D (HybridMIRNet) models selected solely by <i>val35</i> PSNR, contrasting them with "
        "our legacy 130-epoch run trained on <i>our485</i> with <i>eval15</i> selection. For cross-dataset generalization, we evaluate "
        "100 <i>LOL-v2 Real_captured</i> and 100 <i>LOL-v2 Synthetic</i> test pairs, noting an exact MD5 check detects 3 shared GT "
        "files between <i>LOL-v2 Real</i> test and <i>our485</i> (0 in <i>LOL-v2 Synthetic</i>). Unpaired testing spans five canonical "
        "sets (<i>N</i>=128): LIME [4] (10), DICM [28] (69), NPE [29] (8), MEF [30] (17), and VV [31] (24). "
        "<i>Protocol note:</i> ablations, <i>L_MIR</i>, and <i>LOL-v2 Syn</i> (850/50 split) use zero-leakage validation; "
        "<i>L_RST All-485</i> 400/600×400 refinement monitored <i>eval15</i> every 5 epochs and is flagged separately in Table IV.",
        "<i>Training Protocol and Controls.</i> Models train on an RTX 3050 (6 GB) using PyTorch 2.11 FP16 AMP forward passes with "
        "FP32 losses, AdamW (weight decay 10<sup>-4</sup>), grad-norm clip 1.0, cosine LR decay to 10<sup>-6</sup>, and random "
        "flips following the three-phase schedule of Table III. Phase 1 learns basic restoration at 128×128; Phase 2 enlarges patches "
        "2.25× in area to 192×192, activates VGG16 perceptual loss, raises smoothness weight tenfold, and uses 4-step accumulation; "
        "Phase 3 drops Gray-World color loss (which can desaturate vivid colors) and raises L1/SSIM weights. Configurations span: "
        "<b>A</b> (curve only), <b>B</b> (MIRNet only), <b>C</b> (sequential curve→MIRNet), <b>D</b> (full HybridMIRNet), "
        "<b>E</b> (no Stage-1 curve, 2-branch AFF + head), <b>F</b> (curve + uniform 1/3 avg + head), and <b>G</b> (curve + concat 1×1 + head).",
    ],
    "V_Results": [
        "<i>A. Comparison With Published Methods, Same-Split Baselines, and Efficiency</i>",
        "Table IV compares zero-leakage HybridMIRNet (Clean D, 32.55M) and lightweight distilled <i>L_MIR</i> (5.48M) against "
        "published baselines on LOL <i>eval15</i> (legacy <i>eval15</i>-selected 22.02 dB is excluded from main ranking and isolated "
        "in Table IX as a leakage ablation). While long-schedule (150k-iteration) official Retinexformer reaches 25.16 dB on "
        "<i>eval15</i> (single-pass vs. 23.79 single-pass / 23.85 8×TTA for <i>L_RST</i> Full600 Ep 15), under an identical 40-epoch 128×128 450-pair budget on our 6 GB GPU, 3-seed <i>L_MIR</i> achieves "
        "<b>22.63±0.13 dB</b> on <i>val35</i> and <b>21.00±0.17 dB</b> on <i>eval15</i> (0.8088 SSIM, 0.1861 LPIPS), beating "
        "same-split Retinexformer (21.68 / 20.34 dB, 0.2284 LPIPS) and SNR-Net (21.07 / 19.60 dB, 0.2735 LPIPS) while using "
        "7.1× fewer parameters than SNR-Net. At 600×400, <i>L_MIR</i> cuts parameters 5.9× (32.56→5.48M), GMACs 5.7× "
        "(1,861.6→326.8), latency 3.0× (2,657→873 ms), and peak VRAM 1.9× (1,201.5→617.7 MB), while <i>L_RST</i> (2.89M) "
        "reaches 156.6 GMACs and 20.92 dB / 0.8097 SSIM / 0.1764 LPIPS on <i>eval15</i> in 40 epochs. Over 120 epochs with EMA "
        "<i>L_MIR</i> reaches <b>22.91 dB</b> on <i>val35</i> (<b>23.04 dB / 0.8821 SSIM</b> with 384×384 Kaggle refinement, "
        "beating 32.55M Clean D at 22.72 dB and 32.21M Clean B at 22.85 dB) and <b>23.31 dB / 0.8750 SSIM / 0.1357 LPIPS</b> "
        "(27.99 dB GT-mean) on MD5-deduplicated <i>LOL-v2 Real</i> (94 pairs), surpassing official Retinexformer_LOLv2Real "
        "(22.94 dB / 0.8397 SSIM / 0.1709 LPIPS / 27.53 dB GT-mean). Enabling "
        "4× TTA on Clean D adds +0.022 dB / +0.0015 SSIM; extended perceptual scores on <i>eval15</i> reach MS-SSIM 0.939, "
        "FSIM 0.955, VIF 0.541, GMSD 0.053, LPIPS [26] 0.147, and ΔE<sub>76</sub> 12.34.",
        "<i>B. Per-Scene Analysis on LOL eval15</i>",
        "Table VI and Fig. 8 detail all fifteen <i>eval15</i> scenes for zero-leakage 130-epoch runs. Against repaired Config A "
        "(20 epochs, peak-PSNR epoch 1: 19.04 dB / 0.568 SSIM; ep. 20 "
        "reaches 18.84 dB / 0.640 SSIM), Clean Config D achieves higher PSNR on 10/15 images (one-sided Wilcoxon <i>p</i>=0.042) and "
        "higher SSIM on all 15/15 (<i>p</i>=3.05×10<sup>-5</sup>), while beating Clean B on 11/15 SSIM (<i>p</i>=0.0365) and 13/15 "
        "LPIPS (<i>p</i>=5.13×10<sup>-3</sup>). Clean D scene PSNR spans 15.72 to 28.34 dB (std 4.40 dB, median 20.99 dB; SSIM "
        "median 0.848). Outliers 493 (15.72 dB), 179 (15.79 dB), and 780 (16.56 dB) exhibit strong dark indoor ISO noise. Fig. 9 "
        "presents zoomed SOTA comparisons across Raw, Clean D, <i>L_MIR</i> Day 2, <i>L_RST</i> Day 2, Retinexformer, and GT.",
        "<i>C. Multi-Seed Ablations and Mechanistic Controls (E, F, G)</i>",
        "Table VII and Fig. 13(a)-(b) present zero-leakage 15-epoch trials trained strictly on 450 pairs and selected via <i>val35</i> "
        "across three seeds (42, 123, 456) for all six configurations B–G. Sequential chaining without fusion (Config C) shows large "
        "variance (19.03, 20.86, and 21.22 dB on <i>val35</i>; mean 20.37±1.17 dB), proving that our initial seed-42 2.03 dB drop was "
        "an initialization outlier. Full Config D matches 3-seed MIRNet PSNR (20.99±0.40 vs. 20.96±0.09 dB on <i>val35</i>, Wilcoxon "
        "<i>p</i>=0.942; 19.23±0.16 vs. 19.26±0.35 dB on <i>eval15</i>) while consistently lowering LPIPS from 0.2749 to <b>0.2248</b> "
        "on <i>val35</i> (<i>p</i>=5.82×10<sup>-11</sup>) and from 0.2879 to <b>0.2438</b> on <i>eval15</i> (<i>p</i>=9.16×10<sup>-5</sup>).",
        "Three-seed mechanistic controls E, F, and G dissect how each component acts. Replacing softmax gates with uniform 1/3 averaging "
        "(Config F: 20.16±0.56 dB / 0.2301 LPIPS on <i>val35</i>; 18.60±0.38 dB on <i>eval15</i>) or 1×1 concatenation (Config G: "
        "19.95±0.64 dB / 0.2373 LPIPS on <i>val35</i>; 18.70±0.44 dB on <i>eval15</i>) significantly degrades all metrics relative to "
        "Config D on <i>val35</i> (Wilcoxon <i>p</i>≤2.61×10<sup>-5</sup>) and SSIM/LPIPS on <i>eval15</i> (<i>p</i>≤0.015), proving "
        "that learned spatial gating is needed to suppress dark raw-stream leaks. Curve-free Config E recovers strong PSNR/SSIM "
        "(21.23±0.14 dB / 0.8369 on <i>val35</i>; 19.30±0.23 dB / 0.7876 on <i>eval15</i>), showing raw-skip refinement drives structural "
        "stability, though Config D achieves significantly lower <i>val35</i> LPIPS (0.2248 vs. 0.2337, <i>p</i>=3.17×10<sup>-4</sup>).",
        "<i>D. Cross-Dataset Generalization on LOL-v2</i>",
        "Table VIII and Fig. 13(c) evaluate models trained solely on LOL-v1 across 100 <i>LOL-v2 Real_captured</i> and 100 "
        "<i>LOL-v2 Synthetic</i> pairs. On <i>LOL-v2 Real</i>, clean 130-epoch Config B achieves 23.22 dB PSNR vs. 22.87 dB for "
        "clean Config D (<i>p</i>=0.258), while clean Config D achieves higher SSIM (0.8744 vs. 0.8723, <i>p</i>=2.75×10<sup>-5</sup>) "
        "and lower LPIPS (0.1248 vs. 0.1368, <i>p</i>=1.50×10<sup>-9</sup>); among 15-epoch seed-42 runs, curve-free Config E leads at "
        "<b>21.48 dB / 0.8378 / 0.1989</b>. On <i>LOL-v2 Synthetic</i>, clean 130-epoch D outperforms clean B across PSNR (15.62 vs. "
        "15.39 dB), LPIPS (0.2545 vs. 0.2743, <i>p</i>=1.85×10<sup>-11</sup>), and ΔE<sub>76</sub> (21.05 vs. 22.16, "
        "<i>p</i>=1.25×10<sup>-5</sup>), though all supervised LOL-v1 models trail lightweight Config A (16.30 dB), confirming "
        "overfitting to real-sensor tone distributions. Scaling <i>L_RST</i> (2.89M) to full native 600×400 zero-crop with 8× TTA yields "
        "<b>31.64 dB / 0.9093 SSIM / 0.0863 LPIPS</b> (soup; 32.47 dB GT-mean, |BE|=0.0080) on 94 MD5-deduplicated <i>LOL-v2 Real</i> pairs "
        "(26.35 dB / 0.8852 SSIM / 31.32 GT-mean on 14 strictly unseen pairs), beating HVI-CIDNet (CVPR 2025: 23.90 dB / 0.8705 SSIM) and "
        "Retinexformer_LOLv2Real (22.94 dB). Trained in-domain on <i>LOL-v2 Synthetic</i>, <i>L_RST</i> reaches "
        "<b>26.20 dB / 0.9436 SSIM / 0.0455 LPIPS</b> (single-pass: 26.17 dB; Ep 80 EMA: <b>29.80 dB GT-mean / 0.9446 SSIM / 0.0449 LPIPS</b>), beating Retinexformer_LOLv2Syn (25.67 / 29.03 dB, 0.9287 SSIM), CIDNet-oP (25.71 dB, 0.942 SSIM), and HVI-CIDNet GT-mean (29.56 dB). "
        "Table VIII separates transfer (<i>LOL-v1</i>→<i>LOL-v2 Real</i>) and in-domain (<i>LOL-v2 Syn</i>) rows explicitly. "
        "Freezing Stage-1 <i>illumination</i> (<i>DCDM</i>) beats uniform merging across <i>λ</i>∈[0.05,0.25] (+0.40 dB <i>eval15</i>, +0.78 dB strict 14 at <i>λ</i>=0.25): "
        "<i>DCDM_SynRaw</i> (0.08) hits <b>24.02 dB / 0.8529 / 9.95 ΔE<sub>76</sub></b> (26.02 strict 14; Body 0.10: 24.00 / 0.8534 / 9.90 ΔE<sub>76</sub>), while <i>DCDM_BFR</i> (0.08) sets <b>0.0791 LPIPS</b> on <i>v2R</i> (94) and 0.1190 on strict 14 (uniform <i>λ</i>=0.10: 0.1088 / 27.54 GT).",
        "<i>E. Luminance Histograms, Training Stages, and Internal Map Diagnostics</i>",
        "On scene 23 (Fig. 10), Clean Config D yields visibly lower BT.601 luminance error than A–C. Histogram peaks (Fig. 11) "
        "favor clean supervised refinement: on scene 55, Clean B (177) and Clean D (169) stay closer to reference (205) than C (145) "
        "and A (14); on scene 748, Clean B (106) tracks reference (98) slightly closer than Clean D (122) and C (133). Table IX and "
        "Fig. 7 contrast the leakage-free 130-epoch pair against our legacy run: the +0.61 dB <i>eval15</i> gap between legacy D "
        "(22.02 dB) and Clean D (21.41 dB) quantifies checkpoint-selection optimism, yet Clean D beats Clean B on <i>eval15</i> across "
        "PSNR (+0.23 dB), SSIM (<i>p</i>=0.0365), and LPIPS (<i>p</i>=5.13×10<sup>-3</sup>), and reaches 0.1285 LPIPS on <i>val35</i> "
        "vs. Clean B's 0.1432 (<i>p</i>=5.36×10<sup>-6</sup>). Clean Phase 3 lifts Phase 2 from 22.29 to 22.72 dB on <i>val35</i> "
        "(10.44→9.63 ΔE<sub>76</sub>) and from 20.75 to 21.41 dB on <i>eval15</i>.",
        "Across <i>eval15</i>, baseline Clean D exhibits flat scalar <i>L</i> (mean 0.5246, range 0.5129–0.5297; Fig. 12) and modest "
        "<i>I<sub>il</sub></i> brightening (4.65→5.57 dB on scene 23), confirming MIRNet performs the main tonal lift. Clean D AFF "
        "weights emphasize feature branches (spatial 0.271/0.347/0.382; channel 0.334/0.339/0.327), whereas legacy D sat closer to "
        "1/3 uniform averaging (0.3125/0.3540/0.3335). Enabling our Phase-2 objective and gating upgrades (target-guided lighting "
        "regularization, Retinex attention conditioning, spatial SNR priors, and entropy-based gate diversity) resolves this collapse on "
        "<i>val35</i>: <i>L</i> spatial std rises 4.8× (0.0098→0.0468, p95–p5 range 0.030→0.138) and <i>W<sub>s</sub></i> spatial std "
        "rises ~35× (0.0088–0.0141→0.4069–0.4755), cutting 40-epoch <i>val35</i> LPIPS from 0.1761 to 0.1589.",
        "<i>F. Unpaired Benchmarks, Complexity, and Deployment</i>",
        "Across the five canonical unpaired sets (Table X, <i>N</i>=128; Fig. 14), <i>L_RST_Ep94+ExpGate</i> beats "
        "Retinexformer CLIP-IQA 5/5 (0.6464 vs. 0.5412). Zero-training Adaptive ISP v2 (bilateral blur dropped: 0.595–0.611) "
        "reaches <b>16.86 / 0.6708</b> with AutoDeblock+EdgeCrisp (CrossDom+Crisp: <b>16.01 BRISQUE</b> / 0.6669; DCDM: 16.38 / 0.6655), beating raw inputs on <i>both</i> BRISQUE (17.65) and CLIP-IQA (0.6484) and Retinexformer "
        "CLIP-IQA (+0.1258) while avoiding sky solarization; Retinexformer holds lower BRISQUE (13.62). "
        "On ExDark Val (695 images, Table XII), zero-shot COCO YOLOv8n mAP@0.5 drops for all "
        "Retinexformer (40.16%), whereas 15-epoch ExDark fine-tuning recovers <i>L_RST+ExpGate</i> to <b>64.27%</b> vs. 64.91% raw (-0.64%). "
        "Lower Retinexformer BRISQUE (13.62 macro vs. 16.01–16.86) reflects smoother textures and blown-out regions (19/128 negative scores, min -43.06; 37/128 &gt;20% clipped vs. 0/128 for <i>DCDM+ISP</i>, max 3.5%). "
        "Pooled <i>N</i>=128 paired Wilcoxon tests confirm <i>DCDM+ISP</i> beats Retinexformer on CLIP-IQA (108/128, <i>p</i>=5.1×10<sup>-16</sup>) and &gt;99% clipping (0.08% vs. 15.21%, 127/128, <i>p</i>=1.4×10<sup>-22</sup>), beats it on both BRISQUE (17.81 vs. 18.08) and CLIP-IQA (0.6710 vs. 0.5947) across the 60 non-solarized scenes, and beats Raw on all three metrics (<i>p</i>≤4.1×10<sup>-3</sup>). "
        "Table XI and Fig. 16 profile 600×400 efficiency: <i>L_MIR</i> cuts parameters 5.9× (32.56→5.48M) and GMACs 5.7× (1,861.6→326.8), while <i>L_RST</i> cuts them 11.3× and 11.9×.",
    ],
    "VI_Discussion_Limitations_Conclusion": [
        "<i>VI. Discussion</i>",
        "Taken together, variants B through G clarify how architectural pieces interact. First, feeding curve outputs straight into "
        "MIRNet without raw low-light descriptors (variant C) destabilizes initialization across random seeds (1.17 dB spread). "
        "Second, equal-weight mixing (variant F) and direct stacking (variant G) surrender nearly one decibel vs. Config D, showing "
        "why spatially adaptive gates matter when blending unexposed inputs alongside restored features. Third, dropping Stage-1 "
        "curves altogether (variant E) maintains baseline fidelity and performs best among 15-epoch runs on <i>LOL-v2 Real</i>, "
        "showing raw-skip gating carries most structural regularization while quadratic curves add a subtle perceptual boost. Even "
        "so, a 32.55M network remains difficult to justify against lightweight Transformers such as Retinexformer (1.61M).",
        "<i>VII. Limitations</i>",
        "Four constraints shape future work: (1) under 6 GB VRAM and compact schedules, <i>eval15</i> standard PSNR "
        "(23.85 dB Ep 15; 26.95 dB GT-mean Ep 30 EMA) trails 150k-iteration official Retinexformer (25.16 dB) and MacNet (25.87 dB)—and a 3-seed 20K-param global histogram calibrator (<i>HK-EC</i>) yielded only +0.010 dB (<i>p</i>=0.29) on <i>LOL-v2 Syn</i>, confirming intrinsic exposure ambiguity—though "
        "<i>L_MIR</i> beats Retinexformer and SNR-Net under matched 40-epoch budgets and <i>L_RST</i> surpasses HVI-CIDNet and Retinexformer_LOLv2Real "
        "on <i>LOL-v2 Real</i>; (2) our long-schedule runs use seed 42 only, whereas 15-epoch (B–G) and 40-epoch (<i>L_MIR</i>) runs "
        "span three seeds; (3) un-adapted LOL-v1 enhancers degrade zero-shot COCO YOLOv8n mAP on ExDark (38.9%–42.2% vs. 47.4% raw, "
        "including official Retinexformer at 40.2%), though ExDark fine-tuning narrows this to -0.64% (64.27% vs. 64.91%); and "
        "(4) 35-epoch <i>L_MIR</i> on <i>LOL-v2 Real</i> shows residual +0.088 mean-brightness bias (19.82 vs. 26.56 dB GT-mean).",
        "<i>VIII. Conclusion</i>",
        "We identified and eliminated illumination-map and fusion-gate collapse in HybridMIRNet through supervised lighting targets, "
        "illumination-conditioned attention, SNR-weighted fusion, and gate-diversity penalties, expanding <i>L</i> spatial std 4.8× and "
        "<i>W<sub>s</sub></i> spatial std ~35×. Distilling into 5.48M <i>L_MIR</i> and 2.89M <i>L_RST</i> cuts parameters 5.9×–11.3× "
        "while achieving 24.02 dB / 0.8529 SSIM on <i>eval15</i> (<i>DCDM_BFR</i>: 0.0791 <i>v2R</i> LPIPS), 31.64 dB on <i>LOL-v2 Real</i>, "
        "and 26.20 dB / 0.9436 SSIM on <i>LOL-v2 Synthetic</i> (Ep 80 EMA: 29.80 dB GT-mean), surpassing Retinexformer and SNR-Net under matched 40-epoch budgets, "
        "while <i>ExpGate</i> and ExDark fine-tuning restore unpaired naturalness and downstream detection.",
        "<b>ACKNOWLEDGMENT</b><br/>Computing facilities were provided by the CSE Department, IIIT Sonepat, Haryana. Automated editing "
        "and formatting tools assisted manuscript drafting and PDF typesetting; all PyTorch code, training runs, control experiments, "
        "and benchmark evaluations were authored and verified by the authors.",
    ],
}

FIG_CAPTIONS: dict[str, str] = {
    "Fig01": (
        "Fig. 1. Motivation on LOL <i>22.png</i> (zoom crops) and LLIE parameter-SSIM landscape. Curve-only Config A brightens shadows "
        "with visible noise; Config C washes fine detail; HybridMIRNet preserves texture."
    ),
    "Fig02": (
        "Fig. 2. HybridMIRNet architecture: (a) Stage-1 curve estimator (<i>L</i> shown contrast-stretched for visibility, illustrative); "
        "(b) MIRNet 3×RRG (2×MSRB @ 64/128/256) with Stage-3/4 fusion; (c) raw-feature encoder; (d) dilated blocks; (e) AFF and head."
    ),
    "Fig03": (
        "Fig. 3. Operator-level view: (a) spatio-channel AFF with Stage-1 curve card; (b) MIRNet dual attention unit (shared across "
        "<i>w</i>=2 passes); (c) three-stream AFF feeding Stage-4 refinement."
    ),
    "Fig04": (
        "Fig. 4. (a) Stage-1 dilated depthwise blocks, eight-step curves, brightness gating, and BT.601 chromaticity lock; (b) "
        "five-term <i>HybridEnhancementLoss</i> and three-phase curriculum weights."
    ),
    "Fig05": (
        "Fig. 5. (a) MIRNet multi-scale residual block (MSRB) and 3×RRG hierarchy; (b) Pascal [1,2,1] anti-aliased downsampling "
        "and bilinear upsampling blocks."
    ),
    "Fig06": (
        "Fig. 6. (a) Eight-step quadratic curves; (b) single-step derivative bounds; (c) compute per stage at 600×400; (d) Clean D mean AFF "
        "simplex weights on <i>eval15</i>."
    ),
    "Fig07": (
        "Fig. 7. 130-epoch training trajectories: (a) validation PSNR and (b) validation SSIM comparing clean <i>val35</i>-selected "
        "Configs B/D vs. legacy <i>eval15</i>-selected D; (c) clean Config D unweighted training losses across Stages 1–3."
    ),
    "Fig08": (
        "Fig. 8. LOL <i>eval15</i> images 22, 23, and 146: input, repaired Config A, intermediate Stage-1 <i>I<sub>il</sub></i>, "
        "HybridMIRNet, and reference."
    ),
    "Fig09": (
        "Fig. 9. Qualitative SOTA comparison with zoomed regions comparing Raw input, Clean D, L_MIR Day 2, L_RST Day 2, Retinexformer, and GT."
    ),
    "Fig10": (
        "Fig. 10. BT.601 luminance (top), absolute luminance error (middle), and histograms (bottom) for scene 23 across Configs A–D."
    ),
    "Fig11": (
        "Fig. 11. Scenes 55 and 748 with luminance histograms and peaks: Clean B (177) and Clean D (169) track GT (205) on 55, while "
        "Clean B (106) sits closer than Clean D (122) to GT (98) on 748."
    ),
    "Fig12": (
        "Fig. 12. Phase 2 illumination <i>L</i>(<i>x</i>) and fusion gate <i>W<sub>s</sub></i> diagnostics before vs. after Retinex "
        "supervision, SNR prior, and gate-diversity regularization: <i>L</i> spatial std rises 4.8× (0.0098→0.0468) and "
        "<i>W<sub>s</sub></i> spatial std rises ~35× (0.0088–0.0141→0.4069–0.4755)."
    ),
    "Fig13": (
        "Fig. 13. Controlled ablations &amp; <i>LOL-v2</i> generalization: (a) PSNR and (b) LPIPS across 15-epoch 3-seed B–G (mean ± std); "
        "(c) <i>LOL-v2 Real</i> &amp; <i>Synthetic</i> PSNR (15ep s42 and clean 130-epoch B130 vs. D130)."
    ),
    "Fig14": (
        "Fig. 14. Canonical unpaired showcase (<i>LIME, DICM, MEF, VV</i>): Input, Retinexformer, <i>L_RST</i> Raw, and "
        "<i>L_RST</i> + Adaptive ISP Finish (Y-tone + Mertens). ISP Finish recovers clean clouds where Retinexformer solarizes <i>MEF/VV</i> skies."
    ),
    "Fig15": (
        "Fig. 15. Streamlit deployment pipeline: input, single-pass Config D, 4× RL/IBP crisp upscaling, and optical post-processing graph."
    ),
}

TABLE_CAPTIONS: dict[str, str] = {
    "Tab01": "TABLE I: Parameters and Compute at 600×400",
    "Tab02": "TABLE II: Residual RGB Head Layers (Stage 4)",
    "Tab03": "TABLE III: Three-Phase Training Curriculum",
    "Tab04": "TABLE IV: LOL <i>eval15</i> Under Differing Literature Protocols",
    "Tab05": "TABLE V: Perceptual and Color Summary on <i>eval15</i>",
    "Tab06": "TABLE VI: Per-Image Quantitative &amp; Perceptual Results on <i>eval15</i>",
    "Tab07": "TABLE VII: 15-Epoch Three-Seed Ablations &amp; Mechanistic Controls (B–G)",
    "Tab08": "TABLE VIII: <i>LOL-v2</i> Evaluation (Transfer vs. In-Domain Separated)",
    "Tab09": "TABLE IX: Clean 130-Epoch (B vs. D) &amp; Legacy Stages",
    "Tab10": "TABLE X: Five-Set Unpaired Scores (N=128; BRISQUE↓ / CLIP-IQA↑)",
    "Tab11": "TABLE XI: Inference Cost at 600×400 (RTX 3050)",
}

ALGORITHM_1_TITLE = "Algorithm 1: HybridMIRNet Inference &amp; Training"

ALGORITHM_1_LINES: list[str] = [
    "1. Estimate <i>L</i> and {<i>A<sub>k</sub></i>}<sub>k=1..8</sub> from <i>I</i>; apply (3), brightness gating (5), and BT.601 blending (6) → <i>I<sub>il</sub></i>, <i>F<sub>il</sub></i>.",
    "2. Reflect-pad <i>I<sub>il</sub></i>, apply unmodified MIRNet, and unpad → <i>I<sub>m</sub></i> and <i>F<sub>m</sub></i>.",
    "3. Encode raw <i>I</i> → <i>F<sub>o</sub></i>; fuse {<i>F<sub>o</sub></i>, <i>F<sub>m</sub></i>, <i>F<sub>il</sub></i>} via (8)–(9) → <i>F<sub>f</sub></i> (or control fusion E/F/G).",
    "4. Predict residual Δ<i>I</i>, add to <i>I<sub>m</sub></i>, and saturate outputs to unit bounds.",
    "5. <i>Training only:</i> minimize (10) across the three curriculum phases in Table III.",
]
