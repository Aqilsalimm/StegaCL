# StegaCL (v2.0)

Official reproducible codebase for:

> **Feature-Space Optimization and Adversarial Hardening for Clean-Label Steganographic Backdoor Attacks Using Invertible Networks**  
> Mas Muhammad Aqil Salim, Yusuf Muhammad Zaki, and Tohari Ahmad  
> Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia  
> *Submitted to Pattern Recognition (Elsevier)*

**StegaCL** adapts invertible neural network (INN) Fixed Transformation Layer (FTL) steganographic backdoor generators (built on HiNet / SDriBA) to the **All-to-One clean-label** poisoning setting. It combines surrogate feature-space trigger pushing, residual direction consistency, classifier-side Expectation over Transformation (EoT) with straight-through 8-bit quantization, perceptual fidelity guardrails around a learnable secret trigger, surrogate-guided hard-sample target selection, and optional bounded PGD-$L_\infty$ pre-hardening.

**v2.0** integrates the full finalized manuscript evaluation protocol (`EXP03`–`EXP13`): non-oracle converged checkpoint evaluation (`last_ep300` / `last_ep120` primary, `best_val_cda` secondary), clean `0%` semantic-transfer controls (`TAR_clean0` & `Backdoor Lift`), modern clean-label baselines (`Vanilla SDriBA-FTL 2%`, `Narcissus 1x/3x`, `CSSBA`), INN/bound ablations (`lambda_r=0`, matched `NonInvStegoUNet`, strict `L_inf <= 16/255` with LPIPS, differentiable `JPEG-EoT`), strictly disjoint 2-fold surrogate & cross-family `DenseNet-121` transfer, preprocessing stress tests (`JPEG-75/50`, Gaussian blur, 5-bit depth), two-sided Spectral Signatures & STRIP entropy-reversal reporting, and modern defenses (`ANP`, `NAD`, `ASD`).

---

## Repository Structure

```text
StegaCL/
├── configs/
│   ├── cifar10_stegacl.yaml          # Locked CIFAR-10 (32x32, 10 classes) + rebuttal configs
│   └── gtsrb_stegacl.yaml            # Zero-tuning GTSRB (64x64, 43 classes, no_hflip) config
├── manifests/
│   ├── cifar10_train_indices.json    # Locked 45,000 train indices (seed 42)
│   ├── cifar10_val_indices.json      # Locked 5,000 val indices (seed 42)
│   ├── cifar10_test_indices.json     # Locked 10,000 test indices (OOF only)
│   └── provenance_sha256.json        # SHA-256 checksums for triggers, splits, & SDriBA refs
├── triggers/
│   ├── cifar10/airplane_best1.png    # Official SDriBA CIFAR-10 initial trigger (32x32)
│   ├── gtsrb/gtsrb_warplane_ref.png  # Official SDriBA ImageNet warplane trigger (128x128)
│   └── README.md
├── stegacl/                          # Self-contained Python package (zero external repo deps)
│   ├── __init__.py                   # __version__ = "2.0.0"
│   ├── utils.py                      # Determinism, hashing, YAML/JSON/CSV I/O, PSNR/SSIM/L_inf/L_2
│   ├── hinet.py                      # 16-block HiNet INN + device-agnostic Haar DWT/IWT
│   ├── models.py                     # VGG-19-BN, ResNet-18, DenseNet-121, NonInvStegoUNet (~4.03M)
│   ├── datasets.py                   # CIFAR-10 & ERDA GTSRB downloaders + track-ID split builder
│   ├── objectives.py                 # STE uint8/L_inf, DiffJPEGProxy, EoT, SSIM, SPL, StegaCL loss
│   ├── attacks.py                    # Eq. (15) selection + audit, PGD, Narcissus, CSSBA, recovery
│   └── defenses.py                   # STRIP, NC, FP50+FT, Spectral/AC, Preproc, LPIPS, ANP/NAD/ASD
├── scripts/
│   ├── stage0_prepare_data.py        # Verify SHA-256 provenance, download data, lock splits
│   ├── stage1_train_surrogate.py     # Train clean VGG-19-BN surrogate (val-only selection)
│   ├── stage2_spl_diagnostic.py      # SPL intervention + Pool3/Pool4/Pool5 CKA/AUROC probes
│   ├── stage3_adapt_generator.py     # INN-FTL, lambda_r=0, Linf<=16, JPEG-EoT, U-Net, CSSBA
│   ├── stage4_train_victims.py       # Clean 0% controls, StegaCL, & 6 baselines (3 checkpoints)
│   ├── stage5_evaluate_oof.py        # Non-oracle OOF, Backdoor Lift, robustness, LPIPS, recovery
│   ├── stage6_run_defenses.py        # 4-family defenses (last_ep default) + JPEG/Blur/5-bit tests
│   ├── stage7_rebuttal_disjoint_and_ablations.py # Disjoint 2-fold, DenseNet-121, & INN ablations
│   ├── stage8_modern_defenses.py     # Calibrated ANP, NAD (beta=500), & training-time ASD
│   └── smoke_test.py                 # Automated end-to-end verification (Stages 0 -> 8)
├── setup_env.ps1 / setup_env.sh      # Virtualenv + PyTorch + requirements installer
├── run_pipeline.ps1 / run_pipeline.sh # Interactive menu & CLI runner (step-by-step or all)
├── requirements.txt                  # Includes lpips>=0.1.4
├── LICENSE
└── README.md
```

---

## Quick Setup

### Windows (PowerShell 5.1+)
```powershell
.\setup_env.ps1 -CudaVersion cu124 -DownloadData
```
*(Use `-CudaVersion cpu` on machines without CUDA.)*

### Linux / macOS (Bash)
```bash
chmod +x setup_env.sh run_pipeline.sh
./setup_env.sh --cuda cu124 --download-data
```

---

## Running Experiments (Step-by-Step or Full Pipeline)

### Interactive menu (choose any stage `0`–`8`, `all`, or `smoke`)
```powershell
.\run_pipeline.ps1 -Dataset cifar10
```
```bash
./run_pipeline.sh --dataset cifar10
```

### Run full end-to-end pipeline
```powershell
# CIFAR-10 (Stages 0 -> 8)
.\run_pipeline.ps1 -Dataset cifar10 -Stage all -Download

# GTSRB 64x64 zero-tuning transfer (Stages 0 -> 6 & 8, --noflip enforced automatically)
.\run_pipeline.ps1 -Dataset gtsrb -Stage all -Download
```
```bash
# Linux / macOS
./run_pipeline.sh --dataset cifar10 --stage all --download
./run_pipeline.sh --dataset gtsrb --stage all --download
```

### Run specific rebuttal tracks directly
```powershell
# Stage 7: Disjoint 2-fold out-of-sample surrogate, DenseNet-121 transfer, & INN/Linf16/JPEG-EoT ablations
.\run_pipeline.ps1 -Dataset cifar10 -Stage 7 -Track all

# Stage 8: Modern defenses (calibrated ANP, NAD beta=500, training-time ASD)
.\run_pipeline.ps1 -Dataset cifar10 -Stage 8

# Stage 3: Adapt with strict L_inf <= 16/255 + LPIPS or differentiable JPEG-EoT
python scripts/stage3_adapt_generator.py --config configs/cifar10_stegacl.yaml --surrogate-ckpt outputs/cifar10/stage1_surrogate/best_val_surrogate.pth --mode inn_linf16
python scripts/stage3_adapt_generator.py --config configs/cifar10_stegacl.yaml --surrogate-ckpt outputs/cifar10/stage1_surrogate/best_val_surrogate.pth --mode inn_jpeg_eot
```

### Run automated smoke test (Stages `0` → `8`)
```powershell
.\run_pipeline.ps1 -Stage smoke -DataRoot ".\data"
```
```bash
./run_pipeline.sh --stage smoke --data-root ./data
```

---

## Pipeline Stages & Outputs

| Stage | Script | Purpose | Key Outputs (`outputs/<dataset>/`) |
| :---: | :--- | :--- | :--- |
| **0** | `stage0_prepare_data.py` | Verify trigger & split SHA-256 checksums, prepare datasets | `stage0_report.json` |
| **1** | `stage1_train_surrogate.py` | Train clean `VGG-19-BN` surrogate (val-only) | `stage1_surrogate/best_val_surrogate.pth` |
| **2** | `stage2_spl_diagnostic.py` | Baseline vs. SPL-FTL + cosine/CKA/AUROC probes | `stage2_spl_diagnostic/spl_representation_probes.csv` |
| **3** | `stage3_adapt_generator.py` | Adapt HiNet INN-FTL, ablations (`lambda_r=0`, `Linf<=16`, `JPEG-EoT`), or U-Net | `stage3_adapted_ftl/best_val_adapted_ftl.pt` |
| **4** | `stage4_train_victims.py` | Victims + clean `0%` controls + 6 baselines (`last_ep`, `best_val_cda`, `best_val`) | `stage4_victims/<run_id>/last_checkpoint.pth.tar` |
| **5** | `stage5_evaluate_oof.py` | Non-oracle OOF test eval, `TAR_clean0`, `Backdoor Lift`, robustness, LPIPS | `stage5_oof/oof_results.csv` |
| **6** | `stage6_run_defenses.py` | STRIP (with reversal flag), NC, FP50+FT, Spectral (raw/2-sided), AC, JPEG/Blur/5-bit | `stage6_defenses/defense_summary.csv`, `preprocessing_defenses.csv` |
| **7** | `stage7_rebuttal_disjoint_and_ablations.py` | Disjoint 2-fold surrogate, `DenseNet-121`, `lambda_r=0`, `NonInv-UNet`, `Linf<=16`, `JPEG-EoT` | `stage7_rebuttal/stage7_rebuttal_summary.csv` |
| **8** | `stage8_modern_defenses.py` | Calibrated `ANP`, `NAD` ($\beta=500$), and training-time `ASD` | `stage8_modern_defenses/modern_defenses_anp_nad.csv`, `modern_defenses_asd.csv` |

---

## Finalized Reference Results (Converged Non-Oracle Evaluation)

### CIFAR-10, 2% Clean-Label (`last_ep300` Primary, Official 10k Test OOF)

| Method | Arch (ResNet-18 / VGG-19-BN) | Train PSNR (dB) | CDA (%) | TCA (%) | Strict ASR (%) | Backdoor Lift (pp) | FP50+FT ASR (%) | NAD ASR (%) | JPEG-75/50 ASR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Vanilla SDriBA (2%) | R18 / VGG-19-BN | 38.93 | 95.08 / 93.42 | 94.50 / 94.80 | 28.81 / 1.76 | +28.06 / +0.92 | 15.09 / 1.91 | -- | -- |
| BadNets-C | R18 / VGG-19-BN | 25.62 | 95.04 / 93.49 | 95.80 / 95.00 | 19.41 / 51.10 | -- | 10.08 / 16.88 | -- | 37.27--63.31 / 42.66--60.17 |
| Blended-C ($\alpha=0.2$) | R18 / VGG-19-BN | 24.82 | 94.71 / 93.12 | 93.80 / 92.20 | 10.93 / 11.33 | -- | 11.07 / 5.57 | -- | 4.44--5.32 / 4.83--5.48 |
| LC ($\varepsilon=8/255$) | R18 / VGG-19-BN | 21.23 | 94.92 / 93.19 | 93.50 / 91.60 | 73.72 / 86.19 | -- | 39.44 / 13.34 | 2.13 / 2.31 | 59.56--85.50 / 38.17--73.88 |
| Narcissus ($1\times$) | R18 / VGG-19-BN | 27.33 | 94.69 / 93.12 | 92.00 / 90.00 | 94.86 / 84.52 | +52.83 / +46.04 | 88.72 / 72.39 | -- | 1.44--27.10 / 0.83--1.01 |
| Narcissus ($3\times$) | R18 / VGG-19-BN | 27.33 | 94.69 / 93.12 | 92.00 / 90.00 | 100.00 / 100.00 | +7.62 / +1.30 | 100.00 / 100.00 | -- | 99.03--100.00 / 64.74--99.73 |
| CSSBA (non-inv.) | R18 / VGG-19-BN | 32.35 | 94.76 / 93.22 | 92.50 / 90.60 | 93.72 / 95.29 | +26.68 / +15.39 | 83.37 / 92.19 | -- | 2.54--2.58 / 1.60--1.66 |
| **StegaCL ($\varepsilon=0$)** | R18 / VGG-19-BN | **32.74** | 94.86 / 93.20 | 93.20 / 90.20 | 89.12 / 84.78 | +22.76 / +12.09 | 93.46 / 83.88 | 87.62 / 80.99 | 1.98--2.34 / 1.11--2.02 |
| **StegaCL ($\varepsilon=4/255$)** | R18 / VGG-19-BN | 31.89 | 94.80 / 93.01 | 92.50 / 90.30 | 95.81 / 91.47 | +29.45 / +18.78 | **95.07** / 87.94 | **91.64** / 85.73 | 1.97--1.98 / 1.29--1.46 |
| **StegaCL ($\varepsilon=8/255$)** | R18 / VGG-19-BN | 31.19 | 94.69 / 93.31 | 92.60 / 90.60 | **97.32** / 95.70 | +30.96 / +23.01 | 92.72 / 94.93 | 87.18 / 88.90 | 2.50--3.22 / 1.11--1.92 |

### Key Rebuttal Controls (`EXP12` & `EXP13`, `last_ep300` / `last_ep120`)

- **Reversible Secret Recovery:** **37.32 dB PSNR / 0.9658 SSIM** across 9,000 non-target held-out CIFAR-10 test images (cover **32.60 dB / 0.9545 SSIM**).
- **Disjoint 2-Fold Surrogate ($\varepsilon=0$, 22.5k / 22.5k):** `TAR_clean0` drops to 27.17% / 34.38% while Strict ASR stays **84.99% / 87.26%** (**+57.82 / +52.88 pp** Backdoor Lift).
- **Cross-Family Transfer (`DenseNet-121`):** **90.24% ($\varepsilon=0$) / 96.53% ($\varepsilon=8/255$)** Strict ASR (**+33.91 / +40.20 pp** lift above 56.33% clean control).
- **INN & Pixel-Bound Ablations:** Dropping recovery ($\lambda_r=0$) destroys extraction (5.01 dB vs. 37.27 dB train); replacing HiNet with a matched `NonInvStegoUNet` collapses lift to **+0.13 to +2.83 pp** (`TAR_clean0` 91.31%–93.50%); strict `L_inf <= 16/255` achieves 32.05 dB PSNR, 31.36 dB recovery, and **+39.60 to +39.63 pp** lift; `JPEG-EoT` preserves clean ASR (87.00%–88.87%) yet remains vulnerable to JPEG-75/50 (1.47%–2.59%).
- **Modern Defenses:** `ANP` ($\le 3\%$ val CDA drop) leaves **87.03%–98.81%** ASR on 5/6 main models (VGG-19-BN $\varepsilon=8/255$: 73.46%); `NAD` retains **80.99%–91.64%** (vs. 2.13%–2.31% for LC); `ASD` yields **79.56%–86.54%** ASR (at 80.10%–82.91% CDA).
- **GTSRB (`64x64`, `--noflip`, `last_ep120`):** Zero-tuning transfer achieves **47.93%–56.41%** Strict ASR (**-4.20 to +11.38 pp** lift above 43.24% / 52.13% clean controls), while NC misses 4/4 converged 35% models (AI 0.44–1.37).

---

## Citation

```bibtex
@article{salim2026stegacl,
  author  = {Salim, Mas Muhammad Aqil and Zaki, Yusuf Muhammad and Ahmad, Tohari},
  title   = {Feature-Space Optimization and Adversarial Hardening for Clean-Label Steganographic Backdoor Attacks Using Invertible Networks},
  journal = {Pattern Recognit.},
  year    = {2026},
  note    = {Submitted manuscript}
}
```
