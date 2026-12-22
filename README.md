# StegaCL

Official reproducible codebase for:

> **Feature-Space Optimization and Adversarial Hardening for Clean-Label Steganographic Backdoor Attacks Using Invertible Networks**  
> Mas Muhammad Aqil Salim, Yusuf Muhammad Zaki, and Tohari Ahmad  
> Department of Informatics, Institut Teknologi Sepuluh Nopember, Surabaya, Indonesia  
> *Submitted to Pattern Recognition (Elsevier)*

**StegaCL** adapts invertible neural network (INN) Fixed Transformation Layer (FTL) steganographic backdoor generators (built on HiNet / SDriBA) to the **All-to-One clean-label** poisoning setting. It combines surrogate feature-space trigger pushing, residual direction consistency, classifier-side Expectation over Transformation (EoT) with straight-through 8-bit quantization, perceptual fidelity guardrails around a learnable secret trigger, surrogate-guided hard-sample target selection, and optional bounded PGD-L∞ pre-hardening.

---

## Repository Structure

```text
StegaCL/
├── configs/
│   ├── cifar10_stegacl.yaml        # Locked CIFAR-10 (32x32, 10 classes) hyperparameters
│   └── gtsrb_stegacl.yaml          # Zero-tuning GTSRB (64x64, 43 classes, no_hflip) config
├── manifests/
│   ├── cifar10_train_indices.json  # Locked 45,000 train indices (seed 42)
│   ├── cifar10_val_indices.json    # Locked 5,000 val indices (seed 42)
│   ├── cifar10_test_indices.json   # Locked 10,000 test indices (OOF only)
│   └── provenance_sha256.json      # SHA-256 checksums for triggers, splits, & SDriBA init refs
├── triggers/
│   ├── cifar10/airplane_best1.png  # Official SDriBA CIFAR-10 initial trigger (32x32)
│   ├── gtsrb/gtsrb_warplane_ref.png# Official SDriBA ImageNet warplane trigger (128x128)
│   └── README.md
├── stegacl/                        # Self-contained Python package (zero external repo deps)
│   ├── __init__.py
│   ├── utils.py                    # Determinism, hashing, YAML/JSON/CSV I/O, PSNR/SSIM/L_inf/L_2
│   ├── hinet.py                    # 16-block HiNet INN + device-agnostic Haar DWT/IWT
│   ├── models.py                   # VGG-19-BN & ResNet-18 (32x32 & 64x64) + frozen surrogate
│   ├── datasets.py                 # CIFAR-10 & ERDA GTSRB downloaders + track-ID split builder
│   ├── objectives.py               # STE uint8, EoT, SSIM, learnable trigger, SPL, StegaCL loss
│   ├── attacks.py                  # Hard-sample selection, PGD pre-hardening, baselines, recovery
│   └── defenses.py                 # STRIP, Neural Cleanse, Fine-Pruning+CleanFT, Spectral & AC
├── scripts/
│   ├── stage0_prepare_data.py      # Verify SHA-256 provenance, download data, lock splits
│   ├── stage1_train_surrogate.py   # Train clean VGG-19-BN surrogate (val-only selection)
│   ├── stage2_spl_diagnostic.py    # SPL intervention + Pool3/Pool4/Pool5 CKA/AUROC probes
│   ├── stage3_adapt_generator.py   # Algorithm 1: offline HiNet INN-FTL + trigger adaptation
│   ├── stage4_train_victims.py     # Clean-label victim training (StegaCL, BadNets-C, Blended-C, LC)
│   ├── stage5_evaluate_oof.py      # Held-out test OOF evaluation, spatial robustness, recovery
│   ├── stage6_run_defenses.py      # 4-family backdoor defense suite on best_val checkpoints
│   └── smoke_test.py               # Automated end-to-end verification (CIFAR-10 + GTSRB)
├── setup_env.ps1 / setup_env.sh    # Virtualenv + PyTorch + requirements installer
├── run_pipeline.ps1 / run_pipeline.sh # Interactive menu & CLI runner (step-by-step or all)
├── requirements.txt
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

### Interactive menu (choose any stage `0`–`6`, `all`, or `smoke`)
```powershell
.\run_pipeline.ps1 -Dataset cifar10
```
```bash
./run_pipeline.sh --dataset cifar10
```

### Run full end-to-end pipeline
```powershell
# CIFAR-10 (Stages 0 -> 6)
.\run_pipeline.ps1 -Dataset cifar10 -Stage all -Download

# GTSRB 64x64 zero-tuning transfer (Stages 0 -> 6, --noflip enforced automatically)
.\run_pipeline.ps1 -Dataset gtsrb -Stage all -Download
```
```bash
# Linux / macOS
./run_pipeline.sh --dataset cifar10 --stage all --download
./run_pipeline.sh --dataset gtsrb --stage all --download
```

### Run a single stage directly
```powershell
# Example: only Stage 3 (generator adaptation) with optional SDriBA warm-start checkpoint
.\run_pipeline.ps1 -Dataset cifar10 -Stage 3 -InitFtl "path\to\sdriba_ftl_cifar10.pt"

# Example: Stage 4 ablation (random sample selection or fixed trigger)
python scripts/stage3_adapt_generator.py --config configs/cifar10_stegacl.yaml --surrogate-ckpt outputs/cifar10/stage1_surrogate/best_val_surrogate.pth --fixed-trigger
python scripts/stage4_train_victims.py --config configs/cifar10_stegacl.yaml --surrogate-ckpt outputs/cifar10/stage1_surrogate/best_val_surrogate.pth --ftl-ckpt outputs/cifar10/stage3_adapted_ftl/best_val_adapted_ftl.pt --selection-mode random --rates 0.02 --eps-list 0
```

### Run automated smoke test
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
| **3** | `stage3_adapt_generator.py` | Algorithm 1: HiNet INN-FTL + learnable trigger | `stage3_adapted_ftl/best_val_adapted_ftl.pt` |
| **4** | `stage4_train_victims.py` | Victim training (`ResNet-18` & `VGG-19-BN`, 0 label flips) | `stage4_victims/<run_id>/best_validation_checkpoint.pth.tar` |
| **5** | `stage5_evaluate_oof.py` | Strict OOF test eval, HF/SP/CR/Rot15, PSNR/SSIM, recovery | `stage5_oof/oof_results.csv` |
| **6** | `stage6_run_defenses.py` | STRIP, Neural Cleanse, FP50+FT/CleanFT, Spectral & AC | `stage6_defenses/defense_summary.csv` |

---

## Reference Results (CIFAR-10, 2% Clean-Label, `best_val` OOF)

| Method | Arch | CDA (%) | TCA (%) | Strict ASR (%) | Train PSNR (dB) | FP50+FT ASR (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BadNets-C | ResNet-18 / VGG-19-BN | 92.29 / 92.67 | 91.60 / 92.50 | 77.72 / 90.17 | 25.62 | 42.56 / 91.58 |
| Blended-C (α=0.2) | ResNet-18 / VGG-19-BN | 92.08 / 91.77 | 93.20 / 91.50 | 20.63 / 11.79 | 24.82 | 10.06 / 9.13 |
| LC (ε=8/255) | ResNet-18 / VGG-19-BN | 92.81 / 91.29 | 89.20 / 88.10 | 94.00 / 92.30 | 21.23 | 65.20 / 48.46 |
| **StegaCL (ε=0)** | ResNet-18 / VGG-19-BN | 92.58 / 90.23 | 91.70 / 92.10 | 94.57 / 89.57 | **32.74** | 94.13 / 89.58 |
| **StegaCL (ε=4/255)** | ResNet-18 / VGG-19-BN | 92.43 / 90.19 | 93.50 / 91.80 | 97.78 / 97.49 | 31.89 | 94.29 / 94.50 |
| **StegaCL (ε=8/255)** | ResNet-18 / VGG-19-BN | 93.26 / 91.12 | 91.00 / 95.50 | **98.34** / 96.94 | 31.19 | **96.04** / 95.66 |

Reversible secret recovery across 9,000 non-target held-out CIFAR-10 test images achieves **37.32 dB PSNR / 0.9658 SSIM** (cover **32.60 dB / 0.9545 SSIM**).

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

