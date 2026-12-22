# Trigger Images

This folder holds the initial secret trigger images used by **StegaCL** for reproducible adaptation and baseline comparisons (`Blended-C` at `alpha = 0.2`).

| Dataset | File | Resolution | Provenance | SHA-256 |
| :--- | :--- | :---: | :--- | :--- |
| **CIFAR-10** | `cifar10/airplane_best1.png` | `32x32` RGB | Official SDriBA-FTL CIFAR-10 trigger (`airplane_best/airplane_best1.png`) | `0e78c0d4cbb401ecf8305cee19b126b598bebd8c61f891037502898dd0c482dc` |
| **GTSRB** | `gtsrb/gtsrb_warplane_ref.png` | `128x128` RGB (resized to `64x64` at load time) | Official SDriBA-FTL ImageNet warplane trigger (`single_warplane2_128/n04552348_2681_2.png`) | Recorded in `../manifests/provenance_sha256.json` |

During `StegaCL` generator adaptation (`stage3_adapt_generator.py`), the trigger image is used to initialize the jointly learnable secret tensor `t = sigmoid(u)` (pass `--fixed-trigger` to reproduce the fixed-trigger ablation).

