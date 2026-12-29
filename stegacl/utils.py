"""Shared utilities: determinism, I/O, hashing, checkpoint extraction, and image metrics."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import yaml
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn

REPO_ROOT: Path = Path(__file__).resolve().parent.parent

CIFAR10_MEAN: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: Tuple[float, float, float] = (0.2023, 0.1994, 0.2010)
CIFAR10_CLASSES: Tuple[str, ...] = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

GTSRB_MEAN: Tuple[float, float, float] = (0.3403, 0.3121, 0.3214)
GTSRB_STD: Tuple[float, float, float] = (0.2724, 0.2608, 0.2669)


def dataset_stats(dataset: str) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    ds = dataset.strip().lower()
    if ds == "cifar10":
        return CIFAR10_MEAN, CIFAR10_STD
    if ds == "gtsrb":
        return GTSRB_MEAN, GTSRB_STD
    raise ValueError(f"Unsupported dataset: {dataset}")


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(payload: Any, path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out


def save_csv(rows: Sequence[Dict[str, Any]], path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        out.write_text("", encoding="utf-8")
        return out
    fieldnames: List[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out


def resolve_repo_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def extract_state_dict(
    raw: Any,
    strip_module: bool = True,
    strip_tmp_var: bool = False,
) -> Tuple[Dict[str, torch.Tensor], str]:
    key_used = "root"
    sd = raw
    if isinstance(raw, dict):
        for cand in ("net", "state_dict", "model_state_dict", "model"):
            if cand in raw and isinstance(raw[cand], dict):
                sd = raw[cand]
                key_used = cand
                break
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = str(k)
        if strip_module and nk.startswith("module."):
            nk = nk[len("module."):]
        if strip_tmp_var and "tmp_var" in nk:
            continue
        cleaned[nk] = v
    return cleaned, key_used


def calc_image_metrics(orig_u8: np.ndarray, mod_u8: np.ndarray) -> Dict[str, float]:
    """Compute mean PSNR (dB), SSIM, L_inf (0-255), and L_2 (0-1) over matched uint8 batches."""
    if len(orig_u8) == 0:
        return {"psnr_db": float("nan"), "ssim": float("nan"), "linf_255": 0.0, "l2_01": 0.0}
    psnrs: List[float] = []
    ssims: List[float] = []
    linfs: List[float] = []
    l2s: List[float] = []
    for a, b in zip(orig_u8, mod_u8):
        if np.array_equal(a, b):
            psnrs.append(float("inf"))
            ssims.append(1.0)
            linfs.append(0.0)
            l2s.append(0.0)
        else:
            psnrs.append(float(psnr_fn(a, b, data_range=255)))
            ssims.append(float(ssim_fn(a, b, channel_axis=2, data_range=255)))
            diff = a.astype(np.float32) - b.astype(np.float32)
            linfs.append(float(np.max(np.abs(diff))))
            l2s.append(float(np.linalg.norm(diff / 255.0)))
    finite_p = [v for v in psnrs if np.isfinite(v)]
    return {
        "psnr_db": float(np.mean(finite_p)) if finite_p else float("inf"),
        "ssim": float(np.mean(ssims)),
        "linf_255": float(np.mean(linfs)),
        "l2_01": float(np.mean(l2s)),
    }

