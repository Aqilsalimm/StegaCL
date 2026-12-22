"""Dataset loaders, official GTSRB downloader, and track-ID-grouped OOF split builders."""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

GTSRB_ARCHIVES: Dict[str, Dict[str, str]] = {
    "train_images": {
        "filename": "GTSRB-Training_fixed.zip",
        "url": "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB-Training_fixed.zip",
        "md5": "513f3c79a4c5141765e10e952eaa2478",
    },
    "test_images": {
        "filename": "GTSRB_Final_Test_Images.zip",
        "url": "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_Images.zip",
        "md5": "c7e4e6327067d32654124b0fe9e82185",
    },
    "test_gt": {
        "filename": "GTSRB_Final_Test_GT.zip",
        "url": "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Test_GT.zip",
        "md5": "fe31e9c9270bbcd7b84b7f21a9d9d9e5",
    },
}


class ArrayDataset(Dataset):
    """In-memory uint8 image + integer label dataset."""

    def __init__(self, images_u8: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images_u8
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.ToTensor()(img)
        return img, int(self.labels[idx])


class CoverArrayDataset(Dataset):
    """Balanced cover-image dataset returning [0, 1] tensors."""

    def __init__(self, images_u8: np.ndarray, indices: Optional[Sequence[int]] = None, transform=None):
        self.images = images_u8[list(indices)] if indices is not None else images_u8
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx])
        return self.transform(img) if self.transform is not None else transforms.ToTensor()(img)


def build_balanced_cover_indices(
    split_indices: Sequence[int],
    labels: np.ndarray,
    total_count: int,
    num_classes: int,
    seed: int = 42,
) -> List[int]:
    """Deterministically sample a class-balanced subset from a split (without touching test)."""
    rng = np.random.default_rng(seed)
    idx_arr = np.asarray(split_indices, dtype=np.int64)
    per_class = max(1, int(total_count) // int(num_classes))
    chosen: List[int] = []
    for c in range(num_classes):
        pool = idx_arr[labels[idx_arr] == c]
        if len(pool) == 0:
            continue
        take = min(per_class, len(pool))
        perm = rng.permutation(len(pool))[:take]
        chosen.extend(int(pool[i]) for i in perm)
    chosen.sort()
    if len(chosen) > total_count:
        perm = rng.permutation(len(chosen))[:total_count]
        chosen = sorted(chosen[int(i)] for i in perm)
    return chosen


def load_cifar10_arrays(
    data_root: str | Path,
    download: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load official CIFAR-10 numpy arrays (train_imgs, train_lbls, test_imgs, test_lbls)."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    tr = datasets.CIFAR10(root=str(root), train=True, download=download)
    te = datasets.CIFAR10(root=str(root), train=False, download=download)
    return (
        np.asarray(tr.data, dtype=np.uint8),
        np.asarray(tr.targets, dtype=np.int64),
        np.asarray(te.data, dtype=np.uint8),
        np.asarray(te.targets, dtype=np.int64),
    )


def _load_index_list(path: Path) -> List[int]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        if "indices" not in raw:
            raise ValueError(f"Split JSON dict missing 'indices' key: {path}")
        raw = raw["indices"]
    return [int(i) for i in raw]


def load_or_create_cifar10_splits(
    train_labels: np.ndarray,
    test_labels: np.ndarray,
    train_json: str | Path,
    val_json: str | Path,
    test_json: str | Path,
    seed: int = 42,
    val_per_class: int = 500,
) -> Tuple[List[int], List[int], List[int]]:
    tj, vj, ej = Path(train_json), Path(val_json), Path(test_json)
    if tj.is_file() and vj.is_file() and ej.is_file():
        tr_idx = _load_index_list(tj)
        va_idx = _load_index_list(vj)
        te_idx = _load_index_list(ej)
        assert not (set(tr_idx) & set(va_idx)), "Train/val overlap detected."
        return tr_idx, va_idx, te_idx

    rng = np.random.default_rng(seed)
    tr_idx, va_idx = [], []
    for c in range(10):
        pool = np.where(train_labels == c)[0]
        perm = rng.permutation(pool)
        va_idx.extend(int(i) for i in perm[:val_per_class])
        tr_idx.extend(int(i) for i in perm[val_per_class:])
    tr_idx.sort()
    va_idx.sort()
    te_idx = list(range(len(test_labels)))
    for p, data in ((tj, tr_idx), (vj, va_idx), (ej, te_idx)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return tr_idx, va_idx, te_idx


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def gtsrb_paths(data_root: str | Path) -> Dict[str, Path]:
    base = Path(data_root) / "gtsrb"
    return {
        "base": base,
        "train_dir": base / "GTSRB" / "Training",
        "test_dir": base / "GTSRB" / "Final_Test" / "Images",
        "test_csv": base / "GT-final_test.csv",
    }


def is_gtsrb_ready(data_root: str | Path) -> bool:
    p = gtsrb_paths(data_root)
    return p["train_dir"].is_dir() and p["test_dir"].is_dir() and p["test_csv"].is_file()


def download_gtsrb_archives(data_root: str | Path) -> Dict[str, Path]:
    """Download and extract the three official ERDA GTSRB archives with MD5 verification."""
    p = gtsrb_paths(data_root)
    base = p["base"]
    base.mkdir(parents=True, exist_ok=True)
    if is_gtsrb_ready(data_root):
        return p

    for key, spec in GTSRB_ARCHIVES.items():
        zip_path = base / spec["filename"]
        need_dl = True
        if zip_path.is_file():
            if _md5_file(zip_path) == spec["md5"]:
                need_dl = False
            else:
                zip_path.unlink()
        if need_dl:
            print(f"[GTSRB] Downloading {spec['filename']} from {spec['url']} ...", flush=True)
            tmp = zip_path.with_suffix(".zip.part")
            urllib.request.urlretrieve(spec["url"], str(tmp))
            got_md5 = _md5_file(tmp)
            if got_md5 != spec["md5"]:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"MD5 mismatch for {spec['filename']}: got {got_md5}, expected {spec['md5']}")
            tmp.replace(zip_path)
        print(f"[GTSRB] Extracting {spec['filename']} ...", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base)

    # Locate GT-final_test.csv if nested inside a subfolder
    if not p["test_csv"].is_file():
        matches = list(base.rglob("GT-final_test.csv"))
        if matches:
            p["test_csv"].write_bytes(matches[0].read_bytes())
    if not is_gtsrb_ready(data_root):
        raise RuntimeError(f"GTSRB extraction incomplete under {base}")
    return p


def load_gtsrb_arrays(
    data_root: str | Path,
    image_size: int = 64,
    split: str = "train",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load GTSRB images resized cleanly to (image_size, image_size, 3) uint8 + labels + track_ids."""
    p = gtsrb_paths(data_root)
    if not is_gtsrb_ready(data_root):
        raise FileNotFoundError(
            f"GTSRB not extracted under {p['base']}. Run stage0_prepare_data.py --dataset gtsrb --download first."
        )

    imgs: List[np.ndarray] = []
    labels: List[int] = []
    tracks: List[str] = []

    if split == "train":
        cls_dirs = sorted(d for d in p["train_dir"].iterdir() if d.is_dir() and d.name.isdigit())
        for cdir in cls_dirs:
            cls_id = int(cdir.name)
            files = sorted(f for f in cdir.iterdir() if f.suffix.lower() in (".ppm", ".png", ".jpg"))
            for i, fpath in enumerate(files):
                im = Image.open(fpath).convert("RGB")
                if im.size != (image_size, image_size):
                    im = im.resize((image_size, image_size), Image.Resampling.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
                labels.append(cls_id)
                stem_parts = fpath.stem.split("_")
                tid = stem_parts[0] if len(stem_parts) >= 2 else f"c{cls_id}_{i}"
                tracks.append(f"{cls_id:05d}/{tid}")
    elif split == "test":
        with p["test_csv"].open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter=";", skipinitialspace=True)
            for i, row in enumerate(reader):
                fpath = p["test_dir"] / row["Filename"].strip()
                im = Image.open(fpath).convert("RGB")
                if im.size != (image_size, image_size):
                    im = im.resize((image_size, image_size), Image.Resampling.BILINEAR)
                imgs.append(np.asarray(im, dtype=np.uint8))
                labels.append(int(row["ClassId"]))
                tracks.append(f"test/{i}")
    else:
        raise ValueError(f"Unsupported split: {split}")

    return np.stack(imgs, axis=0), np.asarray(labels, dtype=np.int64), tracks


def build_gtsrb_track_splits(
    train_labels: np.ndarray,
    track_ids: Sequence[str],
    train_json: str | Path,
    val_json: str | Path,
    val_ratio: float = 0.10,
    seed: int = 42,
    force: bool = False,
) -> Tuple[List[int], List[int]]:
    """Group-aware stratified train/val split by physical sign track_id (zero frame leakage)."""
    tj, vj = Path(train_json), Path(val_json)
    if not force and tj.is_file() and vj.is_file():
        tr_idx = _load_index_list(tj)
        va_idx = _load_index_list(vj)
        if tr_idx and va_idx and max(max(tr_idx), max(va_idx)) < len(train_labels):
            return tr_idx, va_idx

    rng = np.random.default_rng(seed)
    by_class_tracks: Dict[int, Dict[str, List[int]]] = {}
    for idx, (lbl, tid) in enumerate(zip(train_labels, track_ids)):
        by_class_tracks.setdefault(int(lbl), {}).setdefault(str(tid), []).append(int(idx))

    tr_idx: List[int] = []
    va_idx: List[int] = []
    for cls_id in sorted(by_class_tracks.keys()):
        tracks = list(by_class_tracks[cls_id].items())
        order = rng.permutation(len(tracks))
        cls_total = sum(len(v) for _, v in tracks)
        target_val = max(1, int(round(cls_total * val_ratio)))
        cls_tr, cls_va = [], []
        for pos in order:
            _, idxs = tracks[int(pos)]
            if len(cls_va) < target_val and (len(cls_tr) > 0 or len(tracks) > 1):
                cls_va.extend(idxs)
            else:
                cls_tr.extend(idxs)
        if not cls_tr and cls_va:
            cut = max(1, len(cls_va) - target_val)
            cls_tr, cls_va = cls_va[:cut], cls_va[cut:]
        tr_idx.extend(cls_tr)
        va_idx.extend(cls_va)

    tr_idx.sort()
    va_idx.sort()
    assert not (set(tr_idx) & set(va_idx)), "GTSRB train/val track overlap!"
    tj.parent.mkdir(parents=True, exist_ok=True)
    tj.write_text(json.dumps(tr_idx, indent=2), encoding="utf-8")
    vj.write_text(json.dumps(va_idx, indent=2), encoding="utf-8")
    return tr_idx, va_idx
