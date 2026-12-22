#!/usr/bin/env python3
"""Stage 1: Train frozen clean VGG-19-BN surrogate classifier (validation-only selection)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.datasets import (
    ArrayDataset,
    build_gtsrb_track_splits,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.models import build_classifier
from stegacl.utils import dataset_stats, get_device, load_yaml, resolve_repo_path, save_json, set_seed, sha256_file


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 1: Train clean VGG-19-BN surrogate.")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    no_hflip = bool(cfg["experiment"].get("no_hflip", False))
    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    set_seed(seed)
    device = get_device(True)

    sc = cfg["surrogate"]
    epochs = 2 if args.smoke_test else int(args.epochs or sc["epochs"])
    bs = int(args.batch_size or sc["batch_size"])
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage1_surrogate")
    out_dir.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        tr_img, tr_lbl, _, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        tr_idx, va_idx, _ = load_or_create_cifar10_splits(
            tr_lbl, te_lbl,
            resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]),
            resolve_repo_path(cfg["assets"]["test_indices_json"]),
            seed=seed,
        )
    else:
        tr_img, tr_lbl, tracks = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="train")
        tr_idx, va_idx = build_gtsrb_track_splits(
            tr_lbl, tracks,
            resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]),
            seed=seed,
        )

    if args.smoke_test:
        tr_idx = tr_idx[:256]
        va_idx = va_idx[:128]

    mean, std = dataset_stats(ds)
    norm = transforms.Normalize(mean, std)
    tr_ops = [transforms.RandomCrop(img_sz, padding=4 if img_sz == 32 else 6)]
    if not no_hflip:
        tr_ops.append(transforms.RandomHorizontalFlip())
    tr_ops.extend([transforms.ToTensor(), norm])
    tr_tf = transforms.Compose(tr_ops)
    ev_tf = transforms.Compose([transforms.ToTensor(), norm])

    tr_loader = DataLoader(ArrayDataset(tr_img[tr_idx], tr_lbl[tr_idx], tr_tf), batch_size=bs, shuffle=True, num_workers=0)
    va_loader = DataLoader(ArrayDataset(tr_img[va_idx], tr_lbl[va_idx], ev_tf), batch_size=min(128, bs * 2), shuffle=False, num_workers=0)

    model = build_classifier(str(sc["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
    opt = optim.SGD(model.parameters(), lr=float(sc["lr"]), momentum=float(sc["momentum"]), weight_decay=float(sc["weight_decay"]))
    sched = optim.lr_scheduler.MultiStepLR(opt, milestones=list(sc["milestones"]), gamma=float(sc["gamma"]))
    crit = nn.CrossEntropyLoss()

    best_acc = -1.0
    best_ep = 0
    best_ckpt = out_dir / "best_val_surrogate.pth"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        for x, y in tr_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        sched.step()

        model.eval()
        hits, tot = 0, 0
        with torch.no_grad():
            for x, y in va_loader:
                p = model(x.to(device)).argmax(dim=1).cpu()
                hits += int((p == y).sum().item())
                tot += int(y.size(0))
        val_acc = 100.0 * hits / max(1, tot)
        if val_acc >= best_acc:
            best_acc, best_ep = val_acc, ep
            torch.save({"epoch": ep, "val_acc": val_acc, "arch": sc["arch"], "dataset": ds, "state_dict": model.state_dict()}, best_ckpt)
        if ep == 1 or ep % 20 == 0 or ep == epochs:
            print(f"[Stage1 {ds}] ep {ep:3d}/{epochs} | val_acc={val_acc:.2f}% (best={best_acc:.2f}% @ ep {best_ep})", flush=True)

    summary = {
        "dataset": ds, "arch": sc["arch"], "epochs": epochs, "seed": seed,
        "best_epoch": best_ep, "best_val_acc": round(best_acc, 4),
        "checkpoint": str(best_ckpt), "sha256": sha256_file(best_ckpt),
        "elapsed_s": round(time.perf_counter() - t0, 2), "test_used_for_selection": False,
    }
    save_json(summary, out_dir / "surrogate_summary.json")
    print(f"[DONE] Stage 1 surrogate saved: {best_ckpt}")


if __name__ == "__main__":
    main()

