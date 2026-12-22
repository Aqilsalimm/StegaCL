#!/usr/bin/env python3
"""Stage 0: Verify trigger/manifest SHA-256 provenance, prepare datasets, and lock OOF splits."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.datasets import (
    build_gtsrb_track_splits,
    download_gtsrb_archives,
    is_gtsrb_ready,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.utils import load_yaml, resolve_repo_path, save_json, sha256_file


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 0: Prepare datasets, triggers, and locked OOF splits.")
    p.add_argument("--config", default=None, help="Path to YAML config.")
    p.add_argument("--dataset", choices=["cifar10", "gtsrb", "all"], default="cifar10")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--download", action="store_true", help="Download missing CIFAR-10 / GTSRB official archives.")
    p.add_argument("--out-dir", default=str(REPO_ROOT / "outputs" / "stage0"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    targets = ["cifar10", "gtsrb"] if args.dataset == "all" else [args.dataset]
    report = {"data_root": str(data_root), "datasets": {}}

    prov_path = resolve_repo_path("manifests/provenance_sha256.json")
    prov = {}
    if prov_path.is_file():
        import json
        prov = json.loads(prov_path.read_text(encoding="utf-8"))

    # Verify committed triggers
    for rel, exp_sha in prov.get("triggers", {}).items():
        fp = resolve_repo_path(rel)
        assert fp.is_file(), f"Missing trigger image: {fp}"
        got = sha256_file(fp)
        assert got == exp_sha, f"Trigger SHA-256 mismatch for {rel}: {got} != {exp_sha}"
        print(f"[OK] Trigger verified: {rel} ({got[:12]}...)")

    if "cifar10" in targets:
        cfg_p = args.config if (args.config and args.dataset == "cifar10") else "configs/cifar10_stegacl.yaml"
        cfg = load_yaml(resolve_repo_path(cfg_p))
        tr_img, tr_lbl, te_img, te_lbl = load_cifar10_arrays(data_root, download=args.download)
        tr_j = resolve_repo_path(cfg["assets"]["train_indices_json"])
        va_j = resolve_repo_path(cfg["assets"]["val_indices_json"])
        te_j = resolve_repo_path(cfg["assets"]["test_indices_json"])
        tr_idx, va_idx, te_idx = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, tr_j, va_j, te_j, seed=int(cfg["experiment"]["seed"])
        )
        for rel, exp_sha in prov.get("cifar10_splits", {}).items():
            fp = resolve_repo_path(rel)
            got = sha256_file(fp)
            assert got == exp_sha, f"Split SHA-256 mismatch for {rel}: {got} != {exp_sha}"
        report["datasets"]["cifar10"] = {
            "train_total": len(tr_img), "train_split": len(tr_idx),
            "val_split": len(va_idx), "test_split": len(te_idx),
            "test_used_for_selection": False,
        }
        print(f"[OK] CIFAR-10 ready: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    if "gtsrb" in targets:
        cfg_p = args.config if (args.config and args.dataset == "gtsrb") else "configs/gtsrb_stegacl.yaml"
        cfg = load_yaml(resolve_repo_path(cfg_p))
        if not is_gtsrb_ready(data_root):
            if args.download:
                download_gtsrb_archives(data_root)
            else:
                print(f"[WARN] GTSRB not found under {data_root / 'gtsrb'}. Pass --download to fetch official archives.")
                report["datasets"]["gtsrb"] = {"status": "missing_archives"}
                save_json(report, out_dir / "stage0_report.json")
                return
        sz = int(cfg["experiment"]["image_size"])
        tr_img, tr_lbl, tr_tracks = load_gtsrb_arrays(data_root, image_size=sz, split="train")
        te_img, te_lbl, _ = load_gtsrb_arrays(data_root, image_size=sz, split="test")
        tr_idx, va_idx = build_gtsrb_track_splits(
            tr_lbl, tr_tracks,
            resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]),
            seed=int(cfg["experiment"]["seed"]),
        )
        report["datasets"]["gtsrb"] = {
            "train_total": len(tr_img), "train_split": len(tr_idx),
            "val_split": len(va_idx), "test_split": len(te_img),
            "group_aware_by_track_id": True, "test_used_for_selection": False,
        }
        print(f"[OK] GTSRB ({sz}x{sz}) ready: train={len(tr_idx)}, val={len(va_idx)}, test={len(te_img)}")

    save_json(report, out_dir / "stage0_report.json")
    print(f"[DONE] Stage 0 report saved to {out_dir / 'stage0_report.json'}")


if __name__ == "__main__":
    main()

