#!/usr/bin/env python3
"""End-to-end automated smoke test chaining Stages 0 -> 6 on real CIFAR-10 and GTSRB (64x64, --noflip)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.datasets import is_gtsrb_ready


def _run(cmd: list[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {' '.join(cmd)}")


def _make_synthetic_gtsrb(root: Path, n_classes: int = 43, img_sz: int = 64) -> None:
    """Create a tiny valid ERDA-format GTSRB tree for offline 64x64 smoke testing."""
    rng = np.random.default_rng(42)
    base = root / "gtsrb"
    tr_root = base / "GTSRB" / "Training"
    te_root = base / "GTSRB" / "Final_Test" / "Images"
    te_root.mkdir(parents=True, exist_ok=True)
    for c in range(n_classes):
        cd = tr_root / f"{c:05d}"
        cd.mkdir(parents=True, exist_ok=True)
        for trk in range(2):
            for frm in range(3):
                arr = rng.integers(0, 256, size=(img_sz, img_sz, 3), dtype=np.uint8)
                Image.fromarray(arr).save(cd / f"{trk:05d}_{frm:05d}.ppm")
    csv_lines = ["Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId"]
    for i in range(n_classes * 2):
        cid = i % n_classes
        fname = f"{i:05d}.ppm"
        arr = rng.integers(0, 256, size=(img_sz, img_sz, 3), dtype=np.uint8)
        Image.fromarray(arr).save(te_root / fname)
        csv_lines.append(f"{fname};{img_sz};{img_sz};0;0;{img_sz};{img_sz};{cid}")
    (base / "GT-final_test.csv").write_text("\n".join(csv_lines) + "\n", encoding="utf-8")


def _assert_finite_csv(csv_path: Path, required_cols: list[str], allow_nan_cols: set[str] = set()) -> int:
    assert csv_path.is_file(), f"Missing CSV: {csv_path}"
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) > 0, f"Empty CSV: {csv_path}"
    for col in required_cols:
        assert col in rows[0], f"Missing column '{col}' in {csv_path}"
    for r in rows:
        for col in required_cols:
            if col in allow_nan_cols and r[col] in ("", "nan", "NaN", "None"):
                continue
            v = float(r[col])
            assert math.isfinite(v), f"Non-finite value for {col} in {csv_path}: {r[col]}"
    return len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Run full end-to-end StegaCL smoke test.")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--work-dir", default=str(REPO_ROOT / "outputs" / "_smoke_test"))
    p.add_argument("--skip-gtsrb", action="store_true")
    args = p.parse_args()

    py = sys.executable
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    # =========================================================================
    # 1. REAL CIFAR-10 END-TO-END (Stages 0 -> 6, all methods & both archs)
    # =========================================================================
    c_out = work / "cifar10"
    _run([py, "scripts/stage0_prepare_data.py", "--dataset", "cifar10", "--data-root", str(data_root), "--out-dir", str(c_out / "s0")])
    _run([py, "scripts/stage1_train_surrogate.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--out-dir", str(c_out / "s1"), "--smoke-test"])
    surr_c = str(c_out / "s1" / "best_val_surrogate.pth")
    _run([py, "scripts/stage2_spl_diagnostic.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--surrogate-ckpt", surr_c, "--out-dir", str(c_out / "s2"), "--smoke-test"])
    _run([py, "scripts/stage3_adapt_generator.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--surrogate-ckpt", surr_c, "--out-dir", str(c_out / "s3"), "--smoke-test"])
    ftl_c = str(c_out / "s3" / "best_val_adapted_ftl.pt")
    _run([py, "scripts/stage4_train_victims.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--surrogate-ckpt", surr_c, "--ftl-ckpt", ftl_c, "--methods", "stegacl,badnets_c,blended_c,lc_eps8", "--archs", "resnet18,vgg19_bn", "--rates", "0.02", "--eps-list", "0,4,8", "--out-dir", str(c_out / "s4"), "--smoke-test"])
    _run([py, "scripts/stage5_evaluate_oof.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--victims-dir", str(c_out / "s4"), "--out-dir", str(c_out / "s5"), "--smoke-test"])
    _run([py, "scripts/stage6_run_defenses.py", "--config", "configs/cifar10_stegacl.yaml", "--data-root", str(data_root), "--surrogate-ckpt", surr_c, "--victims-dir", str(c_out / "s4"), "--out-dir", str(c_out / "s6"), "--smoke-test"])

    n_oof = _assert_finite_csv(c_out / "s5" / "oof_results.csv", ["test_cda_pct", "test_tca_pct", "test_strict_asr_pct", "test_cover_psnr_db", "test_secret_rec_psnr_db"], allow_nan_cols={"test_secret_rec_psnr_db"})
    n_def = _assert_finite_csv(c_out / "s6" / "defense_summary.csv", ["strip_auroc", "nc_target_anomaly_index", "fp_50_plus_ft_asr", "spectral_auroc", "ac_silhouette"], allow_nan_cols={"spectral_auroc"})
    for sj_p in (c_out / "s4").glob("*/selection_summary.json"):
        sj = json.loads(sj_p.read_text(encoding="utf-8"))
        assert sj["clean_label_violations"] == 0, f"Label flip detected in {sj_p}"
        assert sj["test_used_for_selection"] is False, f"Test leakage flag in {sj_p}"
    print(f"[PASS] CIFAR-10 smoke test: {n_oof} OOF rows, {n_def} defense rows, 0 label flips, test_used=False")

    # =========================================================================
    # 2. GTSRB 64x64 --noflip END-TO-END (Real if present, else synthetic fixture)
    # =========================================================================
    if not args.skip_gtsrb:
        g_out = work / "gtsrb"
        with tempfile.TemporaryDirectory() as tmpdir:
            if is_gtsrb_ready(data_root):
                g_data = data_root
                g_mode = "real"
            else:
                g_data = Path(tmpdir)
                _make_synthetic_gtsrb(g_data)
                g_mode = "synthetic_64x64_fixture"
            print(f"\n[GTSRB Smoke Mode]: {g_mode} ({g_data})", flush=True)
            _run([py, "scripts/stage1_train_surrogate.py", "--config", "configs/gtsrb_stegacl.yaml", "--data-root", str(g_data), "--out-dir", str(g_out / "s1"), "--smoke-test"])
            surr_g = str(g_out / "s1" / "best_val_surrogate.pth")
            _run([py, "scripts/stage3_adapt_generator.py", "--config", "configs/gtsrb_stegacl.yaml", "--data-root", str(g_data), "--surrogate-ckpt", surr_g, "--out-dir", str(g_out / "s3"), "--smoke-test"])
            ftl_g = str(g_out / "s3" / "best_val_adapted_ftl.pt")
            _run([py, "scripts/stage4_train_victims.py", "--config", "configs/gtsrb_stegacl.yaml", "--data-root", str(g_data), "--surrogate-ckpt", surr_g, "--ftl-ckpt", ftl_g, "--methods", "stegacl", "--archs", "resnet18,vgg19_bn", "--rates", "0.35", "--eps-list", "0,4", "--out-dir", str(g_out / "s4"), "--smoke-test"])
            _run([py, "scripts/stage5_evaluate_oof.py", "--config", "configs/gtsrb_stegacl.yaml", "--data-root", str(g_data), "--victims-dir", str(g_out / "s4"), "--out-dir", str(g_out / "s5"), "--smoke-test"])
            _run([py, "scripts/stage6_run_defenses.py", "--config", "configs/gtsrb_stegacl.yaml", "--data-root", str(g_data), "--surrogate-ckpt", surr_g, "--victims-dir", str(g_out / "s4"), "--out-dir", str(g_out / "s6"), "--smoke-test"])
            ng_oof = _assert_finite_csv(g_out / "s5" / "oof_results.csv", ["test_cda_pct", "test_tca_pct", "test_strict_asr_pct", "test_cover_psnr_db"])
            ng_def = _assert_finite_csv(g_out / "s6" / "defense_summary.csv", ["strip_auroc", "nc_target_anomaly_index", "fp_50_plus_ft_asr", "ac_silhouette"])
            # Remove temporary GTSRB manifests created from synthetic fixture
            if g_mode != "real":
                for mf in ("manifests/gtsrb_train_indices.json", "manifests/gtsrb_val_indices.json"):
                    (REPO_ROOT / mf).unlink(missing_ok=True)
            print(f"[PASS] GTSRB ({g_mode}) smoke test: {ng_oof} OOF rows, {ng_def} defense rows")

    print("\n=== ALL SMOKE TESTS PASSED ===")


if __name__ == "__main__":
    main()

