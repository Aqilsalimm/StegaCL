#!/usr/bin/env python3
"""Stage 6: Classic 4-family backdoor defenses + preprocessing stress tests (converged last_ep default)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import apply_test_trigger, build_attack_bundle
from stegacl.datasets import (
    build_gtsrb_track_splits,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.defenses import (
    run_fine_pruning,
    run_neural_cleanse,
    run_preprocessing_defenses,
    run_spectral_and_ac,
    run_strip_defense,
)
from stegacl.models import FrozenSurrogateEnsemble, build_classifier, load_classifier_weights
from stegacl.utils import get_device, load_yaml, resolve_repo_path, save_csv, save_json, set_seed, sha256_file


_CKPT_MAP = {
    "last_ep": ("last_checkpoint.pth.tar", "last_checkpoint_sha256"),
    "best_val_cda": ("best_val_cda_checkpoint.pth.tar", "best_val_cda_checkpoint_sha256"),
    "best_val": ("best_validation_checkpoint.pth.tar", "selected_checkpoint_sha256"),
}


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 6: Run 4-family defenses + preprocessing stress tests.")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--victims-dir", required=True)
    p.add_argument("--ckpt-kind", choices=["last_ep", "best_val_cda", "best_val"], default="last_ep")
    p.add_argument("--skip-preprocessing", action="store_true")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    no_hflip = bool(cfg["experiment"].get("no_hflip", False))
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = get_device(True)

    dc = cfg["defenses"]
    pc = cfg.get("preprocessing_defenses", {})
    victims_dir = Path(args.victims_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage6_defenses")
    out_dir.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        tr_img, tr_lbl, te_img, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        _, va_idx, te_idx = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]), seed=seed,
        )
        va_img, va_lbl = tr_img[va_idx], tr_lbl[va_idx]
        te_img, te_lbl = te_img[te_idx], te_lbl[te_idx]
    else:
        tr_img, tr_lbl, tracks = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="train")
        _, va_idx = build_gtsrb_track_splits(
            tr_lbl, tracks, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), seed=seed,
        )
        va_img, va_lbl = tr_img[va_idx], tr_lbl[va_idx]
        te_img, te_lbl = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="test")[:2]

    if args.smoke_test:
        te_img, te_lbl = te_img[:128], te_lbl[:128]
        va_img, va_lbl = va_img[:128], va_lbl[:128]

    surr_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
    load_classifier_weights(surr_m, args.surrogate_ckpt, device)
    surrogate = FrozenSurrogateEnsemble([surr_m], dataset=ds, device=device)
    trig_path = resolve_repo_path(cfg["assets"]["trigger_image"])

    summaries = sorted(victims_dir.glob("*/selection_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No selection_summary.json found under {victims_dir}")

    ckpt_name, sha_key = _CKPT_MAP[args.ckpt_kind]
    rows: List[Dict[str, object]] = []
    preproc_rows: List[Dict[str, object]] = []
    fp_curves_all: List[Dict[str, object]] = []
    bundle_cache = {}
    for sf in summaries:
        sj = json.loads(sf.read_text(encoding="utf-8"))
        ml = str(sj["method"]).lower()
        if ml == "clean_0pct":
            continue
        run_dir = sf.parent
        arch, tgt_cls = str(sj["arch"]), int(sj["target_class"])
        key = (ml, sj.get("ftl_checkpoint"), sj.get("narcissus_delta_path"))
        if key not in bundle_cache:
            bundle_cache[key] = build_attack_bundle(
                method=ml, image_size=img_sz, device=device,
                ftl_ckpt_path=sj.get("ftl_checkpoint"), trigger_path=trig_path,
                baseline_cfg=cfg.get("baselines", {}).get(ml, {}),
                additive_delta_path=sj.get("narcissus_delta_path"),
            )
        bundle = bundle_cache[key]

        ckpt_p = run_dir / ckpt_name
        if not ckpt_p.is_file():
            continue
        if sha_key in sj and sj[sha_key]:
            assert sha256_file(ckpt_p) == sj[sha_key], f"SHA-256 mismatch for {ckpt_p}"
        model = build_classifier(arch, num_classes=num_cls, image_size=img_sz, device=device)
        load_classifier_weights(model, ckpt_p, device)
        model.eval()

        nt_mask = te_lbl != tgt_cls
        te_trig_nt = apply_test_trigger(te_img[nt_mask], bundle, mult=1.0)
        y_te_nt = te_lbl[nt_mask]

        strip_m = run_strip_defense(
            model, te_img, te_trig_nt, va_img, dataset=ds, device=device,
            n_samples=32 if args.smoke_test else int(dc["strip_n"]),
            k_overlays=8 if args.smoke_test else int(dc["strip_k"]), seed=seed,
        )
        nc_m = run_neural_cleanse(
            model, va_img, dataset=ds, device=device, target_class=tgt_cls, num_classes=num_cls,
            val_n=64 if args.smoke_test else int(dc["nc_val_n"]),
            epochs=1 if args.smoke_test else int(dc["nc_epochs"]),
            lr=float(dc["nc_lr"]), init_cost=float(dc["nc_init_cost"]),
            atk_succ_thr=float(dc["nc_atk_succ_threshold"]), seed=seed,
        )
        fp_m, curves = run_fine_pruning(
            model, va_img, va_lbl, te_img, te_lbl, te_trig_nt, y_te_nt,
            dataset=ds, device=device, target_class=tgt_cls, no_hflip=no_hflip,
            val_n=64 if args.smoke_test else int(dc["fp_val_n"]),
            ratios=[0.0, 0.5] if args.smoke_test else list(dc["fp_ratios"]),
            ft_ratio=float(dc["fp_ft_ratio"]),
            ft_epochs=1 if args.smoke_test else int(dc["fp_ft_epochs"]),
            ft_lr=float(dc["fp_ft_lr"]), seed=seed,
        )
        spec_m = run_spectral_and_ac(
            model, run_dir / "poison_manifest.csv", bundle, surrogate, tr_img,
            dataset=ds, device=device, target_class=tgt_cls,
            adv_eps_255=float(sj["adv_eps_255"]), adv_steps=int(sj["adv_steps"]),
            adv_step_size_255=float(sj["adv_step_size_255"]),
            spectral_mult=float(dc["spectral_multiplier"]), ac_pca_dims=int(dc["ac_pca_dims"]), seed=seed,
        )
        row = {
            "run_id": sj["run_id"], "dataset": ds, "checkpoint_kind": args.ckpt_kind,
            "method": ml, "arch": arch, "adv_eps_255": sj["adv_eps_255"],
            **strip_m, **nc_m, **fp_m, **spec_m,
        }
        rows.append(row)
        for c in curves:
            fp_curves_all.append({"run_id": sj["run_id"], "method": ml, "arch": arch, **c})

        if not args.skip_preprocessing:
            pm = run_preprocessing_defenses(
                model, te_img, te_lbl, te_trig_nt, y_te_nt, dataset=ds, device=device, target_class=tgt_cls,
                jpeg_qualities=pc.get("jpeg_qualities", [75, 50]),
                blur_sigma=float(pc.get("gaussian_blur_sigma", 0.5)),
                bit_depth=int(pc.get("bit_depth", 5)),
            )
            preproc_rows.append({"run_id": sj["run_id"], "dataset": ds, "checkpoint_kind": args.ckpt_kind, "method": ml, "arch": arch, **pm})

        print(
            f"[Stage6 DEF ({args.ckpt_kind})] {sj['run_id']} | STRIP={strip_m['strip_auroc']:.3f}(rev={strip_m['strip_entropy_reversed']}) "
            f"| NC_AI={nc_m['nc_target_anomaly_index']:.2f} | Spec2={spec_m['spectral_auroc_twosided']:.3f} | FP50+FT_ASR={fp_m['fp_50_plus_ft_asr']:.1f}%",
            flush=True,
        )

    save_csv(rows, out_dir / "defense_summary.csv")
    save_csv(fp_curves_all, out_dir / "fine_pruning_curves.csv")
    if not args.skip_preprocessing:
        save_csv(preproc_rows, out_dir / "preprocessing_defenses.csv")
    save_json({"dataset": ds, "checkpoint_kind": args.ckpt_kind, "results": rows, "preprocessing": preproc_rows}, out_dir / "defense_summary.json")
    print(f"[DONE] Stage 6 defense summary saved to {out_dir / 'defense_summary.csv'}")


if __name__ == "__main__":
    main()
