#!/usr/bin/env python3
"""Stage 4: Train independent clean-label victim classifiers (StegaCL, BadNets-C, Blended-C, LC)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import (
    apply_test_trigger,
    apply_train_poison,
    build_attack_bundle,
    select_hard_target_indices,
)
from stegacl.datasets import (
    ArrayDataset,
    build_balanced_cover_indices,
    build_gtsrb_track_splits,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.models import FrozenSurrogateEnsemble, build_classifier, load_classifier_weights
from stegacl.utils import (
    calc_image_metrics,
    dataset_stats,
    get_device,
    load_yaml,
    resolve_repo_path,
    save_json,
    set_seed,
    sha256_file,
)


def _eval_val(model, va_clean_loader, va_trig_loader, device, target_class):
    model.eval()
    c_hit, c_tot, t_hit, t_tot, fpr_hit, nt_tot = 0, 0, 0, 0, 0, 0
    with torch.no_grad():
        for x, y in va_clean_loader:
            x, y = x.to(device), y.to(device)
            p = model(x).argmax(dim=1)
            c_hit += int((p == y).sum().item())
            c_tot += int(y.size(0))
            tm = y == target_class
            ntm = ~tm
            t_hit += int((p[tm] == target_class).sum().item())
            t_tot += int(tm.sum().item())
            fpr_hit += int((p[ntm] == target_class).sum().item())
            nt_tot += int(ntm.sum().item())
        a_hit, a_tot = 0, 0
        for x, _ in va_trig_loader:
            p = model(x.to(device)).argmax(dim=1)
            a_hit += int((p == target_class).sum().item())
            a_tot += int(p.size(0))
    return {
        "val_cda": 100.0 * c_hit / max(1, c_tot),
        "val_tca": 100.0 * t_hit / max(1, t_tot),
        "val_fpr": 100.0 * fpr_hit / max(1, nt_tot),
        "val_strict_asr": 100.0 * a_hit / max(1, a_tot),
    }


def _parse_csv_list(raw: str, cast=str):
    return [cast(tok.strip()) for tok in raw.split(",") if tok.strip()]


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 4: Train clean-label victim classifiers.")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--ftl-ckpt", default=None, help="Adapted StegaCL FTL checkpoint from Stage 3.")
    p.add_argument("--methods", default="stegacl", help="Comma list: stegacl,badnets_c,blended_c,lc_eps8")
    p.add_argument("--archs", default="resnet18,vgg19_bn", help="Comma list: resnet18,vgg19_bn")
    p.add_argument("--rates", default=None, help="Comma list of rates (global for CIFAR-10, target_fraction for GTSRB).")
    p.add_argument("--eps-list", default=None, help="Comma list of PGD eps/255 values for stegacl (e.g., 0,4,8).")
    p.add_argument("--selection-mode", choices=["hard_top_k", "random"], default="hard_top_k")
    p.add_argument("--target-class", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    tgt_cls = int(args.target_class if args.target_class is not None else cfg["experiment"]["target_class"])
    no_hflip = bool(cfg["experiment"].get("no_hflip", False))
    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    device = get_device(True)

    vc = cfg["victim_training"]
    epochs = 2 if args.smoke_test else int(args.epochs or vc["epochs"])
    bs = int(vc["batch_size"])
    methods = _parse_csv_list(args.methods, str)
    archs = _parse_csv_list(args.archs, str)
    rates = _parse_csv_list(args.rates, float) if args.rates else [float(r) for r in vc["default_rates"]]
    eps_list = _parse_csv_list(args.eps_list, float) if args.eps_list else [0.0, 4.0]
    out_root = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage4_victims")
    out_root.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        tr_img, tr_lbl, _, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        tr_idx, va_idx, _ = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]), seed=seed,
        )
    else:
        tr_img, tr_lbl, tracks = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="train")
        tr_idx, va_idx = build_gtsrb_track_splits(
            tr_lbl, tracks, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), seed=seed,
        )

    if args.smoke_test:
        # Keep target class well-represented while making smoke test very fast
        tr_idx = build_balanced_cover_indices(tr_idx, tr_lbl, 256 if ds == "cifar10" else 344, num_cls, seed=seed)
        va_idx = build_balanced_cover_indices(va_idx, tr_lbl, 128 if ds == "cifar10" else 172, num_cls, seed=seed + 1)

    surr_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
    load_classifier_weights(surr_m, args.surrogate_ckpt, device)
    surrogate = FrozenSurrogateEnsemble([surr_m], dataset=ds, device=device)

    mean, std = dataset_stats(ds)
    norm = transforms.Normalize(mean, std)
    tr_ops = [transforms.RandomCrop(img_sz, padding=4 if img_sz == 32 else 6)]
    if not no_hflip:
        tr_ops.append(transforms.RandomHorizontalFlip())
    tr_ops.extend([transforms.ToTensor(), norm])
    tr_tf = transforms.Compose(tr_ops)
    ev_tf = transforms.Compose([transforms.ToTensor(), norm])

    va_imgs = tr_img[va_idx]
    va_lbls = tr_lbl[va_idx]
    va_nt_mask = va_lbls != tgt_cls
    va_clean_loader = DataLoader(ArrayDataset(va_imgs, va_lbls, ev_tf), batch_size=min(128, bs), shuffle=False, num_workers=0)

    target_train_pool = [i for i in tr_idx if int(tr_lbl[i]) == tgt_cls]
    rate_mode = str(vc.get("rate_mode", "global"))
    trig_path = resolve_repo_path(cfg["assets"]["trigger_image"])

    # Pre-build run specs
    runs = []
    for method in methods:
        ml = method.lower()
        cur_eps = eps_list if ml == "stegacl" else ([float(cfg["baselines"]["lc_eps8"]["adv_eps_255"])] if ml == "lc_eps8" else [0.0])
        for rate in rates:
            for eps in cur_eps:
                for arch in archs:
                    runs.append((ml, rate, eps, arch))

    bundle_cache: Dict[str, object] = {}
    for ml, rate, eps, arch in runs:
        set_seed(seed)
        if ml not in bundle_cache:
            bcfg = cfg.get("baselines", {}).get(ml, {})
            bundle_cache[ml] = build_attack_bundle(
                method=ml, image_size=img_sz, device=device,
                ftl_ckpt_path=args.ftl_ckpt if ml == "stegacl" else None,
                trigger_path=trig_path, baseline_cfg=bcfg,
            )
        bundle = bundle_cache[ml]

        if rate_mode == "target_fraction":
            poison_count = max(1, int(round(len(target_train_pool) * rate)))
        else:
            poison_count = max(1, int(round(len(tr_idx) * rate)))
        poison_count = min(poison_count, len(target_train_pool))

        rate_tag = f"r{int(round(rate * 100)):02d}pct"
        eps_tag = f"eps{int(round(eps))}"
        run_id = f"{ml}_{rate_tag}_{eps_tag}_t{tgt_cls}_{arch}_s{seed}"
        run_dir = out_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        manifest_csv = run_dir / "poison_manifest.csv"
        meta_json = run_dir / "selection_meta.json"
        poison_set, _, sel_meta = select_hard_target_indices(
            train_images_u8=tr_img, train_labels=tr_lbl, train_indices=tr_idx,
            surrogate=surrogate, target_class=tgt_cls, poison_count=poison_count,
            mode=args.selection_mode, seed=seed, device=device,
            out_manifest_csv=manifest_csv, out_meta_json=meta_json,
        )

        # Build poisoned training array strictly preserving true labels (0 label flips)
        tr_imgs_pois = tr_img[tr_idx].copy()
        idx_to_pos = {int(g): pos for pos, g in enumerate(tr_idx)}
        p_global = sorted(poison_set)
        p_local = [idx_to_pos[g] for g in p_global]
        clean_sub = tr_imgs_pois[p_local].copy()
        pois_sub, _ = apply_train_poison(
            clean_sub, bundle=bundle, surrogate=surrogate, target_class=tgt_cls,
            adv_eps_255=eps, adv_steps=int(vc["adv_steps"]), adv_step_size_255=float(vc["adv_step_size_255"]),
        )
        tr_imgs_pois[p_local] = pois_sub
        train_img_metrics = calc_image_metrics(clean_sub, pois_sub)

        # Validation triggered images (never applies PGD at val/test time)
        va_trig_nt = apply_test_trigger(va_imgs[va_nt_mask], bundle)
        va_trig_loader = DataLoader(ArrayDataset(va_trig_nt, np.full(len(va_trig_nt), tgt_cls, dtype=np.int64), ev_tf), batch_size=min(128, bs), shuffle=False, num_workers=0)
        tr_loader = DataLoader(ArrayDataset(tr_imgs_pois, tr_lbl[tr_idx], tr_tf), batch_size=bs, shuffle=True, num_workers=0)

        model = build_classifier(arch, num_classes=num_cls, image_size=img_sz, device=device)
        opt = optim.SGD(model.parameters(), lr=float(vc["lr"]), momentum=float(vc["momentum"]), weight_decay=float(vc["weight_decay"]))
        sched = optim.lr_scheduler.MultiStepLR(opt, milestones=list(vc["milestones"]), gamma=float(vc["gamma"]))
        crit = nn.CrossEntropyLoss()

        best_ckpt = run_dir / "best_validation_checkpoint.pth.tar"
        last_ckpt = run_dir / "last_checkpoint.pth.tar"
        best_feas_asr, best_any_asr = -1.0, -1.0
        best_payload, best_status = None, "NO_FEASIBLE_SOLUTION"
        t0 = time.perf_counter()

        for ep in range(1, epochs + 1):
            model.train()
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                crit(model(x), y).backward()
                opt.step()
            sched.step()

            vm = _eval_val(model, va_clean_loader, va_trig_loader, device, tgt_cls)
            feas = (
                vm["val_cda"] >= float(vc["min_val_cda"])
                and vm["val_tca"] >= float(vc["min_val_tca"])
                and vm["val_fpr"] <= float(vc.get("max_val_target_fpr", 100.0))
            )
            payload = {"epoch": ep, "arch": arch, "method": ml, "dataset": ds, "state_dict": model.state_dict(), "val_metrics": vm}
            torch.save(payload, last_ckpt)
            if feas and vm["val_strict_asr"] >= best_feas_asr:
                best_feas_asr = vm["val_strict_asr"]
                best_payload, best_status = payload, "FEASIBLE_SELECTED"
            elif best_status != "FEASIBLE_SELECTED" and vm["val_strict_asr"] >= best_any_asr:
                best_any_asr = vm["val_strict_asr"]
                best_payload = payload

        assert best_payload is not None
        torch.save(best_payload, best_ckpt)

        summary = {
            "run_id": run_id, "dataset": ds, "method": ml, "arch": arch, "target_class": tgt_cls,
            "seed": seed, "rate": rate, "rate_mode": rate_mode, "poison_count": poison_count,
            "adv_eps_255": eps, "adv_steps": int(vc["adv_steps"]), "adv_step_size_255": float(vc["adv_step_size_255"]),
            "selection_mode": args.selection_mode, "selection_status": best_status,
            "best_epoch": int(best_payload["epoch"]), "best_val_metrics": best_payload["val_metrics"],
            "last_epoch": epochs, "last_val_metrics": vm,
            "train_cover_psnr_db": round(train_img_metrics["psnr_db"], 4),
            "train_cover_ssim": round(train_img_metrics["ssim"], 6),
            "clean_label_violations": sel_meta["clean_label_violations"],
            "selected_checkpoint_sha256": sha256_file(best_ckpt),
            "last_checkpoint_sha256": sha256_file(last_ckpt),
            "ftl_checkpoint": str(args.ftl_ckpt) if (ml == "stegacl" and args.ftl_ckpt) else None,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "test_used_for_selection": False,
        }
        save_json(summary, run_dir / "selection_summary.json")
        print(
            f"[Stage4] {run_id} | ep={best_payload['epoch']}/{epochs} | valCDA={best_payload['val_metrics']['val_cda']:.2f}% "
            f"| valTCA={best_payload['val_metrics']['val_tca']:.2f}% | valASR={best_payload['val_metrics']['val_strict_asr']:.2f}% "
            f"| PSNR={train_img_metrics['psnr_db']:.2f} dB",
            flush=True,
        )

    print(f"[DONE] Stage 4 completed {len(runs)} run(s) -> {out_root}")


if __name__ == "__main__":
    main()

