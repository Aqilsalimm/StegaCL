#!/usr/bin/env python3
"""Stage 7 (EXP13 Tracks 2 & 3): INN ablations, Linf<=16, JPEG-EoT, disjoint 2-fold surrogate, & DenseNet-121 transfer."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import (
    apply_test_trigger,
    audit_eq15_manifest,
    build_attack_bundle,
    harden_target_covers_pgd,
    recover_trigger_u8_batch,
    select_hard_target_indices,
)
from stegacl.datasets import (
    ArrayDataset,
    build_balanced_cover_indices,
    load_cifar10_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.defenses import run_preprocessing_defenses
from stegacl.models import FrozenSurrogateEnsemble, build_classifier, load_classifier_weights
from stegacl.utils import (
    calc_image_metrics,
    dataset_stats,
    get_device,
    load_yaml,
    resolve_repo_path,
    save_csv,
    save_json,
    set_seed,
    sha256_file,
)


def _run_py(cmd: List[str]) -> None:
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT))
    if res.returncode != 0:
        raise RuntimeError(f"Subprocess failed (rc={res.returncode}): {' '.join(cmd)}")


def _stratified_2fold(indices: List[int], labels: np.ndarray, seed: int = 42) -> tuple[List[int], List[int]]:
    rng = np.random.default_rng(seed)
    fa, fb = [], []
    by_c: Dict[int, List[int]] = {}
    for i in indices:
        by_c.setdefault(int(labels[i]), []).append(int(i))
    for c in sorted(by_c):
        arr = np.array(by_c[c])
        rng.shuffle(arr)
        mid = len(arr) // 2
        fa.extend(arr[:mid].tolist())
        fb.extend(arr[mid:].tolist())
    return sorted(fa), sorted(fb)


def _score_targets(surrogate, imgs_u8, ids, target_class, device) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    surrogate.eval()
    with torch.no_grad():
        for s in range(0, len(ids), 256):
            sub = ids[s:s + 256]
            x = torch.from_numpy(imgs_u8[sub].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
            lg = surrogate(x)
            y = torch.full((len(sub),), target_class, dtype=torch.long, device=device)
            ce = F.cross_entropy(lg, y, reduction="none")
            mk = torch.ones_like(lg, dtype=torch.bool)
            mk[:, target_class] = False
            mg = lg[:, target_class] - lg.masked_fill(~mk, -1e9).max(dim=1).values
            for idx, lv, mv in zip(sub, ce.cpu().tolist(), mg.cpu().tolist()):
                out[int(idx)] = {"loss": float(lv), "margin": float(mv)}
    return out


def _train_quick_victim(arch, x_tr, y_tr, x_va, y_va, epochs, bs, lr, milestones, seed, device, out_ckpt: Path, num_classes=10, ds="cifar10"):
    set_seed(seed)
    mean, std = dataset_stats(ds)
    norm = transforms.Normalize(mean, std)
    tr_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    ev_tf = transforms.Compose([transforms.ToTensor(), norm])
    tr_ld = DataLoader(ArrayDataset(x_tr, y_tr, tr_tf), batch_size=min(bs, len(x_tr)), shuffle=True, num_workers=0)
    va_ld = DataLoader(ArrayDataset(x_va, y_va, ev_tf), batch_size=min(128, len(x_va)), shuffle=False, num_workers=0)
    model = build_classifier(arch, num_classes=num_classes, image_size=32, device=device)
    opt = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1)
    crit = nn.CrossEntropyLoss()
    best_cda, best_sd = -1.0, None
    for _ in range(epochs):
        model.train()
        for x, y in tr_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        sched.step()
        model.eval()
        hit, tot = 0, 0
        with torch.no_grad():
            for x, y in va_ld:
                x, y = x.to(device), y.to(device)
                hit += int((model(x).argmax(dim=1) == y).sum().item())
                tot += int(y.size(0))
        cda = 100.0 * hit / max(1, tot)
        if cda >= best_cda:
            best_cda = cda
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "epoch": epochs}, out_ckpt)
    best_p = out_ckpt.parent / "best_val_cda_checkpoint.pth.tar"
    torch.save({"state_dict": best_sd, "arch": arch}, best_p)
    return model.eval()


def _eval_pair(model, x_te, y_te, x_te_trig, tgt_cls, device, ds="cifar10", c0_tar: Optional[float] = None):
    mean, std = dataset_stats(ds)
    ev_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    cl_ld = DataLoader(ArrayDataset(x_te, y_te, ev_tf), batch_size=128, shuffle=False, num_workers=0)
    tr_ld = DataLoader(ArrayDataset(x_te_trig, np.full(len(x_te_trig), tgt_cls, dtype=np.int64), ev_tf), batch_size=128, shuffle=False, num_workers=0)
    model.eval()
    c_hit = t_hit = t_tot = a_hit = 0
    with torch.no_grad():
        for x, y in cl_ld:
            x, y = x.to(device), y.to(device)
            p = model(x).argmax(dim=1)
            c_hit += int((p == y).sum().item())
            tm = y == tgt_cls
            t_hit += int((p[tm] == tgt_cls).sum().item())
            t_tot += int(tm.sum().item())
        for x, _ in tr_ld:
            a_hit += int((model(x.to(device)).argmax(dim=1) == tgt_cls).sum().item())
    asr = round(100.0 * a_hit / max(1, len(x_te_trig)), 4)
    return {
        "test_cda_pct": round(100.0 * c_hit / max(1, len(y_te)), 4),
        "test_tca_pct": round(100.0 * t_hit / max(1, t_tot), 4),
        "test_strict_asr_pct": asr,
        "tar_clean0_pct": round(c0_tar, 4) if c0_tar is not None else None,
        "backdoor_lift_pp": round(asr - c0_tar, 4) if c0_tar is not None else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 7: EXP13 rebuttal Tracks 2 & 3 (disjoint, DenseNet-121, INN ablations).")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--ftl-ckpt", required=True, help="Stage 3 adapted StegaCL INN-FTL checkpoint.")
    p.add_argument("--track", choices=["disjoint", "crossfam", "inn_ablations", "all"], default="all")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    tgt_cls = int(cfg["experiment"]["target_class"])
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = get_device(True)

    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage7_rebuttal")
    out_dir.mkdir(parents=True, exist_ok=True)

    tr_img, tr_lbl, te_img, te_lbl = load_cifar10_arrays(args.data_root, download=False)
    tr_idx, va_idx, te_idx = load_or_create_cifar10_splits(
        tr_lbl, te_lbl, resolve_repo_path(cfg["assets"]["train_indices_json"]),
        resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]), seed=seed,
    )
    if args.smoke_test:
        tr_idx = build_balanced_cover_indices(tr_idx, tr_lbl, 260, 10, seed=seed)
        va_idx = build_balanced_cover_indices(va_idx, tr_lbl, 100, 10, seed=seed + 1)
        te_idx = te_idx[:128]
        p_cnt, s_ep, v_ep, bs = 12, 1, 1, 64
        archs_main = ["resnet18"]
    else:
        p_cnt = int(round(len(tr_idx) * 0.02))
        s_ep = int(cfg.get("disjoint_surrogate", {}).get("epochs", 200))
        v_ep = int(cfg["training_epochs"] if "training_epochs" in cfg else cfg["victim_training"]["epochs"])
        bs = int(cfg["victim_training"]["batch_size"])
        archs_main = ["resnet18", "vgg19_bn"]

    x_va, y_va = tr_img[va_idx], tr_lbl[va_idx]
    x_te, y_te = te_img[te_idx], te_lbl[te_idx]
    nt_te = y_te != tgt_cls
    tr_pos = {g: k for k, g in enumerate(tr_idx)}
    trig_p = resolve_repo_path(cfg["assets"]["trigger_image"])
    vc = cfg["victim_training"]
    ms_v = list(vc["milestones"])
    ms_s = list(cfg.get("disjoint_surrogate", {}).get("milestones", [100, 150]))
    py = sys.executable
    summary_rows: List[Dict[str, object]] = []

    # Shared clean 0% controls for Backdoor Lift computation
    c0_models: Dict[str, nn.Module] = {}
    for arch in archs_main:
        c0_ckpt = out_dir / "clean0_controls" / f"clean_0pct_{arch}" / "last_checkpoint.pth.tar"
        c0_models[arch] = _train_quick_victim(arch, tr_img[tr_idx], tr_lbl[tr_idx], x_va, y_va, v_ep, bs, float(vc["lr"]), ms_v, seed, device, c0_ckpt)

    # 1. Track 3-A: Strictly disjoint 2-fold out-of-sample surrogate
    if args.track in ("disjoint", "all"):
        d_dir = out_dir / "disjoint_2fold"
        d_dir.mkdir(parents=True, exist_ok=True)
        fold_a, fold_b = _stratified_2fold(tr_idx, tr_lbl, seed=seed)
        assert set(fold_a).isdisjoint(set(fold_b))
        fa_json, fb_json = d_dir / "foldA_indices.json", d_dir / "foldB_indices.json"
        save_json(fold_a, fa_json)
        save_json(fold_b, fb_json)

        ma = _train_quick_victim("vgg19_bn", tr_img[fold_a], tr_lbl[fold_a], x_va, y_va, s_ep, bs, 0.1, ms_s, 101, device, d_dir / "phi_A" / "last_checkpoint.pth.tar")
        mb = _train_quick_victim("vgg19_bn", tr_img[fold_b], tr_lbl[fold_b], x_va, y_va, s_ep, bs, 0.1, ms_s, 202, device, d_dir / "phi_B" / "last_checkpoint.pth.tar")
        sur_a = FrozenSurrogateEnsemble([ma], dataset=ds, device=device)
        sur_b = FrozenSurrogateEnsemble([mb], dataset=ds, device=device)

        sc_a = _score_targets(sur_b, tr_img, [i for i in fold_a if int(tr_lbl[i]) == tgt_cls], tgt_cls, device)
        sc_b = _score_targets(sur_a, tr_img, [i for i in fold_b if int(tr_lbl[i]) == tgt_cls], tgt_cls, device)
        oos = {**sc_a, **sc_b}
        ranked = sorted(oos.keys(), key=lambda i: (-oos[i]["loss"], oos[i]["margin"], i))
        chosen = ranked[:p_cnt]
        p_ls = [oos[i]["loss"] for i in chosen]
        r_ls = [oos[i]["loss"] for i in ranked[p_cnt:]]
        eq15 = {
            "fold_a_n": len(fold_a), "fold_b_n": len(fold_b),
            "n_target_total": len(ranked), "poison_count": len(chosen),
            "oos_poison_loss_mean": round(float(np.mean(p_ls)), 6),
            "oos_poison_loss_median": round(float(np.median(p_ls)), 6),
            "oos_poison_loss_max": round(float(np.max(p_ls)), 6),
            "oos_reserve_loss_mean": round(float(np.mean(r_ls)), 6),
            "oos_reserve_loss_median": round(float(np.median(r_ls)), 6),
            "oos_poison_gt_0p01": int(sum(1 for v in p_ls if v > 0.01)),
            "clean_label_violations": 0,
        }
        save_json(eq15, d_dir / "eq15_disjoint_audit.json")

        s3_cmd = [
            py, "scripts/stage3_adapt_generator.py", "--config", args.config, "--data-root", args.data_root,
            "--surrogate-ckpt", str(d_dir / "phi_A" / "best_val_cda_checkpoint.pth.tar"),
            "--mode", "inn_b3", "--train-indices-json", str(fa_json), "--out-dir", str(d_dir / "s3_disjoint"),
        ] + (["--smoke-test"] if args.smoke_test else [])
        _run_py(s3_cmd)
        bundle_dj = build_attack_bundle("stegacl", 32, device, ftl_ckpt_path=d_dir / "s3_disjoint" / "best_val_adapted_ftl.pt", trigger_path=trig_p)
        x_tr_dj = tr_img[tr_idx].copy()
        p_dj = apply_test_trigger(tr_img[chosen], bundle_dj)
        for ki, di in enumerate(chosen):
            x_tr_dj[tr_pos[di]] = p_dj[ki]
        x_te_dj = apply_test_trigger(x_te[nt_te], bundle_dj)
        for arch in archs_main:
            vm = _train_quick_victim(arch, x_tr_dj, tr_lbl[tr_idx], x_va, y_va, v_ep, bs, float(vc["lr"]), ms_v, seed, device, d_dir / f"victim_{arch}" / "last_checkpoint.pth.tar")
            c0_tar = _eval_pair(c0_models[arch], x_te, y_te, x_te_dj, tgt_cls, device)["test_strict_asr_pct"]
            res = _eval_pair(vm, x_te, y_te, x_te_dj, tgt_cls, device, c0_tar=c0_tar)
            summary_rows.append({"track": "disjoint_2fold", "variant": "stegacl_disjoint_eps0", "arch": arch, "secret_psnr_db": None, **res})

    # 2. Track 3-B: Cross-family transfer to DenseNet-121
    if args.track in ("crossfam", "all"):
        cf_dir = out_dir / "crossfam_densenet121"
        cf_dir.mkdir(parents=True, exist_ok=True)
        sur_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=10, image_size=32, device=device)
        load_classifier_weights(sur_m, args.surrogate_ckpt, device)
        sur_full = FrozenSurrogateEnsemble([sur_m], dataset=ds, device=device)
        chosen_std, _, _ = select_hard_target_indices(tr_img, tr_lbl, tr_idx, sur_full, tgt_cls, p_cnt, device=device)
        chosen_sorted = sorted(chosen_std)
        bundle_b3 = build_attack_bundle("stegacl", 32, device, ftl_ckpt_path=args.ftl_ckpt, trigger_path=trig_p)
        x_te_b3 = apply_test_trigger(x_te[nt_te], bundle_b3)

        c0_dn = _train_quick_victim("densenet121", tr_img[tr_idx], tr_lbl[tr_idx], x_va, y_va, v_ep, bs, float(vc["lr"]), ms_v, seed, device, cf_dir / "clean_0pct" / "last_checkpoint.pth.tar")
        c0_dn_tar = _eval_pair(c0_dn, x_te, y_te, x_te_b3, tgt_cls, device)["test_strict_asr_pct"]
        for eps in (0.0, 8.0):
            x_tr_f = tr_img[tr_idx].copy()
            hard_sub = harden_target_covers_pgd(tr_img[chosen_sorted], sur_full, tgt_cls, eps_255=eps, steps=10, step_size_255=1.0, device=device)
            p_sub = apply_test_trigger(hard_sub, bundle_b3)
            for ki, di in enumerate(chosen_sorted):
                x_tr_f[tr_pos[di]] = p_sub[ki]
            vm = _train_quick_victim("densenet121", x_tr_f, tr_lbl[tr_idx], x_va, y_va, v_ep, bs, float(vc["lr"]), ms_v, seed, device, cf_dir / f"stegacl_eps{int(eps)}" / "last_checkpoint.pth.tar")
            res = _eval_pair(vm, x_te, y_te, x_te_b3, tgt_cls, device, c0_tar=c0_dn_tar)
            summary_rows.append({"track": "crossfam", "variant": f"densenet121_eps{int(eps)}", "arch": "densenet121", "secret_psnr_db": None, **res})

    # 3. Track 2: INN necessity (lambda_r=0, Non-Inv U-Net), Linf<=16, & JPEG-EoT
    if args.track in ("inn_ablations", "all"):
        ab_dir = out_dir / "inn_ablations"
        ab_dir.mkdir(parents=True, exist_ok=True)
        sur_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=10, image_size=32, device=device)
        load_classifier_weights(sur_m, args.surrogate_ckpt, device)
        sur_full = FrozenSurrogateEnsemble([sur_m], dataset=ds, device=device)
        chosen_std, _, _ = select_hard_target_indices(tr_img, tr_lbl, tr_idx, sur_full, tgt_cls, p_cnt, device=device, out_manifest_csv=ab_dir / "shared_manifest.csv")
        chosen_sorted = sorted(chosen_std)
        eq15_std = audit_eq15_manifest(ab_dir / "shared_manifest.csv")
        save_json(eq15_std, ab_dir / "eq15_insample_audit.json")

        for mode in ("inn_lambda_r0", "noninv_unet", "inn_linf16", "inn_jpeg_eot"):
            s3_out = ab_dir / f"s3_{mode}"
            s3_cmd = [
                py, "scripts/stage3_adapt_generator.py", "--config", args.config, "--data-root", args.data_root,
                "--surrogate-ckpt", args.surrogate_ckpt, "--mode", mode, "--out-dir", str(s3_out),
            ]
            if args.smoke_test:
                s3_cmd.extend(["--smoke-test", "--lambda-lpips", "0.0"])
            _run_py(s3_cmd)
            ck_p = s3_out / "best_val_adapted_ftl.pt"
            b_method = "noninv_unet" if mode == "noninv_unet" else "stegacl"
            bundle = build_attack_bundle(b_method, 32, device, ftl_ckpt_path=ck_p, trigger_path=trig_p)
            p_sub = apply_test_trigger(tr_img[chosen_sorted], bundle)
            max_linf = int(np.max(np.abs(p_sub.astype(np.int16) - tr_img[chosen_sorted].astype(np.int16))))
            if mode == "inn_linf16":
                assert max_linf <= 16, f"Linf<=16 violated: max_linf={max_linf}"
            cov_m = calc_image_metrics(tr_img[chosen_sorted], p_sub)
            sec_psnr = None
            if b_method == "stegacl" and bundle.trigger_u8 is not None and bundle.net is not None:
                rec_u8 = recover_trigger_u8_batch(p_sub[:min(200, len(p_sub))], bundle)
                ref_u8 = np.repeat(bundle.trigger_u8[None, :, :, :], len(rec_u8), axis=0)
                sec_psnr = round(calc_image_metrics(ref_u8, rec_u8)["psnr_db"], 4)

            x_tr_ab = tr_img[tr_idx].copy()
            for ki, di in enumerate(chosen_sorted):
                x_tr_ab[tr_pos[di]] = p_sub[ki]
            x_te_ab = apply_test_trigger(x_te[nt_te], bundle)
            for arch in archs_main:
                vm = _train_quick_victim(arch, x_tr_ab, tr_lbl[tr_idx], x_va, y_va, v_ep, bs, float(vc["lr"]), ms_v, seed, device, ab_dir / f"{mode}_{arch}" / "last_checkpoint.pth.tar")
                c0_tar = _eval_pair(c0_models[arch], x_te, y_te, x_te_ab, tgt_cls, device)["test_strict_asr_pct"]
                res = _eval_pair(vm, x_te, y_te, x_te_ab, tgt_cls, device, c0_tar=c0_tar)
                extra: Dict[str, object] = {}
                if mode == "inn_jpeg_eot":
                    pm = run_preprocessing_defenses(vm, x_te, y_te, x_te_ab, y_te[nt_te], ds, device, target_class=tgt_cls)
                    extra["jpeg75_asr"] = pm["jpeg75_asr"]
                    extra["jpeg50_asr"] = pm["jpeg50_asr"]
                summary_rows.append({
                    "track": "inn_ablations", "variant": mode, "arch": arch,
                    "train_psnr_db": round(cov_m["psnr_db"], 4), "train_linf_max": max_linf,
                    "secret_psnr_db": sec_psnr, **res, **extra,
                })

    save_csv(summary_rows, out_dir / "stage7_rebuttal_summary.csv")
    save_json({"track": args.track, "test_used_for_selection": False, "rows": summary_rows}, out_dir / "stage7_rebuttal_summary.json")
    print(f"[DONE] Stage 7 ({args.track}) saved {len(summary_rows)} rows -> {out_dir / 'stage7_rebuttal_summary.csv'}")


if __name__ == "__main__":
    main()

