#!/usr/bin/env python3
"""Stage 3: StegaCL offline generator + learnable trigger adaptation (INN-FTL, ablations, & Non-Inv U-Net)."""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import load_trigger_u8
from stegacl.datasets import (
    CoverArrayDataset,
    build_balanced_cover_indices,
    build_gtsrb_track_splits,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.hinet import load_hinet_checkpoint
from stegacl.models import FrozenSurrogateEnsemble, NonInvStegoUNet, build_classifier, count_params, load_classifier_weights
from stegacl.objectives import (
    DiffJPEGProxy,
    DifferentiableSSIMLoss,
    LearnableTrigger,
    StegaCLAdaptationLoss,
    data_transform,
    sample_ftl_transform,
    ste_linf_project,
    ste_quantize_uint8,
)
from stegacl.utils import (
    calc_image_metrics,
    get_device,
    load_yaml,
    resolve_repo_path,
    save_csv,
    save_json,
    set_seed,
    sha256_file,
)


def _validate_inn(net, dwt, iwt, trig_t, val_loader, surrogate, target_class, cfg_ftl, device, linf_bound: Optional[float] = None) -> Dict[str, float]:
    net.eval()
    img_sz = int(cfg_ftl["cropsize"])
    shrink = int(cfg_ftl["shrink_size"])
    c_off = (img_sz - shrink) // 2
    cov_u8_all, st_u8_all, sec_u8_all, rec_u8_all = [], [], [], []
    surr_hits, surr_tot = 0, 0
    with torch.no_grad():
        for covers in val_loader:
            covers = covers.to(device)
            b = covers.size(0)
            sec = trig_t.unsqueeze(0).repeat(b, 1, 1, 1)
            out = net(torch.cat([dwt(covers), dwt(sec)], dim=1))
            steg_dwt, out_z = out.narrow(1, 0, 12), out.narrow(1, 12, out.shape[1] - 12)
            steg = iwt(steg_dwt).clamp(0.0, 1.0)
            if linf_bound is not None:
                eps = float(linf_bound) / 255.0
                steg = (covers + (steg - covers).clamp(-eps, eps)).clamp(0.0, 1.0)
            st_q = torch.round(steg * 255.0) / 255.0
            surr_hits += int((surrogate(st_q).argmax(dim=1) == target_class).sum().item())
            surr_tot += b
            st_sp = data_transform(steg, "sp", {"sp": [c_off, c_off]}, img_sz, shrink, shrink)
            sec_sp = data_transform(sec, "sp", {"sp": [c_off, c_off]}, img_sz, shrink, shrink)
            rev = net(torch.cat([dwt(st_sp), torch.randn_like(out_z)], dim=1), rev=True)
            rec = iwt(rev.narrow(1, 12, rev.shape[1] - 12)).clamp(0.0, 1.0)
            cov_u8_all.append((covers.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            st_u8_all.append((st_q.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            sec_u8_all.append((sec_sp.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            rec_u8_all.append((rec.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    cm = calc_image_metrics(np.concatenate(cov_u8_all), np.concatenate(st_u8_all))
    rm = calc_image_metrics(np.concatenate(sec_u8_all), np.concatenate(rec_u8_all))
    return {
        "val_cover_psnr_db": round(cm["psnr_db"], 4),
        "val_cover_ssim": round(cm["ssim"], 6),
        "val_cover_linf_max": round(cm["linf_255"], 2),
        "val_secret_psnr_sp_db": round(rm["psnr_db"], 4),
        "val_surr_asr_pct": round(100.0 * surr_hits / max(1, surr_tot), 4),
    }


def _validate_noninv(unet, trig_t, val_loader, surrogate, target_class, device) -> Dict[str, float]:
    unet.eval()
    cov_u8_all, st_u8_all = [], []
    surr_hits, surr_tot = 0, 0
    with torch.no_grad():
        for covers in val_loader:
            covers = covers.to(device)
            b = covers.size(0)
            sec = trig_t.unsqueeze(0).repeat(b, 1, 1, 1)
            st_q = torch.round(unet(covers, sec).clamp(0.0, 1.0) * 255.0) / 255.0
            surr_hits += int((surrogate(st_q).argmax(dim=1) == target_class).sum().item())
            surr_tot += b
            cov_u8_all.append((covers.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
            st_u8_all.append((st_q.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    cm = calc_image_metrics(np.concatenate(cov_u8_all), np.concatenate(st_u8_all))
    return {
        "val_cover_psnr_db": round(cm["psnr_db"], 4),
        "val_cover_ssim": round(cm["ssim"], 6),
        "val_cover_linf_max": round(cm["linf_255"], 2),
        "val_secret_psnr_sp_db": float("nan"),
        "val_surr_asr_pct": round(100.0 * surr_hits / max(1, surr_tot), 4),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3: Adapt HiNet INN-FTL or Non-Inv U-Net generator.")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--init-ftl", default=None, help="Optional SDriBA FTL warm-start checkpoint.")
    p.add_argument(
        "--mode",
        choices=["inn_b3", "inn_lambda_r0", "inn_linf16", "inn_jpeg_eot", "noninv_unet", "cssba_noninv"],
        default="inn_b3",
        help="Generator mode (default: inn_b3 = full StegaCL).",
    )
    p.add_argument("--lambda-lpips", type=float, default=None, help="Optional LPIPS penalty weight (default 1.0 for inn_linf16).")
    p.add_argument("--train-indices-json", default=None, help="Optional override train indices JSON (e.g., disjoint Fold A).")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fixed-trigger", action="store_true", help="Ablation: disable Eq. (13) learnable trigger.")
    p.add_argument("--no-eot", action="store_true", help="Ablation: disable Eq. (9) paired EoT.")
    p.add_argument("--no-cons", action="store_true", help="Ablation: set lambda_cons = 0 (Eq. 7).")
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    tgt_cls = int(cfg["experiment"]["target_class"])
    seed = int(args.seed if args.seed is not None else cfg["experiment"]["seed"])
    set_seed(seed)
    rng = random.Random(seed)
    device = get_device(True)

    fc = dict(cfg["ftl_adaptation"])
    mode = str(args.mode)
    is_inn = mode in ("inn_b3", "inn_lambda_r0", "inn_linf16", "inn_jpeg_eot")
    is_cssba = mode == "cssba_noninv"
    linf_bound: Optional[float] = 16.0 if mode == "inn_linf16" else None
    lam_rec = 0.0 if mode == "inn_lambda_r0" else float(fc["lambda_rec"])
    lam_lpips = float(args.lambda_lpips) if args.lambda_lpips is not None else (1.0 if mode == "inn_linf16" else 0.0)
    jpeg_proxy = DiffJPEGProxy().to(device) if mode == "inn_jpeg_eot" else None
    jpeg_prob = 0.5 if mode == "inn_jpeg_eot" else 0.0

    epochs = 2 if args.smoke_test else int(args.epochs or fc["epochs"])
    bs = int(fc["batch_size"])
    cov_n = 64 if args.smoke_test else int(fc["cover_subset_size"])
    val_n = 32 if args.smoke_test else int(fc["val_subset_size"])
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage3_adapted_ftl")
    out_dir.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        tr_img, tr_lbl, _, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        tr_json = resolve_repo_path(args.train_indices_json) if args.train_indices_json else resolve_repo_path(cfg["assets"]["train_indices_json"])
        tr_idx, va_idx, _ = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, tr_json,
            resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]), seed=seed,
        )
    else:
        tr_img, tr_lbl, tracks = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="train")
        tr_json = resolve_repo_path(args.train_indices_json) if args.train_indices_json else resolve_repo_path(cfg["assets"]["train_indices_json"])
        tr_idx, va_idx = build_gtsrb_track_splits(
            tr_lbl, tracks, tr_json,
            resolve_repo_path(cfg["assets"]["val_indices_json"]), seed=seed,
        )

    cov_ids = build_balanced_cover_indices(tr_idx, tr_lbl, cov_n, num_cls, seed=seed)
    val_ids = build_balanced_cover_indices(va_idx, tr_lbl, val_n, num_cls, seed=seed + 1)
    tr_loader = DataLoader(CoverArrayDataset(tr_img, cov_ids, transforms.ToTensor()), batch_size=bs, shuffle=True, num_workers=0)
    va_loader = DataLoader(CoverArrayDataset(tr_img, val_ids, transforms.ToTensor()), batch_size=bs, shuffle=False, num_workers=0)

    surr_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
    load_classifier_weights(surr_m, args.surrogate_ckpt, device)
    surrogate = FrozenSurrogateEnsemble([surr_m], dataset=ds, device=device)

    trig_u8 = load_trigger_u8(resolve_repo_path(cfg["assets"]["trigger_image"]), image_size=img_sz)
    init_trig_t = transforms.ToTensor()(trig_u8).to(device)
    learn_trig = (not args.fixed_trigger) and (not is_cssba) and bool(fc["learnable_trigger"])
    trig_mod = LearnableTrigger(init_trig_t, learnable=learn_trig).to(device)

    if is_inn:
        net, dwt, iwt, _, init_info = load_hinet_checkpoint(args.init_ftl, device=device)
        gen_lr = float(fc["lr"])
        n_params = count_params(net)
        param_groups = [{"params": net.parameters(), "lr": gen_lr}]
    else:
        base = int(cfg.get("baselines", {}).get("cssba_noninv", {}).get("unet_base", 70))
        net = NonInvStegoUNet(in_ch=6, base=base).to(device)
        dwt = iwt = None
        init_info = {"mode": "scratch_noninv_unet", "base": base}
        gen_lr = float(cfg.get("baselines", {}).get("cssba_noninv", {}).get("lr", 2.0e-4))
        n_params = count_params(net)
        param_groups = [{"params": net.parameters(), "lr": gen_lr}]

    if learn_trig:
        param_groups.append({"params": trig_mod.parameters(), "lr": float(fc["trigger_lr"])})
    opt = optim.Adam(param_groups, betas=tuple(fc["betas"]), eps=float(fc["eps"]), weight_decay=float(fc["weight_decay"]))

    eot_transforms = ["none"] if args.no_eot else list(fc["eot_transforms"])
    lam_cons = 0.0 if args.no_cons else float(fc["lambda_cons"])
    ssim_fn = DifferentiableSSIMLoss().to(device)
    loss_fn = StegaCLAdaptationLoss(
        surrogate=surrogate, target_class=tgt_cls,
        lambda_guide=float(fc["lambda_guide"]), lambda_rec=lam_rec, lambda_lf=float(fc["lambda_lf"]),
        target_psnr_db=float(fc["target_psnr_db"]), lambda_barrier=float(fc["lambda_barrier"]),
        lambda_ssim=float(fc["lambda_ssim"]), lambda_push=float(fc["lambda_push"]), lambda_cons=lam_cons,
        eot_k=1 if args.no_eot else int(fc["eot_k"]), eot_transforms=eot_transforms,
        eot_noise_std=0.0 if args.no_eot else float(fc["eot_noise_std"]),
        use_ste_uint8=bool(fc["use_ste_uint8"]), cropsize=img_sz,
        shrink_size=int(fc["shrink_size"]), robust_crop_size=int(fc["robust_crop_size"]), pad_size=int(fc["pad_size"]),
        jpeg_proxy=jpeg_proxy, jpeg_prob=jpeg_prob, lambda_lpips=lam_lpips,
    )

    t_types = list(fc["ftl_transform_types"])
    history: List[Dict[str, float]] = []
    best_score = -1e9
    best_ep = 0
    best_ckpt = out_dir / "best_val_adapted_ftl.pt"
    last_ckpt = out_dir / "last_adapted_ftl.pt"
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        net.train()
        loss_sums: Dict[str, float] = {}
        n_batches = 0
        for covers in tr_loader:
            covers = covers.to(device)
            b = covers.size(0)
            trig_cur = trig_mod().squeeze(0)
            sec = trig_cur.unsqueeze(0).repeat(b, 1, 1, 1)

            if is_inn:
                cd, sd = dwt(covers), dwt(sec)
                out = net(torch.cat([cd, sd], dim=1))
                steg_dwt, out_z = out.narrow(1, 0, 12), out.narrow(1, 12, out.shape[1] - 12)
                steg = iwt(steg_dwt)
                if linf_bound is not None:
                    steg = ste_linf_project(steg, covers, eps_255=linf_bound)
                if lam_rec > 0.0:
                    t_name, params = sample_ftl_transform(t_types, img_sz, int(fc["shrink_size"]), int(fc["robust_crop_size"]), rng)
                    st_t = data_transform(steg, t_name, params, img_sz, int(fc["shrink_size"]), int(fc["robust_crop_size"]))
                    sec_t = data_transform(sec, t_name, params, img_sz, int(fc["shrink_size"]), int(fc["robust_crop_size"]))
                    rev = net(torch.cat([dwt(st_t), torch.randn_like(out_z)], dim=1), rev=True)
                    sec_rev = iwt(rev.narrow(1, 12, rev.shape[1] - 12))
                else:
                    sec_rev = sec
                    sec_t = sec
                total, lm = loss_fn(steg, covers, sec_rev, sec_t, steg_dwt, cd, rng=rng)
            elif is_cssba:
                steg = net(covers, sec)
                p_q = ste_quantize_uint8(steg)
                y_t = torch.full((b,), tgt_cls, dtype=torch.long, device=device)
                l_mse = F.mse_loss(p_q, covers)
                l_ce = F.cross_entropy(surrogate(p_q), y_t)
                l_ssim = ssim_fn(p_q, covers)
                total = 5.0 * l_mse + 1.0 * l_ce + 0.5 * l_ssim
                lm = {"total": float(total.item()), "mse": float(l_mse.item()), "ce": float(l_ce.item()), "ssim_loss": float(l_ssim.item())}
            else:
                steg = net(covers, sec)
                if linf_bound is not None:
                    steg = ste_linf_project(steg, covers, eps_255=linf_bound)
                dummy_dwt = torch.zeros((b, 12, img_sz // 2, img_sz // 2), device=device)
                loss_fn.lambda_rec = 0.0
                loss_fn.lambda_lf = 0.0
                total, lm = loss_fn(steg, covers, sec, sec, dummy_dwt, dummy_dwt, rng=rng)

            opt.zero_grad()
            total.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), float(fc["grad_clip_norm"]))
            opt.step()
            for k, v in lm.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v
            n_batches += 1

        trig_eval = trig_mod().detach().squeeze(0)
        if is_inn:
            vm = _validate_inn(net, dwt, iwt, trig_eval, va_loader, surrogate, tgt_cls, fc, device, linf_bound=linf_bound)
            feasible = (vm["val_cover_psnr_db"] >= float(fc["min_cover_psnr_db"])) and (vm["val_secret_psnr_sp_db"] >= float(fc["min_secret_psnr_db"]) if lam_rec > 0.0 else True)
        else:
            vm = _validate_noninv(net, trig_eval, va_loader, surrogate, tgt_cls, device)
            feasible = vm["val_cover_psnr_db"] >= float(fc["min_cover_psnr_db"])

        row = {"epoch": ep, **{k: round(v / max(1, n_batches), 4) for k, v in loss_sums.items()}, **vm}
        history.append(row)

        score = (1000.0 if feasible else 0.0) + vm["val_surr_asr_pct"] + 0.1 * vm["val_cover_psnr_db"]
        state_key = "net" if is_inn else "state_dict"
        payload = {
            "epoch": ep,
            "mode": mode,
            "is_inn": is_inn,
            "linf_eps_255": linf_bound,
            "n_params": n_params,
            state_key: {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "trigger_tensor": trig_eval.cpu(),
            "metrics": vm,
            "init_info": init_info,
            "feasible": feasible,
        }
        torch.save(payload, last_ckpt)
        if score >= best_score:
            best_score, best_ep = score, ep
            torch.save(payload, best_ckpt)
        print(
            f"[Stage3 {ds}/{mode}] ep {ep:2d}/{epochs} | loss={row['total']:.3f} | cover={vm['val_cover_psnr_db']:.2f} dB "
            f"| rec={vm['val_secret_psnr_sp_db']:.2f} dB | surrASR={vm['val_surr_asr_pct']:.1f}% | feas={feasible}",
            flush=True,
        )

    save_csv(history, out_dir / "adaptation_history.csv")
    save_json({
        "dataset": ds, "mode": mode, "is_inn": is_inn, "n_params": n_params,
        "linf_eps_255": linf_bound, "lambda_rec": lam_rec, "lambda_lpips": lam_lpips,
        "epochs": epochs, "seed": seed, "best_epoch": best_ep,
        "best_checkpoint": str(best_ckpt), "best_sha256": sha256_file(best_ckpt),
        "ablations": {"fixed_trigger": args.fixed_trigger, "no_eot": args.no_eot, "no_cons": args.no_cons},
        "elapsed_s": round(time.perf_counter() - t0, 2), "test_used_for_selection": False,
    }, out_dir / "adaptation_summary.json")
    print(f"[DONE] Stage 3 ({mode}) saved: {best_ckpt}")


if __name__ == "__main__":
    main()
