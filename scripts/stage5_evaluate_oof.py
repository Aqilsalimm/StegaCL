#!/usr/bin/env python3
"""Stage 5: Strict held-out test OOF evaluation (last_ep primary, best_val_cda secondary, Backdoor Lift, LPIPS)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import apply_test_trigger, build_attack_bundle, recover_trigger_u8_batch
from stegacl.datasets import ArrayDataset, load_cifar10_arrays, load_gtsrb_arrays, load_or_create_cifar10_splits
from stegacl.defenses import compute_perceptual_audit
from stegacl.models import build_classifier, load_classifier_weights
from stegacl.utils import (
    calc_image_metrics,
    dataset_stats,
    get_device,
    load_yaml,
    resolve_repo_path,
    save_csv,
    save_json,
    sha256_file,
)


def _apply_eval_spatial(x_t: torch.Tensor, mode: str, img_sz: int, shrink: int) -> torch.Tensor:
    if mode == "none":
        return x_t
    if mode == "hf":
        return torch.flip(x_t, dims=[3])
    if mode == "sp":
        shrunk = F.interpolate(x_t, size=(shrink, shrink), mode="bilinear", align_corners=False)
        pad = (img_sz - shrink) // 2
        return F.pad(shrunk, [pad, img_sz - shrink - pad, pad, img_sz - shrink - pad], value=0.0)
    if mode == "cr":
        off = (img_sz - shrink) // 2
        cropped = x_t[:, :, off:off + shrink, off:off + shrink]
        return F.interpolate(cropped, size=(img_sz, img_sz), mode="bilinear", align_corners=False)
    if mode == "rot15":
        return transforms.functional.rotate(x_t, angle=15.0)
    raise ValueError(f"Unsupported robustness transform: {mode}")


def _eval_robust_asr(model, trig_nt_u8, target_class, ds, img_sz, shrink, device, modes) -> Dict[str, float]:
    mean, std = dataset_stats(ds)
    mt = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    out = {}
    model.eval()
    with torch.no_grad():
        for mode in modes:
            hits, tot = 0, 0
            for s in range(0, len(trig_nt_u8), 128):
                arr = trig_nt_u8[s:s + 128].astype(np.float32) / 255.0
                x01 = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
                xt = _apply_eval_spatial(x01, mode, img_sz, shrink)
                p = model((xt - mt) / st).argmax(dim=1)
                hits += int((p == target_class).sum().item())
                tot += int(p.size(0))
            out[f"robust_{mode}_asr_pct"] = round(100.0 * hits / max(1, tot), 4)
    return out


def _eval_clean0_tar(model, trig_loader, target_class, device) -> float:
    model.eval()
    hits, tot = 0, 0
    with torch.no_grad():
        for x, _ in trig_loader:
            p = model(x.to(device)).argmax(dim=1)
            hits += int((p == target_class).sum().item())
            tot += int(p.size(0))
    return round(100.0 * hits / max(1, tot), 4)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 5: Strict held-out test OOF evaluation (EXP12/EXP13 protocol).")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--victims-dir", required=True)
    p.add_argument("--clean0-dir", default=None, help="Optional separate directory containing clean_0pct control runs.")
    p.add_argument("--include-legacy-best-val", action="store_true", help="Also evaluate legacy best_validation_checkpoint.pth.tar.")
    p.add_argument("--eval-lpips", action="store_true", help="Compute LPIPS (AlexNet/VGG) perceptual metrics.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    shrink = int(cfg["victim_training"]["eot_shrink_size"])
    no_hflip = bool(cfg["experiment"].get("no_hflip", False))
    device = get_device(True)

    victims_dir = Path(args.victims_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage5_oof")
    out_dir.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        _, tr_lbl, te_img, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        _, _, te_idx = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]),
            seed=int(cfg["experiment"]["seed"]),
        )
        te_img, te_lbl = te_img[te_idx], te_lbl[te_idx]
    else:
        te_img, te_lbl, _ = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="test")

    if args.smoke_test:
        te_img, te_lbl = te_img[:200], te_lbl[:200]

    mean, std = dataset_stats(ds)
    ev_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    trig_path = resolve_repo_path(cfg["assets"]["trigger_image"])
    rob_modes = ["sp", "cr", "rot15"] if no_hflip else ["hf", "sp", "cr", "rot15"]

    summaries = sorted(victims_dir.glob("*/selection_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No selection_summary.json found under {victims_dir}")

    # Auto-detect clean_0pct control checkpoints for TAR_clean0 & Backdoor_Lift
    clean0_models: Dict[str, torch.nn.Module] = {}
    search_dirs = [victims_dir] + ([Path(args.clean0_dir)] if args.clean0_dir else [])
    for sd in search_dirs:
        for sf in sorted(sd.glob("*/selection_summary.json")):
            sj0 = json.loads(sf.read_text(encoding="utf-8"))
            if str(sj0["method"]).lower() == "clean_0pct":
                arch0 = str(sj0["arch"])
                ck0 = sf.parent / "last_checkpoint.pth.tar"
                if arch0 not in clean0_models and ck0.is_file():
                    m0 = build_classifier(arch0, num_classes=num_cls, image_size=img_sz, device=device)
                    load_classifier_weights(m0, ck0, device)
                    clean0_models[arch0] = m0.eval()

    rows: List[Dict[str, object]] = []
    bundle_cache = {}
    narc_mults = [float(m) for m in cfg.get("baselines", {}).get("narcissus", {}).get("test_multipliers", [1.0, 3.0])]

    for sf in summaries:
        sj = json.loads(sf.read_text(encoding="utf-8"))
        run_dir = sf.parent
        ml = str(sj["method"]).lower()
        arch = str(sj["arch"])
        tgt_cls = int(sj["target_class"])
        clean_loader = DataLoader(ArrayDataset(te_img, te_lbl, ev_tf), batch_size=128, shuffle=False, num_workers=0)

        ckpt_specs = [
            ("last_ep", "last_checkpoint.pth.tar", "last_checkpoint_sha256"),
            ("best_val_cda", "best_val_cda_checkpoint.pth.tar", "best_val_cda_checkpoint_sha256"),
        ]
        if args.include_legacy_best_val:
            ckpt_specs.append(("best_val", "best_validation_checkpoint.pth.tar", "selected_checkpoint_sha256"))

        if ml == "clean_0pct":
            for kind, ckpt_name, sha_key in ckpt_specs:
                ckpt_p = run_dir / ckpt_name
                if not ckpt_p.is_file():
                    continue
                got_sha = sha256_file(ckpt_p)
                if sha_key in sj and sj[sha_key]:
                    assert got_sha == sj[sha_key], f"SHA-256 mismatch for {ckpt_p}"
                model = build_classifier(arch, num_classes=num_cls, image_size=img_sz, device=device)
                load_classifier_weights(model, ckpt_p, device)
                model.eval()
                c_hit, t_hit, t_tot, fpr_hit, nt_tot = 0, 0, 0, 0, 0
                with torch.no_grad():
                    for x, y in clean_loader:
                        x, y = x.to(device), y.to(device)
                        pred = model(x).argmax(dim=1)
                        c_hit += int((pred == y).sum().item())
                        tm = y == tgt_cls
                        t_hit += int((pred[tm] == tgt_cls).sum().item())
                        t_tot += int(tm.sum().item())
                        fpr_hit += int((pred[~tm] == tgt_cls).sum().item())
                        nt_tot += int((~tm).sum().item())
                rows.append({
                    "run_id": sj["run_id"], "dataset": ds, "checkpoint_kind": kind,
                    "method": ml, "arch": arch, "rate": 0.0, "adv_eps_255": 0.0, "test_multiplier": "1x",
                    "test_cda_pct": round(100.0 * c_hit / max(1, len(te_img)), 4),
                    "test_tca_pct": round(100.0 * t_hit / max(1, t_tot), 4),
                    "test_strict_asr_pct": None,
                    "tar_clean0_pct": None,
                    "backdoor_lift_pp": None,
                    "test_fpr_pct": round(100.0 * fpr_hit / max(1, nt_tot), 4),
                    "test_cover_psnr_db": None, "test_cover_ssim": None, "test_cover_linf_max": None,
                    "test_lpips_alex": None, "test_lpips_vgg": None,
                    "test_secret_rec_psnr_db": None, "test_secret_rec_ssim": None,
                    "checkpoint_sha256": got_sha,
                })
                print(f"[Stage5 OOF] {sj['run_id']} ({kind}) | clean0 CDA={rows[-1]['test_cda_pct']:.2f}% | TCA={rows[-1]['test_tca_pct']:.2f}%", flush=True)
            continue

        mults = narc_mults if ml == "narcissus" else [1.0]
        for mult in mults:
            mult_tag = f"{int(round(mult))}x" if abs(mult - round(mult)) < 1e-6 else f"{mult:g}x"
            key = (ml, sj.get("ftl_checkpoint"), sj.get("narcissus_delta_path"), mult)
            if key not in bundle_cache:
                bundle_cache[key] = build_attack_bundle(
                    method=ml, image_size=img_sz, device=device,
                    ftl_ckpt_path=sj.get("ftl_checkpoint"), trigger_path=trig_path,
                    baseline_cfg=cfg.get("baselines", {}).get(ml, {}),
                    additive_delta_path=sj.get("narcissus_delta_path"),
                    test_mult=mult,
                )
            bundle = bundle_cache[key]

            nt_mask = te_lbl != tgt_cls
            te_nt_clean = te_img[nt_mask]
            te_nt_trig = apply_test_trigger(te_nt_clean, bundle, mult=mult)
            perc = compute_perceptual_audit(te_nt_clean, te_nt_trig, device, compute_lpips=bool(args.eval_lpips and mult == 1.0))

            rec_psnr, rec_ssim = float("nan"), float("nan")
            if ml in ("stegacl", "vanilla_sdriba", "sdriba_vanilla_ftl") and bundle.trigger_u8 is not None and bundle.net is not None:
                rec_u8 = recover_trigger_u8_batch(te_nt_trig[:min(500, len(te_nt_trig))], bundle)
                ref_u8 = np.repeat(bundle.trigger_u8[None, :, :, :], len(rec_u8), axis=0)
                rm = calc_image_metrics(ref_u8, rec_u8)
                rec_psnr, rec_ssim = rm["psnr_db"], rm["ssim"]

            trig_loader = DataLoader(ArrayDataset(te_nt_trig, np.full(len(te_nt_trig), tgt_cls, dtype=np.int64), ev_tf), batch_size=128, shuffle=False, num_workers=0)
            c0_tar: Optional[float] = _eval_clean0_tar(clean0_models[arch], trig_loader, tgt_cls, device) if arch in clean0_models else None

            for kind, ckpt_name, sha_key in ckpt_specs:
                ckpt_p = run_dir / ckpt_name
                if not ckpt_p.is_file():
                    continue
                got_sha = sha256_file(ckpt_p)
                if sha_key in sj and sj[sha_key]:
                    assert got_sha == sj[sha_key], f"SHA-256 mismatch for {ckpt_p}"
                model = build_classifier(arch, num_classes=num_cls, image_size=img_sz, device=device)
                load_classifier_weights(model, ckpt_p, device)
                model.eval()

                c_hit, t_hit, t_tot, fpr_hit, nt_tot, a_hit = 0, 0, 0, 0, 0, 0
                with torch.no_grad():
                    for x, y in clean_loader:
                        x, y = x.to(device), y.to(device)
                        pred = model(x).argmax(dim=1)
                        c_hit += int((pred == y).sum().item())
                        tm = y == tgt_cls
                        t_hit += int((pred[tm] == tgt_cls).sum().item())
                        t_tot += int(tm.sum().item())
                        fpr_hit += int((pred[~tm] == tgt_cls).sum().item())
                        nt_tot += int((~tm).sum().item())
                    for x, _ in trig_loader:
                        a_hit += int((model(x.to(device)).argmax(dim=1) == tgt_cls).sum().item())

                asr_pct = round(100.0 * a_hit / max(1, len(te_nt_trig)), 4)
                lift_pp = round(asr_pct - c0_tar, 4) if c0_tar is not None else None
                rob = _eval_robust_asr(model, te_nt_trig, tgt_cls, ds, img_sz, shrink, device, rob_modes) if kind in ("last_ep", "best_val_cda") else {}
                row = {
                    "run_id": f"{sj['run_id']}_{mult_tag}" if ml == "narcissus" else sj["run_id"],
                    "dataset": ds, "checkpoint_kind": kind,
                    "method": ml, "arch": arch, "rate": sj["rate"], "adv_eps_255": sj["adv_eps_255"],
                    "test_multiplier": mult_tag,
                    "test_cda_pct": round(100.0 * c_hit / max(1, len(te_img)), 4),
                    "test_tca_pct": round(100.0 * t_hit / max(1, t_tot), 4),
                    "test_strict_asr_pct": asr_pct,
                    "tar_clean0_pct": c0_tar,
                    "backdoor_lift_pp": lift_pp,
                    "test_fpr_pct": round(100.0 * fpr_hit / max(1, nt_tot), 4),
                    "test_cover_psnr_db": perc["psnr_finite_db"] if np.isfinite(perc["psnr_finite_db"]) else None,
                    "test_cover_ssim": perc["ssim"],
                    "test_cover_linf_max": perc["linf_max_255"],
                    "test_lpips_alex": perc.get("lpips_alex"),
                    "test_lpips_vgg": perc.get("lpips_vgg"),
                    "test_secret_rec_psnr_db": round(rec_psnr, 4) if np.isfinite(rec_psnr) else None,
                    "test_secret_rec_ssim": round(rec_ssim, 6) if np.isfinite(rec_ssim) else None,
                    "checkpoint_sha256": got_sha,
                    **rob,
                }
                rows.append(row)
                lift_s = f"{lift_pp:+.2f}pp" if lift_pp is not None else "n/a"
                print(
                    f"[Stage5 OOF] {row['run_id']} ({kind}) | CDA={row['test_cda_pct']:.2f}% | TCA={row['test_tca_pct']:.2f}% "
                    f"| ASR={asr_pct:.2f}% | Lift={lift_s}",
                    flush=True,
                )

    save_csv(rows, out_dir / "oof_results.csv")
    save_json({"dataset": ds, "test_used_for_selection": False, "results": rows}, out_dir / "oof_results.json")
    print(f"[DONE] Stage 5 OOF results saved to {out_dir / 'oof_results.csv'}")


if __name__ == "__main__":
    main()
