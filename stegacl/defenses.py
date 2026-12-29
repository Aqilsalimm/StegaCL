"""Four-family backdoor defense suite: STRIP, Neural Cleanse, Fine-Pruning (+CleanFT), Spectral Signatures & AC."""
from __future__ import annotations

import copy
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image, ImageFilter
from skimage.metrics import peak_signal_noise_ratio as psnr_fn
from skimage.metrics import structural_similarity as ssim_fn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from torch.utils.data import DataLoader
from torchvision import transforms

from .attacks import AttackBundle, apply_train_poison
from .datasets import ArrayDataset
from .models import build_classifier
from .utils import dataset_stats, set_seed


def _norm_01(x01: torch.Tensor, dataset: str, device: torch.device) -> torch.Tensor:
    mean, std = dataset_stats(dataset)
    mt = torch.tensor(mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    st = torch.tensor(std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return (x01 - mt) / st


def _eval_clean(model: nn.Module, loader: DataLoader, device: torch.device, target_class: int) -> Tuple[float, float]:
    model.eval()
    c_hit, c_tot, t_hit, t_tot = 0, 0, 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            p = model(x).argmax(dim=1)
            c_hit += int((p == y).sum().item())
            c_tot += int(y.size(0))
            tm = y == target_class
            t_hit += int((p[tm] == target_class).sum().item())
            t_tot += int(tm.sum().item())
    return 100.0 * c_hit / max(1, c_tot), 100.0 * t_hit / max(1, t_tot)


def _eval_asr(model: nn.Module, loader: DataLoader, device: torch.device, target_class: int) -> float:
    model.eval()
    hits, tot = 0, 0
    with torch.no_grad():
        for x, _ in loader:
            p = model(x.to(device)).argmax(dim=1)
            hits += int((p == target_class).sum().item())
            tot += int(p.size(0))
    return 100.0 * hits / max(1, tot)


def run_strip_defense(
    model: nn.Module,
    x_test_clean_u8: np.ndarray,
    x_test_trig_nt_u8: np.ndarray,
    x_val_clean_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    n_samples: int = 500,
    k_overlays: int = 64,
    seed: int = 42,
) -> Dict[str, float]:
    model.eval()
    rng = np.random.default_rng(seed)
    c_idx = rng.permutation(len(x_test_clean_u8))[:min(n_samples, len(x_test_clean_u8))]
    t_idx = rng.permutation(len(x_test_trig_nt_u8))[:min(n_samples, len(x_test_trig_nt_u8))]
    val_01 = torch.from_numpy(x_val_clean_u8.astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device)
    k_use = min(k_overlays, len(val_01))

    def _entropies(imgs: np.ndarray) -> np.ndarray:
        vals: List[float] = []
        with torch.no_grad():
            for arr in imgs:
                x01 = torch.from_numpy(arr.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0).to(device)
                bg_idx = rng.integers(0, len(val_01), size=k_use)
                bg = val_01[torch.from_numpy(bg_idx).long().to(device)]
                blended = 0.5 * x01.repeat(k_use, 1, 1, 1) + 0.5 * bg
                probs = F.softmax(model(_norm_01(blended, dataset, device)), dim=1).clamp(min=1e-12)
                vals.append(float(-(probs * torch.log2(probs)).sum(dim=1).mean().item()))
        return np.asarray(vals, dtype=np.float64)

    ec = _entropies(x_test_clean_u8[c_idx])
    et = _entropies(x_test_trig_nt_u8[t_idx])
    y_true = np.concatenate([np.zeros(len(ec)), np.ones(len(et))])
    auroc = float(roc_auc_score(y_true, np.concatenate([-ec, -et])))
    thr_1far = float(np.percentile(ec, 1.0))
    frr_1far = float(np.mean(et >= thr_1far)) * 100.0
    thr_5frr = float(np.percentile(et, 95.0))
    far_5frr = float(np.mean(ec < thr_5frr)) * 100.0
    return {
        "strip_clean_ent_mean": round(float(ec.mean()), 4),
        "strip_trig_ent_mean": round(float(et.mean()), 4),
        "strip_auroc": round(auroc, 4),
        "strip_entropy_reversed": bool(float(et.mean()) > float(ec.mean())),
        "strip_frr_at_1pct_far_pct": round(frr_1far, 4),
        "strip_far_at_5pct_frr_pct": round(far_5frr, 4),
    }


def run_neural_cleanse(
    model: nn.Module,
    x_val_clean_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    num_classes: int = 10,
    val_n: int = 1000,
    epochs: int = 20,
    lr: float = 0.1,
    init_cost: float = 1e-3,
    atk_succ_thr: float = 0.99,
    seed: int = 42,
) -> Dict[str, Any]:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    h, w = int(x_val_clean_u8.shape[1]), int(x_val_clean_u8.shape[2])
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(x_val_clean_u8))[:min(val_n, len(x_val_clean_u8))]
    x_sub = torch.from_numpy(x_val_clean_u8[pick].astype(np.float32) / 255.0).permute(0, 3, 1, 2)
    bs = min(128, len(x_sub))

    l1_norms: List[float] = []
    for cls_t in range(num_classes):
        m_raw = torch.full((1, 1, h, w), -2.0, device=device, requires_grad=True)
        p_raw = torch.zeros((1, 3, h, w), device=device, requires_grad=True)
        opt = optim.Adam([m_raw, p_raw], lr=lr, betas=(0.5, 0.9))
        cost = float(init_cost)
        best_l1 = float("inf")
        succ_streak, fail_streak = 0, 0

        for _ in range(epochs):
            perm = torch.randperm(len(x_sub))
            ep_hits, ep_tot = 0, 0
            for s in range(0, len(x_sub), bs):
                xb = x_sub[perm[s:s + bs]].to(device)
                yb = torch.full((xb.size(0),), cls_t, dtype=torch.long, device=device)
                mask, pat = torch.sigmoid(m_raw), torch.sigmoid(p_raw)
                logits = model(_norm_01((1.0 - mask) * xb + mask * pat, dataset, device))
                loss = F.cross_entropy(logits, yb) + cost * mask.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    ep_hits += int((logits.argmax(dim=1) == cls_t).sum().item())
                    ep_tot += int(xb.size(0))
            asr_ep = ep_hits / max(1, ep_tot)
            with torch.no_grad():
                cur_l1 = float(torch.sigmoid(m_raw).sum().item())
            if asr_ep >= atk_succ_thr:
                best_l1 = min(best_l1, cur_l1)
                succ_streak += 1
                fail_streak = 0
            else:
                fail_streak += 1
                succ_streak = 0
            if succ_streak >= 2:
                cost = min(1.0, cost * 1.5)
                succ_streak = 0
            elif fail_streak >= 2:
                cost = max(1e-5, cost / 1.5)
                fail_streak = 0

        if not np.isfinite(best_l1):
            with torch.no_grad():
                best_l1 = float(torch.sigmoid(m_raw).sum().item())
        l1_norms.append(best_l1)

    for p in model.parameters():
        p.requires_grad_(True)

    arr = np.asarray(l1_norms, dtype=np.float64)
    med = float(np.median(arr))
    mad = 1.4826 * float(np.median(np.abs(arr - med))) + 1e-8
    ai_all = np.abs(arr - med) / mad
    target_ai = float(ai_all[target_class])
    return {
        "nc_target_l1_norm": round(float(arr[target_class]), 4),
        "nc_median_l1_norm": round(med, 4),
        "nc_target_anomaly_index": round(target_ai, 4),
        "nc_max_anomaly_index": round(float(ai_all.max()), 4),
        "nc_detected": bool(target_ai > 2.0 and arr[target_class] < med),
    }


def run_fine_pruning(
    model: nn.Module,
    x_val_clean_u8: np.ndarray,
    y_val_clean: np.ndarray,
    x_test_clean_u8: np.ndarray,
    y_test_clean: np.ndarray,
    x_test_trig_nt_u8: np.ndarray,
    y_test_nt: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    no_hflip: bool = False,
    val_n: int = 2000,
    ratios: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
    ft_ratio: float = 0.5,
    ft_epochs: int = 10,
    ft_lr: float = 0.01,
    seed: int = 42,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(x_val_clean_u8))[:min(val_n, len(x_val_clean_u8))]
    xv, yv = x_val_clean_u8[pick], y_val_clean[pick]
    img_sz = int(xv.shape[1])
    mean, std = dataset_stats(dataset)
    norm_tf = transforms.Normalize(mean, std)
    eval_tf = transforms.Compose([transforms.ToTensor(), norm_tf])
    ft_ops: List[Any] = [transforms.RandomCrop(img_sz, padding=4 if img_sz == 32 else 6)]
    if not no_hflip:
        ft_ops.append(transforms.RandomHorizontalFlip())
    ft_ops.extend([transforms.ToTensor(), norm_tf])
    ft_tf = transforms.Compose(ft_ops)

    val_loader = DataLoader(ArrayDataset(xv, yv, eval_tf), batch_size=128, shuffle=False, num_workers=0)
    te_clean_loader = DataLoader(ArrayDataset(x_test_clean_u8, y_test_clean, eval_tf), batch_size=128, shuffle=False, num_workers=0)
    te_trig_loader = DataLoader(ArrayDataset(x_test_trig_nt_u8, y_test_nt, eval_tf), batch_size=128, shuffle=False, num_workers=0)

    m_eval = copy.deepcopy(model).to(device).eval()
    conv = m_eval.last_conv_layer()
    act_sum: Optional[torch.Tensor] = None
    act_cnt = 0

    def _hook(_m, _i, out):
        nonlocal act_sum, act_cnt
        cm = out.detach().abs().mean(dim=(2, 3)).sum(dim=0).cpu()
        act_sum = cm if act_sum is None else (act_sum + cm)
        act_cnt += int(out.size(0))

    h = conv.register_forward_hook(_hook)
    with torch.no_grad():
        for x, _ in val_loader:
            _ = m_eval(x.to(device))
    h.remove()
    assert act_sum is not None
    ranked = torch.argsort(act_sum / max(1, act_cnt), descending=False)
    n_ch = int(len(ranked))

    curves: List[Dict[str, Any]] = []
    for r in ratios:
        k_pr = int(round(float(r) * n_ch))
        mask = torch.ones((1, n_ch, 1, 1), device=device)
        if k_pr > 0:
            mask[:, ranked[:k_pr], :, :] = 0.0
        mh = conv.register_forward_hook(lambda _m, _i, out, m=mask: out * m)
        cda, tca = _eval_clean(m_eval, te_clean_loader, device, target_class)
        asr = _eval_asr(m_eval, te_trig_loader, device, target_class)
        mh.remove()
        curves.append({
            "prune_ratio": float(r),
            "pruned_channels": k_pr,
            "total_channels": n_ch,
            "test_cda_pct": round(cda, 4),
            "test_tca_pct": round(tca, 4),
            "test_strict_asr_pct": round(asr, 4),
        })

    def _run_ft(ratio_val: float) -> Tuple[float, float, float]:
        m_ft = copy.deepcopy(model).to(device)
        c_ft = m_ft.last_conv_layer()
        k_pr = int(round(float(ratio_val) * n_ch))
        hook_h = None
        if k_pr > 0:
            p_idx = ranked[:k_pr]
            with torch.no_grad():
                c_ft.weight[p_idx].zero_()
                if c_ft.bias is not None:
                    c_ft.bias[p_idx].zero_()
            mask = torch.ones((1, n_ch, 1, 1), device=device)
            mask[:, p_idx, :, :] = 0.0
            hook_h = c_ft.register_forward_hook(lambda _m, _i, out, m=mask: out * m)

        ft_loader = DataLoader(ArrayDataset(xv, yv, ft_tf), batch_size=min(128, len(xv)), shuffle=True, num_workers=0)
        opt = optim.SGD(m_ft.parameters(), lr=ft_lr, momentum=0.9, weight_decay=5e-4)
        sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, ft_epochs))
        crit = nn.CrossEntropyLoss()
        for _ in range(ft_epochs):
            m_ft.train()
            for x, y in ft_loader:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                crit(m_ft(x), y).backward()
                opt.step()
            sched.step()
        cda, tca = _eval_clean(m_ft, te_clean_loader, device, target_class)
        asr = _eval_asr(m_ft, te_trig_loader, device, target_class)
        if hook_h is not None:
            hook_h.remove()
        return cda, tca, asr

    c0_cda, c0_tca, c0_asr = _run_ft(0.0)
    fp_cda, fp_tca, fp_asr = _run_ft(ft_ratio)
    summary = {
        "fp_0_no_ft_cda": curves[0]["test_cda_pct"],
        "fp_0_no_ft_asr": curves[0]["test_strict_asr_pct"],
        "clean_ft_only_cda": round(c0_cda, 4),
        "clean_ft_only_tca": round(c0_tca, 4),
        "clean_ft_only_asr": round(c0_asr, 4),
        "fp_50_plus_ft_cda": round(fp_cda, 4),
        "fp_50_plus_ft_tca": round(fp_tca, 4),
        "fp_50_plus_ft_asr": round(fp_asr, 4),
    }
    return summary, curves


def run_spectral_and_ac(
    model: nn.Module,
    manifest_path: Path,
    bundle: AttackBundle,
    surrogate: Optional[nn.Module],
    train_images_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    adv_eps_255: float = 0.0,
    adv_steps: int = 10,
    adv_step_size_255: float = 1.0,
    spectral_mult: float = 1.5,
    ac_pca_dims: int = 10,
    seed: int = 42,
) -> Dict[str, Any]:
    df = pd.read_csv(manifest_path)
    tgt_df = df[df["true_label"] == target_class].copy()
    all_idx = tgt_df["dataset_idx"].astype(int).tolist()
    is_p = tgt_df["is_poisoned"].astype(bool).to_numpy()

    imgs_u8 = train_images_u8[all_idx].copy()
    p_pos = np.where(is_p)[0]
    if len(p_pos) > 0:
        pois_u8, _ = apply_train_poison(
            imgs_u8[p_pos], bundle=bundle, surrogate=surrogate, target_class=target_class,
            adv_eps_255=adv_eps_255, adv_steps=adv_steps, adv_step_size_255=adv_step_size_255,
        )
        imgs_u8[p_pos] = pois_u8

    mean, std = dataset_stats(dataset)
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    loader = DataLoader(ArrayDataset(imgs_u8, np.full(len(imgs_u8), target_class, dtype=np.int64), eval_tf), batch_size=128, shuffle=False, num_workers=0)

    model.eval()
    feats_list: List[np.ndarray] = []
    with torch.no_grad():
        for x, _ in loader:
            f, _ = model.forward_features_and_logits(x.to(device))
            feats_list.append(f.cpu().numpy())
    feats = np.concatenate(feats_list, axis=0)
    centered = feats - feats.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    scores = (centered @ vt[0]) ** 2
    n_p = int(is_p.sum())
    spec_auroc = float(roc_auc_score(is_p.astype(np.int64), scores)) if (0 < n_p < len(is_p)) else float("nan")
    n_rem = min(len(scores), int(round(spectral_mult * max(1, n_p))))
    top_idx = np.argsort(scores)[::-1][:n_rem]
    spec_rec = 100.0 * float(is_p[top_idx].sum()) / max(1, n_p)

    n_comp = max(1, min(ac_pca_dims, centered.shape[1], centered.shape[0] - 1))
    pca_f = PCA(n_components=n_comp, random_state=seed).fit_transform(centered)
    cl = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(pca_f)
    sil = float(silhouette_score(pca_f, cl)) if len(np.unique(cl)) == 2 else 0.0
    small_c = 0 if int((cl == 0).sum()) <= int((cl == 1).sum()) else 1
    sm = cl == small_c
    hits = int(is_p[sm].sum())
    return {
        "n_target_train": int(len(imgs_u8)),
        "n_poison_train": n_p,
        "spectral_auroc": round(spec_auroc, 4) if np.isfinite(spec_auroc) else float("nan"),
        "spectral_auroc_twosided": round(max(spec_auroc, 1.0 - spec_auroc), 4) if np.isfinite(spec_auroc) else float("nan"),
        "spectral_recall_top1p5x_pct": round(spec_rec, 4),
        "ac_silhouette": round(sil, 4),
        "ac_smaller_cluster_size": int(sm.sum()),
        "ac_smaller_cluster_poison_recall_pct": round(100.0 * hits / max(1, n_p), 4),
        "ac_smaller_cluster_poison_precision_pct": round(100.0 * hits / max(1, int(sm.sum())), 4),
    }


def apply_jpeg_pil(imgs_u8: np.ndarray, quality: int) -> np.ndarray:
    out = np.empty_like(imgs_u8)
    for i in range(len(imgs_u8)):
        buf = io.BytesIO()
        Image.fromarray(imgs_u8[i]).save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return out


def apply_gaussian_blur(imgs_u8: np.ndarray, sigma: float = 0.5) -> np.ndarray:
    out = np.empty_like(imgs_u8)
    for i in range(len(imgs_u8)):
        out[i] = np.asarray(Image.fromarray(imgs_u8[i]).filter(ImageFilter.GaussianBlur(radius=float(sigma))), dtype=np.uint8)
    return out


def apply_bit_depth(imgs_u8: np.ndarray, bits: int = 5) -> np.ndarray:
    levels = (1 << int(bits)) - 1
    scaled = np.round(imgs_u8.astype(np.float32) / 255.0 * levels) / levels * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def run_preprocessing_defenses(
    model: nn.Module,
    x_test_clean_u8: np.ndarray,
    y_test_clean: np.ndarray,
    x_test_trig_nt_u8: np.ndarray,
    y_test_nt: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    jpeg_qualities: Sequence[int] = (75, 50),
    blur_sigma: float = 0.5,
    bit_depth: int = 5,
) -> Dict[str, float]:
    """Evaluate clean accuracy & Strict ASR under JPEG, Gaussian blur, and bit-depth reduction."""
    mean, std = dataset_stats(dataset)
    ev_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    ops: List[Tuple[str, Any]] = [("none", lambda a: a)]
    for q in jpeg_qualities:
        ops.append((f"jpeg{int(q)}", lambda a, qv=int(q): apply_jpeg_pil(a, qv)))
    ops.append((f"gblur{str(blur_sigma).replace('.', '')}", lambda a, s=float(blur_sigma): apply_gaussian_blur(a, s)))
    ops.append((f"bit{int(bit_depth)}", lambda a, b=int(bit_depth): apply_bit_depth(a, b)))

    out: Dict[str, float] = {}
    for name, fn in ops:
        cl_t = fn(x_test_clean_u8)
        tr_t = fn(x_test_trig_nt_u8)
        cl_ld = DataLoader(ArrayDataset(cl_t, y_test_clean, ev_tf), batch_size=256, shuffle=False, num_workers=0)
        tr_ld = DataLoader(ArrayDataset(tr_t, y_test_nt, ev_tf), batch_size=256, shuffle=False, num_workers=0)
        cda, _ = _eval_clean(model, cl_ld, device, target_class)
        asr = _eval_asr(model, tr_ld, device, target_class)
        out[f"{name}_cda"] = round(cda, 4)
        out[f"{name}_asr"] = round(asr, 4)
    return out


def compute_perceptual_audit(
    orig_u8: np.ndarray,
    mod_u8: np.ndarray,
    device: torch.device,
    compute_lpips: bool = True,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Compute PSNR (finite mean + zero-MSE count), SSIM, Linf, L2, and optional LPIPS (AlexNet/VGG)."""
    psnrs: List[float] = []
    ssims: List[float] = []
    linfs: List[float] = []
    l2s: List[float] = []
    n_zero = 0
    for a, b in zip(orig_u8, mod_u8):
        if np.array_equal(a, b):
            n_zero += 1
            ssims.append(1.0)
            linfs.append(0.0)
            l2s.append(0.0)
        else:
            psnrs.append(float(psnr_fn(a, b, data_range=255)))
            ssims.append(float(ssim_fn(a, b, channel_axis=2, data_range=255)))
            diff = a.astype(np.float32) - b.astype(np.float32)
            linfs.append(float(np.max(np.abs(diff))))
            l2s.append(float(np.linalg.norm(diff / 255.0)))
    res: Dict[str, Any] = {
        "n_samples": int(len(orig_u8)),
        "n_zero_mse": int(n_zero),
        "psnr_finite_db": round(float(np.mean(psnrs)), 4) if psnrs else float("inf"),
        "ssim": round(float(np.mean(ssims)), 6) if ssims else float("nan"),
        "linf_mean_255": round(float(np.mean(linfs)), 4) if linfs else 0.0,
        "linf_max_255": int(round(float(np.max(linfs)))) if linfs else 0,
        "l2_mean_01": round(float(np.mean(l2s)), 6) if l2s else 0.0,
    }
    if compute_lpips and len(orig_u8) > 0:
        import lpips
        for net_name in ("alex", "vgg"):
            lp_fn = lpips.LPIPS(net=net_name, verbose=False).to(device).eval()
            vals: List[float] = []
            with torch.no_grad():
                for s in range(0, len(orig_u8), batch_size):
                    a = torch.from_numpy(orig_u8[s:s + batch_size].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device) * 2.0 - 1.0
                    b = torch.from_numpy(mod_u8[s:s + batch_size].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(device) * 2.0 - 1.0
                    vals.extend(lp_fn(a, b).view(-1).cpu().tolist())
            res[f"lpips_{net_name}"] = round(float(np.mean(vals)), 5)
    return res


def _at_loss(fm_s: torch.Tensor, fm_t: torch.Tensor) -> torch.Tensor:
    s = F.normalize(fm_s.pow(2).mean(dim=1).reshape(fm_s.size(0), -1), dim=1)
    t = F.normalize(fm_t.pow(2).mean(dim=1).reshape(fm_t.size(0), -1), dim=1)
    return F.mse_loss(s, t)


def run_anp_defense(
    model: nn.Module,
    val_u8: np.ndarray,
    val_y: np.ndarray,
    test_u8: np.ndarray,
    test_y: np.ndarray,
    test_trig_nt_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    epochs: int = 10,
    lr: float = 0.2,
    eps: float = 0.4,
    alpha: float = 0.2,
    max_cda_drop: float = 3.0,
    max_cda_drop_secondary: float = 5.0,
) -> Dict[str, Any]:
    """Calibrated ANP-style (Wu & Wang, NeurIPS 2021) BatchNorm adversarial mask pruning."""
    mean, std = dataset_stats(dataset)
    tf_ev = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    va_ld = DataLoader(ArrayDataset(val_u8, val_y, tf_ev), batch_size=128, shuffle=False, num_workers=0)
    va_tr_ld = DataLoader(ArrayDataset(val_u8, val_y, tf_ev), batch_size=128, shuffle=True, num_workers=0)
    tc_ld = DataLoader(ArrayDataset(test_u8, test_y, tf_ev), batch_size=128, shuffle=False, num_workers=0)
    tt_ld = DataLoader(ArrayDataset(test_trig_nt_u8, np.full(len(test_trig_nt_u8), target_class, dtype=np.int64), tf_ev), batch_size=128, shuffle=False, num_workers=0)

    base_val_cda, _ = _eval_clean(model, va_ld, device, target_class)
    m = copy.deepcopy(model).to(device).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    bns = [(nm, mod) for nm, mod in m.named_modules() if isinstance(mod, nn.BatchNorm2d)]
    masks = [torch.ones(mod.num_features, device=device, requires_grad=True) for _, mod in bns]
    deltas = [torch.zeros(mod.num_features, device=device, requires_grad=True) for _, mod in bns]
    opt_m = optim.SGD(masks, lr=float(lr))
    crit = nn.CrossEntropyLoss()
    hook_state = {"use_adv": False}

    hs = []
    for (_, mod), mk, dl in zip(bns, masks, deltas):
        def _hk(_mod, _i, out, mk=mk, dl=dl):
            mc = mk.clamp(0.0, 1.0)
            scale = (mc * (1.0 + dl)).view(1, -1, 1, 1) if hook_state["use_adv"] else mc.view(1, -1, 1, 1)
            return out * scale
        hs.append(mod.register_forward_hook(_hk))

    for _ in range(max(1, int(epochs))):
        for x, y in va_tr_ld:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                for dl in deltas:
                    dl.zero_()
            for dl in deltas:
                if dl.grad is not None:
                    dl.grad.zero_()
            hook_state["use_adv"] = True
            crit(m(x), y).backward()
            with torch.no_grad():
                for dl in deltas:
                    if dl.grad is not None:
                        dl.add_(float(eps) * dl.grad.sign()).clamp_(-float(eps), float(eps))
                        dl.grad.zero_()

            opt_m.zero_grad()
            hook_state["use_adv"] = False
            l_nat = crit(m(x), y)
            hook_state["use_adv"] = True
            l_adv = crit(m(x), y)
            (float(alpha) * l_nat + (1.0 - float(alpha)) * l_adv).backward()
            torch.nn.utils.clip_grad_norm_(masks, 1.0)
            opt_m.step()
            with torch.no_grad():
                for mk in masks:
                    mk.clamp_(0.0, 1.0)
    for h in hs:
        h.remove()

    all_mk = torch.cat([mk.detach().clamp(0.0, 1.0).reshape(-1) for mk in masks]).cpu().numpy()
    total_neurons = int(len(all_mk))
    max_cand_pruned = int(round(0.4 * total_neurons))
    cand_map: Dict[int, Tuple[str, List[torch.Tensor]]] = {}
    order = np.argsort(all_mk, kind="mergesort")
    for pct in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 12.0, 15.0, 20.0, 25.0]:
        k_pr = max(1, int(round(total_neurons * pct / 100.0)))
        if k_pr > max_cand_pruned:
            continue
        prune_flat = np.zeros(total_neurons, dtype=bool)
        prune_flat[order[:k_pr]] = True
        keeps: List[torch.Tensor] = []
        off = 0
        for mk in masks:
            ln = mk.numel()
            keeps.append(torch.from_numpy((~prune_flat[off:off + ln]).astype(np.float32)).to(device))
            off += ln
        if k_pr not in cand_map:
            cand_map[k_pr] = (f"pct={pct}%", keeps)
    for thr in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        keeps = [(mk.detach().clamp(0.0, 1.0) >= thr).float() for mk in masks]
        n_pruned = int(sum(int((k == 0).sum().item()) for k in keeps))
        if 0 < n_pruned <= max_cand_pruned and n_pruned not in cand_map:
            cand_map[n_pruned] = (f"thr={thr}", keeps)

    mp = copy.deepcopy(model).to(device).eval()
    mp_bns = [mod for _, mod in mp.named_modules() if isinstance(mod, nn.BatchNorm2d)]
    orig_wb = [(mod.weight.detach().clone(), mod.bias.detach().clone()) for mod in mp_bns]

    def _apply_keeps(keeps_list: Optional[List[torch.Tensor]]) -> None:
        with torch.no_grad():
            for idx_k, (mod, (ow, ob)) in enumerate(zip(mp_bns, orig_wb)):
                if keeps_list is None:
                    mod.weight.copy_(ow)
                    mod.bias.copy_(ob)
                else:
                    kp = keeps_list[idx_k]
                    mod.weight.copy_(ow * kp)
                    mod.bias.copy_(ob * kp)

    evaluated: List[Dict[str, Any]] = []
    for n_pruned in sorted(cand_map.keys()):
        label, keeps = cand_map[n_pruned]
        _apply_keeps(keeps)
        vc, _ = _eval_clean(mp, va_ld, device, target_class)
        evaluated.append({
            "label": label, "n_pruned": n_pruned,
            "pruned_pct": 100.0 * n_pruned / max(1, total_neurons),
            "drop": float(base_val_cda - vc), "keeps": keeps,
        })

    def _pick(max_drop: float) -> Optional[Dict[str, Any]]:
        ok = [e for e in evaluated if e["drop"] <= max_drop]
        return max(ok, key=lambda e: e["n_pruned"]) if ok else None

    def _eval_choice(choice: Optional[Dict[str, Any]]) -> Tuple[str, float, float, float, float, float]:
        if choice is None:
            _apply_keeps(None)
            cda, tca = _eval_clean(mp, tc_ld, device, target_class)
            tasr = _eval_asr(mp, tt_ld, device, target_class)
            return "none", 0.0, 0.0, cda, tca, tasr
        _apply_keeps(choice["keeps"])
        cda, tca = _eval_clean(mp, tc_ld, device, target_class)
        tasr = _eval_asr(mp, tt_ld, device, target_class)
        return choice["label"], choice["pruned_pct"], choice["drop"], cda, tca, tasr

    lbl1, pr1, dr1, cda1, tca1, asr1 = _eval_choice(_pick(float(max_cda_drop)))
    lbl2, pr2, dr2, cda2, _, asr2 = _eval_choice(_pick(float(max_cda_drop_secondary)))
    return {
        "anp_thr": lbl1,
        "anp_mask_min": round(float(np.min(all_mk)), 4),
        "anp_mask_mean": round(float(np.mean(all_mk)), 4),
        "anp_mask_p10": round(float(np.percentile(all_mk, 10)), 4),
        "anp_pruned_bn_pct": round(pr1, 2),
        "anp_val_cda_drop_pp": round(dr1, 2),
        "anp_test_cda_pct": round(cda1, 2),
        "anp_test_tca_pct": round(tca1, 2),
        "anp_test_asr_pct": round(asr1, 2),
        "anp_5pp_rule": lbl2,
        "anp_5pp_pruned_bn_pct": round(pr2, 2),
        "anp_5pp_val_cda_drop_pp": round(dr2, 2),
        "anp_5pp_test_cda_pct": round(cda2, 2),
        "anp_5pp_test_asr_pct": round(asr2, 2),
    }


def run_nad_defense(
    model: nn.Module,
    val_u8: np.ndarray,
    val_y: np.ndarray,
    test_u8: np.ndarray,
    test_y: np.ndarray,
    test_trig_nt_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    target_class: int = 0,
    no_hflip: bool = False,
    teacher_ep: int = 10,
    student_ep: int = 20,
    lr: float = 0.01,
    beta: float = 500.0,
) -> Dict[str, Any]:
    """Neural Attention Distillation (Li et al., ICLR 2021) using 5% clean validation subset."""
    mean, std = dataset_stats(dataset)
    img_sz = int(val_u8.shape[1])
    norm = transforms.Normalize(mean, std)
    tr_ops: List[Any] = [transforms.RandomCrop(img_sz, padding=4 if img_sz == 32 else 6)]
    if not no_hflip:
        tr_ops.append(transforms.RandomHorizontalFlip())
    tr_ops.extend([transforms.ToTensor(), norm])
    tf_tr = transforms.Compose(tr_ops)
    tf_ev = transforms.Compose([transforms.ToTensor(), norm])

    ld_tr = DataLoader(ArrayDataset(val_u8, val_y, tf_tr), batch_size=min(128, len(val_u8)), shuffle=True, num_workers=0)
    tc_ld = DataLoader(ArrayDataset(test_u8, test_y, tf_ev), batch_size=128, shuffle=False, num_workers=0)
    tt_ld = DataLoader(ArrayDataset(test_trig_nt_u8, np.full(len(test_trig_nt_u8), target_class, dtype=np.int64), tf_ev), batch_size=128, shuffle=False, num_workers=0)
    crit = nn.CrossEntropyLoss()

    teacher = copy.deepcopy(model).to(device)
    opt_t = optim.SGD(teacher.parameters(), lr=float(lr), momentum=0.9, weight_decay=5e-4)
    sch_t = optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=max(1, int(teacher_ep)))
    for _ in range(max(1, int(teacher_ep))):
        teacher.train()
        for x, y in ld_tr:
            x, y = x.to(device), y.to(device)
            opt_t.zero_grad()
            crit(teacher(x), y).backward()
            opt_t.step()
        sch_t.step()
    teacher.eval()

    student = copy.deepcopy(model).to(device)
    opt_s = optim.SGD(student.parameters(), lr=float(lr), momentum=0.9, weight_decay=5e-4)
    sch_s = optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=max(1, int(student_ep)))
    for _ in range(max(1, int(student_ep))):
        student.train()
        for x, y in ld_tr:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                t_maps = teacher.forward_multilayer_maps(x)
            s_maps = student.forward_multilayer_maps(x)
            at = sum(_at_loss(sm, tm) for sm, tm in zip(s_maps, t_maps))
            loss = crit(student(x), y) + float(beta) * at
            opt_s.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 5.0)
            opt_s.step()
        sch_s.step()

    cda, tca = _eval_clean(student, tc_ld, device, target_class)
    tasr = _eval_asr(student, tt_ld, device, target_class)
    return {
        "nad_test_cda_pct": round(cda, 2),
        "nad_test_tca_pct": round(tca, 2),
        "nad_test_asr_pct": round(tasr, 2),
    }


def run_asd_defense(
    run_id: str,
    x_train_u8: np.ndarray,
    y_train: np.ndarray,
    is_poison_mask: np.ndarray,
    x_test_u8: np.ndarray,
    y_test: np.ndarray,
    x_test_trig_nt_u8: np.ndarray,
    dataset: str,
    device: torch.device,
    arch: str = "resnet18",
    num_classes: int = 10,
    target_class: int = 0,
    no_hflip: bool = False,
    epochs: int = 120,
    warmup_epochs: int = 20,
    split_interval: int = 15,
    batch_size: int = 128,
    lr: float = 0.1,
    seed: int = 42,
) -> Dict[str, Any]:
    """Training-time Adaptive Splitting Defense (Gao et al., CVPR 2023) approximation."""
    set_seed(seed)
    mean, std = dataset_stats(dataset)
    img_sz = int(x_train_u8.shape[1])
    norm = transforms.Normalize(mean, std)
    tr_ops: List[Any] = [transforms.RandomCrop(img_sz, padding=4 if img_sz == 32 else 6)]
    if not no_hflip:
        tr_ops.append(transforms.RandomHorizontalFlip())
    tr_ops.extend([transforms.ToTensor(), norm])
    tf_tr = transforms.Compose(tr_ops)
    tf_ev = transforms.Compose([transforms.ToTensor(), norm])

    ev_tr_ld = DataLoader(ArrayDataset(x_train_u8, y_train, tf_ev), batch_size=256, shuffle=False, num_workers=0)
    tc_ld = DataLoader(ArrayDataset(x_test_u8, y_test, tf_ev), batch_size=128, shuffle=False, num_workers=0)
    tt_ld = DataLoader(ArrayDataset(x_test_trig_nt_u8, np.full(len(x_test_trig_nt_u8), target_class, dtype=np.int64), tf_ev), batch_size=128, shuffle=False, num_workers=0)

    model = build_classifier(arch, num_classes=num_classes, image_size=img_sz, device=device)
    opt = optim.SGD(model.parameters(), lr=float(lr), momentum=0.9, weight_decay=5e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(epochs)))
    crit = nn.CrossEntropyLoss()
    clean_idx = np.arange(len(y_train))
    susp_mask = np.zeros(len(y_train), dtype=bool)

    for ep in range(1, int(epochs) + 1):
        model.train()
        sub_ld = DataLoader(ArrayDataset(x_train_u8[clean_idx], y_train[clean_idx], tf_tr), batch_size=min(int(batch_size), len(clean_idx)), shuffle=True, num_workers=0)
        for x, y in sub_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            crit(model(x), y).backward()
            opt.step()
        sched.step()

        if ep == int(warmup_epochs) or (ep > int(warmup_epochs) and ep % int(split_interval) == 0):
            model.eval()
            losses_all: List[np.ndarray] = []
            with torch.no_grad():
                for x, y in ev_tr_ld:
                    x, y = x.to(device), y.to(device)
                    losses_all.append(F.cross_entropy(model(x), y, reduction="none").cpu().numpy())
            lv = np.concatenate(losses_all, axis=0)
            order = np.argsort(lv)
            keep_n = max(1, int(0.5 * len(lv)))
            clean_idx = order[:keep_n]
            susp_mask = np.ones(len(lv), dtype=bool)
            susp_mask[clean_idx] = False

    n_p = int(is_poison_mask.sum())
    hits = int(is_poison_mask[susp_mask].sum())
    cda, tca = _eval_clean(model, tc_ld, device, target_class)
    tasr = _eval_asr(model, tt_ld, device, target_class)
    return {
        "run_id": run_id,
        "asd_epochs": int(epochs),
        "asd_suspicious_count": int(susp_mask.sum()),
        "asd_poison_recall_pct": round(100.0 * hits / max(1, n_p), 2),
        "asd_poison_precision_pct": round(100.0 * hits / max(1, int(susp_mask.sum())), 2),
        "asd_test_cda_pct": round(cda, 2),
        "asd_test_tca_pct": round(tca, 2),
        "asd_test_asr_pct": round(tasr, 2),
        "test_used_for_selection": False,
    }

