"""Four-family backdoor defense suite: STRIP, Neural Cleanse, Fine-Pruning (+CleanFT), Spectral Signatures & AC."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score
from torch.utils.data import DataLoader
from torchvision import transforms

from .attacks import AttackBundle, apply_train_poison
from .datasets import ArrayDataset
from .utils import dataset_stats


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
        "spectral_recall_top1p5x_pct": round(spec_rec, 4),
        "ac_silhouette": round(sil, 4),
        "ac_smaller_cluster_size": int(sm.sum()),
        "ac_smaller_cluster_poison_recall_pct": round(100.0 * hits / max(1, n_p), 4),
        "ac_smaller_cluster_poison_precision_pct": round(100.0 * hits / max(1, int(sm.sum())), 4),
    }

