"""StegaCL loss functions: FTL transforms, STE quantization, EoT, learnable trigger, SPL, and feature-space push."""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def ste_clamp01(x: torch.Tensor) -> torch.Tensor:
    """Clamp to [0, 1] in forward pass with straight-through identity gradient."""
    return x + (x.clamp(0.0, 1.0) - x).detach()


def ste_quantize_uint8(x01: torch.Tensor) -> torch.Tensor:
    """Simulate 8-bit integer rounding round(x*255)/255 in forward pass with STE gradient (Eq. 8)."""
    xc = ste_clamp01(x01)
    xq = torch.round(xc * 255.0) / 255.0
    return xc + (xq - xc).detach()


def sample_ftl_transform(
    transform_types: Sequence[str],
    cropsize: int,
    shrink_size: int,
    robust_crop_size: int,
    rng: random.Random,
) -> Tuple[str, Dict[str, List[int]]]:
    t_type = transform_types[rng.randint(0, len(transform_types) - 1)]
    params: Dict[str, List[int]] = {}
    if t_type == "sp":
        diff = cropsize - shrink_size
        params["sp"] = [rng.randint(0, diff), rng.randint(0, diff)]
    elif t_type == "cr":
        diff = cropsize - robust_crop_size
        params["cr"] = [rng.randint(0, diff), rng.randint(0, diff)]
    return t_type, params


def data_transform(
    img: torch.Tensor,
    transform_type: str,
    params: Dict[str, List[int]],
    cropsize: int = 32,
    shrink_size: int = 28,
    robust_crop_size: int = 28,
) -> torch.Tensor:
    """Differentiable SDriBA FTL transformations: none, flip, sp (shrink-and-pad), cr (crop-and-resize)."""
    if transform_type == "none":
        return img
    if transform_type == "flip":
        return torch.flip(img, dims=[3])
    if transform_type == "sp":
        left_pad, up_pad = params["sp"]
        shrunk = F.interpolate(img, [shrink_size, shrink_size], mode="bilinear", align_corners=False)
        diff = cropsize - shrink_size
        return F.pad(shrunk, [left_pad, diff - left_pad, up_pad, diff - up_pad], mode="constant", value=0.0)
    if transform_type == "cr":
        k, j = params["cr"]
        cropped = img[:, :, k:k + robust_crop_size, j:j + robust_crop_size]
        return F.interpolate(cropped, [cropsize, cropsize], mode="bilinear", align_corners=False)
    raise ValueError(f"Unsupported FTL transform: {transform_type}")


class DifferentiableSSIMLoss(nn.Module):
    """11x11 Gaussian differentiable SSIM loss returning (1 - mean SSIM) (Eq. 12)."""

    def __init__(self, window_size: int = 11, sigma: float = 1.5, channels: int = 3):
        super().__init__()
        self.window_size = int(window_size)
        self.channels = int(channels)
        coords = torch.arange(self.window_size, dtype=torch.float32) - (self.window_size // 2)
        g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
        g = g / g.sum()
        kernel = (g[:, None] * g[None, :]).view(1, 1, self.window_size, self.window_size).repeat(self.channels, 1, 1, 1)
        self.register_buffer("window", kernel)

    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        pad = self.window_size // 2
        w = self.window.to(dtype=img1.dtype, device=img1.device)
        mu1 = F.conv2d(img1, w, padding=pad, groups=self.channels)
        mu2 = F.conv2d(img2, w, padding=pad, groups=self.channels)
        mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
        s1_sq = F.conv2d(img1 * img1, w, padding=pad, groups=self.channels) - mu1_sq
        s2_sq = F.conv2d(img2 * img2, w, padding=pad, groups=self.channels) - mu2_sq
        s12 = F.conv2d(img1 * img2, w, padding=pad, groups=self.channels) - mu1_mu2
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * s12 + c2)) / ((mu1_sq + mu2_sq + c1) * (s1_sq + s2_sq + c2) + 1e-8)
        return 1.0 - ssim_map.mean()


class ClassifierEoTTransform(nn.Module):
    """Paired classifier-side Expectation over Transformation (Eq. 9)."""

    def __init__(
        self,
        transform_types: Sequence[str] = ("none", "hflip", "sp", "cr", "pad4_crop32"),
        cropsize: int = 32,
        shrink_size: int = 28,
        robust_crop_size: int = 28,
        pad_size: int = 4,
        noise_std: float = 0.01,
    ):
        super().__init__()
        self.transform_types = list(transform_types)
        self.cropsize = int(cropsize)
        self.shrink_size = int(shrink_size)
        self.robust_crop_size = int(robust_crop_size)
        self.pad_size = int(pad_size)
        self.noise_std = float(noise_std)

    def _apply_one(self, img: torch.Tensor, t_name: str, params: Dict[str, Any]) -> torch.Tensor:
        if t_name == "none":
            return img
        if t_name == "hflip":
            return torch.flip(img, dims=[3])
        if t_name in ("sp", "cr"):
            return data_transform(img, t_name, params, self.cropsize, self.shrink_size, self.robust_crop_size)
        if t_name.startswith("pad") and "_crop" in t_name:
            i0, j0 = params[t_name]
            padded = F.pad(img, [self.pad_size] * 4, mode="constant", value=0.0)
            return padded[:, :, i0:i0 + self.cropsize, j0:j0 + self.cropsize]
        raise ValueError(f"Unsupported EoT transform: {t_name}")

    def sample_spec(self, rng: random.Random) -> Tuple[str, Dict[str, Any]]:
        t_name = self.transform_types[rng.randint(0, len(self.transform_types) - 1)]
        params: Dict[str, Any] = {}
        if t_name == "sp":
            d = self.cropsize - self.shrink_size
            params["sp"] = [rng.randint(0, d), rng.randint(0, d)]
        elif t_name == "cr":
            d = self.cropsize - self.robust_crop_size
            params["cr"] = [rng.randint(0, d), rng.randint(0, d)]
        elif t_name.startswith("pad") and "_crop" in t_name:
            m = 2 * self.pad_size
            params[t_name] = [rng.randint(0, m), rng.randint(0, m)]
        return t_name, params

    def forward_pair(
        self,
        steg01: torch.Tensor,
        cover01: torch.Tensor,
        rng: random.Random,
        add_noise: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        t_name, params = self.sample_spec(rng)
        p_t = self._apply_one(steg01, t_name, params)
        c_t = self._apply_one(cover01, t_name, params)
        if add_noise and self.noise_std > 0.0:
            p_t = (p_t + torch.randn_like(p_t) * self.noise_std).clamp(0.0, 1.0)
        return p_t, c_t, t_name


class LearnableTrigger(nn.Module):
    """Sigmoid-parameterized jointly optimizable secret trigger image t = sigmoid(u) (Eq. 13)."""

    def __init__(self, init_trigger_01: torch.Tensor, learnable: bool = True):
        super().__init__()
        if init_trigger_01.dim() == 3:
            init_trigger_01 = init_trigger_01.unsqueeze(0)
        clamped = init_trigger_01.detach().clone().clamp(1e-4, 1.0 - 1e-4)
        self.logits = nn.Parameter(torch.log(clamped / (1.0 - clamped)), requires_grad=bool(learnable))

    def forward(self) -> torch.Tensor:
        return torch.sigmoid(self.logits)


class OriginalFTLLoss(nn.Module):
    """Original SDriBA-FTL steganographic loss (Eq. 3)."""

    def __init__(self, lambda_rec: float = 5.0, lambda_guide: float = 1.0, lambda_lf: float = 1.0):
        super().__init__()
        self.lambda_rec = float(lambda_rec)
        self.lambda_guide = float(lambda_guide)
        self.lambda_lf = float(lambda_lf)

    def forward(
        self,
        steg_img: torch.Tensor,
        cover_img: torch.Tensor,
        secret_rev: torch.Tensor,
        secret_target: torch.Tensor,
        steg_dwt: torch.Tensor,
        cover_dwt: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = float(max(1, cover_img.size(0)))
        g = F.mse_loss(steg_img, cover_img, reduction="sum") / b
        r = F.mse_loss(secret_rev, secret_target, reduction="sum") / b
        l = F.mse_loss(steg_dwt.narrow(1, 0, 3), cover_dwt.narrow(1, 0, 3), reduction="sum") / b
        tot = self.lambda_rec * r + self.lambda_guide * g + self.lambda_lf * l
        return tot, {"g_loss": float(g.item()), "r_loss": float(r.item()), "l_loss": float(l.item()), "orig_total": float(tot.item())}


class SemanticPreservationLoss(nn.Module):
    """Diagnostic Semantic Preservation Loss (SPL, Eq. 4) on frozen reference features."""

    def __init__(self, surrogate: nn.Module, layer_index: int = 52):
        super().__init__()
        self.surrogate = surrogate
        self.layer_index = int(layer_index)

    def forward(self, steg_img: torch.Tensor, cover_img: torch.Tensor) -> Tuple[torch.Tensor, float]:
        with torch.no_grad():
            c_map = self.surrogate.forward_multilayer(cover_img.clamp(0.0, 1.0), layer_indices=(self.layer_index,))
            fc = next(iter(c_map.values())).detach()
        p_map = self.surrogate.forward_multilayer(steg_img.clamp(0.0, 1.0), layer_indices=(self.layer_index,))
        fp = next(iter(p_map.values()))
        cos = F.cosine_similarity(fc, fp, dim=-1, eps=1e-8)
        loss = (1.0 - cos).mean()
        return loss, float(cos.mean().item())


class StegaCLAdaptationLoss(nn.Module):
    """Full StegaCL offline generator adaptation objective (Eqs. 6, 7, 10, 11, 12, 14)."""

    def __init__(
        self,
        surrogate: nn.Module,
        target_class: int = 0,
        lambda_guide: float = 0.20,
        lambda_rec: float = 1.0,
        lambda_lf: float = 0.02,
        target_psnr_db: float = 32.5,
        lambda_barrier: float = 15.0,
        lambda_ssim: float = 2.0,
        lambda_push: float = 2.5,
        lambda_cons: float = 2.0,
        eot_k: int = 2,
        eot_transforms: Sequence[str] = ("none", "hflip", "sp", "cr", "pad4_crop32"),
        eot_noise_std: float = 0.01,
        use_ste_uint8: bool = True,
        cropsize: int = 32,
        shrink_size: int = 28,
        robust_crop_size: int = 28,
        pad_size: int = 4,
    ):
        super().__init__()
        self.surrogate = surrogate
        self.target_class = int(target_class)
        self.lambda_guide = float(lambda_guide)
        self.lambda_rec = float(lambda_rec)
        self.lambda_lf = float(lambda_lf)
        self.target_psnr_db = float(target_psnr_db)
        self.lambda_barrier = float(lambda_barrier)
        self.lambda_ssim = float(lambda_ssim)
        self.lambda_push = float(lambda_push)
        self.lambda_cons = float(lambda_cons)
        self.eot_k = max(1, int(eot_k))
        self.use_ste_uint8 = bool(use_ste_uint8)
        self.ssim_fn = DifferentiableSSIMLoss()
        self.eot = ClassifierEoTTransform(
            transform_types=eot_transforms,
            cropsize=cropsize,
            shrink_size=shrink_size,
            robust_crop_size=robust_crop_size,
            pad_size=pad_size,
            noise_std=eot_noise_std,
        )

    def forward(
        self,
        steg_img: torch.Tensor,
        cover_img: torch.Tensor,
        secret_rev: torch.Tensor,
        secret_target: torch.Tensor,
        steg_dwt: torch.Tensor,
        cover_dwt: torch.Tensor,
        rng: random.Random,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        b = max(1, cover_img.size(0))
        per_sample_g = ((steg_img - cover_img) ** 2).view(b, -1).sum(dim=1)
        g_loss = per_sample_g.mean()
        g_budget = float(cover_img[0].numel()) * (10.0 ** (-self.target_psnr_db / 10.0))
        excess = F.relu(per_sample_g - g_budget)
        l_bar = (excess + excess.pow(2)).mean()
        r_loss = F.mse_loss(secret_rev, secret_target, reduction="sum") / float(b)
        l_loss = F.mse_loss(steg_dwt.narrow(1, 0, 3), cover_dwt.narrow(1, 0, 3), reduction="sum") / float(b)

        p_q = ste_quantize_uint8(steg_img) if self.use_ste_uint8 else ste_clamp01(steg_img)
        ssim_loss = self.ssim_fn(p_q, cover_img)

        target_vec = torch.full((b,), self.target_class, dtype=torch.long, device=cover_img.device)
        push_terms: List[torch.Tensor] = []
        cons_terms: List[torch.Tensor] = []
        surr_hits, surr_tot = 0, 0

        for _ in range(self.eot_k):
            p_eot, c_eot, _ = self.eot.forward_pair(p_q, cover_img, rng=rng, add_noise=True)
            with torch.no_grad():
                c_feats, _ = self.surrogate.forward_features_and_logits(c_eot)
            p_feats, p_logits = self.surrogate.forward_features_and_logits(p_eot)

            push_terms.append(F.cross_entropy(p_logits, target_vec))
            surr_hits += int((p_logits.argmax(dim=1) == self.target_class).sum().item())
            surr_tot += b

            for fp, fc in zip(p_feats, c_feats):
                delta = fp - fc.detach()
                mean_dir = F.normalize(delta.mean(dim=0, keepdim=True), dim=-1, eps=1e-8).detach()
                cos_align = F.cosine_similarity(delta, mean_dir.expand_as(delta), dim=-1, eps=1e-8)
                cons_terms.append((1.0 - cos_align).mean())

        l_push = torch.stack(push_terms).mean()
        l_cons = torch.stack(cons_terms).mean()

        total = (
            self.lambda_guide * g_loss
            + self.lambda_rec * r_loss
            + self.lambda_lf * l_loss
            + self.lambda_barrier * l_bar
            + self.lambda_ssim * ssim_loss
            + self.lambda_push * l_push
            + self.lambda_cons * l_cons
        )
        return total, {
            "total": float(total.item()),
            "g_loss": float(g_loss.item()),
            "l_bar": float(l_bar.item()),
            "r_loss": float(r_loss.item()),
            "l_loss": float(l_loss.item()),
            "ssim_loss": float(ssim_loss.item()),
            "l_push": float(l_push.item()),
            "l_cons": float(l_cons.item()),
            "train_surr_eot_asr": 100.0 * surr_hits / max(1, surr_tot),
        }


def compute_linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    """Linear Centered Kernel Alignment between two paired feature matrices [N, D]."""
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    dot = float(np.linalg.norm(xc.T @ yc, ord="fro") ** 2)
    nx = float(np.linalg.norm(xc.T @ xc, ord="fro"))
    ny = float(np.linalg.norm(yc.T @ yc, ord="fro"))
    return dot / max(nx * ny, 1e-12)


def compute_linear_probe_auroc(clean_feats: np.ndarray, stego_feats: np.ndarray, seed: int = 42) -> float:
    """50/50 split L-BFGS logistic linear-probe AUROC distinguishing clean vs. stego features."""
    rng = np.random.default_rng(seed)
    n = len(clean_feats)
    perm = rng.permutation(n)
    half = max(1, n // 2)
    tr_p, te_p = perm[:half], perm[half:]
    if len(te_p) == 0:
        te_p = tr_p

    x_tr = np.concatenate([clean_feats[tr_p], stego_feats[tr_p]], axis=0)
    y_tr = np.concatenate([np.zeros(len(tr_p)), np.ones(len(tr_p))])
    x_te = np.concatenate([clean_feats[te_p], stego_feats[te_p]], axis=0)
    y_te = np.concatenate([np.zeros(len(te_p)), np.ones(len(te_p))])

    scaler = StandardScaler()
    x_tr = scaler.fit_transform(x_tr)
    x_te = scaler.transform(x_te)
    clf = LogisticRegression(solver="lbfgs", max_iter=300, C=1.0, random_state=seed)
    clf.fit(x_tr, y_tr)
    probs = clf.predict_proba(x_te)[:, 1]
    return float(roc_auc_score(y_te, probs))

