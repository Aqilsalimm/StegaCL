"""Attack engine: hard-sample selection, PGD pre-hardening, StegaCL INN-FTL, baselines, and secret recovery."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from PIL import Image
from torchvision import transforms

from .hinet import load_hinet_checkpoint
from .models import NonInvStegoUNet
from .utils import save_json, set_seed, sha256_file


@dataclass
class AttackBundle:
    method: str
    device: torch.device
    image_size: int = 32
    net: Optional[nn.Module] = None
    dwt: Optional[nn.Module] = None
    iwt: Optional[nn.Module] = None
    noninv_net: Optional[nn.Module] = None
    trigger_tensor: Optional[torch.Tensor] = None  # [3, H, W] in [0, 1]
    trigger_u8: Optional[np.ndarray] = None        # [H, W, 3] uint8
    blend_alpha: float = 0.2
    patch_size: int = 3
    pixel_value: int = 255
    linf_eps_255: Optional[float] = None
    additive_delta_01: Optional[np.ndarray] = None  # [H, W, 3] float32 in [-eps, +eps]
    test_mult: float = 1.0
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None


def load_trigger_u8(trigger_path: str | Path, image_size: int = 32) -> np.ndarray:
    img = Image.open(str(trigger_path)).convert("RGB")
    if img.size != (image_size, image_size):
        img = img.resize((image_size, image_size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype=np.uint8)


def select_hard_target_indices(
    train_images_u8: np.ndarray,
    train_labels: np.ndarray,
    train_indices: Sequence[int],
    surrogate: nn.Module,
    target_class: int,
    poison_count: int,
    mode: str = "hard_top_k",
    seed: int = 42,
    device: Optional[torch.device] = None,
    batch_size: int = 256,
    out_manifest_csv: Optional[Path] = None,
    out_meta_json: Optional[Path] = None,
) -> Tuple[Set[int], pd.DataFrame, Dict[str, Any]]:
    """Rank target-class training images by surrogate cross-entropy loss (Eq. 15) with 0 label flips."""
    if mode not in ("hard_top_k", "random"):
        raise ValueError(f"Unsupported selection mode: {mode}")
    target_ids = sorted(int(i) for i in train_indices if int(train_labels[i]) == int(target_class))
    if poison_count > len(target_ids):
        raise ValueError(f"poison_count={poison_count} exceeds available target samples={len(target_ids)}")

    dev = device or next(surrogate.parameters()).device
    surrogate.eval()
    losses_map: Dict[int, float] = {}
    margins_map: Dict[int, float] = {}
    with torch.no_grad():
        for s in range(0, len(target_ids), batch_size):
            batch_ids = target_ids[s:s + batch_size]
            arr = train_images_u8[batch_ids].astype(np.float32) / 255.0
            x_t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(dev)
            logits = surrogate(x_t)
            y_t = torch.full((len(batch_ids),), int(target_class), dtype=torch.long, device=dev)
            ce = F.cross_entropy(logits, y_t, reduction="none")
            tgt_l = logits[:, int(target_class)]
            mask = torch.ones_like(logits, dtype=torch.bool)
            mask[:, int(target_class)] = False
            margin = tgt_l - logits.masked_fill(~mask, -1e9).max(dim=1).values
            for idx, lv, mv in zip(batch_ids, ce.cpu().tolist(), margin.cpu().tolist()):
                losses_map[int(idx)] = float(lv)
                margins_map[int(idx)] = float(mv)

    if mode == "hard_top_k":
        ranked = sorted(target_ids, key=lambda idx: (-losses_map[idx], margins_map[idx], idx))
    else:
        rng = np.random.default_rng(seed)
        ranked = [target_ids[int(i)] for i in rng.permutation(len(target_ids))]

    rank_lookup = {idx: r + 1 for r, idx in enumerate(ranked)}
    poison_set = set(ranked[:poison_count])
    assert len(poison_set) == poison_count
    assert all(int(train_labels[i]) == int(target_class) for i in poison_set), "Clean-label violation!"

    rows = [
        {
            "split_pos": pos,
            "dataset_idx": int(idx),
            "true_label": int(train_labels[idx]),
            "assigned_label": int(train_labels[idx]),
            "is_poisoned": idx in poison_set,
            "surrogate_loss": losses_map.get(int(idx), float("nan")),
            "surrogate_margin": margins_map.get(int(idx), float("nan")),
            "target_hardness_rank": rank_lookup.get(int(idx), -1),
        }
        for pos, idx in enumerate(sorted(int(i) for i in train_indices))
    ]
    df = pd.DataFrame(rows)
    reserve_set = set(target_ids) - poison_set
    summary = {
        "selection_mode": mode,
        "target_class": int(target_class),
        "n_train_total": len(train_indices),
        "n_target_total": len(target_ids),
        "poison_count": int(poison_count),
        "clean_reserve_count": int(len(reserve_set)),
        "clean_label_violations": 0,
        "poisoned_mean_surr_loss": float(np.mean([losses_map[i] for i in poison_set])) if poison_set else 0.0,
        "reserve_mean_surr_loss": float(np.mean([losses_map[i] for i in reserve_set])) if reserve_set else 0.0,
    }
    if out_manifest_csv is not None:
        out_manifest_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_manifest_csv, index=False)
    if out_meta_json is not None:
        save_json(summary, out_meta_json)
    return poison_set, df, summary


def harden_target_covers_pgd(
    imgs_u8: np.ndarray,
    surrogate: nn.Module,
    target_class: int,
    eps_255: float = 4.0,
    steps: int = 10,
    step_size_255: float = 1.0,
    device: Optional[torch.device] = None,
    batch_size: int = 128,
) -> np.ndarray:
    """Poison-time bounded untargeted PGD-Linf pre-hardening away from target_class (Eq. 5)."""
    if eps_255 <= 0.0 or steps <= 0 or len(imgs_u8) == 0:
        return imgs_u8.copy()
    dev = device or next(surrogate.parameters()).device
    surrogate.eval()
    eps = float(eps_255) / 255.0
    alpha = float(step_size_255) / 255.0
    chunks: List[np.ndarray] = []
    for s in range(0, len(imgs_u8), batch_size):
        arr = imgs_u8[s:s + batch_size].astype(np.float32) / 255.0
        x0 = torch.from_numpy(arr).permute(0, 3, 1, 2).to(dev)
        y_t = torch.full((x0.size(0),), int(target_class), dtype=torch.long, device=dev)
        x_adv = x0.clone().detach()
        for _ in range(int(steps)):
            x_adv.requires_grad_(True)
            loss = F.cross_entropy(surrogate(x_adv), y_t, reduction="mean")
            grad = torch.autograd.grad(loss, x_adv, only_inputs=True)[0]
            with torch.no_grad():
                x_adv = x_adv + alpha * grad.sign()
                delta = torch.clamp(x_adv - x0, min=-eps, max=eps)
                x_adv = torch.clamp(x0 + delta, min=0.0, max=1.0).detach()
        chunks.append((x_adv.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    return np.concatenate(chunks, axis=0)


def optimize_narcissus_trigger(
    surrogate: nn.Module,
    target_imgs_u8: np.ndarray,
    target_class: int = 0,
    eps_255: float = 16.0,
    steps: int = 200,
    lr: float = 0.01,
    batch_size: int = 64,
    no_hflip: bool = False,
    device: Optional[torch.device] = None,
    seed: int = 42,
) -> np.ndarray:
    """Clean-label Narcissus-style (Zeng et al., ACM CCS 2023) universal additive trigger."""
    set_seed(seed)
    dev = device or next(surrogate.parameters()).device
    h, w = int(target_imgs_u8.shape[1]), int(target_imgs_u8.shape[2])
    pad = 6 if h == 64 else 4
    eps = float(eps_255) / 255.0
    delta = torch.zeros((1, 3, h, w), device=dev, requires_grad=True)
    opt = optim.Adam([delta], lr=float(lr))
    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed)
    surrogate.eval()

    for _ in range(int(steps)):
        idx = rng.integers(0, len(target_imgs_u8), size=min(int(batch_size), len(target_imgs_u8)))
        x = torch.from_numpy(target_imgs_u8[idx].astype(np.float32) / 255.0).permute(0, 3, 1, 2).to(dev)
        xp = (x + delta).clamp(0.0, 1.0)
        xp_pad = F.pad(xp, [pad] * 4, mode="reflect")
        i0, j0 = py_rng.randint(0, 2 * pad), py_rng.randint(0, 2 * pad)
        xt = xp_pad[:, :, i0:i0 + h, j0:j0 + w]
        if (not no_hflip) and (py_rng.random() < 0.5):
            xt = torch.flip(xt, dims=[3])
        y = torch.full((xt.size(0),), int(target_class), dtype=torch.long, device=dev)
        feats, logits = surrogate.forward_features_and_logits(xt)
        with torch.no_grad():
            cf, _ = surrogate.forward_features_and_logits(x)
            centroid = cf[0].mean(dim=0, keepdim=True)
        loss = F.cross_entropy(logits, y) + 0.1 * F.mse_loss(feats[0], centroid.expand_as(feats[0]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            delta.clamp_(-eps, eps)

    return delta.detach().squeeze(0).permute(1, 2, 0).cpu().numpy().astype(np.float32)


def audit_eq15_manifest(manifest_or_df: Union[str, Path, pd.DataFrame]) -> Dict[str, Any]:
    """Summarize Eq. (15) surrogate loss and margin separation between poisoned and reserve target samples."""
    df = pd.read_csv(manifest_or_df) if isinstance(manifest_or_df, (str, Path)) else manifest_or_df.copy()
    if "true_label" in df.columns and "is_poisoned" in df.columns:
        tgt_vals = df.loc[df["is_poisoned"].astype(bool), "true_label"].unique()
        if len(tgt_vals) > 0:
            df = df[df["true_label"] == tgt_vals[0]].copy()
    p_df = df[df["is_poisoned"].astype(bool)]
    r_df = df[~df["is_poisoned"].astype(bool)]
    p_ls = p_df["surrogate_loss"].astype(float).to_numpy()
    r_ls = r_df["surrogate_loss"].astype(float).to_numpy()
    p_mg = p_df["surrogate_margin"].astype(float).to_numpy()
    r_mg = r_df["surrogate_margin"].astype(float).to_numpy()
    return {
        "n_target_total": int(len(df)),
        "poison_count": int(len(p_df)),
        "reserve_count": int(len(r_df)),
        "poison_loss_mean": round(float(np.mean(p_ls)), 6) if len(p_ls) else 0.0,
        "poison_loss_median": round(float(np.median(p_ls)), 6) if len(p_ls) else 0.0,
        "poison_loss_max": round(float(np.max(p_ls)), 6) if len(p_ls) else 0.0,
        "poison_gt_0p01": int(np.sum(p_ls > 0.01)) if len(p_ls) else 0,
        "reserve_loss_mean": round(float(np.mean(r_ls)), 6) if len(r_ls) else 0.0,
        "reserve_loss_median": round(float(np.median(r_ls)), 6) if len(r_ls) else 0.0,
        "poison_margin_mean": round(float(np.mean(p_mg)), 4) if len(p_mg) else 0.0,
        "reserve_margin_mean": round(float(np.mean(r_mg)), 4) if len(r_mg) else 0.0,
    }


def apply_additive_trigger(imgs_u8: np.ndarray, delta_01: np.ndarray, mult: float = 1.0) -> np.ndarray:
    if len(imgs_u8) == 0:
        return imgs_u8.copy()
    x = imgs_u8.astype(np.float32) / 255.0 + float(mult) * delta_01.astype(np.float32)[None, :, :, :]
    return np.clip(np.round(x * 255.0), 0, 255).astype(np.uint8)


def build_attack_bundle(
    method: str,
    image_size: int,
    device: torch.device,
    ftl_ckpt_path: Optional[str | Path] = None,
    trigger_path: Optional[str | Path] = None,
    baseline_cfg: Optional[Dict[str, Any]] = None,
    additive_delta_01: Optional[np.ndarray] = None,
    additive_delta_path: Optional[str | Path] = None,
    test_mult: float = 1.0,
    linf_eps_255: Optional[float] = None,
) -> AttackBundle:
    m = method.strip().lower()
    bc = baseline_cfg or {}
    if m == "clean_0pct":
        return AttackBundle(method=m, device=device, image_size=image_size)
    if m in ("stegacl", "ours_inn_ftl", "sdriba_vanilla_ftl", "vanilla_sdriba"):
        net, dwt, iwt, ckpt_trig, info = load_hinet_checkpoint(ftl_ckpt_path, device=device)
        net.eval()
        stored_linf = linf_eps_255
        if ftl_ckpt_path is not None and stored_linf is None:
            raw_obj = torch.load(str(ftl_ckpt_path), map_location="cpu", weights_only=False)
            if isinstance(raw_obj, dict) and raw_obj.get("linf_eps_255") is not None:
                stored_linf = float(raw_obj["linf_eps_255"])
        if ckpt_trig is not None:
            trig_t = ckpt_trig
            if trig_t.shape[-1] != image_size or trig_t.shape[-2] != image_size:
                trig_t = F.interpolate(trig_t.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
            trig_u8 = (trig_t.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        else:
            if trigger_path is None:
                raise ValueError(f"trigger_path required when {ftl_ckpt_path} does not embed trigger_tensor.")
            trig_u8 = load_trigger_u8(trigger_path, image_size=image_size)
            trig_t = transforms.ToTensor()(Image.fromarray(trig_u8)).to(device)
        return AttackBundle(
            method=m,
            device=device,
            image_size=image_size,
            net=net,
            dwt=dwt,
            iwt=iwt,
            trigger_tensor=trig_t.detach(),
            trigger_u8=trig_u8,
            linf_eps_255=stored_linf,
            checkpoint_path=info["path"],
            checkpoint_sha256=info["sha256"],
        )
    if m in ("cssba_noninv", "noninv_unet"):
        if ftl_ckpt_path is None:
            raise ValueError(f"ftl_ckpt_path required for {m}.")
        raw = torch.load(str(ftl_ckpt_path), map_location=device, weights_only=False)
        base = int(bc.get("unet_base", 70))
        unet = NonInvStegoUNet(in_ch=6, base=base).to(device)
        sd = raw["state_dict"] if isinstance(raw, dict) and "state_dict" in raw else raw
        unet.load_state_dict(sd, strict=True)
        unet.eval()
        if isinstance(raw, dict) and raw.get("trigger_tensor") is not None:
            trig_t = raw["trigger_tensor"].to(device)
            if trig_t.dim() == 4:
                trig_t = trig_t.squeeze(0)
            if trig_t.shape[-1] != image_size or trig_t.shape[-2] != image_size:
                trig_t = F.interpolate(trig_t.unsqueeze(0), size=(image_size, image_size), mode="bilinear", align_corners=False).squeeze(0)
            trig_u8 = (trig_t.clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
        else:
            if trigger_path is None:
                raise ValueError(f"trigger_path required for {m}.")
            trig_u8 = load_trigger_u8(trigger_path, image_size=image_size)
            trig_t = transforms.ToTensor()(Image.fromarray(trig_u8)).to(device)
        return AttackBundle(
            method=m,
            device=device,
            image_size=image_size,
            noninv_net=unet,
            trigger_tensor=trig_t.detach(),
            trigger_u8=trig_u8,
            checkpoint_path=str(ftl_ckpt_path),
            checkpoint_sha256=sha256_file(ftl_ckpt_path),
        )
    if m == "narcissus":
        delta = additive_delta_01
        ckpt_p = str(additive_delta_path) if additive_delta_path is not None else None
        ckpt_sha = sha256_file(additive_delta_path) if additive_delta_path is not None else None
        if delta is None:
            if additive_delta_path is None:
                raise ValueError("narcissus requires additive_delta_01 or additive_delta_path.")
            delta = np.load(str(additive_delta_path)).astype(np.float32)
        return AttackBundle(
            method=m,
            device=device,
            image_size=image_size,
            additive_delta_01=delta.astype(np.float32),
            test_mult=float(test_mult),
            checkpoint_path=ckpt_p,
            checkpoint_sha256=ckpt_sha,
        )
    if m == "badnets_c":
        return AttackBundle(method=m, device=device, image_size=image_size, patch_size=int(bc.get("patch_size", 3)))
    if m == "blended_c":
        tp = trigger_path or bc.get("trigger_image")
        if tp is None:
            raise ValueError("blended_c requires trigger_path.")
        trig_u8 = load_trigger_u8(tp, image_size=image_size)
        return AttackBundle(
            method=m,
            device=device,
            image_size=image_size,
            trigger_u8=trig_u8,
            blend_alpha=float(bc.get("blend_alpha", 0.2)),
            checkpoint_path=str(tp),
            checkpoint_sha256=sha256_file(tp),
        )
    if m in ("lc_eps8", "lc_eps4"):
        return AttackBundle(
            method=m,
            device=device,
            image_size=image_size,
            patch_size=int(bc.get("patch_size", 3)),
            pixel_value=int(bc.get("pixel_value", 255)),
        )
    raise ValueError(f"Unsupported attack method: {method}")


def embed_noninv_u8_batch(
    imgs_u8: np.ndarray,
    net: nn.Module,
    secret_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    net.eval()
    chunks: List[np.ndarray] = []
    if secret_t.dim() == 4:
        secret_t = secret_t.squeeze(0)
    with torch.no_grad():
        for s in range(0, len(imgs_u8), batch_size):
            arr = imgs_u8[s:s + batch_size].astype(np.float32) / 255.0
            cov = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)
            sec = secret_t.unsqueeze(0).repeat(cov.size(0), 1, 1, 1).to(device)
            steg = net(cov, sec).clamp(0.0, 1.0)
            chunks.append((steg.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    h, w = int(secret_t.shape[-2]), int(secret_t.shape[-1])
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, h, w, 3), dtype=np.uint8)


def embed_inn_u8_batch(
    imgs_u8: np.ndarray,
    net: nn.Module,
    dwt: nn.Module,
    iwt: nn.Module,
    secret_t: torch.Tensor,
    device: torch.device,
    batch_size: int = 128,
    linf_eps_255: Optional[float] = None,
) -> np.ndarray:
    net.eval()
    to_t = transforms.ToTensor()
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for s in range(0, len(imgs_u8), batch_size):
            arr = imgs_u8[s:s + batch_size]
            cov = torch.stack([to_t(Image.fromarray(x)) for x in arr]).to(device)
            sec = secret_t.unsqueeze(0).repeat(cov.size(0), 1, 1, 1)
            out = net(torch.cat([dwt(cov), dwt(sec)], dim=1))
            steg = iwt(out.narrow(1, 0, 12)).clamp(0.0, 1.0)
            if linf_eps_255 is not None:
                eps = float(linf_eps_255) / 255.0
                steg = (cov + (steg - cov).clamp(-eps, eps)).clamp(0.0, 1.0)
            chunks.append((steg.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    h, w = int(secret_t.shape[-2]), int(secret_t.shape[-1])
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, h, w, 3), dtype=np.uint8)


def recover_trigger_u8_batch(
    poisoned_u8: np.ndarray,
    bundle: AttackBundle,
    batch_size: int = 128,
    seed: int = 12345,
    linf_eps_255: Optional[float] = None,
) -> np.ndarray:
    """Inverse HiNet branch secret trigger recovery."""
    assert bundle.net is not None and bundle.dwt is not None and bundle.iwt is not None
    bundle.net.eval()
    to_t = transforms.ToTensor()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    chunks: List[np.ndarray] = []
    use_linf = linf_eps_255 if linf_eps_255 is not None else bundle.linf_eps_255
    with torch.no_grad():
        for s in range(0, len(poisoned_u8), batch_size):
            arr = poisoned_u8[s:s + batch_size]
            st_t = torch.stack([to_t(Image.fromarray(x)) for x in arr]).to(bundle.device)
            if use_linf is not None:
                st_t = st_t.clamp(0.0, 1.0)
            st_dwt = bundle.dwt(st_t)
            z = torch.randn(st_dwt.shape, generator=gen, dtype=st_dwt.dtype).to(bundle.device)
            rev = bundle.net(torch.cat([st_dwt, z], dim=1), rev=True)
            sec_rev = bundle.iwt(rev.narrow(1, 12, rev.shape[1] - 12)).clamp(0.0, 1.0)
            chunks.append((sec_rev.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8))
    sz = bundle.image_size
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, sz, sz, 3), dtype=np.uint8)


def apply_trigger_only(imgs_u8: np.ndarray, bundle: AttackBundle, batch_size: int = 128, mult: float = 1.0) -> np.ndarray:
    if len(imgs_u8) == 0 or bundle.method == "clean_0pct":
        return imgs_u8.copy()
    if bundle.method in ("stegacl", "ours_inn_ftl", "sdriba_vanilla_ftl", "vanilla_sdriba"):
        assert bundle.net is not None and bundle.dwt is not None and bundle.iwt is not None and bundle.trigger_tensor is not None
        return embed_inn_u8_batch(
            imgs_u8, bundle.net, bundle.dwt, bundle.iwt, bundle.trigger_tensor,
            bundle.device, batch_size=batch_size, linf_eps_255=bundle.linf_eps_255,
        )
    if bundle.method in ("cssba_noninv", "noninv_unet"):
        assert bundle.noninv_net is not None and bundle.trigger_tensor is not None
        return embed_noninv_u8_batch(imgs_u8, bundle.noninv_net, bundle.trigger_tensor, bundle.device, batch_size=batch_size)
    if bundle.method == "narcissus":
        assert bundle.additive_delta_01 is not None
        return apply_additive_trigger(imgs_u8, bundle.additive_delta_01, mult=mult)
    if bundle.method == "badnets_c":
        out = imgs_u8.copy()
        h, w = out.shape[1], out.shape[2]
        p = bundle.patch_size
        checker = np.zeros((p, p, 3), dtype=np.uint8)
        for r in range(p):
            for c in range(p):
                if (r + c) % 2 == 0:
                    checker[r, c, :] = 255
        out[:, h - p:h, w - p:w, :] = checker[None, :, :, :]
        return out
    if bundle.method == "blended_c":
        assert bundle.trigger_u8 is not None
        a = bundle.blend_alpha
        blended = (1.0 - a) * imgs_u8.astype(np.float32) + a * bundle.trigger_u8.astype(np.float32)[None, :, :, :]
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)
    if bundle.method in ("lc_eps8", "lc_eps4"):
        out = imgs_u8.copy()
        h, w = out.shape[1], out.shape[2]
        p, v = bundle.patch_size, np.uint8(bundle.pixel_value)
        out[:, :p, :p, :] = v
        out[:, :p, w - p:w, :] = v
        out[:, h - p:h, :p, :] = v
        out[:, h - p:h, w - p:w, :] = v
        return out
    raise ValueError(f"Unsupported attack method: {bundle.method}")


def apply_train_poison(
    clean_subset_u8: np.ndarray,
    bundle: AttackBundle,
    surrogate: Optional[nn.Module],
    target_class: int,
    adv_eps_255: float = 0.0,
    adv_steps: int = 10,
    adv_step_size_255: float = 1.0,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    if adv_eps_255 > 0.0:
        if surrogate is None:
            raise ValueError(f"Surrogate required for PGD hardening (eps={adv_eps_255}).")
        hard = harden_target_covers_pgd(
            clean_subset_u8, surrogate, target_class,
            eps_255=adv_eps_255, steps=adv_steps, step_size_255=adv_step_size_255,
            device=bundle.device, batch_size=batch_size,
        )
    else:
        hard = clean_subset_u8.copy()
    pois = apply_trigger_only(hard, bundle, batch_size=batch_size, mult=1.0)
    trig_only = pois if adv_eps_255 <= 0.0 else apply_trigger_only(clean_subset_u8, bundle, batch_size=batch_size, mult=1.0)
    return pois, trig_only


def apply_test_trigger(nontarget_u8: np.ndarray, bundle: AttackBundle, batch_size: int = 128, mult: Optional[float] = None) -> np.ndarray:
    """Inference-time trigger ONLY (never applies PGD hardening at test time)."""
    use_m = bundle.test_mult if mult is None else float(mult)
    return apply_trigger_only(nontarget_u8, bundle, batch_size=batch_size, mult=use_m)

