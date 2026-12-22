#!/usr/bin/env python3
"""Stage 2: SPL diagnostic (Baseline FTL vs. SPL-FTL) + Pool3/Pool4/Pool5 cosine, CKA, and linear-probe AUROC."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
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
from stegacl.models import FrozenSurrogateEnsemble, build_classifier, load_classifier_weights
from stegacl.objectives import (
    OriginalFTLLoss,
    SemanticPreservationLoss,
    compute_linear_cka,
    compute_linear_probe_auroc,
    data_transform,
    sample_ftl_transform,
)
from stegacl.utils import get_device, load_yaml, resolve_repo_path, save_csv, save_json, set_seed


def _run_probe(net, dwt, iwt, secret_t, val_loader, surrogate, probe_layers, device, seed):
    net.eval()
    clean_map: Dict[str, List[np.ndarray]] = {k: [] for k in probe_layers}
    stego_map: Dict[str, List[np.ndarray]] = {k: [] for k in probe_layers}
    idx_list = list(probe_layers.values())
    with torch.no_grad():
        for covers in val_loader:
            covers = covers.to(device)
            secrets = secret_t.unsqueeze(0).repeat(covers.size(0), 1, 1, 1)
            out = net(torch.cat([dwt(covers), dwt(secrets)], dim=1))
            steg = iwt(out.narrow(1, 0, 12)).clamp(0.0, 1.0)
            fc = surrogate.forward_multilayer(covers, layer_indices=idx_list)
            fp = surrogate.forward_multilayer(steg, layer_indices=idx_list)
            for name, lidx in probe_layers.items():
                key = lidx if lidx in fc else next(iter(fc.keys()))
                clean_map[name].append(fc[key].cpu().numpy())
                stego_map[name].append(fp[key].cpu().numpy())
    metrics = {}
    for name in probe_layers:
        c_arr = np.concatenate(clean_map[name], axis=0)
        s_arr = np.concatenate(stego_map[name], axis=0)
        c_norm = c_arr / np.maximum(np.linalg.norm(c_arr, axis=1, keepdims=True), 1e-12)
        s_norm = s_arr / np.maximum(np.linalg.norm(s_arr, axis=1, keepdims=True), 1e-12)
        metrics[name] = {
            "cosine_sim": round(float(np.mean(np.sum(c_norm * s_norm, axis=1))), 4),
            "linear_cka": round(compute_linear_cka(c_arr, s_arr), 4),
            "linear_probe_auroc": round(compute_linear_probe_auroc(c_arr, s_arr, seed=seed), 4),
        }
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2: Controlled SPL feature-space diagnostic.")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--init-ftl", default=None, help="Optional official SDriBA FTL checkpoint.")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(resolve_repo_path(args.config))
    ds = str(cfg["experiment"]["dataset"]).lower()
    img_sz = int(cfg["experiment"]["image_size"])
    num_cls = int(cfg["experiment"]["num_classes"])
    seed = int(cfg["experiment"]["seed"])
    set_seed(seed)
    device = get_device(True)

    sc = cfg["spl_diagnostic"]
    epochs = 1 if args.smoke_test else int(args.epochs or sc["epochs"])
    bs = int(sc["batch_size"])
    cov_n = 64 if args.smoke_test else int(sc["cover_subset_size"])
    val_n = 40 if args.smoke_test else int(sc["val_subset_size"])
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage2_spl_diagnostic")
    out_dir.mkdir(parents=True, exist_ok=True)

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

    cov_ids = build_balanced_cover_indices(tr_idx, tr_lbl, cov_n, num_cls, seed=seed)
    val_ids = build_balanced_cover_indices(va_idx, tr_lbl, val_n, num_cls, seed=seed + 1)
    tr_loader = DataLoader(CoverArrayDataset(tr_img, cov_ids, transforms.ToTensor()), batch_size=bs, shuffle=True, num_workers=0)
    va_loader = DataLoader(CoverArrayDataset(tr_img, val_ids, transforms.ToTensor()), batch_size=bs, shuffle=False, num_workers=0)

    ref_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
    load_classifier_weights(ref_m, args.surrogate_ckpt, device)
    surrogate = FrozenSurrogateEnsemble([ref_m], dataset=ds, device=device)

    trig_u8 = load_trigger_u8(resolve_repo_path(cfg["assets"]["trigger_image"]), image_size=img_sz)
    secret_t = transforms.ToTensor()(trig_u8).to(device)
    probe_layers = dict(sc["probe_layers"])

    results = {}
    rows = []
    import random
    for label, lam_sem in (("baseline_ftl", 0.0), ("spl_ftl", float(sc["lambda_sem"]))):
        set_seed(seed)
        rng = random.Random(seed)
        net, dwt, iwt, _, _ = load_hinet_checkpoint(args.init_ftl, device=device)
        opt = optim.Adam(net.parameters(), lr=float(sc["lr"]), betas=(0.5, 0.999), eps=1e-6, weight_decay=1e-5)
        orig_fn = OriginalFTLLoss(float(sc["lambda_rec"]), float(sc["lambda_guide"]), float(sc["lambda_lf"]))
        spl_fn = SemanticPreservationLoss(surrogate, layer_index=int(sc["feature_layer"]))
        shrink = int(cfg["ftl_adaptation"]["shrink_size"])
        t_types = list(cfg["ftl_adaptation"]["ftl_transform_types"])

        for _ in range(epochs):
            net.train()
            for covers in tr_loader:
                covers = covers.to(device)
                secrets = secret_t.unsqueeze(0).repeat(covers.size(0), 1, 1, 1)
                cd, sd = dwt(covers), dwt(secrets)
                out = net(torch.cat([cd, sd], dim=1))
                steg_dwt, out_z = out.narrow(1, 0, 12), out.narrow(1, 12, out.shape[1] - 12)
                steg = iwt(steg_dwt)
                t_name, params = sample_ftl_transform(t_types, img_sz, shrink, shrink, rng)
                st_t = data_transform(steg, t_name, params, img_sz, shrink, shrink)
                sec_t = data_transform(secrets, t_name, params, img_sz, shrink, shrink)
                rev = net(torch.cat([dwt(st_t), torch.randn_like(out_z)], dim=1), rev=True)
                sec_rev = iwt(rev.narrow(1, 12, rev.shape[1] - 12))
                loss_o, _ = orig_fn(steg, covers, sec_rev, sec_t, steg_dwt, cd)
                loss_s, _ = spl_fn(steg, covers)
                loss = loss_o + lam_sem * loss_s
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()

        torch.save({"net": net.state_dict(), "lambda_sem": lam_sem, "epochs": epochs}, out_dir / f"{label}.pt")
        probe = _run_probe(net, dwt, iwt, secret_t, va_loader, surrogate, probe_layers, device, seed)
        results[label] = {"lambda_sem": lam_sem, "probe": probe}
        for lname, m in probe.items():
            rows.append({"variant": label, "lambda_sem": lam_sem, "layer": lname, **m})
        print(f"[Stage2 {label}] {probe}", flush=True)

    save_json(results, out_dir / "spl_diagnostic_summary.json")
    save_csv(rows, out_dir / "spl_representation_probes.csv")
    print(f"[DONE] Stage 2 saved to {out_dir}")


if __name__ == "__main__":
    main()

