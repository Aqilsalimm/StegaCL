#!/usr/bin/env python3
"""Stage 8 (EXP13 Track 4): Modern defenses on converged last_ep checkpoints (ANP, NAD, & ASD)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from stegacl.attacks import apply_test_trigger, apply_train_poison, build_attack_bundle
from stegacl.datasets import (
    build_balanced_cover_indices,
    build_gtsrb_track_splits,
    load_cifar10_arrays,
    load_gtsrb_arrays,
    load_or_create_cifar10_splits,
)
from stegacl.defenses import run_anp_defense, run_asd_defense, run_nad_defense
from stegacl.models import FrozenSurrogateEnsemble, build_classifier, load_classifier_weights
from stegacl.utils import get_device, load_yaml, resolve_repo_path, save_csv, save_json, set_seed, sha256_file


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 8: Modern defenses (ANP, NAD, & ASD).")
    p.add_argument("--config", default="configs/cifar10_stegacl.yaml")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"))
    p.add_argument("--surrogate-ckpt", required=True)
    p.add_argument("--victims-dir", required=True)
    p.add_argument("--skip-anp-nad", action="store_true")
    p.add_argument("--skip-asd", action="store_true")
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

    mc = cfg.get("modern_defenses", {})
    anp_c = mc.get("anp", {})
    nad_c = mc.get("nad", {})
    asd_c = mc.get("asd", {})

    victims_dir = Path(args.victims_dir)
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "outputs" / ds / "stage8_modern_defenses")
    out_dir.mkdir(parents=True, exist_ok=True)

    if ds == "cifar10":
        tr_img, tr_lbl, te_img, te_lbl = load_cifar10_arrays(args.data_root, download=False)
        tr_idx, va_idx, te_idx = load_or_create_cifar10_splits(
            tr_lbl, te_lbl, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), resolve_repo_path(cfg["assets"]["test_indices_json"]), seed=seed,
        )
        va_img, va_lbl = tr_img[va_idx], tr_lbl[va_idx]
        te_img, te_lbl = te_img[te_idx], te_lbl[te_idx]
    else:
        tr_img, tr_lbl, tracks = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="train")
        tr_idx, va_idx = build_gtsrb_track_splits(
            tr_lbl, tracks, resolve_repo_path(cfg["assets"]["train_indices_json"]),
            resolve_repo_path(cfg["assets"]["val_indices_json"]), seed=seed,
        )
        va_img, va_lbl = tr_img[va_idx], tr_lbl[va_idx]
        te_img, te_lbl = load_gtsrb_arrays(args.data_root, image_size=img_sz, split="test")[:2]

    if args.smoke_test:
        va_img, va_lbl = va_img[:96], va_lbl[:96]
        te_img, te_lbl = te_img[:128], te_lbl[:128]
        tr_idx = build_balanced_cover_indices(tr_idx, tr_lbl, 256 if ds == "cifar10" else 344, num_cls, seed=seed)

    trig_path = resolve_repo_path(cfg["assets"]["trigger_image"])
    summaries = sorted(victims_dir.glob("*/selection_summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No selection_summary.json found under {victims_dir}")

    anp_nad_rows: List[Dict[str, object]] = []
    asd_rows: List[Dict[str, object]] = []
    bundle_cache = {}
    surrogate = None

    if not args.skip_anp_nad:
        rng = np.random.default_rng(seed)
        anp_n = len(va_img) if args.smoke_test else min(int(anp_c.get("val_n", 2500)), len(va_img))
        nad_n = len(va_img) if args.smoke_test else min(int(nad_c.get("val_n", 2500)), len(va_img))
        pick_a = rng.permutation(len(va_img))[:anp_n]
        pick_n = rng.permutation(len(va_img))[:nad_n]

        for sf in summaries:
            sj = json.loads(sf.read_text(encoding="utf-8"))
            ml = str(sj["method"]).lower()
            if ml in ("clean_0pct", "badnets_c", "blended_c", "vanilla_sdriba"):
                continue
            ckpt_p = sf.parent / "last_checkpoint.pth.tar"
            if not ckpt_p.is_file():
                continue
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
            model = build_classifier(arch, num_classes=num_cls, image_size=img_sz, device=device)
            load_classifier_weights(model, ckpt_p, device)
            model.eval()

            nt_mask = te_lbl != tgt_cls
            te_trig_nt = apply_test_trigger(te_img[nt_mask], bundle, mult=1.0)
            anp_m = run_anp_defense(
                model, va_img[pick_a], va_lbl[pick_a], te_img, te_lbl, te_trig_nt,
                dataset=ds, device=device, target_class=tgt_cls,
                epochs=1 if args.smoke_test else int(anp_c.get("epochs", 10)),
                lr=float(anp_c.get("lr", 0.2)), eps=float(anp_c.get("eps", 0.4)),
                alpha=float(anp_c.get("alpha", 0.2)),
                max_cda_drop=float(anp_c.get("max_cda_drop", 3.0)),
                max_cda_drop_secondary=float(anp_c.get("max_cda_drop_secondary", 5.0)),
            )
            nad_m = run_nad_defense(
                model, va_img[pick_n], va_lbl[pick_n], te_img, te_lbl, te_trig_nt,
                dataset=ds, device=device, target_class=tgt_cls, no_hflip=no_hflip,
                teacher_ep=1 if args.smoke_test else int(nad_c.get("teacher_epochs", 10)),
                student_ep=1 if args.smoke_test else int(nad_c.get("student_epochs", 20)),
                lr=float(nad_c.get("lr", 0.01)), beta=float(nad_c.get("beta", 500.0)),
            )
            row = {
                "run_id": sj["run_id"], "dataset": ds, "arch": arch, "method": ml,
                "adv_eps_255": sj["adv_eps_255"], "checkpoint_sha256": sha256_file(ckpt_p),
                **anp_m, **nad_m, "test_used_for_selection": False,
            }
            anp_nad_rows.append(row)
            print(
                f"[Stage8 ANP/NAD] {sj['run_id']} | ANP={anp_m['anp_test_asr_pct']:.2f}% (pruned {anp_m['anp_pruned_bn_pct']}%) "
                f"| NAD={nad_m['nad_test_asr_pct']:.2f}% (CDA {nad_m['nad_test_cda_pct']:.2f}%)",
                flush=True,
            )
        save_csv(anp_nad_rows, out_dir / "modern_defenses_anp_nad.csv")

    if not args.skip_asd:
        surr_m = build_classifier(str(cfg["surrogate"]["arch"]), num_classes=num_cls, image_size=img_sz, device=device)
        load_classifier_weights(surr_m, args.surrogate_ckpt, device)
        surrogate = FrozenSurrogateEnsemble([surr_m], dataset=ds, device=device)
        tr_pos = {int(g): k for k, g in enumerate(tr_idx)}
        for sf in summaries:
            sj = json.loads(sf.read_text(encoding="utf-8"))
            ml = str(sj["method"]).lower()
            arch = str(sj["arch"])
            eps = float(sj["adv_eps_255"])
            if arch != "resnet18" or ml not in ("stegacl", "lc_eps8"):
                continue
            if ml == "stegacl" and eps not in (0.0, 8.0):
                continue
            tgt_cls = int(sj["target_class"])
            key = (ml, sj.get("ftl_checkpoint"), sj.get("narcissus_delta_path"))
            if key not in bundle_cache:
                bundle_cache[key] = build_attack_bundle(
                    method=ml, image_size=img_sz, device=device,
                    ftl_ckpt_path=sj.get("ftl_checkpoint"), trigger_path=trig_path,
                    baseline_cfg=cfg.get("baselines", {}).get(ml, {}),
                    additive_delta_path=sj.get("narcissus_delta_path"),
                )
            bundle = bundle_cache[key]
            man_p = sf.parent / "poison_manifest.csv"
            df = pd.read_csv(man_p)
            p_ids = [int(i) for i in df.loc[df["is_poisoned"].astype(bool), "dataset_idx"].tolist() if int(i) in tr_pos]
            x_tr_p = tr_img[tr_idx].copy()
            y_tr_p = tr_lbl[tr_idx].copy()
            is_pm = np.zeros(len(tr_idx), dtype=bool)
            if p_ids:
                p_loc = [tr_pos[i] for i in p_ids]
                pois_u8, _ = apply_train_poison(
                    x_tr_p[p_loc], bundle=bundle, surrogate=surrogate, target_class=tgt_cls,
                    adv_eps_255=eps, adv_steps=int(sj["adv_steps"]), adv_step_size_255=float(sj["adv_step_size_255"]),
                )
                x_tr_p[p_loc] = pois_u8
                is_pm[p_loc] = True
            nt_mask = te_lbl != tgt_cls
            te_trig_nt = apply_test_trigger(te_img[nt_mask], bundle, mult=1.0)
            asd_m = run_asd_defense(
                f"asd_{sj['run_id']}", x_tr_p, y_tr_p, is_pm, te_img, te_lbl, te_trig_nt,
                dataset=ds, device=device, arch="resnet18", num_classes=num_cls,
                target_class=tgt_cls, no_hflip=no_hflip,
                epochs=2 if args.smoke_test else int(asd_c.get("epochs", 120)),
                warmup_epochs=1 if args.smoke_test else int(asd_c.get("warmup_epochs", 20)),
                split_interval=1 if args.smoke_test else int(asd_c.get("split_interval", 15)),
                batch_size=int(asd_c.get("batch_size", 128)),
                lr=float(asd_c.get("lr", 0.1)), seed=seed,
            )
            asd_rows.append(asd_m)
            print(f"[Stage8 ASD] {asd_m['run_id']} | Rec={asd_m['asd_poison_recall_pct']:.2f}% | CDA={asd_m['asd_test_cda_pct']:.2f}% | ASR={asd_m['asd_test_asr_pct']:.2f}%", flush=True)
        save_csv(asd_rows, out_dir / "modern_defenses_asd.csv")

    save_json({"dataset": ds, "anp_nad": anp_nad_rows, "asd": asd_rows}, out_dir / "modern_defenses_summary.json")
    print(f"[DONE] Stage 8 modern defenses saved -> {out_dir}")


if __name__ == "__main__":
    main()

