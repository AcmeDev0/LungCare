"""Outer-fold training runner for Track B (LUNA16 3D candidate classification).

Strictly enforces:
- Official LUNA16 subset as outer held-out fold; scan-grouped inner train/val.
- Early stopping, temperature scaling, and abstention threshold fit on VAL only.
- Outer test fold evaluated ONCE at the end.
- Full provenance saved (git commit, dirty state, seed, manifest SHA-256, spec).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from platform import python_version

import numpy as np

from .datasets import (
    build_patch_cache_dataset,
    require_study_manifest,
    cap_training_negatives,
    load_candidate_manifest,
    make_balanced_sampler,
    make_outer_fold_records,
)
from .evaluate import (
    compute_binary_metrics,
    fit_temperature,
    scan_cluster_bootstrap_ci,
    selective_risk,
    softmax_probs_pos,
)
from .models import MODEL_REGISTRY, build_model, count_parameters
from .preprocessing import FROZEN_SPEC


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_info() -> dict[str, str]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--short"], check=True, capture_output=True, text=True
        ).stdout.strip()
        return {"commit": commit, "dirty": "yes" if dirty else "no"}
    except Exception:
        return {"commit": "unknown", "dirty": "unknown"}


def _collect_outputs(model, loader, device):
    import torch

    model.eval()
    logits_all, labels_all, rows_all, scans_all = [], [], [], []
    with torch.inference_mode():
        for patches, labels, source_rows, scan_ids in loader:
            out = model(patches.to(device, non_blocking=True))
            logits_all.append(out.cpu().numpy())
            labels_all.append(labels.numpy())
            rows_all.extend(int(r) for r in source_rows)
            scans_all.extend(str(s) for s in scan_ids)
    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(labels_all, axis=0),
        rows_all,
        scans_all,
    )


def main(argv: list[str] | None = None) -> int:
    import torch
    import torch.nn as nn
    from sklearn.metrics import average_precision_score
    from torch.utils.data import DataLoader

    parser = argparse.ArgumentParser(description="Train one LUNA16 3D outer fold.")
    parser.add_argument("--manifest-csv", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(MODEL_REGISTRY), default="resnet3d18")
    parser.add_argument("--outer-fold", type=int, required=True, choices=range(10))
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pilot", action="store_true", help="Explicit engineering-only sampled experiment.")
    parser.add_argument("--max-train-negatives-per-scan", type=int, default=None)
    parser.add_argument("--require-gpu", action="store_true")
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--target-selective-conf", type=float, default=0.80)
    args = parser.parse_args(argv)

    seed_everything(args.seed + args.outer_fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.require_gpu and device.type != "cuda":
        raise RuntimeError("GPU runtime required; select T4 GPU in Colab.")
    records = load_candidate_manifest(args.manifest_csv)
    manifest_info = require_study_manifest(args.manifest_csv, records, pilot=args.pilot)
    train_rec, val_rec, test_rec = make_outer_fold_records(
        records,
        outer_fold=args.outer_fold,
        val_fraction=args.val_fraction,
        seed=args.seed, pilot=args.pilot,
    )
    original_train_size = len(train_rec)
    train_rec = cap_training_negatives(train_rec, args.max_train_negatives_per_scan, args.seed + args.outer_fold)

    train_ds = build_patch_cache_dataset(train_rec, args.cache_dir)
    val_ds = build_patch_cache_dataset(val_rec, args.cache_dir)
    test_ds = build_patch_cache_dataset(test_rec, args.cache_dir)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=make_balanced_sampler(train_rec),
        num_workers=args.workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=pin
    )

    model = build_model(args.model).to(device)
    param_counts = count_parameters(model)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.output_dir / f"{args.model}_fold{args.outer_fold}_weights.pt"

    split_path = args.output_dir / "split.json"
    split_path.write_text(json.dumps({
        part: {"scans": sorted({r["seriesuid"] for r in group}), "candidates": len(group),
               "positives": sum(r["label"] for r in group)}
        for part, group in (("train", train_rec), ("validation", val_rec), ("test", test_rec))
    }, indent=2))
    history = []
    best_val_auprc = -1.0
    best_epoch = 0
    patience_left = args.patience
    start_time = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for patches, labels, _, _ in train_loader:
            patches = patches.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=pin):
                logits = model(patches)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().item())
            steps += 1

        val_logits, val_labels, _, _ = _collect_outputs(model, val_loader, device)
        val_probs = softmax_probs_pos(val_logits, temperature=1.0)
        val_auprc = float(average_precision_score(val_labels, val_probs))
        history.append({"epoch": epoch, "train_loss": total_loss / steps, "validation_ap": val_auprc})
        (args.output_dir / "history.json").write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch}/{args.epochs}: train loss={total_loss / steps:.4f}, validation AP={val_auprc:.4f}", flush=True)
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            best_epoch = epoch
            patience_left = args.patience
            torch.save(model.state_dict(), ckpt_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    elapsed_s = time.perf_counter() - start_time
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))

    # Validation-only temperature calibration.
    val_logits, val_labels, _, val_scans = _collect_outputs(model, val_loader, device)
    temperature = fit_temperature(val_logits, val_labels)
    val_probs_cal = softmax_probs_pos(val_logits, temperature=temperature)
    val_metrics = compute_binary_metrics(val_labels, val_probs_cal, scan_ids=val_scans)

    # Outer held-out test fold evaluated ONCE.
    test_logits, test_labels, test_rows, test_scans = _collect_outputs(model, test_loader, device)
    test_probs_raw = softmax_probs_pos(test_logits, temperature=1.0)
    test_probs_cal = softmax_probs_pos(test_logits, temperature=temperature)
    test_metrics_raw = compute_binary_metrics(test_labels, test_probs_raw, scan_ids=test_scans)
    test_metrics_cal = compute_binary_metrics(test_labels, test_probs_cal, scan_ids=test_scans)
    test_cis = scan_cluster_bootstrap_ci(
        test_labels, test_probs_cal, test_scans,
        replicates=args.bootstrap_replicates, seed=args.seed + args.outer_fold,
    )
    selective = selective_risk(test_labels, test_probs_cal, min_confidence=args.target_selective_conf)

    # Persist exactly one outer-test prediction per candidate row.
    pred_csv = args.output_dir / f"oof_predictions_{args.model}_fold{args.outer_fold}.csv"
    with pred_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "source_row", "seriesuid", "subset", "label",
                "logit_0", "logit_1", "prob_pos_raw", "prob_pos_cal", "abstain",
            ],
        )
        writer.writeheader()
        for i, row_id in enumerate(test_rows):
            conf = max(float(test_probs_cal[i]), 1.0 - float(test_probs_cal[i]))
            writer.writerow({
                "source_row": row_id,
                "seriesuid": test_scans[i],
                "subset": f"subset{args.outer_fold}",
                "label": int(test_labels[i]),
                "logit_0": float(test_logits[i, 0]),
                "logit_1": float(test_logits[i, 1]),
                "prob_pos_raw": float(test_probs_raw[i]),
                "prob_pos_cal": float(test_probs_cal[i]),
                "abstain": int(conf < args.target_selective_conf),
            })

    summary = {
        "utc": datetime.now(timezone.utc).isoformat(),
        "git": _git_info(),
        "python": python_version(),
        "device": str(device),
        "model": args.model,
        "mode": "engineering_pilot" if args.pilot else "full_study",
        "manifest_provenance": manifest_info,
        "train_candidates_before_cap": original_train_size,
        "training_config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "gpu": torch.cuda.get_device_name(0) if pin else None,
        "torch_version": torch.__version__,
        "parameters": param_counts,
        "outer_fold": args.outer_fold,
        "seed": args.seed,
        "manifest_sha256": _sha256_file(args.manifest_csv),
        "preprocessing_version": FROZEN_SPEC.version,
        "preprocessing_spec_sha256": FROZEN_SPEC.digest,
        "checkpoint_sha256": _sha256_file(ckpt_path),
        "best_epoch": best_epoch,
        "best_val_auprc_raw": best_val_auprc,
        "temperature_fit_on_val": temperature,
        "train_wall_seconds": round(elapsed_s, 2),
        "validation_metrics_calibrated": val_metrics,
        "outer_test_metrics_raw": test_metrics_raw,
        "outer_test_metrics_calibrated": test_metrics_cal,
        "outer_test_scan_cluster_ci95": test_cis,
        "outer_test_selective_prediction": selective,
        "disclaimer": (
            "LUNA16 candidate classification only (not cancer diagnosis, "
            "not nodule detection, and not an official LUNA16 FROC/CPM score). " +
            ("Sampled pilot; test prevalence altered, not publication-grade." if args.pilot else "Full-study manifest.")
        ),
    }
    metrics_path = args.output_dir / f"metrics_{args.model}_fold{args.outer_fold}.json"
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Fold {args.outer_fold} complete ({args.model}). Metrics: {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
