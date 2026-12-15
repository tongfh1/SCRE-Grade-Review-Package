#!/usr/bin/env python
"""Minimal testing & label-free inference runner for SCRE-Grade (TorchScript).

Loads the compiled TorchScript model (weights/scre_grade_liuyang.pt) and frozen
label-free inference reference (weights/inference_reference.pt), extracts
512-dimensional multimodal representations from paired UAV RGB-TIR patches, and
predicts ordinal rice blast severity grades (DL1: mild, DL2: moderate,
DL3: severe) without using manual severity labels.

Reference severity labels, if present in an optional split file, are NEVER used
for feature extraction, clustering, or cluster ordering; they are used solely
for post-hoc evaluation reporting.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import tifffile
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score, recall_score

GRADE_NAMES = {0: "DL1 (Mild)", 1: "DL2 (Moderate)", 2: "DL3 (Severe)"}
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
TTA_VIEWS = ("id", "hflip", "vflip", "hvflip")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test compiled TorchScript SCRE-Grade weights on paired UAV RGB-TIR patches."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to TorchScript model binary (default: weights/scre_grade_liuyang.pt).",
    )
    parser.add_argument(
        "--reference-path",
        type=Path,
        default=None,
        help="Path to frozen label-free inference reference tensors (default: weights/inference_reference.pt).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory containing paired RGB (visual3/) and TIR (red3/) folders (default: sample_data/liuyang_demo).",
    )
    parser.add_argument(
        "--rgb-dir",
        default="visual3",
        help="Subfolder name for RGB patches inside --data-dir (default: visual3).",
    )
    parser.add_argument(
        "--ir-dir",
        default="red3",
        help="Subfolder name for TIR patches inside --data-dir (default: red3).",
    )
    parser.add_argument(
        "--sample-list",
        type=Path,
        default=None,
        help="Optional text file listing sample IDs (and optional reference grades for post-hoc evaluation).",
    )
    parser.add_argument(
        "--transductive",
        action="store_true",
        help="Re-fit PCA and Ward clustering directly on the supplied dataset instead of using frozen reference centroids.",
    )
    parser.add_argument(
        "--pca-dim",
        type=int,
        default=16,
        help="Number of PCA components in --transductive mode (default: 16).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Inference batch size (default: 64).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "cuda"],
        help="Execution device (default: cpu).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for predictions.csv, backbone_features.npy, and summary.json.",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "cuda" or (name == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strip_modality_prefix(stem: str) -> str:
    for prefix in ("v-", "rgb-", "r-", "ir-", "tir-"):
        if stem.lower().startswith(prefix):
            return stem[len(prefix):]
    return stem


def load_image_as_rgb_float(path: Path) -> np.ndarray:
    """Load an image (PNG/JPG/TIFF) as float32 HxWx3 in [0, 1]."""
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = tifffile.imread(str(path))
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        max_val = float(arr.max()) if arr.size else 1.0
        if max_val > 1.0:
            arr = arr / (65535.0 if max_val > 255.0 else 255.0)
        return np.clip(arr, 0.0, 1.0)
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def discover_pairs(
    data_dir: Path,
    rgb_subdir: str,
    ir_subdir: str,
    sample_list: Optional[Path] = None,
) -> List[Dict[str, object]]:
    rgb_dir = data_dir / rgb_subdir
    ir_dir = data_dir / ir_subdir
    if not rgb_dir.is_dir() or not ir_dir.is_dir():
        raise FileNotFoundError(
            f"Expected paired folders '{rgb_subdir}/' and '{ir_subdir}/' under {data_dir}"
        )

    rgb_map = {
        strip_modality_prefix(p.stem): p
        for p in sorted(rgb_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    }
    ir_map = {
        strip_modality_prefix(p.stem): p
        for p in sorted(ir_dir.iterdir())
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    }

    records: List[Dict[str, object]] = []
    if sample_list is not None and sample_list.is_file():
        with sample_list.open("r", encoding="utf-8-sig") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                sid = strip_modality_prefix(Path(parts[0]).stem)
                if sid not in rgb_map or sid not in ir_map:
                    raise FileNotFoundError(f"Missing RGB/TIR pair for sample '{sid}' in {data_dir}")
                ref_label = int(parts[1]) if len(parts) >= 2 else None
                records.append(
                    {
                        "sample_id": sid,
                        "rgb_path": rgb_map[sid],
                        "ir_path": ir_map[sid],
                        "ref_label": ref_label,
                    }
                )
    else:
        for sid in sorted(set(rgb_map.keys()) & set(ir_map.keys())):
            records.append(
                {
                    "sample_id": sid,
                    "rgb_path": rgb_map[sid],
                    "ir_path": ir_map[sid],
                    "ref_label": None,
                }
            )

    if not records:
        raise RuntimeError(f"No paired RGB-TIR samples found in {data_dir}")
    return records


def load_paired_tensors(records: List[Dict[str, object]], input_size: int = 64) -> torch.Tensor:
    tensors = []
    for rec in records:
        rgb = torch.from_numpy(load_image_as_rgb_float(rec["rgb_path"])).permute(2, 0, 1)
        ir = torch.from_numpy(load_image_as_rgb_float(rec["ir_path"])).permute(2, 0, 1)
        if ir.shape[1:] != rgb.shape[1:]:
            ir = F.interpolate(ir.unsqueeze(0), size=rgb.shape[1:], mode="bilinear", align_corners=False).squeeze(0)
        x = torch.cat([rgb, ir], dim=0)
        x = F.interpolate(x.unsqueeze(0), size=(input_size, input_size), mode="bilinear", align_corners=False).squeeze(0)
        tensors.append((x - 0.5) / 0.25)
    return torch.stack(tensors, dim=0)


def apply_view(x: torch.Tensor, view: str) -> torch.Tensor:
    if view == "id":
        return x
    if view == "hflip":
        return torch.flip(x, dims=[-1])
    if view == "vflip":
        return torch.flip(x, dims=[-2])
    if view == "hvflip":
        return torch.flip(x, dims=[-2, -1])
    raise ValueError(f"Unsupported view: {view}")


@torch.no_grad()
def extract_features_ts(
    ts_model: torch.jit.ScriptModule,
    x_tensor: torch.Tensor,
    device: torch.device,
    batch_size: int = 64,
) -> np.ndarray:
    feats = []
    step = max(1, int(batch_size))
    for i in range(0, x_tensor.shape[0], step):
        batch = x_tensor[i : i + step].to(device)
        feats.append(ts_model(batch).cpu())
    return torch.cat(feats, dim=0).numpy()


def red_green_severity_evidence(x_norm: torch.Tensor) -> np.ndarray:
    """Compute label-free mean(R - G) severity evidence per patch (higher -> more severe)."""
    restored = (x_norm.float() * 0.25 + 0.5).clamp(0.0, 1.0)
    return (restored[:, 0] - restored[:, 1]).flatten(1).mean(dim=1).numpy().astype(np.float64)


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-8)


def gmm_1d_predict(z_vals: np.ndarray, weights: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    log_probs = []
    for w, m, v in zip(weights, means, variances):
        v_safe = max(float(v), 1e-8)
        lp = np.log(max(float(w), 1e-12)) - 0.5 * (np.log(2.0 * np.pi * v_safe) + ((z_vals - m) ** 2) / v_safe)
        log_probs.append(lp)
    return np.argmax(np.stack(log_probs, axis=1), axis=1)


def infer_with_frozen_reference(
    ts_model: torch.jit.ScriptModule,
    x_tensor: torch.Tensor,
    ref: dict,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = ref["scaler_mean"].numpy().astype(np.float64)
    std = ref["scaler_std"].numpy().astype(np.float64)
    pca_mean = ref["pca_mean"].numpy().astype(np.float64)
    pca_comp = ref["pca_components"].numpy().astype(np.float64)
    centroids_l2 = ref["ordered_centroids_l2"].numpy().astype(np.float64)

    base_feats = None
    view_sims = []
    for view in TTA_VIEWS:
        feats = extract_features_ts(ts_model, apply_view(x_tensor, view), device=device, batch_size=batch_size)
        if view == "id":
            base_feats = feats
        z = (feats.astype(np.float64) - mean) / std
        p = (z - pca_mean) @ pca_comp.T
        view_sims.append(l2_normalize(p) @ centroids_l2.T)

    avg_sim = np.mean(view_sims, axis=0)
    pred_grades = np.argmax(avg_sim, axis=1).astype(np.int64)
    rg_scores = red_green_severity_evidence(x_tensor)

    if "gmm_means" in ref:
        rg_z = (rg_scores - float(ref["rg_mean"].item())) / max(float(ref["rg_std"].item()), 1e-6)
        comp = gmm_1d_predict(
            rg_z,
            ref["gmm_weights"].numpy(),
            ref["gmm_means"].numpy(),
            ref["gmm_vars"].numpy(),
        )
        high_comp = int(ref["gmm_high_comp"].item())
        pred_grades[comp == high_comp] = 2

    return base_feats, pred_grades, rg_scores


def infer_transductive(
    ts_model: torch.jit.ScriptModule,
    x_tensor: torch.Tensor,
    device: torch.device,
    batch_size: int,
    pca_dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x_tensor.shape[0] < 3:
        raise RuntimeError("Transductive clustering requires at least 3 paired samples.")
    feats = extract_features_ts(ts_model, x_tensor, device=device, batch_size=batch_size)
    z = (feats.astype(np.float64) - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-6)
    eff_pca = min(int(pca_dim), z.shape[0], z.shape[1])
    z_red = PCA(n_components=eff_pca, random_state=42).fit_transform(z) if 2 <= eff_pca < z.shape[1] else z
    cids = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(z_red)
    rg_scores = red_green_severity_evidence(x_tensor)
    ordered = sorted(range(3), key=lambda c: float(rg_scores[cids == c].mean()))
    c2g = {cid: g for g, cid in enumerate(ordered)}
    pred_grades = np.asarray([c2g[int(c)] for c in cids], dtype=np.int64)
    return feats, pred_grades, rg_scores


def main() -> None:
    args = parse_args()
    pkg_root = Path(__file__).resolve().parent

    model_path = args.model_path or (pkg_root / "weights" / "scre_grade_liuyang.pt")
    ref_path = args.reference_path or (pkg_root / "weights" / "inference_reference.pt")
    data_dir = args.data_dir or (pkg_root / "sample_data" / "liuyang_demo")
    sample_list = args.sample_list
    if sample_list is None:
        default_list = data_dir / "sample_list.txt"
        if default_list.is_file():
            sample_list = default_list
    out_dir = args.output_dir or (pkg_root / "outputs" / "scre_grade_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"[INFO] TorchScript model : {model_path}")
    print(f"[INFO] Data dir          : {data_dir}")
    print(f"[INFO] Device            : {device}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    # Load via Python binary file handle for full cross-platform Unicode path compatibility
    with model_path.open("rb") as f:
        ts_model = torch.jit.load(f, map_location=device)
    ts_model.eval()

    ref_head = None
    if ref_path.is_file():
        ref_head = torch.load(str(ref_path), map_location="cpu", weights_only=True)

    records = discover_pairs(data_dir, args.rgb_dir, args.ir_dir, sample_list=sample_list)
    x_tensor = load_paired_tensors(records, input_size=64)
    print(f"[INFO] Loaded {len(records)} paired RGB-TIR samples -> tensor shape {tuple(x_tensor.shape)}")

    if not args.transductive and ref_head is not None:
        mode = "frozen_reference_4view_tta"
        features, pred_grades, rg_scores = infer_with_frozen_reference(
            ts_model, x_tensor, ref_head, device=device, batch_size=args.batch_size
        )
    else:
        mode = "transductive_ward_clustering"
        features, pred_grades, rg_scores = infer_transductive(
            ts_model, x_tensor, device=device, batch_size=args.batch_size, pca_dim=args.pca_dim
        )

    print(f"[INFO] Inference mode: {mode} | Backbone features: {features.shape}")

    np.save(out_dir / "backbone_features.npy", features)
    has_ref = all(rec["ref_label"] is not None for rec in records)

    csv_path = out_dir / "predictions.csv"
    fieldnames = ["sample_id", "predicted_grade", "predicted_label", "rg_severity_evidence"]
    if has_ref:
        fieldnames.extend(["reference_grade", "reference_label", "correct"])

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, rec in enumerate(records):
            pg = int(pred_grades[idx])
            row = {
                "sample_id": rec["sample_id"],
                "predicted_grade": pg,
                "predicted_label": GRADE_NAMES[pg],
                "rg_severity_evidence": f"{rg_scores[idx]:.4f}",
            }
            if has_ref:
                rg = int(rec["ref_label"])
                row["reference_grade"] = rg
                row["reference_label"] = GRADE_NAMES[rg]
                row["correct"] = int(pg == rg)
            writer.writerow(row)

    grade_counts = {GRADE_NAMES[g]: int(np.sum(pred_grades == g)) for g in (0, 1, 2)}
    summary = {
        "inference_mode": mode,
        "model_path": str(model_path),
        "model_sha256": sha256_file(model_path),
        "num_samples": len(records),
        "feature_dim": int(features.shape[1]),
        "predicted_grade_distribution": grade_counts,
    }
    print(f"[INFO] Predicted grade distribution: {grade_counts}")

    if has_ref:
        y_true = np.asarray([int(rec["ref_label"]) for rec in records], dtype=np.int64)
        oa = float((y_true == pred_grades).mean())
        macro_recall = float(recall_score(y_true, pred_grades, labels=[0, 1, 2], average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_true, pred_grades, labels=[0, 1, 2], average="macro", zero_division=0))
        kappa = float(cohen_kappa_score(y_true, pred_grades, labels=[0, 1, 2]))
        cm = confusion_matrix(y_true, pred_grades, labels=[0, 1, 2])
        summary["evaluation_metrics"] = {
            "OA": round(oa, 4),
            "Macro_Recall": round(macro_recall, 4),
            "Macro_F1": round(macro_f1, 4),
            "Kappa": round(kappa, 4),
            "Confusion_Matrix": cm.tolist(),
        }
        print(
            f"[EVAL] Post-hoc evaluation on {len(records)} samples: "
            f"OA={oa*100:.2f}%, Macro Recall={macro_recall*100:.2f}%, "
            f"Macro F1={macro_f1*100:.2f}%, Kappa={kappa:.4f}"
        )
        print(f"[EVAL] Confusion matrix (rows=true DL1..DL3, cols=pred DL1..DL3):\n{cm}")

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"[DONE] Saved predictions : {csv_path}")
    print(f"[DONE] Saved features    : {out_dir / 'backbone_features.npy'}")
    print(f"[DONE] Saved summary     : {summary_path}")


if __name__ == "__main__":
    main()
