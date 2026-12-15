#!/usr/bin/env python
"""Label-free testing & inference runner for SCRE-Grade (TorchScript).

Loads the compiled TorchScript backbone (weights/scre_grade_liuyang.pt) and
unlabeled reference bank (weights/inference_reference.pt) to reproduce the
manuscript evaluation on the public UVI-RBR dataset (Huang et al., 2026;
https://doi.org/10.6084/m9.figshare.30585938) or grade custom paired UAV
RGB-TIR imagery without manual severity labels.

Reference severity labels, if present in test.txt or --sample-list, are NEVER
used for feature extraction, clustering, boundary refinement, or ordinal grade
mapping; they are used solely for post-hoc evaluation reporting.
"""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import argparse
import csv
import hashlib
import json
import sys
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
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

GRADE_NAMES = {0: "DL1 (Mild)", 1: "DL2 (Moderate)", 2: "DL3 (Severe)"}
SUPPORTED_EXTS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
TTA_VIEWS = ("id", "hflip", "vflip", "hvflip")
DATASET_FIGSHARE_URL = "https://doi.org/10.6084/m9.figshare.30585938"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run label-free SCRE-Grade TorchScript inference on paired UAV RGB-TIR patches."
    )
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="Path to the UVI-RBR dataset or a folder containing visual3/ and red3/.")
    parser.add_argument("--model-path", type=Path, default=None,
                        help="Path to TorchScript weights (default: weights/scre_grade_liuyang.pt).")
    parser.add_argument("--reference-path", type=Path, default=None,
                        help="Path to unlabeled reference bank (default: weights/inference_reference.pt).")
    parser.add_argument("--rgb-dir", default="visual3", help="RGB subfolder under --data-dir (default: visual3).")
    parser.add_argument("--ir-dir", default="red3", help="TIR subfolder under --data-dir (default: red3).")
    parser.add_argument("--sample-list", type=Path, default=None,
                        help="Optional split file (defaults to <data-dir>/test.txt if present).")
    parser.add_argument("--recompute-reference", action="store_true",
                        help="Recompute the unlabeled reference bank directly from <data-dir>/train.txt and val.txt.")
    parser.add_argument("--transductive", action="store_true",
                        help="Re-fit PCA and Ward clustering directly on the supplied dataset without reference bank.")
    parser.add_argument("--pca-dim", type=int, default=16, help="PCA dimension (default: 16).")
    parser.add_argument("--batch-size", type=int, default=64, help="Inference batch size (default: 64).")
    parser.add_argument("--device", default="cpu", choices=["auto", "cpu", "cuda"], help="Device (default: cpu).")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Directory to save predictions.csv, backbone_features.npy, and summary.json.")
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
    if path.suffix.lower() in (".tif", ".tiff"):
        arr = np.asarray(tifffile.imread(str(path)), dtype=np.float32)
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        elif arr.ndim == 3 and arr.shape[2] > 3:
            arr = arr[:, :, :3]
        max_val = float(arr.max()) if arr.size else 1.0
        if max_val > 1.0:
            arr = arr / (65535.0 if max_val > 255.0 else 255.0)
        return np.clip(arr, 0.0, 1.0)
    with Image.open(path) as img:
        return np.clip(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0, 0.0, 1.0)


def discover_pairs(
    data_dir: Path,
    rgb_subdir: str,
    ir_subdir: str,
    sample_list: Optional[Path] = None,
) -> List[Dict[str, object]]:
    rgb_dir, ir_dir = data_dir / rgb_subdir, data_dir / ir_subdir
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
                records.append({
                    "sample_id": sid,
                    "rgb_path": rgb_map[sid],
                    "ir_path": ir_map[sid],
                    "ref_label": int(parts[1]) if len(parts) >= 2 else None,
                })
    else:
        for sid in sorted(set(rgb_map.keys()) & set(ir_map.keys())):
            records.append({"sample_id": sid, "rgb_path": rgb_map[sid], "ir_path": ir_map[sid], "ref_label": None})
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
    ts_model: torch.jit.ScriptModule, x_tensor: torch.Tensor, device: torch.device, batch_size: int = 64
) -> torch.Tensor:
    feats = []
    step = max(1, int(batch_size))
    for i in range(0, x_tensor.shape[0], step):
        feats.append(ts_model(x_tensor[i : i + step].to(device)).cpu().float())
    return torch.cat(feats, dim=0)


def compute_rgb_tir_cues(x_norm: torch.Tensor) -> Dict[str, np.ndarray]:
    """Compute label-free RGB-TIR summary cues from normalized 6-channel patches."""
    restored = (x_norm.float() * 0.25 + 0.5).clamp(0.0, 1.0)
    red, green, blue = restored[:, 0], restored[:, 1], restored[:, 2]
    ir = restored[:, 3:].mean(dim=1)
    return {
        "rg": (red - green).flatten(1).mean(dim=1).numpy().astype(np.float32),
        "ir_red_std": ((ir - red) / (ir + red + 1e-6)).flatten(1).std(dim=1, unbiased=False).numpy().astype(np.float32),
        "gr_nd": ((green - red) / (green + red + 1e-6)).flatten(1).mean(dim=1).numpy().astype(np.float32),
        "exg": (2.0 * green - red - blue).flatten(1).mean(dim=1).numpy().astype(np.float32),
        "ir_mean": ir.flatten(1).mean(dim=1).numpy().astype(np.float32),
    }


def zscore_with_reference(ref: torch.Tensor, *tensors: torch.Tensor) -> List[torch.Tensor]:
    mean = ref.mean(0, keepdim=True)
    std = ref.std(0, keepdim=True, unbiased=False).clamp_min(1e-6)
    return [(ref - mean) / std] + [(t - mean) / std for t in tensors]


def compute_centroids(fit_np: np.ndarray, assignments: np.ndarray, k: int = 3) -> np.ndarray:
    return np.stack([fit_np[assignments == c].mean(axis=0) for c in range(k)], axis=0)


def softmax_centroid_probs(query_np: np.ndarray, centroids: np.ndarray, temp: float = 0.05) -> np.ndarray:
    dists = ((query_np[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    logits = -dists / max(float(temp), 1e-6)
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
    return probs.astype(np.float32, copy=False)


def _select_largest_nearest_pair(fit_assignments: np.ndarray, centroids: np.ndarray) -> Tuple[int, int]:
    counts = np.bincount(fit_assignments.astype(np.int64), minlength=centroids.shape[0])
    anchor = int(np.argmax(counts))
    best_nb = min(
        (c for c in range(centroids.shape[0]) if c != anchor),
        key=lambda c: float(np.linalg.norm(centroids[anchor] - centroids[c])),
    )
    return tuple(sorted((anchor, int(best_nb))))


def _consistency_binary_probs(pair_views: np.ndarray, sharpen_temp: float = 0.7) -> np.ndarray:
    center = np.median(pair_views, axis=0, keepdims=True)
    devs = ((pair_views - center) ** 2).sum(axis=2)
    weights = np.clip(pair_views.max(axis=2), 1e-8, None) / np.clip(devs + 1e-6, 1e-8, None)
    weights /= np.clip(weights.sum(axis=0, keepdims=True), 1e-8, None)
    probs = (pair_views * weights[:, :, None]).sum(axis=0)
    logits = np.log(np.clip(probs, 1e-8, None)) / max(float(sharpen_temp), 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= np.clip(probs.sum(axis=1, keepdims=True), 1e-8, None)
    return probs.astype(np.float32, copy=False)


def _spectral_cut_binary(cand_np: np.ndarray, init_probs: np.ndarray, cand_views: np.ndarray, k: int = 3) -> np.ndarray:
    n = cand_np.shape[0]
    if n < 3:
        return init_probs.astype(np.float32, copy=True)
    eff_k = max(1, min(int(k), n - 1))
    dists, idx = NearestNeighbors(n_neighbors=eff_k + 1, metric="euclidean").fit(cand_np).kneighbors(cand_np)
    dists, idx = dists[:, 1:], idx[:, 1:]
    feat_scale = max(float(np.mean(dists[:, -1])), 1e-6)
    cvecs = cand_views.transpose(1, 0, 2).reshape(n, -1)
    row_ids, flat_idx = np.repeat(np.arange(n), eff_k), idx.reshape(-1)
    cdists = ((cvecs[row_ids] - cvecs[flat_idx]) ** 2).sum(axis=1)
    pos = cdists[cdists > 0]
    cscale = max(float(np.mean(pos)), 1e-6) if pos.size else 1.0
    w = (np.exp(-(dists.reshape(-1) ** 2) / (feat_scale ** 2)) * (np.exp(-cdists / cscale) ** 2.0)).astype(np.float32)
    aff = np.zeros((n, n), dtype=np.float32)
    aff[row_ids, flat_idx] = w
    aff = np.maximum(aff, aff.T)
    np.fill_diagonal(aff, 1.0)
    aff /= np.clip(aff.sum(axis=1, keepdims=True), 1e-8, None)
    aff = 0.5 * (aff + aff.T)
    inv_sqrt_deg = 1.0 / np.sqrt(np.clip(aff.sum(axis=1), 1e-8, None))
    lap = np.eye(n, dtype=np.float32) - (inv_sqrt_deg[:, None] * aff * inv_sqrt_deg[None, :])
    try:
        _, vecs = np.linalg.eigh(lap)
    except np.linalg.LinAlgError:
        return init_probs.astype(np.float32, copy=True)
    cut = vecs[:, 1] if vecs.shape[1] > 1 else vecs[:, 0]
    part = (cut > float(np.median(cut))).astype(np.int64)
    if np.unique(part).size != 2:
        part = (cut > 0.0).astype(np.int64)
    uniq = np.unique(part)
    if uniq.size != 2:
        return init_probs.astype(np.float32, copy=True)
    scores = [float((init_probs[part == u, 1] - init_probs[part == u, 0]).mean()) for u in uniq]
    lbl_one = uniq[int(np.argmax(scores))]
    hard = np.zeros_like(init_probs, dtype=np.float32)
    hard[:, 1], hard[:, 0] = (part == lbl_one), (part != lbl_one)
    return hard


def first_boundary_refinement(
    fit_assignments: np.ndarray, centroids: np.ndarray, test_np: Dict[str, np.ndarray]
) -> Tuple[np.ndarray, Tuple[int, int], int]:
    view_probs = {v: softmax_centroid_probs(test_np[v], centroids, temp=0.05) for v in TTA_VIEWS}
    src = view_probs["id"]
    pair = _select_largest_nearest_pair(fit_assignments, centroids)
    a, b = pair
    top2 = np.sort(np.argsort(src, axis=1)[:, -2:], axis=1)
    da = ((test_np["id"] - centroids[a]) ** 2).sum(axis=1)
    db = ((test_np["id"] - centroids[b]) ** 2).sum(axis=1)
    cand_mask = (top2[:, 0] == a) & (top2[:, 1] == b) & ((np.abs(da - db) / np.clip(da + db, 1e-8, None)) <= 0.35)
    refined = src.copy()
    if np.any(cand_mask):
        pv_list = []
        for v in TTA_VIEWS:
            b2 = view_probs[v][:, [a, b]].astype(np.float32, copy=True)
            b2 /= np.clip(b2.sum(axis=1, keepdims=True), 1e-8, None)
            pv_list.append(b2)
        cand_views = np.stack(pv_list, axis=0)[:, cand_mask, :]
        init_bin = _consistency_binary_probs(cand_views, sharpen_temp=0.7)
        spec_bin = _spectral_cut_binary(test_np["id"][cand_mask], init_bin, cand_views, k=3)
        pmass = src[cand_mask, a] + src[cand_mask, b]
        refined[cand_mask, a] = pmass * spec_bin[:, 0]
        refined[cand_mask, b] = pmass * spec_bin[:, 1]
        refined[cand_mask] /= np.clip(refined[cand_mask].sum(axis=1, keepdims=True), 1e-8, None)
    return refined, pair, int(cand_mask.sum())


def _select_tail_outlier(
    fit_s: np.ndarray, test_s: np.ndarray, cids: np.ndarray, src_c: int, thresh: float, gap_t: float, high: bool
) -> np.ndarray:
    mask = np.zeros_like(cids, dtype=bool)
    idx = np.where(cids == src_c)[0]
    if idx.size == 0:
        return mask
    z = (test_s - float(fit_s.mean())) / float(fit_s.std() + 1e-6)
    order = idx[np.argsort(z[idx])[::-1 if high else 1]]
    top = int(order[0])
    cond = (z[top] >= thresh) if high else (z[top] <= thresh)
    if cond and (order.size == 1 or abs(float(z[order[0]] - z[order[1]])) >= gap_t):
        mask[top] = True
    return mask


def _select_green_tail_demotions(fit_s: np.ndarray, test_s: np.ndarray, cids: np.ndarray, mod_c: int) -> np.ndarray:
    mask = np.zeros_like(cids, dtype=bool)
    idx = np.where(cids == mod_c)[0]
    if idx.size < 2:
        return mask
    z = (test_s - float(fit_s.mean())) / float(fit_s.std() + 1e-6)
    vals = z[idx].reshape(-1, 1).astype(np.float32)
    gmm = GaussianMixture(n_components=2, covariance_type="full", random_state=42, n_init=10)
    comp = gmm.fit_predict(vals)
    hi = int(np.argmax([float(vals[comp == c].mean()) if np.any(comp == c) else -1e9 for c in range(2)]))
    cand = idx[comp == hi]
    cap = max(1, int(round(0.08 * idx.size)))
    if cand.size > cap:
        cand = cand[np.argsort(z[cand])[::-1]][:cap]
    mask[cand] = True
    return mask


def build_reference_from_splits(
    ts_model: torch.jit.ScriptModule, data_dir: Path, rgb_dir: str, ir_dir: str, device: torch.device, batch_size: int
) -> Dict[str, torch.Tensor]:
    train_file, val_file = data_dir / "train.txt", data_dir / "val.txt"
    if not train_file.is_file() or not val_file.is_file():
        raise FileNotFoundError(
            f"--recompute-reference requires '{train_file.name}' and '{val_file.name}' in {data_dir}"
        )
    fit_recs = discover_pairs(data_dir, rgb_dir, ir_dir, train_file) + discover_pairs(data_dir, rgb_dir, ir_dir, val_file)
    x_fit = load_paired_tensors(fit_recs, input_size=64)
    cues = compute_rgb_tir_cues(x_fit)
    return {
        "fit_features_raw": extract_features_ts(ts_model, x_fit, device=device, batch_size=batch_size),
        "fit_rg": torch.from_numpy(cues["rg"]),
        "fit_ir_red_std": torch.from_numpy(cues["ir_red_std"]),
        "fit_gr_nd": torch.from_numpy(cues["gr_nd"]),
        "fit_exg": torch.from_numpy(cues["exg"]),
        "fit_ir_mean": torch.from_numpy(cues["ir_mean"]),
    }


def infer_stage2(
    ts_model: torch.jit.ScriptModule,
    x_query: torch.Tensor,
    bank: Dict[str, torch.Tensor],
    device: torch.device,
    batch_size: int,
    pca_dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    test_raw = {v: extract_features_ts(ts_model, apply_view(x_query, v), device, batch_size) for v in TTA_VIEWS}
    fit_raw = bank["fit_features_raw"].float()
    zref = torch.cat([fit_raw, test_raw["id"]], dim=0)
    normed = zscore_with_reference(zref, fit_raw, *(test_raw[v] for v in TTA_VIEWS))
    fit_norm = normed[1].numpy().astype(np.float32)
    test_norm = {v: normed[i].numpy().astype(np.float32) for i, v in enumerate(TTA_VIEWS, start=2)}

    n_comp = min(int(pca_dim), fit_norm.shape[0], fit_norm.shape[1])
    pca = PCA(n_components=n_comp, whiten=False, random_state=42)
    fit_np = pca.fit_transform(fit_norm).astype(np.float32)
    test_np = {v: pca.transform(test_norm[v]).astype(np.float32) for v in TTA_VIEWS}

    fit_assign = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(fit_np)
    centroids = compute_centroids(fit_np, fit_assign, 3)
    first_probs, pair, _ = first_boundary_refinement(fit_assign, centroids, test_np)
    cids = first_probs.argmax(axis=1).astype(np.int64)

    cues = compute_rgb_tir_cues(x_query)
    fit_rg = bank["fit_rg"].numpy().astype(np.float32)
    mu, sd = fit_rg.mean(), fit_rg.std() + 1e-6
    fit_z = ((fit_rg - mu) / sd).reshape(-1, 1)
    tst_z = ((cues["rg"] - mu) / sd).reshape(-1, 1)
    gmm = GaussianMixture(n_components=3, covariance_type="full", random_state=42, n_init=10)
    fc, tc = gmm.fit_predict(fit_z), gmm.predict(tst_z)
    hi_c = int(np.argmax([float(fit_z[fc == c].mean()) if np.any(fc == c) else -1e9 for c in range(3)]))
    sev_id = int(np.argmax([float(fit_rg[fit_assign == c].mean()) for c in range(3)]))
    cids[(tc == hi_c) & (cids != sev_id)] = sev_id

    a, b = pair
    mod_id = a if float(fit_rg[fit_assign == a].mean()) >= float(fit_rg[fit_assign == b].mean()) else b
    light_id = b if mod_id == a else a

    cids[_select_tail_outlier(bank["fit_ir_red_std"].numpy(), cues["ir_red_std"], cids, light_id, -2.0, 0.50, False)] = mod_id
    cids[_select_green_tail_demotions(bank["fit_gr_nd"].numpy(), cues["gr_nd"], cids, mod_id)] = light_id
    cids[_select_tail_outlier(bank["fit_exg"].numpy(), cues["exg"], cids, mod_id, -0.70, 0.05, False)] = sev_id
    cids[_select_tail_outlier(bank["fit_ir_mean"].numpy(), cues["ir_mean"], cids, light_id, 1.20, 0.35, True)] = mod_id

    c2g = {light_id: 0, mod_id: 1, sev_id: 2}
    pred = np.asarray([c2g[int(c)] for c in cids], dtype=np.int64)
    return test_raw["id"].numpy(), pred, cues["rg"]


def infer_transductive(
    ts_model: torch.jit.ScriptModule, x_query: torch.Tensor, device: torch.device, batch_size: int, pca_dim: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if x_query.shape[0] < 3:
        raise RuntimeError("Transductive clustering requires at least 3 paired samples.")
    feats = extract_features_ts(ts_model, x_query, device, batch_size).numpy()
    z = (feats.astype(np.float64) - feats.mean(axis=0, keepdims=True)) / (feats.std(axis=0, keepdims=True) + 1e-6)
    eff = min(int(pca_dim), z.shape[0], z.shape[1])
    z_red = PCA(n_components=eff, random_state=42).fit_transform(z) if 2 <= eff < z.shape[1] else z
    cids = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(z_red)
    rg = compute_rgb_tir_cues(x_query)["rg"]
    ordered = sorted(range(3), key=lambda c: float(rg[cids == c].mean()))
    c2g = {cid: g for g, cid in enumerate(ordered)}
    return feats, np.asarray([c2g[int(c)] for c in cids], dtype=np.int64), rg


def main() -> None:
    args = parse_args()
    pkg_root = Path(__file__).resolve().parent
    if args.data_dir is None:
        print(
            "[ERROR] Please provide --data-dir pointing to the downloaded UVI-RBR dataset "
            "or a folder containing paired visual3/ (RGB) and red3/ (TIR) subfolders.\n"
            "  Original dataset (Huang et al., 2026, Plant Phenomics 8, 100191):\n"
            f"  {DATASET_FIGSHARE_URL}\n"
            "  Example:\n"
            "    python test_scre_grade.py --data-dir /path/to/UVI-RBR --device cpu"
        )
        sys.exit(2)

    model_path = args.model_path or (pkg_root / "weights" / "scre_grade_liuyang.pt")
    ref_path = args.reference_path or (pkg_root / "weights" / "inference_reference.pt")
    data_dir = args.data_dir
    sample_list = args.sample_list
    if sample_list is None and (data_dir / "test.txt").is_file():
        sample_list = data_dir / "test.txt"
    out_dir = args.output_dir or (pkg_root / "outputs" / "scre_grade_test")
    out_dir.mkdir(parents=True, exist_ok=True)

    device = resolve_device(args.device)
    print(f"[INFO] TorchScript model : {model_path}")
    print(f"[INFO] Data dir          : {data_dir}")
    print(f"[INFO] Sample list       : {sample_list if sample_list else 'auto-paired (all images)'}")
    print(f"[INFO] Device            : {device}")

    if not model_path.is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    with model_path.open("rb") as f:
        ts_model = torch.jit.load(f, map_location=device).eval()

    records = discover_pairs(data_dir, args.rgb_dir, args.ir_dir, sample_list=sample_list)
    x_query = load_paired_tensors(records, input_size=64)
    print(f"[INFO] Loaded {len(records)} paired RGB-TIR samples -> tensor shape {tuple(x_query.shape)}")

    if args.transductive:
        mode = "transductive_ward_clustering"
        features, pred_grades, rg_scores = infer_transductive(
            ts_model, x_query, device=device, batch_size=args.batch_size, pca_dim=args.pca_dim
        )
    else:
        if args.recompute_reference or not ref_path.is_file():
            mode = "stage2_label_free_recomputed_reference"
            bank = build_reference_from_splits(ts_model, data_dir, args.rgb_dir, args.ir_dir, device, args.batch_size)
        else:
            mode = "stage2_label_free_reference_bank"
            with ref_path.open("rb") as f:
                bank = torch.load(f, map_location="cpu", weights_only=True)
        features, pred_grades, rg_scores = infer_stage2(
            ts_model, x_query, bank, device=device, batch_size=args.batch_size, pca_dim=args.pca_dim
        )

    print(f"[INFO] Inference mode: {mode} | Backbone features: {features.shape}")
    np.save(out_dir / "backbone_features.npy", features)
    has_ref = all(rec["ref_label"] is not None for rec in records)

    csv_path = out_dir / "predictions.csv"
    fields = ["sample_id", "predicted_grade", "predicted_label", "rg_severity_evidence"]
    if has_ref:
        fields.extend(["reference_grade", "reference_label", "correct"])
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, rec in enumerate(records):
            pg = int(pred_grades[i])
            row = {
                "sample_id": rec["sample_id"],
                "predicted_grade": pg,
                "predicted_label": GRADE_NAMES[pg],
                "rg_severity_evidence": f"{rg_scores[i]:.4f}",
            }
            if has_ref:
                rg = int(rec["ref_label"])
                row.update({"reference_grade": rg, "reference_label": GRADE_NAMES[rg], "correct": int(pg == rg)})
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
        rec = float(recall_score(y_true, pred_grades, labels=[0, 1, 2], average="macro", zero_division=0))
        f1 = float(f1_score(y_true, pred_grades, labels=[0, 1, 2], average="macro", zero_division=0))
        kap = float(cohen_kappa_score(y_true, pred_grades, labels=[0, 1, 2]))
        cm = confusion_matrix(y_true, pred_grades, labels=[0, 1, 2])
        summary["evaluation_metrics"] = {
            "OA": round(oa, 4), "Macro_Recall": round(rec, 4),
            "Macro_F1": round(f1, 4), "Kappa": round(kap, 4), "Confusion_Matrix": cm.tolist(),
        }
        print(f"[EVAL] Post-hoc evaluation ({len(records)} samples): "
              f"OA={oa*100:.2f}%, Macro Recall={rec*100:.2f}%, Macro F1={f1*100:.2f}%, Kappa={kap:.4f}")
        print(f"[EVAL] Confusion matrix (rows=true DL1..DL3, cols=pred DL1..DL3):\n{cm}")

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Saved predictions : {csv_path}\n[DONE] Saved features    : {out_dir / 'backbone_features.npy'}\n[DONE] Saved summary     : {summary_path}")


if __name__ == "__main__":
    main()
