# SCRE-Grade: Pretrained Model Weights & Testing Instructions

This package provides the pretrained **SCRE-Grade** model weights (serialized as a standalone TorchScript binary), a lightweight testing script, illustrative paired UAV RGB–TIR demo samples, and step-by-step testing instructions accompanying the manuscript:

> **SCRE-Grade: Label-Free ordinal phenotyping of rice blast severity through self-supervised learning from UAV RGB-TIR imagery**

---

## 1. Package Structure

```text
SCRE-Grade-Review-Package/
├── README.md                      # Testing instructions (this file)
├── requirements.txt               # Minimal Python dependencies
├── test_scre_grade.py             # Single-command testing & label-free inference runner
├── weights/
│   ├── scre_grade_liuyang.pt      # Compiled TorchScript SCRE-Grade backbone weights (~47.8 MB; 95.37% OA)
│   ├── inference_reference.pt     # Frozen label-free standardization, PCA(16), and ordered Ward centroids (~35 KB)
│   └── SHA256SUMS.txt             # SHA-256 checksums for integrity verification
└── sample_data/
    └── liuyang_demo/              # 18 illustrative paired RGB-TIR patches (6 DL1, 6 DL2, 6 DL3)
```

---

## 2. Pretrained Model Weights

`weights/scre_grade_liuyang.pt` packages the trained 229-tensor SCRE backbone in standalone **TorchScript** format (`torch.jit.load`), allowing direct testing without requiring full training or architecture source code:

| File | Description | Manuscript Test Performance |
| :--- | :--- | :--- |
| `weights/scre_grade_liuyang.pt` | Pretrained SCRE-Grade backbone trained without severity labels on the Liuyang dataset | OA = **95.37%**, Macro Recall = **96.45%**, Macro F1 = **96.54%**, Kappa = **0.9208** (108 test samples) |
| `weights/inference_reference.pt` | Frozen label-free inference reference tensors (feature standardization, 16-dim PCA projector, ordered Ward centroids, and RGB severity prior) | Fitted purely on unlabeled training samples (`weights_only=True` safe) |

Verify file integrity if desired:

```bash
# Linux / macOS
sha256sum -c weights/SHA256SUMS.txt

# Windows PowerShell
Get-FileHash weights\scre_grade_liuyang.pt, weights\inference_reference.pt -Algorithm SHA256
```

---

## 3. Environment Setup

Python 3.9–3.12 is recommended. CPU execution is fully supported and completes in a few seconds (no GPU or `torchvision` required).

```bash
pip install -r requirements.txt
```

---

## 4. Quick-Start Testing (Bundled Illustrative Demo Samples)

Run the following single command from the package root:

```bash
python test_scre_grade.py --device cpu
```

This command performs the label-free inference workflow:
1. Loads the compiled TorchScript model (`weights/scre_grade_liuyang.pt`) and frozen label-free reference tensors (`weights/inference_reference.pt`).
2. Loads paired RGB (`visual3/`) and TIR (`red3/`) patches, resizes them to `64 × 64`, and applies channel-wise normalization.
3. Extracts frozen 512-dimensional backbone representations across 4 test-time views (`id`, `hflip`, `vflip`, `hvflip`).
4. Projects representations into the 16-dimensional PCA space and assigns ordinal severity grades (`DL1: Mild`, `DL2: Moderate`, `DL3: Severe`) using the label-free ordered Ward centroids and RGB severity prior. *(Pass `--transductive` to re-fit PCA and Ward clustering directly on a larger custom unlabeled batch.)*
5. Saves outputs under `outputs/scre_grade_test/`:
   - `predictions.csv`: per-sample predicted ordinal grade, RGB severity evidence score, and post-hoc match (if optional reference labels exist);
   - `backbone_features.npy`: extracted `N × 512` frozen SCRE representations;
   - `summary.json`: model SHA-256, grade distribution, and post-hoc evaluation metrics (when optional reference labels are supplied).

> **Note on Demo vs. Full-Dataset Metrics**: The bundled 18-sample demo subset (`sample_data/liuyang_demo`) is a lightweight illustrative set designed to verify model loading, feature extraction, and label-free grading out of the box on CPU. The reported manuscript performance (95.37% OA, 96.45% Macro Recall, 96.54% Macro F1, 0.9208 Kappa) was evaluated on the complete 108-sample Liuyang test set with full transductive boundary refinement.

---

## 5. Testing on Custom Paired UAV RGB–TIR Data

Prepare a directory containing spatially aligned RGB and TIR image patches in two subfolders:

```text
my_field_patches/
├── visual3/    # RGB patches (e.g., v-001.png, v-002.png, ... or 001.png, 002.png, ...)
└── red3/       # Paired TIR patches (e.g., r-001.png, r-002.png, ... or 001.png, 002.png, ...)
```

Run label-free grading without any ground-truth labels:

```bash
python test_scre_grade.py \
  --data-dir /path/to/my_field_patches \
  --device cpu \
  --output-dir outputs/my_field_results
```

If you also want post-hoc metric computation, provide an optional `--sample-list labels.txt` file with lines formatted as `<sample_id> <grade>` (`0` = DL1 Mild, `1` = DL2 Moderate, `2` = DL3 Severe). Labels are strictly excluded from feature extraction, clustering, and cluster ordering.

---

## 6. Data Availability Statement

- **Model weights & testing instructions**: Provided in this package for peer review and reproducibility.
- **Primary dataset**: The Liuyang UAV RGB–TIR dataset was originally collected by Huang et al. (2026) (*Plant Phenomics*, 100191) and is available from the original authors upon reasonable request.
