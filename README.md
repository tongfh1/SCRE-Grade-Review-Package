# SCRE-Grade: Pretrained Model Weights & Testing Instructions

This repository provides the pretrained **SCRE-Grade** model weights (compiled as a standalone TorchScript binary), an unlabeled numerical reference bank, a lightweight inference script, and step-by-step testing instructions accompanying the manuscript:

> **SCRE-Grade: Label-Free ordinal phenotyping of rice blast severity through self-supervised learning from UAV RGB-TIR imagery**

To respect the copyright and CC BY-NC-ND 4.0 license of the original benchmark dataset, **no raw images from the UVI-RBR dataset are redistributed in this repository**. Reviewers and users can download the public UVI-RBR dataset directly from the original authors' Figshare repository (Section 3) and combine it with the pretrained weights provided here to reproduce the exact manuscript results (**95.37% OA**).

---

## 1. Repository Structure

```text
SCRE-Grade-Review-Package/
├── README.md                      # Dataset download & testing instructions (this file)
├── requirements.txt               # Minimal Python dependencies
├── test_scre_grade.py             # Single-command label-free inference & evaluation runner
└── weights/
    ├── scre_grade_liuyang.pt      # Compiled TorchScript SCRE-Grade backbone (~47.8 MB)
    ├── inference_reference.pt     # Unlabeled numerical reference bank (422 train+val embeddings & 5 scalar cues, ~855 KB; no raw images or labels)
    └── SHA256SUMS.txt             # SHA-256 checksums for integrity verification
```

---

## 2. Environment Setup

Python 3.9–3.12 is recommended. CPU execution is fully supported and completes in a few seconds (no GPU or `torchvision` required).

```bash
pip install -r requirements.txt
```

Verify weight integrity if desired:

```bash
# Linux / macOS
sha256sum -c weights/SHA256SUMS.txt

# Windows PowerShell
Get-FileHash weights\scre_grade_liuyang.pt, weights\inference_reference.pt -Algorithm SHA256
```

---

## 3. Download the Public Benchmark Dataset (UVI-RBR)

The primary UAV visible–thermal infrared benchmark dataset (**UVI-RBR**, 530 rice plots: 370 train / 52 val / 108 test across DL1–DL3) was published by Huang et al. (2026):

- **Dataset Paper**: Huang, H., Zhou, Z., Guo, T., Yang, A., Zhuang, J., Tan, Z., Fang, M., & Tang, Y. (2026). *A parallel resnet-transformer and cross-modal attention network for identification of rice blast resistance using UAV-based visible-infrared imagery*. **Plant Phenomics**, 8, 100191. https://doi.org/10.1016/j.plaphe.2026.100191
- **Official Dataset Download (Figshare)**: https://doi.org/10.6084/m9.figshare.30585938

Download and extract the UVI-RBR archive locally so that your dataset directory contains the paired RGB (`visual3/`) and TIR (`red3/`) image folders along with the split file (`test.txt`, plus `train.txt` and `val.txt`):

```text
/path/to/UVI-RBR/
├── visual3/      # Paired UAV RGB plot patches (v-*.png)
├── red3/         # Paired UAV TIR plot patches (r-*.png)
├── train.txt     # Unlabeled training split IDs (370 plots)
├── val.txt       # Unlabeled validation split IDs (52 plots)
└── test.txt      # Evaluation split (108 plots)
```

---

## 4. Reproduce Manuscript Results on UVI-RBR (95.37% OA)

Run the following single command from the repository root, pointing `--data-dir` to your extracted UVI-RBR folder:

```bash
python test_scre_grade.py --data-dir /path/to/UVI-RBR --device cpu
```

*(Optional)* To recompute the unlabeled 422-sample reference bank directly from your local `train.txt` and `val.txt` images instead of loading `weights/inference_reference.pt`, add `--recompute-reference`:

```bash
python test_scre_grade.py --data-dir /path/to/UVI-RBR --recompute-reference --device cpu
```

### Expected Output on the 108-Sample UVI-RBR Test Set

Reference labels in `test.txt` are strictly excluded from feature extraction, clustering, boundary graph refinement, and ordinal grade alignment; they are read solely for post-hoc metric reporting:

| Metric | Expected Result |
| :--- | :--- |
| **Overall Accuracy (OA)** | **95.37%** (103 / 108) |
| **Macro Recall** | **96.45%** |
| **Macro F1-score** | **96.54%** |
| **Cohen's Kappa** | **0.9208** |
| **Confusion Matrix (DL1 / DL2 / DL3)** | `[[50, 0, 0], [5, 42, 0], [0, 0, 11]]` |

Outputs are saved under `outputs/scre_grade_test/`:
- `predictions.csv`: per-sample predicted ordinal grade (`DL1`–`DL3`), RGB severity evidence score, and post-hoc match;
- `backbone_features.npy`: extracted `N × 512` frozen SCRE representations;
- `summary.json`: model SHA-256 checksum, predicted grade distribution, and post-hoc evaluation metrics.

---

## 5. Testing on Custom Unlabeled UAV RGB–TIR Patches

Prepare any directory containing spatially aligned RGB (`visual3/`) and TIR (`red3/`) patches (use `--rgb-dir` / `--ir-dir` for custom subfolder names) and run label-free transductive grading:

```bash
python test_scre_grade.py --data-dir /path/to/custom_patches --transductive --device cpu --output-dir outputs/custom_results
```

---

## 6. Data Availability & Citation

- **Pretrained weights & testing instructions**: Hosted in this repository for peer review and reproducibility.
- **Public benchmark dataset (UVI-RBR)**: Available from Figshare at https://doi.org/10.6084/m9.figshare.30585938. Please cite Huang et al. (2026) (*Plant Phenomics* 8, 100191) when using the UVI-RBR dataset.
