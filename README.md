# Robust Open-Set Attribution of Synthetic Imagery Under Real-World Image Degradation

**UMBC INSuRE Fall 2026 — Group 3**  
**Authors:** Scott Gersten, Nikita Lobo, Nathan Tien  
**Faculty Advisor:** Dr. Alan Sherman  
**NSA Mentors:** Dr. Candice Gerstner, Dr. Jeff Meredith, Eric Monti  

> **Upstream Attribution:** This repository is a fork of [Cioni et al. (2024)](https://arxiv.org/abs/2408.09153) (*"Are CLIP Features All You Need for Universal Synthetic Image Origin Attribution?"*, ECCV 2024 TWYN Workshop). Upstream documentation is preserved in [`docs/README_CIONI.md`](docs/README_CIONI.md).

---

## Overview

Passive synthetic image attribution degrades sharply when images undergo routine social media post-processing (JPEG compression, spatial resizing, and Gaussian blur). Extending the frozen **OpenCLIP ViT-B/16 (`vit_base_patch16_clip_224.openai`, Block 8)** baseline, this repository implements:

1. **Progressive Degradation Suite (`degrade.py`):** Generates three stress-tested evaluation splits simulating realistic web laundering:
   - **Pristine (`split1_pilot`):** Unmodified original images
   - **Tier 1 (`split1_pilot_tier1`):** Lossy JPEG compression ($q = 80$)
   - **Tier 2 (`split1_pilot_tier2`):** Bilinear downscaling/upscaling ($0.75\times$) + JPEG compression ($q = 60$)
   - **Tier 3 (`split1_pilot_tier3`):** Gaussian blur ($\sigma = 1.5$) + bilinear downscaling/upscaling ($0.50\times$) + JPEG compression ($q = 40$)
2. **GenDet Latent-Space Feature Augmenter (`models/gendet_modules.py`):** A 1-layer trainable Transformer block (`GenDetAugmenter`) that applies residual adversarial perturbations to cached 768-D Block 8 training embeddings (expanding the clean training pool from 16,000 to 28,000 vectors) and is bypassed completely at inference time for zero added runtime overhead.
3. **Teacher-Student Discrepancy Gate (`models/gendet_modules.py`):** Pairs a frozen Teacher Transformer block ($N_t^*$) with a trainable Student block ($N_s$) trained on known classes, using squared $L_2$ representation divergence $D(x) = \|N_t^*(x) - N_s(x)\|_2^2$ to flag and reject unseen out-of-distribution (OOD) generators.
4. **Reproducible Pilot Partitioning & Baseline Fixes:** Uses `build_pilot_from_tiny_gen.py` to construct a strict, non-overlapping 80/20 `Tiny-GenImage` (`split1_pilot`) train/validation split, patches Windows 11 environment conflicts and sequential Transformer block scoping issues in the baseline probe, and adds `scikit-learn` CPU fallback support in `models/logreg.py` when `cuML` is unavailable.

---

## Repository Structure

```text
UniversalAttribution-Cioni-and-GenDet/
├── linear.py                     # Main hardened attribution pipeline (Cioni + GenDet + Teacher-Student gate)
├── linear_old.py                 # Original upstream Cioni et al. linear probe baseline
├── knn.py                        # Faiss K-Nearest Neighbors baseline
├── degrade.py                    # Tier 1–3 image perturbation generator
├── build_pilot_from_tiny_gen.py  # Builds Tiny-GenImage (split1_pilot) 80/20 train/val manifests
├── setup_mock_data.py            # Generates synthetic dummy dataset for fast local smoke tests
├── models/
│   ├── gendet_modules.py         # GenDetAugmenter and TeacherStudentGate (PyTorch)
│   ├── logreg.py                 # L2 Logistic Regression probe (cuML with sklearn fallback)
│   └── knn.py                    # Faiss inner-product KNN classifier
├── configs/
│   ├── base.py                   # Default model, batch size, and seed settings
│   └── data/
│       └── genimage.yaml         # split1_pilot and Tier 1–3 dataset configurations
├── utils/                        # Feature extraction, OOD/OSCR metrics, data loaders, logging
├── figs/overview.png             # Upstream baseline overview figure
└── docs/
    └── README_CIONI.md           # Original Cioni et al. (2024) repository README
```

---

## Installation

Tested with Python 3.10–3.12 and PyTorch 2.2+. Install PyTorch for your CUDA/CPU environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

*(Note: `models/logreg.py` automatically uses `cuML` if installed on GPU and falls back to `scikit-learn` on CPU.)*

---

## Dataset Preparation & Smoke Test

1. **Build the `Tiny-GenImage` (`split1_pilot`) train/validation splits:**
   ```bash
   python build_pilot_from_tiny_gen.py
   ```
   This populates `./dataset/GenImage/` with non-overlapping `split1_pilot_train` and `split1_pilot_val` manifests across four known classes (`Real`, `VQDM`, `Midjourney`, `Wukong`) and four held-out unseen test generators (`SD 1.5`, `BigGAN`, `ADM`, `GLIDE`).

2. **Generate the degraded evaluation tiers (`Tier 1`–`Tier 3`):**
   ```bash
   python degrade.py --tier tier1
   python degrade.py --tier tier2
   python degrade.py --tier tier3
   ```

3. **Optional Local Smoke Test (Without Full Dataset):**
   ```bash
   python setup_mock_data.py
   ```
   Generates a small synthetic directory structure so you can verify end-to-end training and evaluation locally before running on HPC.

---

## Running Experiments

### 1. Hardened Cioni + GenDet Pipeline (`linear.py`)
Train the GenDet feature augmenter, Teacher-Student discrepancy gate, and $L_2$ logistic regression probe ($C = 31.62$) on OpenCLIP ViT-B/16 Block 8 features:

```bash
# Pristine evaluation
python linear.py -c base -d GenImage:split=split1_pilot -b 8 --C 31.62 --gendet_epochs 10 --gendet_lr 5e-5 --gendet_margin 3.0

# Degraded Tiers 1–3 evaluation
python linear.py -c base -d GenImage:split=split1_pilot_tier1 -b 8 --C 31.62 --gendet_epochs 10 --gendet_lr 5e-5 --gendet_margin 3.0
python linear.py -c base -d GenImage:split=split1_pilot_tier2 -b 8 --C 31.62 --gendet_epochs 10 --gendet_lr 5e-5 --gendet_margin 3.0
python linear.py -c base -d GenImage:split=split1_pilot_tier3 -b 8 --C 31.62 --gendet_epochs 10 --gendet_lr 5e-5 --gendet_margin 3.0
```

### 2. Unhardened Cioni Baseline (`linear.py --disable_gendet` or `linear_old.py`)
Bypass the feature augmenter and Teacher-Student gate using `--disable_gendet` in `linear.py` (or run the original upstream script `linear_old.py` for direct comparison):

```bash
python linear.py -c base -d GenImage:split=split1_pilot -b 8 --C 31.62 --disable_gendet
```

---

## Benchmark Results (`Tiny-GenImage`, `split1_pilot`, Block 8)

| Degradation Tier | Metric | Cioni Baseline | Cioni + GenDet (Ours) | $\Delta$ |
| :--- | :--- | :---: | :---: | :---: |
| **Pristine** (Clean) | Closed-Set Acc / OOD AUROC / OSCR | **94.38%** / 76.35% / **74.69%** | 93.64% / **77.58%** / 74.17% | -0.74% / **+1.23%** / -0.52% |
| **Tier 1** (`JPEG 80`) | Closed-Set Acc / OOD AUROC / OSCR | 83.44% / 70.06% / 63.79% | **84.54%** / **75.46%** / **66.44%** | **+1.10%** / **+5.40%** / **+2.65%** |
| **Tier 2** (`Resize 0.75x + JPEG 60`) | Closed-Set Acc / OOD AUROC / OSCR | 77.64% / 65.35% / 57.41% | **78.22%** / **79.39%** / **65.96%** | **+0.58%** / **+14.04%** / **+8.55%** |
| **Tier 3** (`Blur 1.5 + Resize 0.5x + JPEG 40`) | Closed-Set Acc / OOD AUROC / OSCR | 76.32% / 73.69% / 62.42% | **77.14%** / **83.63%** / **67.61%** | **+0.82%** / **+9.94%** / **+5.19%** |

---

## Citations

If you build upon this repository, please cite the upstream OpenCLIP attribution baseline and GenDet:

```bibtex
@misc{cioni2024clip,
  title         = {Are {CLIP} Features All You Need for Universal Synthetic Image Origin Attribution?},
  author        = {Dario Cioni and Christos Tzelepis and Lorenzo Seidenari and Ioannis Patras},
  year          = {2024},
  eprint        = {2408.09153},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}

@inproceedings{zhu2023gendet,
  title     = {{GenDet}: Towards Good Generalizations for {AI}-Generated Image Detection},
  author    = {Zhu, Mingjian and Chen, Hanting and Huang, Mouxiao and Li, Wei and Hu, Hailin and Hu, Jie and Wang, Yunhe},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV) Workshops},
  year      = {2023}
}
```