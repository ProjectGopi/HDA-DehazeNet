# Hybrid Physics-Informed Image Dehazing and Object Detection Framework

## Overview

This project presents a hybrid image dehazing framework that combines classical atmospheric physics with deep learning for robust single-image dehazing and downstream object detection evaluation.

**Core Contributions:**
- **Physics-guided initialization:** Classical Dark Channel Prior (DCP) provides a physically grounded transmission map estimate, removing the need for the network to learn basic physics from scratch.
- **Residual CNN refinement:** A U-Net with residual blocks learns the correction `Δt(x)` over the DCP baseline — focusing only on what the physics model gets wrong.
- **Multi-component loss:** `L = α·L_MSE + β·L_SSIM + γ·L_Perceptual` (α=0.5, β=0.3, γ=0.2)
- **Spatially-varying haze synthesis:** Depth-dependent `β` maps and spatially non-uniform atmospheric light `A(x)` for more realistic training data than homogeneous fog models.
- **Downstream detection evaluation:** YOLOv8-based detection confidence as an application-level quality metric.

---

## System Architecture

```
Hazy Image I(x)
      │
      ├──► Dark Channel Prior ──► Atmospheric Light A
      │         │
      │    Guided Filter
      │         │
      │   Classical t(x)  ──────────────────────────────┐
      │                                                  │
      └──► [RGB + t_classical] ──► U-Net Refiner ──► Δt(x)
                                                         │
                                     t_refined = t_classical + Δt(x)
                                                         │
                                   Radiance Recovery: J = (I - A) / t + A
                                                         │
                                               Dehazed Image J(x)
                                                         │
                                               YOLOv8 Detection
```

### CNN Architecture: `TransmissionRefiner`
- **Input:** 4-channel tensor — RGB hazy image + 1-channel DCP transmission map
- **Output:** 1-channel residual correction `Δt(x)`
- **Encoder:** 4 levels (4→32→64→128→256 channels), each with 2 residual blocks
- **Bottleneck:** 256→512 with 4 residual blocks
- **Decoder:** 4 levels (512→256→128→64→32) with skip connections
- **Parameters:** ~29M | **FLOPs:** 60.55 GFLOPs | **Inference:** 8.45 ms (118 FPS @ 256×256 on GPU)

---

## Experimental Results

### Quantitative Comparison (Synthetic Test Set, n=20)

| Method | PSNR (dB) ↑ | SSIM ↑ | MSE ↓ |
|---|---|---|---|
| Classical DCP | 13.31 | 0.3572 | 0.0546 |
| DCP w/o Guided Filter | 13.44 | 0.3556 | 0.0533 |
| Linear Enhancement | 6.75 | 0.3376 | 0.2266 |
| **Hybrid-CNN (Ours)** | **15.18** | **0.4039** | **0.0352** |

> Hybrid-CNN shows statistically significant gains over Classical DCP: ΔPSNR = +1.87 dB (p < 0.001), ΔSSIM = +0.047 (p < 0.001).

### Statistical Validation (Paired t-test, n=20 images)
- **DCP vs Hybrid-CNN:** PSNR gain = +1.87 dB, t = -5.49, p < 0.001 ✓
- **DCP vs Hybrid-CNN:** SSIM gain = +0.047, t = -6.62, p < 0.001 ✓
- **DCP vs Hybrid-CNN:** MSE reduction = -0.019, t = +4.61, p < 0.001 ✓

### Computational Complexity
| Metric | Value |
|---|---|
| Parameters | 28.99M trainable |
| FLOPs (256×256) | 60.55 GFLOPs |
| Inference time | 8.45 ± 0.23 ms |
| Throughput | 118 FPS |
| Peak GPU memory | 277 MB |

---

## Project Structure

```text
HDA-DehazeNet/
│
├── configs/
│   └── config.yaml                    # Master configuration (training, architecture, losses)
├── data/
│   ├── generate_synthetic.py          # Spatially-varying haze synthesis script
│   └── synthetic/                     # Generated training data (hazy / clean / transmission)
├── evaluation/
│   ├── metrics.py                     # PSNR, SSIM, MSE, NIQE (piq), LPIPS
│   ├── compare_methods.py             # Quantitative comparison across baseline methods
│   ├── ablation_study.py              # Ablation evaluation (requires pre-trained per-config checkpoints)
│   ├── run_ablation_training.py       # Trains dedicated checkpoint per ablation variant
│   ├── statistical_tests.py           # Paired t-tests + 95% confidence intervals
│   └── complexity_analysis.py         # FLOPs, parameters, inference time, memory
├── models/
│   ├── classical/                     # DCP physics modules (dark channel, guided filter, etc.)
│   ├── cnn_refiner/
│   │   ├── model.py                   # TransmissionRefiner — U-Net with residual blocks
│   │   ├── losses.py                  # CombinedLoss (MSE + SSIM + Perceptual/VGG16)
│   │   ├── dataset.py                 # Multi-format loader (synthetic, RESIDE, O-HAZE, I-HAZE)
│   │   ├── train.py                   # Config-driven training loop
│   │   └── inference.py               # Production inference wrapper
│   ├── detection/                     # YOLOv8 wrapper
│   └── synthetic/                     # Spatial haze generation logic
├── results/
│   ├── metrics/                       # JSON/CSV/TXT evaluation outputs
│   └── plots/                         # Training curves, comparison charts, ablation plots
├── app.py                             # Streamlit interactive demo
└── requirements.txt
```

---

## Installation

### 1. Clone the Repository
```bash
git clone https://github.com/22BCE0585/Hybrid-Dehazing-Detection.git
cd Hybrid-Dehazing-Detection
```

### 2. Create Virtual Environment
**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```
**Linux / Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## Running the Project

### 1. Generate Training Data
```bash
python data/generate_synthetic.py --n_samples 500 --source_dir data/raw/clean
```

### 2. Train the Full Model
All parameters are configurable in `configs/config.yaml`.
```bash
python models/cnn_refiner/train.py
```

### 3. Train Ablation Variants (Required for valid ablation study)
```bash
python evaluation/run_ablation_training.py
```

### 4. Run Evaluations
```bash
# Comparative analysis
python evaluation/compare_methods.py

# Ablation study (after training ablation variants)
python evaluation/ablation_study.py

# Statistical validation (paired t-tests + 95% CI)
python evaluation/statistical_tests.py

# Model complexity analysis
python evaluation/complexity_analysis.py
```

### 5. Interactive Demo
```bash
streamlit run app.py
```

---

## Datasets Supported

| Dataset | Type | Format | Notes |
|---|---|---|---|
| Synthetic (custom) | Synthetic | `hazy/`, `clean/`, `transmission/` | Generated via `data/generate_synthetic.py` |
| RESIDE-ITS/OTS | Synthetic | `hazy/`, `clear/` | Standard indoor/outdoor benchmark |
| O-HAZE | Real | `hazy/`, `GT/` | Outdoor real haze benchmark |
| I-HAZE | Real | `hazy/`, `GT/` | Indoor real haze benchmark |

Set `dataset_type` in `configs/config.yaml` to switch.

---

## Notes on Baselines

The comparison script (`evaluation/compare_methods.py`) includes:
- **DCP** — Classical Dark Channel Prior with Guided Filter (He et al., 2009)
- **DCP-NoGF** — DCP without Guided Filter (simplified variant, not DehazeNet)
- **LinearEnhance** — Simple global luminance scaling baseline

For comparison with DehazeNet (Cai et al., 2016) or AOD-Net (Li et al., 2017), obtain their respective pre-trained weights and integrate using the method wrapper format in `compare_methods.py`.

---

## License

This project is developed for academic and research purposes.

---
## Author Details

**Pokala Gopi Lakshman**
- Email: pokala.gopilakshman@gmail.com
- GitHub: [github.com/pokala-gopi-lakshman](https://github.com/ProjectGopi)
