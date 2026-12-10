# FMA-ViT: Fracture Manifold Attention Embeds Physics Priors into Linear-time Vision Transformers for Crack Segmentation

(The dataset could be found in: https://drive.google.com/drive/folders/1NadKDt2BTYOtvr2Scf6fN6w0cKmnkj0P?usp=drive_link and it should be put into the root folder)

<p align="center">
  <img src="figures/fig1_paradigm_evolution.png" width="90%" alt="Evolution of crack detection paradigms"/>
</p>

<p align="center">
  <img src="figures/fig1_architecture_overview.png" width="90%" alt="FMA-ViT Architecture"/>
</p>

## Highlights

- **Physics-inspired attention**: directional projection bases, energy-gated routing, and inhibitory output control encode fracture mechanics priors directly into the transformer attention mechanism.
- **State-of-the-art performance**: mean F1 = 0.880 across 8 concrete crack benchmarks, outperforming the best baseline by 17.0 pp.
- **Lightweight and real-time**: 6.47M parameters, 76.3 FPS on a single GPU.
- **Cross-domain generalization**: transfers to metal surface defects (F1: 0.82--0.89) and asphalt pavement cracks (F1: 0.75--0.86) without domain adaptation.
- **Physics fidelity**: highest Physics Fidelity Index (PFI = 1.281) under degraded conditions among all evaluated architectures.

## Results Overview

<p align="center">
  <img src="figures/fig2_performance.png" width="85%" alt="Performance Overview"/>
</p>

| Method | Params | F1 | mIoU | ODS | OIS |
|--------|--------|----|------|-----|-----|
| **FMA-ViT (Ours)** | **6.5M** | **0.880 +/- 0.035** | **0.893 +/- 0.024** | **0.891 +/- 0.041** | **0.899 +/- 0.035** |
| CrackFormer-II | 18.1M | 0.710 +/- 0.043 | 0.767 +/- 0.028 | 0.722 +/- 0.054 | 0.719 +/- 0.046 |
| DTrC-Net | 35.2M | 0.708 +/- 0.045 | 0.765 +/- 0.029 | 0.719 +/- 0.054 | 0.715 +/- 0.049 |
| SFIAN | 23.8M | 0.709 +/- 0.043 | 0.766 +/- 0.028 | 0.720 +/- 0.053 | 0.717 +/- 0.047 |
| DeepLabV3+ | 26.7M | 0.707 +/- 0.043 | 0.765 +/- 0.027 | 0.719 +/- 0.051 | 0.718 +/- 0.045 |
| U-Net | 24.4M | 0.705 +/- 0.042 | 0.764 +/- 0.027 | 0.718 +/- 0.050 | 0.717 +/- 0.043 |

*Mean +/- s.d. across 8 datasets and 3 seeds. Full results in Tables S14--S17.*

## Repository Structure

```
FMA-ViT/
|-- README.md                    # This file
|-- requirements.txt             # Python dependencies
|-- LICENSE                      # MIT License
|
|-- fma_vit.py                   # FMA-ViT model architecture (main)
|-- fma_vit_v1.py                # V1 architecture (legacy)
|-- losses.py                    # Physics-informed composite loss
|-- dataset.py                   # Dataset loading and augmentation
|-- baseline_models.py           # VM-UNet, SAM-Adapter, EfficientViT
|-- train.py                     # Training entry point
|-- evaluate.py                  # Evaluation and metrics
|
|-- baselines/                   # Baseline model implementations
|   |-- unet_wrapper.py          # U-Net
|   |-- deeplabv3p_wrapper.py    # DeepLabV3+
|   |-- segformer_wrapper.py     # SegFormer
|   |-- swinunet_wrapper.py      # Swin-UNet
|   |-- sfian_wrapper.py         # SFIAN
|   |-- crackformer_wrapper.py   # CrackFormer-II
|   +-- dtrcnet_wrapper.py       # DTrC-Net
|
|-- scripts/                     # Experiment orchestration
|   |-- run_benchmarks.sh        # Train on all 8 benchmarks (3 seeds)
|   |-- run_ablation.py          # Ablation study (A1-A6, B1-B2, C1-C3)
|   |-- run_baselines.py         # Train all 10 baselines
|   |-- train_cross_domain.py    # Cross-domain generalization
|   |-- generate_synthetic.py    # Synthetic crack generation (Williams field)
|   |-- eval_pfi.py              # Physics Fidelity Index evaluation
|   |-- measure_efficiency.py    # FPS / latency / memory measurement
|   +-- generate_skeleton_gt.py  # Skeleton ground truth extraction
|
|-- visualization/               # Paper figure reproduction
|   |-- plot_fig5_ablation.py    # Fig. 5: Ablation study
|   |-- plot_fig6_comparison.py  # Fig. 6: Method comparison
|   |-- plot_fig8_crossdomain.py # Fig. 8: Cross-domain results
|   +-- plot_fig9_pfi.py         # Fig. 9: Physics fidelity
|
|-- source_data/                 # Raw experimental results (JSON)
|   |-- ablation_raw_data.json   # Ablation study metrics
|   |-- comparison_raw_data.json # Baseline comparison metrics
|   +-- crossdomain_raw_data.json# Cross-domain metrics
|
|-- figures/                     # Paper figures (from manuscript)
|   |-- fig1_paradigm_evolution.png   # Fig. 1: Crack detection paradigms
|   |-- fig1_architecture_overview.png# Fig. 1: FMA-ViT architecture
|   |-- fig2_performance.png          # Fig. 2: Performance and efficiency
|   |-- fig3_qualitative_inference.png# Fig. 3: Qualitative inference
|   |-- fig4_interpretability.png     # Fig. 4: Mechanistic interpretability
|   |-- fig5_ablation_study.png       # Fig. 5: Ablation study
|   |-- fig6_comparison.png           # Fig. 6: Baseline comparison
|   |-- fig7_qualitative_comparison.png# Fig. 7: Qualitative comparison
|   |-- fig8_crossdomain.png          # Fig. 8: Cross-domain generalization
|   |-- fig9_pfi.png                  # Fig. 9: Physics fidelity
|   |-- figS1_interpretability_extended.png  # Fig. S1
|   |-- figS2_comparison_extended.png        # Fig. S2
|   |-- figS3_crossdomain_qualitative.png    # Fig. S3
|   +-- figS4_pfi_qualitative.png            # Fig. S4
|
+-- dataset/                     # Benchmark datasets
    |-- concrete/                # 8 concrete crack datasets
    |-- cross_domain/            # Metal + asphalt datasets
    +-- synthetic/               # Synthetic validation data
```

## Installation

### 1. Create conda environment

```bash
conda create -n FMA python=3.10 -y
conda activate FMA
```

### 2. Install PyTorch (with CUDA)

```bash
# For CUDA 11.8
pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu118

# For CUDA 12.6
pip install torch==2.11.0 torchvision==0.26.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Quick Start

### Train FMA-ViT on a single dataset

```bash
conda activate FMA

python train.py \
    --model tost_crack_v2_small \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --batch_size 4 \
    --lr 1e-4 \
    --img_size 512 \
    --seed 42 \
    --output_dir ./outputs/DeepCrack/seed_42
```

### Evaluate a trained model

```bash
python evaluate.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --save_vis
```

## Reproducing Paper Results

Each Results section in the paper maps to specific code. Below is a step-by-step guide.

### Section 1: Segmentation Performance (Table S4, Fig. 2)

Train FMA-ViT on all 8 benchmarks with 3 seeds:

```bash
bash scripts/run_benchmarks.sh 0    # GPU 0
```

This trains the model on CFD, CRACK500, cracktree200, crack, DeepCrack, Eugen, Rissbilder, and Volker with seeds 42, 123, 456. Results are saved to `./outputs/<dataset>/seed_<seed>/`.

**Key hyperparameters** (identical for all experiments):
- Input size: 512 x 512
- Optimizer: AdamW, lr = 1e-4, weight decay = 0.05
- Scheduler: CosineAnnealingLR
- Epochs: 200
- Batch size: 4
- Loss weights: alpha = 0.2 (Focal), beta = 0.7 (Dice), gamma = 0.1 (Boundary)

### Section 2: Qualitative Inference (Fig. 3)

<p align="center">
  <img src="figures/fig3_qualitative_inference.png" width="90%" alt="Qualitative inference results"/>
</p>

Representative predictions on all 8 datasets. Visualization is generated automatically during evaluation with `--save_vis`.

### Section 3: Mechanistic Interpretability (Fig. 4)

<p align="center">
  <img src="figures/fig4_interpretability.png" width="90%" alt="Mechanistic interpretability"/>
</p>

FMA-ViT's intermediate feature maps carry physically interpretable meaning. The attention maps from FMA blocks show directional selectivity aligned with crack orientation.

To extract attention maps from a trained model, use the evaluation script with `--save_vis`:

```bash
python evaluate.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --save_vis
```

### Section 4: Ablation Studies (Fig. 5, Tables S5--S13)

The ablation study evaluates 10 architectural variants organized in three groups:

| Group | Variant | Description |
|-------|---------|-------------|
| **A: Attention** | A1 | Full FMA-ViT (reference) |
| | A2 | w/o directional projection bases |
| | A3 | w/o energy-gated router (uniform gating) |
| | A4 | Standard multi-head self-attention |
| | A5 | w/o statistics attention weighting |
| | A6 | w/o inhibitory output gain control |
| **B: Encoder** | B1 | Rigid 16x16 patch embedding (no CNN stem) |
| | B2 | w/o skip connections |
| **C: Loss** | C1 | Dice-only loss |
| | C2 | w/o Sobel-weighted boundary loss |
| | C3 | w/o multi-scale deep supervision |

Run all ablation variants:

```bash
python scripts/run_ablation.py
```

Each variant is trained on all 8 datasets with 3 seeds. The ablation flags are controlled via command-line arguments to `train.py`:

```bash
# Example: Train variant A4 (standard MHSA) on DeepCrack
python train.py \
    --model tost_crack_v2_small \
    --ablation A4 \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --seed 42
```

Reproduce Fig. 5:

```bash
python visualization/plot_fig5_ablation.py
# Output: figures/fig5_ablation_study.[svg|pdf|png|tiff]
```

<p align="center">
  <img src="figures/fig5_ablation_study.png" width="85%" alt="Ablation Study"/>
</p>

### Section 5: Comparison with Baselines (Table 1, Fig. 6--7, Tables S14--S17)

Train all 10 baseline methods under identical settings:

```bash
python scripts/run_baselines.py
```

This trains U-Net, DeepLabV3+, SegFormer, Swin-UNet, EfficientViT, CrackFormer-II, SFIAN, DTrC-Net, SAM-Adapter, and VM-UNet on all 8 datasets with 3 seeds.

Individual baseline training:

```bash
# Example: Train U-Net on DeepCrack
python train.py \
    --model unet_crack \
    --data_root ./dataset/concrete \
    --subset DeepCrack \
    --epochs 200 \
    --seed 42
```

Available model names: `unet_crack`, `deeplabv3p_crack`, `segformer_crack`, `swinunet_crack`, `efficientvit_crack`, `crackformer_crack`, `sfian_crack`, `dtrcnet_crack`, `sam_crack`, `vmunet_crack`

<p align="center">
  <img src="figures/fig6_comparison.png" width="80%" alt="Comparison with baselines"/>
</p>

<p align="center">
  <img src="figures/fig7_qualitative_comparison.png" width="90%" alt="Qualitative comparison"/>
</p>

### Section 6: Cross-Domain Generalization (Table 2, Fig. 8)

Evaluate FMA-ViT on 4 non-concrete datasets without domain adaptation:

| Domain | Dataset | N |
|--------|---------|---|
| Metal | Magnetic Tile | 57 |
| Metal | KolektorSDD2 | 712 |
| Asphalt | EdmCrack600 | 600 |
| Asphalt | GAPs384 | 509 |

```bash
python scripts/train_cross_domain.py \
    --data_root ./dataset/cross_domain \
    --domain metal \
    --dataset KolektorSDD2 \
    --epochs 200 \
    --seed 42
```

<p align="center">
  <img src="figures/fig8_crossdomain.png" width="80%" alt="Cross-domain Generalization"/>
</p>

### Section 7: Physics Fidelity Validation (Table 3, Fig. 9)

#### Step 1: Generate synthetic cracks

```bash
python scripts/generate_synthetic.py \
    --output_dir ./dataset/synthetic \
    --n_samples 500 \
    --img_size 512
```

This generates synthetic crack images governed by the Williams stress field (Eq. 11), with exact 1-pixel-wide physics center-lines and simulated thick annotations.

#### Step 2: Evaluate Physics Fidelity Index

```bash
python scripts/eval_pfi.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/synthetic \
    --condition standard
```

For degraded conditions (noise, blur, contrast reduction):

```bash
python scripts/eval_pfi.py \
    --ckpt ./outputs/DeepCrack/seed_42/best_model.pth \
    --data_root ./dataset/synthetic \
    --condition degraded
```

<p align="center">
  <img src="figures/fig9_pfi.png" width="80%" alt="Physics Fidelity Validation"/>
</p>

### Efficiency Measurement (Fig. 2c)

Measure FPS, latency, and GPU memory:

```bash
python scripts/measure_efficiency.py \
    --model tost_crack_v2_small \
    --img_size 512 \
    --warmup 50 \
    --runs 200
```

## Reproducing Paper Figures

All paper figures can be reproduced from the raw experimental data in `source_data/`:

```bash
# Fig. 5: Ablation study
python visualization/plot_fig5_ablation.py

# Fig. 6: Method comparison
python visualization/plot_fig6_comparison.py

# Fig. 8: Cross-domain generalization
python visualization/plot_fig8_crossdomain.py

# Fig. 9: Physics fidelity validation
python visualization/plot_fig9_pfi.py
```

Output figures are saved to `figures/` in SVG, PDF, PNG, and TIFF formats at 600 DPI.

## Model Architecture

FMA-ViT (D=192, L=6, H=4, K=4) comprises three components:

1. **Fractal-resolution convolutional encoder**: 3-stage multi-scale CNN stem that preserves sub-patch spatial details critical for hairline crack detection.

2. **Fracture Manifold Attention (FMA) blocks**: Each block contains:
   - K=4 directional projection bases (Eq. 7)
   - Energy-gated router for selective base activation (Eq. 9)
   - Statistics-weighted attention (Eq. 10)
   - Inhibitory output gain control (Eq. 12)

3. **U-Net decoder with skip connections**: Recovers spatial detail from each encoder stage with deep supervision at every decoder level.

**Architecture specifications:**

| Component | Value |
|-----------|-------|
| Embedding dimension (D) | 192 |
| FMA blocks (L) | 6 |
| Attention heads (H) | 4 |
| Directional bases (K) | 4 |
| Parameters | 6.47M |
| FPS (RTX 3090) | 76.3 +/- 0.6 |
| Latency | 13.1 +/- 0.1 ms |
| GPU memory | 0.27 GB |

## Datasets

The `dataset/` directory contains all benchmark datasets used in the paper:

### Concrete Crack Benchmarks (8 datasets)

| Dataset | Images | Source |
|---------|--------|--------|
| CFD | 118 | Shi et al. (2016) |
| CRACK500 | 3,191 | Zhang et al. (2016) |
| cracktree200 | 206 | Zou et al. (2012) |
| crack | 22 | Bianchi et al. (2022) |
| DeepCrack | 528 | Liu et al. (2019) |
| Eugen | 55 | Benz & Rodehorst (2022) |
| Rissbilder | 3,744 | Benz & Rodehorst (2022) |
| Volker | 964 | Benz & Rodehorst (2022) |

### Cross-Domain Datasets

| Domain | Dataset | Images |
|--------|---------|--------|
| Metal | Magnetic Tile | 57 |
| Metal | KolektorSDD2 | 712 |
| Asphalt | EdmCrack600 | 600 |
| Asphalt | GAPs384 | 509 |

## Citation

Waiting

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
