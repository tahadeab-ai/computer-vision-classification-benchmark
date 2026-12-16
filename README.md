# Computer Vision Classification Benchmark

[![GitHub Release](https://img.shields.io/github/v/release/tahadeab-ai/computer-vision-classification-benchmark?logo=github)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/latest)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Torchvision](https://img.shields.io/badge/Torchvision-0.15+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CIFAR-100](https://img.shields.io/badge/Dataset-CIFAR--100-success.svg)](https://cave.cs.toronto.edu/kriz/cifar.html)

A computer vision classification benchmark comparing scratch CNNs, classical transfer learning backbones, modern lightweight architectures, and Vision Transformers on the **CIFAR-100** dataset.

---

## 1. Executive Summary & Objective

This project systematically investigates the trade-offs in modern computer vision image classification:
- **Accuracy vs. Efficiency**: How do parameters and FLOPs translate to Top-1 / Top-5 classification accuracy and inference latency?
- **Inductive Bias vs. Representation Capacity**: How does a custom-crafted inductive-bias CNN trained from scratch compare against pretrained residual architectures, compound scaled CNNs, and patch-based Vision Transformers (ViT)?
- **Transfer Learning Paradigms**: Comparing linear probing (feature extraction with frozen backbone) against end-to-end fine-tuning.
- **Explainability**: Interpreting decisions via **Grad-CAM** for CNN representations and **Attention Rollout** for self-attention patch layers.

---

## 2. Benchmark Architectures

| Architecture | Family | Pretrained Weights | Primary Characteristics | Target Input Res |
| :--- | :--- | :--- | :--- | :--- |
| **Custom CNN** | Scratch CNN | None | 4-stage Conv-BN-ReLU-MaxPool block, Dropout, Dense head | 32x32 |
| **VGG16** | Classical CNN | `IMAGENET1K_V1` | Deep homogeneous 3x3 convolutions, heavy parameter footprint | 224x224 |
| **MobileNetV2** | Edge / Mobile | `IMAGENET1K_V2` | Inverted residuals & linear bottlenecks for edge latency | 224x224 |
| **ResNet50** | Residual CNN | `IMAGENET1K_V2` | Skip connections mitigating gradient vanishing, identity mapping | 224x224 |
| **EfficientNet-B0** | Scaled CNN | `IMAGENET1K_V1` | Neural architecture search, compound depth/width/resolution scaling | 224x224 |
| **ViT-B/16** | Vision Transformer | `IMAGENET1K_V1` | Multi-head self-attention over non-overlapping 16x16 image patches | 224x224 |

---

## 3. Repository Architecture

```
computer-vision-classification-benchmark/
├── configs/
│   ├── dataset.yaml            # Dataset splits, download paths, normalization
│   ├── models.yaml             # Architecture configurations and head overrides
│   └── training.yaml           # Optimizers, schedulers, AMP, early stopping
├── notebooks/colab/
│   ├── 01_environment_setup.ipynb     # Colab runtime validation & Drive mount
│   ├── 02_data_exploration.ipynb      # CIFAR-100 EDA, stats, class distribution
│   ├── 03_custom_cnn.ipynb            # Train custom CNN from scratch
│   ├── 04_transfer_learning.ipynb     # Feature extraction (frozen backbones)
│   ├── 05_fine_tuning.ipynb           # End-to-end fine-tuning
│   ├── 06_model_comparison.ipynb      # Benchmark aggregation & Pareto analysis
│   └── 07_model_explainability.ipynb  # Grad-CAM & Attention Rollout
├── src/cv_benchmark/
│   ├── data/                   # CIFAR-100 loader, splitters, transforms
│   ├── models/                 # Model factory, head builders, layer freezers
│   ├── training/               # Mixed precision engine, checkpoint recovery, early stopping
│   ├── evaluation/             # Top-1/5, Macro/Weighted F1, profiler
│   ├── explainability/         # Grad-CAM and ViT Attention Rollout
│   ├── visualization/          # Training curves, confusion matrices, Pareto frontiers
│   └── utils/                  # Hardware profiler, config parser, seeding
├── tests/                      # Automated test suite (run in Colab)
├── reports/                    # Benchmark metrics, generated tables, and figures
└── scripts/
    ├── run_smoke_test.py       # Quick end-to-end pipeline verification
    └── run_benchmark.py        # Comprehensive benchmark runner
```

---

## 4. Setup and Remote Colab Execution

### Remote Google Colab Workflow (Colab MCP)
The recorded training and profiling used Google Colab. The CPU smoke test and unit tests do not require that GPU runtime.

1. **Clone and Install in Colab**:
```bash
!git clone https://github.com/tahadeab-ai/computer-vision-classification-benchmark.git
%cd computer-vision-classification-benchmark
!pip install -r requirements.txt
!pip install -e .
```

2. **Run Test Suites**:
```bash
!pytest tests/ -v
```

3. **Execute Benchmark / Smoke Test**:
```bash
!python scripts/run_smoke_test.py
!python scripts/run_benchmark.py --config configs/training.yaml
```

---

## 5. Benchmark Results & Trade-Off Analysis

These historical CIFAR-100 test results are recorded in the [benchmark CSV](reports/tables/benchmark_summary.csv) and [JSON](reports/tables/benchmark_summary.json). The reported runtime was Google Colab on an NVIDIA Tesla T4 (PyTorch 2.11+cu130, CUDA 13.0). The latency, throughput, and peak GPU memory figures describe that run, not device measurements.

| Architecture | Paradigm | Top-1 Acc (%) | Top-5 Acc (%) | Macro F1 | Total Params | Trainable Params | Mean Latency (ms) | Throughput (img/s) | Peak VRAM (MB) | Pretrained Weights (v1.0.0) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | Scratch (4-stage) | 36.88% | 68.75% | 0.3535 | 0.767 M | 0.767 M | **2.31 ms** | **432.9** | **34.5 MB** | [Download (8.8 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/custom_cnn_scratch_cifar100.pt) |
| **MobileNetV2** | Feature Extraction | 46.95% | 76.24% | 0.4544 | 2.352 M | 0.128 M | 5.15 ms | 194.3 | 38.4 MB | [Download (10.2 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/mobilenet_v2_feature_extract_cifar100.pt) |
| **ResNet50** | Feature Extraction | 60.25% | 87.01% | 0.5963 | 23.713 M | 0.205 M | 6.33 ms | 157.9 | 120.8 MB | [Download (92.3 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/resnet50_feature_extract_cifar100.pt) |
| **ResNet50** | **Fine-Tuning** | **71.67%** | **94.17%** | **0.7129** | 23.713 M | 23.713 M | 10.85 ms | 92.2 | 475.5 MB | [Download (271.8 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/resnet50_finetuned_cifar100.pt) |
| **EfficientNet-B0** | Feature Extraction | 55.17% | 83.17% | 0.5446 | 4.136 M | 0.128 M | 8.05 ms | 124.3 | 46.0 MB | [Download (17.1 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/efficientnet_b0_feature_extract_cifar100.pt) |
| **VGG16** | Feature Extraction | 54.46% | 83.68% | 0.5400 | 134.670 M | 0.410 M | 16.83 ms | 59.4 | 562.5 MB | [Download (516.9 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/vgg16_feature_extract_cifar100.pt) |
| **ViT-B/16** | Feature Extraction | **80.31%** | **96.45%** | **0.8023** | 85.876 M | 0.077 M | 15.03 ms | 66.5 | 354.4 MB | [Download (328.2 MB)](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/vit_b_16_feature_extract_cifar100.pt) |

---

### Loading Published Weights

The [v1.0.0 release](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/tag/v1.0.0) lists the published checkpoints and a [SHA-256 manifest](https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/manifest.json). The example loads a checkpoint; it does not evaluate accuracy.

```python
import torch
from cv_benchmark.models import create_model

# 1. Instantiate target model architecture
model, _ = create_model("resnet50", num_classes=100, pretrained=False)

# 2. Download and load checkpoint state dict
checkpoint_url = "https://github.com/tahadeab-ai/computer-vision-classification-benchmark/releases/download/v1.0.0/resnet50_finetuned_cifar100.pt"
checkpoint = torch.hub.load_state_dict_from_url(checkpoint_url, map_location="cpu")
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded ResNet50 checkpoint successfully.")
```

---

### Observed trade-offs

- ViT-B/16 had the highest recorded Top-1 accuracy (80.31%); the scratch CNN had the lowest recorded mean latency (2.31 ms), using 32x32 inputs rather than 224x224.
- MobileNetV2 had the lowest recorded latency of the 224x224 models (5.15 ms). This is not a mobile-device test.
- Fine-tuning ResNet50 increased Top-1 accuracy from 60.25% to 71.67% (+11.42 percentage points). Peak GPU memory is the maximum allocated during post-training profiling. It may include retained training allocations and is not a standalone inference memory requirement.
- EfficientNet-B0 recorded 55.17% Top-1 accuracy versus VGG16's 54.46%, with lower mean latency (8.05 vs 16.83 ms).

---

## 6. Explainability Methodology
- **Grad-CAM (CNNs)**: Extracts activation maps from the final convolutional layer (e.g. `layer4[2].conv3` in ResNet50, `features[18]` in MobileNetV2) weighted by the gradients of the target class score.
- **Attention Rollout (ViT)**: Accounts for multi-head self-attention across transformer encoder blocks, computing the recursive flow of information from the `[CLS]` token to all image spatial tokens.

---

## 7. Source and artifact terms

Authored by Taha Dhiab. This branch does not include a repository license file. Check the dataset and pretrained backbone terms separately before reusing or redistributing data or checkpoints.
