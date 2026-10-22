# On-Device Proof-of-Delivery Validation using YOLO and Edge Inference

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.20.0-green.svg)](https://onnxruntime.ai/)
[![Android SDK](https://img.shields.io/badge/Android-API_26+-brightgreen.svg)](https://developer.android.com/)

Official source code, configurations, exported ONNX models, and native Android application for the research paper:

> **"Object Detection on Proof of Delivery to Validate Package Handover to the Recipient"**  
> *Fauzi Tsani Zharfan, Rojali*  
> Master of Computer Science, Bina Nusantara University (BINUS), 2026.

---

## 📌 Overview

Last-Mile Delivery (LMD) represents 13–75% of total supply chain logistics expenditure. While traditional Electronic Proof of Delivery (EPOD) systems rely on barcodes, timestamps, and GPS pings, they only verify *where* and *when* a smartphone was tapped—not whether a package was handed to an actual recipient or abandoned unattended on a porch.

This repository provides an **end-to-end on-device computer vision pipeline** that validates physical package handover directly on mobile devices without requiring cloud connectivity.

### Key Highlights
- **Dual-Class Detection**: Jointly detects `person` (Class 0) and `package` (Class 1) from real-world courier photos.
- **Deterministic Boolean Validation**:
  $$\text{Valid\_POD} = \left(\max C_{\text{person}} \ge T\right) \land \left(\max C_{\text{package}} \ge T\right), \quad T = 0.25$$
- **On-Device Offline Inference**: Operates offline via ONNX Runtime Android (v1.20.0) with an inference latency of **68–92 ms** per frame on mid-range smartphones.
- **Empirical Optimization Study**: Controlled 8-run benchmark comparing **YOLO11n** vs. **YOLO12n** across **SGD** and **AdamW** optimizers under heavy class imbalance (7.4:1 ratio).

---

## 📊 Experimental Results

Controlled evaluation on 852 multi-angle proof-of-delivery field photos:

| Model Architecture | Optimizer | Epochs | $\text{mAP}_{50}$ | Precision | Recall | Training Time | Peak Epoch |
|---|---|---|---|---|---|---|---|
| **YOLO11n (Conv)** | **SGD** | 100 | **0.741** | 0.738 | **0.744** | **14 min** | Epoch 27 |
| YOLO11n (Conv) | AdamW | 100 | 0.677 | 0.814 | 0.612 | 35 min | Epoch 77 |
| YOLO12n (Area Attention) | SGD | 100 | 0.686 | 0.772 | 0.627 | 14 min | Epoch 55 |
| **YOLO12n (Area Attention)** | **AdamW** | 100 | 0.707 | **0.807** | 0.723 | 36 min | Epoch 77 |

---

## 📁 Repository Structure

```text
.
├── configs/                   # YAML training and platform configurations
│   ├── base_config.yaml       # Base training defaults
│   ├── dataset.yaml           # Dataset paths and class mapping
│   ├── config_loader.py       # Configuration parser with inheritance
│   └── platforms/             # Platform profiles (M4 Apple Silicon, Colab, CUDA)
├── src/                       # Core Python ML source code
│   ├── train.py               # Main training pipeline
│   └── inference.py           # Model testing and validation inference
├── scripts/                   # Workflow automation scripts
│   ├── train.sh               # Unified CLI runner (setup, train, validate, export)
│   ├── export_mobile_model.py # ONNX export with mobile runtime optimizations
│   ├── prepare_data.py        # Dataset verification and stratified splitting
│   ├── analyze_results.py     # Metrics computation and evaluation plots
│   └── plot_confusion_matrices.py
├── mobile_app/                # Native Android application
│   └── android/               # Complete Kotlin + CameraX + ONNX Runtime project
├── weights/                   # Checkpoints and exported models
│   ├── best.pt                # Fine-tuned PyTorch checkpoint (~5.3 MB)
│   └── best.onnx              # Exported ONNX model (~10 MB)
├── requirements.txt           # Python dependencies
└── requirements_mobile_export.txt
```

---

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Clone the repository
git clone https://github.com/fauzi-tsani/pod-yolo-validation.git
cd pod-yolo-validation

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Dataset Preparation

The training imagery is sourced from the open-access **Proof of Delivery** dataset on Roboflow Universe:
- **Dataset Link**: [Roboflow Universe - Proof of Delivery](https://universe.roboflow.com/pod-cseee/proof-of-delivery-vic69)

Download the dataset in YOLOv8/YOLO11 format and place it in the `data/` directory:
```text
data/
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

Verify the dataset structure:
```bash
python scripts/prepare_data.py verify --source data
```

---

## 🏋️ Training & Validation

Use the unified pipeline script `train.sh` or call Python directly:

```bash
# Initialize directories
./scripts/train.sh setup

# Train on Apple Silicon M4 (16GB memory-safe mode)
./scripts/train.sh train --platform m4_16gb_memory_safe --epochs 200

# Train on Google Colab / Linux CUDA GPU
./scripts/train.sh train --platform colab --epochs 100

# Validate model performance (evaluates weights/best.pt)
./scripts/train.sh validate

# Run batch inference on validation images
./scripts/train.sh inference data/images/val
```

---

## 📦 Mobile Model Export

To convert the fine-tuned model checkpoint into an optimized ONNX format for on-device deployment:

```bash
# Export using dedicated script
python scripts/export_mobile_model.py

# Or via train.sh
./scripts/train.sh export onnx
```

The exported asset is automatically validated and saved to:
```
mobile_app/android/app/src/main/assets/pod_yolo11n.onnx
```

---

## 📱 Native Android Application

The `mobile_app/android/` directory contains a production-ready native Android application built with:
- **Language**: Kotlin
- **Camera Pipeline**: Android Jetpack CameraX (low-latency streaming & photo capture)
- **Runtime**: ONNX Runtime Android (`v1.20.0`)
- **Validation**: On-device real-time dual-class Boolean checking

### Running the App:
1. Open Android Studio and select **Open Project** $\rightarrow$ browse to `mobile_app/android`.
2. Ensure Android SDK 26+ (Android 8.0 Oreo) is installed.
3. Connect an Android smartphone with USB debugging enabled.
4. Click **Run 'app'** (`Shift + F10`).
5. The camera viewfinder performs real-time detection:
   - Green bounding box: `person`
   - Blue bounding box: `package`
   - Top banner: **Validated** (if both are present with confidence $\ge 0.25$) or **Invalid POD** (if either is missing).

---

## 📝 Citation

If you use this repository, model weights, or Android application in your research, please cite:

```bibtex
@article{zharfan2026pod,
  title     = {Object Detection on Proof of Delivery to Validate Package Handover to the Recipient},
  author    = {Zharfan, Fauzi Tsani and Rojali},
  journal   = {Bina Nusantara University Graduate Program},
  year      = {2026}
}

@software{zharfan2026pod_repo,
  author    = {Zharfan, Fauzi Tsani},
  title     = {On-Device Proof-of-Delivery Validation using YOLO and Edge Inference},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/fauzi-tsani/pod-yolo-validation}
}
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
