# LumaCam: Edge-Native Adaptive Low-Light Computational Photography

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flutter](https://img.shields.io/badge/Flutter-3.44+-02569B.svg?logo=flutter&logoColor=white)](https://flutter.dev/)
[![LiteRT](https://img.shields.io/badge/LiteRT-TFLite-FF6F00.svg?logo=tensorflow&logoColor=white)](https://ai.google.dev/edge/litert)

> **Final Year Capstone Project — Team 21**  
> **Institution**: Sree Chitra Thirunal College of Engineering (SCTCE), Dept. of Computer Science & Engineering  
> **Faculty Guide**: Asst. Prof. Arya Sreedhar  
> **Team Members**: Sreelakshmi A (262), Sreenandan S (263), Sreeveni R (264)  
> **Target Device**: Google Pixel 7 (Tensor G2, Camera2 Level 3 / RAW_SENSOR, NNAPI & GPU Delegates)  

---

## 📸 Overview

**LumaCam** is a real-time, edge-native Low-Light Image Enhancement (LLIE) mobile camera application inspired by the Google Pixel GCam interface.

While recent advancements in low-light computational photography rely heavily on multi-second diffusion models or heavy vision transformers (e.g., DiffLight, RetinexMamba), their computational latency (exceeding 2–4 seconds per frame) prohibits real-time mobile viewfinder deployment. Furthermore, existing feed-forward restoration networks operate as static "black-box" models without giving the photographer tactile control over exposure.

LumaCam bridges this efficiency-quality gap through four core innovations:
1. **Raw Bayer Pipeline**: Bypasses conventional demosaicing algorithms by operating directly on packed 4-channel raw sensor arrays $(H/2, W/2, 4)$, preserving 14-bit dynamic range and suppressing shot noise before color reconstruction.
2. **Exposure-Conditioned Attention U-Net GAN**: A single-pass generator combining **Spatial Attention Gates** on skip connections (to filter dark noise) and a **FiLM Latent Conditioning Layer** at the bottleneck, allowing continuous user exposure adjustment ($\alpha$).
3. **PatchGAN Discriminator**: A $70 \times 70$ Markovian patch discriminator penalizing synthetic over-smoothing and recovering realistic micro-textures.
4. **Edge Quantization & Zero-Copy Camera2 Streaming**: Post-Training INT8 Quantization (PTQ) executed via LiteRT with NNAPI/GPU delegates, piped directly into a Flutter GCam viewfinder via Android `SurfaceTexture`.

---

## 🏗️ System Architecture

```
                  ┌──────────────────────────────────────────────┐
                  │            Android Camera2 Sensor            │
                  │   (Preview Stream: YUV420 / RAW Sensor)      │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │       Native C++ / Kotlin Preprocessing      │
                  │ (Bayer Packing / Normalization / Amplification)│
                  └──────────────────────┬───────────────────────┘
                                         │
       User Exposure Slider ─────────────┼──────────────┐
       (Conditioning Vector α)           │              │
                                         ▼              ▼
                  ┌──────────────────────────────────────────────┐
                  │            LiteRT Inference Engine           │
                  │  (Quantized INT8 Exposure-Conditioned U-Net) │
                  │     Hardware Delegates: NPU (NNAPI) / GPU    │
                  └──────────────────────┬───────────────────────┘
                                         │
                                         ▼
                  ┌──────────────────────────────────────────────┐
                  │            Color & Tonal Correction          │
                  │ (Auto-White Balance, Saturation, Tone Curve) │
                  └──────────────┬────────────────┬──────────────┘
                                 │                │
            Viewfinder Stream    ▼                ▼    Full Capture
         ┌──────────────────────────────┐  ┌─────────────────────────────┐
         │     Flutter GCam-Style UI    │  │       Storage Service       │
         │ (Texture Widget / 30 FPS Live│  │ (DNG / JPEG Gallery Export) │
         └──────────────────────────────┘  └─────────────────────────────┘
```

---

## 📂 Repository Structure

```text
LumaCam/
├── AGENTS.md                               # AI agent specifications, Master Rules, and coding standards
├── CHANGELOG.md                            # Mandatory change log across branches
├── Progress.md                             # Milestone tracking, architecture state & handoff log
├── README.md                               # Public project documentation (this file)
├── app.py                                  # Interactive Streamlit demo dashboard & ISP showcase
├── demo_raw_camera.py                      # Offline Bayer raw sensor capture simulator & visualizer
├── requirements.txt                        # Python dependencies
├── .gitignore                              # Git ignore rules
├── docs/
│   ├── api_specifications.md               # Cross-team tensor, checkpoint, and ONNX contracts
│   └── pixel7_benchmarking.md              # Google Pixel 7 ADB staging & profiling guide
├── model/                                  # Workstream 1: Model Engineering & Training
│   ├── configs/train_config.yaml           # Hyperparameters for GTX 1650 & Kaggle P100
│   ├── datasets/
│   │   ├── raw_processing.py               # Bayer quad packing, black-level calibration
│   │   └── sid_dataset.py                  # See-in-the-Dark (SID) Sony loader & synthetic fallback
│   ├── networks/
│   │   ├── attention_gate.py               # Spatial Attention Gate module
│   │   ├── conditioning.py                 # Latent FiLM exposure conditioning layer
│   │   ├── generator.py                    # Exposure-Conditioned Attention U-Net
│   │   └── discriminator.py                # 70x70 Markovian PatchGAN discriminator
│   ├── losses/composite_loss.py            # MS-SSIM + L1 + cGAN PatchGAN composite loss
│   ├── postprocess/color_science.py        # Linear-light Gray-World AWB & hue-safe saturation
│   ├── train.py                            # Alternating GAN training & validation loop
│   ├── evaluate.py                         # PSNR, SSIM & latency benchmarking runner
│   └── export_onnx.py                      # ONNX Opset 17 exporter + PyTorch parity verifier
├── edge_opt/                               # Workstream 2: Quantization & Edge Optimization
│   ├── quantize_int8.py                    # INT8 Post-Training Quantization (PTQ)
│   ├── benchmark_onnx.py                   # ONNX Runtime latency & throughput profiler
│   ├── benchmark_pixel7.ps1                # Pixel 7 ADB model staging script
│   └── models/                             # Exported FP32 & INT8 ONNX models (local/ignored)
├── mobile/                                 # Workstream 3: Flutter & Android Native App
│   ├── android/                            # Native Android Camera2 controller & MediaStore bridge
│   ├── ios/                                # iOS Flutter runner configuration
│   ├── lib/                                # Flutter GCam UI, exposure slider, before/after review
│   └── test/                               # Flutter widget tests
├── evaluations/                            # Benchmark JSON, evaluation figures & viva guide
├── notebooks/
│   ├── train_lumacam_kaggle.ipynb          # Kaggle Cloud training & resume notebook
│   └── train_lumacam_colab.ipynb           # Google Colab T4 notebook with Google Drive checkpoint persistence
├── project_presentation/                   # Presentation deck script, demo guide & 300 DPI figures
├── Report/                                 # Final report (final/), Phase 1 report & LaTeX source
├── scripts/                                # Presentation and showcase asset generation scripts
└── tests/unit/                             # Automated PyTorch, ONNX, PTQ, and color science tests
```

---

## ⚡ Current Implementation Status

See [`Progress.md`](Progress.md) and [`CHANGELOG.md`](CHANGELOG.md) for the detailed milestone history.

| Module | Status | Description |
|---|---|---|
| Bayer Raw Processing & SID Loader | ✅ Implemented | NumPy & PyTorch quad packing $(H, W) \rightarrow (H/2, W/2, 4)$, official Sony SID split & synthetic fallback. |
| Attention U-Net GAN & FiLM | ✅ Implemented | 4-stage encoder-decoder with Spatial Attention Gates, zero-init FiLM conditioning, and `PixelShuffle(2)`. |
| PatchGAN & Composite Loss | ✅ Implemented | $70 \times 70$ Markovian PatchGAN paired with $L_1 + \text{MS-SSIM} + \mathcal{L}_{cGAN}$ and Kaggle resume trainer. |
| Color Science Pipeline | ✅ Implemented | Linear-light Gray-World AWB, IEC sRGB encode/decode, hue-preserving saturation scaling. |
| ONNX Export & INT8 PTQ | ✅ Implemented | Opset 17 FP32 export (31.16 MB) and mixed-precision INT8 (8.63 MB), 0.24 dB PSNR loss on the SID test split. |
| Streamlit Interactive Demo | ✅ Implemented | 4-way pipeline dashboard with Flagship Dual-Domain ISP, post-ISP denoising, and XAI attention maps. |
| GCam UI & Android Camera2 App | 🔄 Phone test pending | NIGHT SIGHT and PRO take a RAW photo and run the INT8 model on it (ONNX Runtime, CPU); BURST uses a multi-frame filter. Builds and passes its tests; not yet run on a phone. |
| Final Training & Benchmark | ✅ Complete | 100 epochs without GAN: **28.15 dB PSNR, 0.770 SSIM** on 562 SID test pairs (INT8: 27.90 dB). See the [final report](Report/final/LumaCam_Final_Report.pdf). Pixel 7 speed is not yet measured. |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- PyTorch 2.2+ with CUDA support (optional for CPU tests/demo)
- Flutter 3.44+ & Android SDK (for building the mobile APK)

### Setup & Quick Commands
```bash
# Clone the repository
git clone https://github.com/Sreenandan2004/LumaCam.git
cd LumaCam

# Install Python dependencies
pip install -r requirements.txt

# Run the Python unit tests
python -m pytest tests/unit -v

# Launch the interactive Streamlit demo
streamlit run app.py

# Full training, ONNX export, and INT8 quantization guide
# See train.md

# Analyze & test the Flutter mobile app
cd mobile && flutter analyze && flutter test
```

---

## 📖 Key References

1. **Base Paper**: Yash Thesia and Meera Suthar. *"Bridging robustness and efficiency: Real-time low-light enhancement via attention u-net gan."* arXiv preprint arXiv:2601.06518, 2026.
2. **SID**: Chen et al. *"Learning to See in the Dark."* CVPR, 2018.
3. **PatchGAN / pix2pix**: Isola et al. *"Image-to-Image Translation with Conditional Adversarial Networks."* CVPR, 2017.
4. **FiLM**: Perez et al. *"FiLM: Visual Reasoning with a General Conditioning Layer."* AAAI, 2018.
5. **Attention U-Net**: Oktay et al. *"Attention U-Net: Learning Where to Look for the Pancreas."* MIDL, 2018.
