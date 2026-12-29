# LumaCam: Project Progress, Architecture State & AI Harness Handoff
> **Repository**: `D:\Development\LumaCam`  
> **Active Git Branch**: `dev` (integration). Open feature branches are listed in [`CHANGELOG.md`](CHANGELOG.md).  
> **Target Mobile Device**: Google Pixel 7 (Tensor G2, Camera2 Level 3 / RAW_SENSOR, NNAPI/GPU Delegate)  
> **Development Hardware**: Local NVIDIA GTX 1650 (4GB VRAM) for testing + Google AI Pro / Colab / Kaggle P100 for full training  
> **Academic Context**: Final Year Capstone Project — Team 21 (SCTCE, Guided by Asst. Prof. Arya Sreedhar)  
> **Team Members**: Sreelakshmi A (262), Sreenandan S (263), Sreeveni R (264)  
> **Last Updated**: December 29, 2026 (change history: [`CHANGELOG.md`](CHANGELOG.md))

---

## 1. Executive Summary & Objective

**LumaCam** is an edge-native, real-time Low-Light Image Enhancement (LLIE) camera mobile application inspired by the Google Pixel GCam interface. It replaces heavy, multi-second diffusion models with an **Exposure-Conditioned Attention U-Net GAN** capable of single-pass inference at near real-time rates (~30 FPS preview target on Pixel 7).

### Key Architectural Pillars:
1. **Raw Bayer Pipeline**: Operating directly on packed 4-channel raw sensor data $(H/2, W/2, 4)$ to preserve 14-bit dynamic range and suppress shot noise before demosaicing.
2. **Exposure Conditioning (FiLM)**: User-controlled exposure slider ($\alpha$) dynamically modulates the bottleneck features using Feature-wise Linear Modulation: $\text{FiLM}(F) = (1 + \gamma(\alpha)) \odot F + \beta(\alpha)$.
3. **Attention Gates (AG)**: Spatial attention gates on skip connections filter out heavy dark-region sensor noise before concatenating with decoder representations.
4. **PatchGAN Discriminator**: A $70 \times 70$ Markovian patch discriminator prevents CNN mean-squared over-smoothing and recovers realistic high-frequency micro-textures.
5. **Edge Optimization**: Post-Training INT8 Quantization (PTQ) deployed via LiteRT (TensorFlow Lite) accelerated by Google Tensor G2 GPU/NNAPI delegates.
6. **Flutter + Camera2 System**: A zero-copy Android `SurfaceTexture` / Flutter `Texture` pipeline providing low-latency viewfinder preview and full-fidelity capture.

---

## 2. Completed Milestones & Code Inventory

The following core modules, training infrastructure, and tests have been implemented and verified:

| File Path | Component | Status | Description |
|---|---|---|---|
| [`AGENTS.md`](AGENTS.md) | AI Agent Guide | ✅ Complete | Complete project specification, team breakdown, and agent guidelines. |
| [`.gitignore`](.gitignore) | Version Control | ✅ Complete | Configured for checkpoints, raw datasets (`.ARW`, `.dng`), results, Flutter, and Android. |
| [`requirements.txt`](requirements.txt) | Environment Spec | ✅ Complete | Python dependencies (PyTorch, rawpy, onnx, lpips, opencv-python, pyyaml, etc.). |
| [`model/datasets/raw_processing.py`](model/datasets/raw_processing.py) | Bayer Pipeline | ✅ Complete | NumPy & PyTorch implementations of Bayer quad packing $(H, W) \rightarrow (H/2, W/2, 4)$, black-level calibration (512 for Sony), normalization, and amplification ratio $\alpha$. |
| [`model/networks/attention_gate.py`](model/networks/attention_gate.py) | Skip Filtering | ✅ Complete | Spatial Attention Gate module (Oktay et al. / Thesia & Suthar) computing soft attention map $\alpha \in [0, 1]$. |
| [`model/networks/conditioning.py`](model/networks/conditioning.py) | Latent FiLM | ✅ Complete | Feature-wise Linear Modulation layer mapping user exposure scalar to scale $(\gamma)$ and shift $(\beta)$ vectors. Zero-initialized for identity pass-through. |
| [`model/networks/generator.py`](model/networks/generator.py) | Core Generator | ✅ Complete | Exposure-Conditioned Attention U-Net with 4 downsampling stages, FiLM bottleneck, 4 Attention Gates, and Sub-Pixel `PixelShuffle(2)` reconstruction head. |
| [`model/networks/discriminator.py`](model/networks/discriminator.py) | Adversarial Patch | ✅ Complete | $70 \times 70$ receptive field Markovian PatchGAN evaluating local texture realism to enforce high-frequency fidelity. |
| [`model/losses/composite_loss.py`](model/losses/composite_loss.py) | Loss Engine | ✅ Complete | Implements differentiable `MSSSIMLoss` (Wang et al. 2003, 5-scale Gaussian pyramid), `AdversarialLoss` (PatchGAN BCE), and `CompositeLoss` ($\mathcal{L}_{total} = \lambda_1 \mathcal{L}_1 + \lambda_{ms} \mathcal{L}_{ms} + \lambda_{adv} \mathcal{L}_{adv}$). |
| [`model/datasets/sid_dataset.py`](model/datasets/sid_dataset.py) | Dataset Pipeline | ✅ Complete (fixed 2026-10-12) | Implements `SIDSonyDataset` (reads Sony $\alpha$7S II `.ARW` with Bayer phase-aligned random cropping) and `DummySIDDataset` (synthetic Poisson-Gaussian sensor noise generator for offline verification). **2026-10-12 fixes:** official list files parse correctly, `data_root` = `Sony/` in all modes, leak-free official split via `split=`, and inputs clipped to 1.0 as in SID. ⚠️ Earlier validation PSNR was measured on training scenes; retrain before benchmarking (see [CHANGELOG](CHANGELOG.md)). |
| [`tests/unit/test_model_forward.py`](tests/unit/test_model_forward.py) | Unit Test Suite | ✅ Complete | 10 comprehensive unit tests passing across all layers, loss functions, FiLM gradients, Attention Gate bounds, and dataset tensors. |
| [`model/configs/train_config.yaml`](model/configs/train_config.yaml) | Training Config | ✅ Complete | YAML configuration tuned for both local 4GB GTX 1650 development and cloud Kaggle P100 / Colab training. |
| [`model/train.py`](model/train.py) | Training Orchestrator | ✅ Complete | Full alternating GAN training loop with validation PSNR & SSIM metrics, automated best-checkpoint saving (`checkpoints/lumacam_best.pt`), and `--dry-run` mode. |
| [`demo_raw_camera.py`](demo_raw_camera.py) | Camera Demo & Simulator | ✅ Complete | Interactive raw camera demo simulating physical Bayer sensor capture, amplification, and enhancement with side-by-side visual output. |
| [`notebooks/train_lumacam_kaggle.ipynb`](notebooks/train_lumacam_kaggle.ipynb) | Cloud Training | ✅ Complete | Full end-to-end training notebook for Kaggle P100 GPU with automatic SID dataset detection, PSNR curves, and visual plots. |
| [`history.md`](history.md) | Sprint Execution Log | ✅ Complete | Chronological day-by-day executed plan (Oct 5 – Oct 19) tracking daily milestones, blockers, and Git commits. |
| [`report.md`](report.md) | Technical Capstone Report | ✅ Complete | Academic project report with full LaTeX mathematical formulations, architecture diagrams, and team breakdown. |
| [`model/export_onnx.py`](model/export_onnx.py) | ONNX Exporter (Task 6) | ✅ Complete (2026-10-12, Lakshmi) | Exports the generator as `input_bayer` + `alpha_exposure` → `enhanced_rgb` (opset 17, fixed 256×256 by default, `--dynamic` optional), runs `onnx.checker`, and checks PyTorch↔ONNX Runtime parity. Verified on a `train.py` checkpoint: 31.15 MB FP32, max \|diff\| 8.9e-08. 8 tests in `tests/unit/test_export_onnx.py`. Unblocks INT8 quantization (Task 7). |
| [`model/postprocess/color_science.py`](model/postprocess/color_science.py) | Color Science (Task 13) | ✅ Complete (2026-10-12, Lakshmi) | `apply_color_pipeline`: Gray-World AWB in **linear** light (strength 0.5, capped gains, clipped pixels ignored), IEC sRGB transfer functions, hue-preserving saturation ×1.15. **No extra gamma on model output**, which is already BT.709-gamma sRGB. NumPy wrapper `apply_color_pipeline_np`. 16 tests in `tests/unit/test_color_science.py`. |
| [`app.py`](app.py) | Interactive Demo GUI | ✅ Complete (2026-10-26, Nandan) | Real-time Streamlit dashboard showcasing 4-way computational photography comparison, tactile exposure slider (α), Attention Gate XAI heatmaps, and latency/PSNR metrics. |
| [`model/evaluate.py`](model/evaluate.py) | Benchmark Suite | ✅ Complete (2026-10-26, Nandan) | Standalone evaluation runner computing quantitative PSNR, SSIM, and latency statistics across SID test scenes. |

| [evaluations/metrics_guide.md](evaluations/metrics_guide.md) | Metrics & Presentation Guide | ✅ Complete (2026-10-26, Nandan) | Comprehensive teacher guide explaining visual figures, Attention Gate XAI, PSNR/SSIM/LPIPS formulas, latency targets, and viva Q&A talking points. |
| [edge_opt/benchmark_onnx.py](edge_opt/benchmark_onnx.py) | ONNX Runtime Profiler | ✅ Complete (2026-10-26, Nandan) | Automated latency and throughput benchmarking for exported ONNX graphs across execution providers. |
| [edge_opt/quantize_int8.py](edge_opt/quantize_int8.py) | INT8 PTQ Quantizer | ✅ Complete (2026-10-26, Nandan) | Converts FP32 ONNX graph to INT8 QDQ precision, shrinking model from 31.16 MB to 7.94 MB (74.5% reduction) for Google Pixel 7 Tensor G2 NPU. |
| [edge_opt/export_tflite.py](edge_opt/export_tflite.py) | LiteRT (`.tflite`) Converter | ✅ Complete (2026-12-29) | Converts FP32 ONNX → TF SavedModel (NHWC) → FP32 & INT8 PTQ `.tflite` flatbuffers with parity auditing on Linux/Colab/WSL2; fails fast on Windows without Linux LiteRT deps. |
| [edge_opt/benchmark_pixel7.ps1](edge_opt/benchmark_pixel7.ps1) | Pixel 7 ADB Profiler | ✅ Complete (upgraded 2026-12-29) | Auto-detects `adb.exe`, stages `.onnx`/`.tflite`, runs `onnxruntime_perf_test` or `benchmark_model` across CPU/GPU/NNAPI, logs thermal & RAM telemetry, and exports JSON/Markdown reports against the 33.3 ms (30 FPS) target. |
| [docs/pixel7_benchmarking.md](docs/pixel7_benchmarking.md) | Pixel 7 Edge Guide | ✅ Complete (updated 2026-12-29) | Compares ONNX Runtime Android vs LiteRT deployment paths, records real host CPU baseline, and gives step-by-step ADB profiling commands. |
| [mobile/lib/main.dart](mobile/lib/main.dart) | Pixel GCam Flutter App | ✅ Complete (2026-11-02, Team 21) | AMOLED GCam UI with live Camera2 30-60 FPS sensor stream, dynamic Auto-Exposure EV compensation, BURST/NIGHT SIGHT/PRO carousel, Lucky Imaging anchor fusion, and native MediaStore gallery saving. |
| [project_presentation/contents.md](project_presentation/contents.md) | Presentation Slide Deck & Script | ✅ Complete (2026-11-01, Team 21) | 16-slide detailed presentation script spanning the 8 required sections, speaker notes, examiner viva defense Q&A, and demo playbook. |
| [project_presentation/assets/](project_presentation/assets/) | Curated Presentation Assets | ✅ Complete (2026-11-01, Team 21) | 11 publication-grade assets including 300 DPI loss curves, block diagrams, XAI heatmaps, and side-by-side crops. |
| [mobile/android/.../Camera2RawController.kt](mobile/android/app/src/main/kotlin/com/lumacam/lumacam/Camera2RawController.kt) | Camera2 Raw Controller | ✅ Complete (2026-11-02, Team 21) | Native Kotlin Camera2 controller with continuous AE/AWB/AF, dynamic exposure compensation bias, 6-frame Night Sight burst integration ($\bar{Y} = \sum Y / K$), and hardware Edge Flagship ISP (S-curve, bilateral luminance denoise, chroma clean, unsharp mask deblurring). |
| [mobile/lib/presentation/screens/captured_preview_screen.dart](mobile/lib/presentation/screens/captured_preview_screen.dart) | Capture & Brightening Preview | ✅ Complete (2026-11-01, Nandan & Veni) | Full-screen capture review, post-capture dynamic exposure slider (alpha in [10, 300]), split comparison lens, and gallery export. |
| [Report/contents.md](Report/contents.md) | LaTeX Capstone Report Draft | ✅ Complete (2026-11-01, Team 21) | Comprehensive Phase 1 Capstone Project Report drafted for LaTeX typesetting, complete with front matter, 8 chapters, mathematical proofs, tables, and bibtex citations. |
| [Report/Assets/](Report/Assets/) | LaTeX Report Assets & Data | ✅ Complete (2026-11-01, Team 21) | 17 publication-grade figures, metrics_and_values.json, and mermaid_diagrams.md for direct LaTeX integration. |
---

## 3. Wednesday MVP & Benchmark Status (October 14 Milestone)

For the upcoming Wednesday project review with Asst. Prof. Arya Sreedhar:

| Benchmark Metric | Target | Verified Current State | Notes |
|---|---|---|---|
| **Pipeline Sanity** | 100% test pass | ✅ 10/10 tests passed (3.75s); ✅ **46/46** on 2026-10-12 (model + dataset + ONNX export + color science, CPU, 41 s) | Confirmed zero gradient breaks and shape compatibility |
| **GPU Execution Speed** | $\le 10$s / epoch dry-run | ✅ **4.45s / epoch** on GTX 1650 | 16 batches/epoch on NVIDIA GeForce GTX 1650 |
| **VRAM Footprint** | $\le 3.5$ GB | ✅ **~200 MB VRAM** in float32 | Fits comfortably within 4GB VRAM ceiling |
| **Baseline Validation PSNR** | Measurable metric | ✅ **11.80 dB** (untrained init) | Ready to scale up on Kaggle / Colab |
| **Visual Demonstration** | Side-by-side output | ✅ `results/demo_synthetic.png` | Shows underexposed sensor raw mosaic vs enhanced preview |

---

## 4. Next Steps (Team Sprint Breakdown)

```mermaid
flowchart TD
    subgraph Sreenandan: Model & Training
        N1["✅ Task 1: Composite Loss (composite_loss.py)"]
        N2["✅ Task 2: SID Sony & Dummy Dataset (sid_dataset.py)"]
        N3["✅ Task 3: Comprehensive Unit Tests (test_model_forward.py)"]
        N4["✅ Task 4: Training Loop & Config (train.py)"]
        N5["✅ Task 5: Kaggle P100 Training Notebook (notebooks/train_lumacam_kaggle.ipynb)"]
    end

    subgraph Lakshmi: Export, Color Science & Docs
        L1["✅ Task 6: Export PyTorch to ONNX (model/export_onnx.py)"]
        L4["✅ Task 13: Color Science (model/postprocess/color_science.py)"]
        L5["✅ API Contract (docs/api_specifications.md)"]
        L2["✅ Task 7: INT8 Post-Training Quantization (edge_opt/quantize_int8.py)"]
        L3["✅ Task 8: ONNX Runtime & Edge Benchmarks (edge_opt/benchmark_onnx.py)"]
    end

    subgraph Veni: Mobile Application
        V1["✅ Task 9: Flutter App Scaffolding (mobile/)"]
        V2["✅ Task 10: GCam Viewfinder UI & Exposure Slider (mobile/lib/)"]
        V3["✅ Task 11: Android Camera2 SurfaceTexture Native Bridge & Kotlin ISP"]
    end

    N4 --> N5
    N4 --> L1
    L1 --> L2
    L2 --> L3
    V1 --> V2
    V2 --> V3
    L2 --> V3
```

### Phase 2 Roadmap (Next Engineering Priorities):
1. **Full Convergence Training & SID Test Audit:** Scale Kaggle training from Epoch 5 (`20.79 dB` val PSNR) to 150–200+ epochs on the official Sony SID split, extract real low-light calibration patches, and audit FP32 vs INT8 quantization degradation via [`model/evaluate.py`](model/evaluate.py).
2. **On-Device Neural Inference & RAW_SENSOR Bridge:** 🟡 Added `onnxruntime-android:1.22.0`, `LumaCamOnnxEngine.kt` (NNAPI/CPU + contract validation), `RawBayerPacker.kt` (`[R, G1, B, G2]`, dynamic black/white/CFA), and `getOnnxStatus`/`loadOnnxModel` bridge (2026-12-29). Remaining: wire live `RAW_SENSOR` still capture into `enhanceRaw()` once **OD-1** is settled and converged weights are staged on Pixel 7.
3. **Mobile UX & Camera Controls Polish:** ✅ Wired `1x`/`2x` zoom (`SCALER_CROP_REGION`), tap-to-focus/AE reticle, manual ISO/shutter controls in `PRO` mode, honest measured telemetry, `uprightAfter.recycle()` bug fix, ISP toggle wiring, and saved-gallery thumbnail navigation (2026-12-29). Remaining: custom launcher icon & release APK signing.
4. **Contract & Docs Closure:** ✅ Complete (2026-12-29). Created [`docs/base_paper_notes.md`](docs/base_paper_notes.md) and [`docs/phase1_deliverables.md`](docs/phase1_deliverables.md), refreshed [`me.md`](me.md), and signed off all open decisions (`OD-1` to `OD-6`) in [`docs/api_specifications.md` § 7](docs/api_specifications.md).
