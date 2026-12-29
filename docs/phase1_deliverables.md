# LumaCam — Phase 1 Deliverables Inventory & Phase 2 Handoff

> **Team 21 (SCTCE, Batch R7A):** Sreelakshmi A (262), Sreenandan S (263), Sreeveni R (264)  
> **Guide:** Asst. Prof. Arya Sreedhar  
> **Last Updated:** 2026-12-29

---

## 1. Phase 1 Deliverables Checklist

| Deliverable | Path | Status | Notes |
|---|---|:---:|---|
| Project spec & AI rules | [`AGENTS.md`](../AGENTS.md) | ✅ Complete | Mandatory changelog, doc sync, tests, contract rules |
| Cross-team API contract | [`docs/api_specifications.md`](api_specifications.md) | ✅ Complete | All decisions (`OD-1`–`OD-6`) resolved & signed off 2026-12-29 |
| Base paper notes | [`docs/base_paper_notes.md`](base_paper_notes.md) | ✅ Complete | Summarizes Chen et al., Thesia & Suthar, Oktay, FiLM, PatchGAN, MS-SSIM |
| Pixel 7 profiling guide | [`docs/pixel7_benchmarking.md`](pixel7_benchmarking.md) | ✅ Complete | ONNX Runtime Android + LiteRT paths, ADB profiling & model staging |
| Phase 1 report (Markdown draft) | [`Report/contents.md`](../Report/contents.md) | ✅ Complete | Full front matter + 8 chapters + formulas + tables |
| Phase 1 report (LaTeX / Overleaf) | [`Report/latex/`](../Report/latex/) & `Report/LumaCam_phase1.zip` | ✅ Complete | KTU LaTeX project + figures in `Report/Assets/` |
| Technical summary report | [`report.md`](../report.md) | ✅ Complete | Early snapshot; update `alpha_cond` note after **OD-6** |
| Slide deck script & figures | [`project_presentation/`](../project_presentation/) | ✅ Complete | 16-slide script, viva Q&A, curated 300 DPI PNGs |
| Quantitative metrics guide | [`evaluations/metrics_guide.md`](../evaluations/metrics_guide.md) | ✅ Complete | Teacher walkthrough & viva talking points |
| Interactive Streamlit MVP demo | [`app.py`](../app.py) | ✅ Complete | Dual-domain ISP, edge-preserving denoise, α slider, XAI heatmaps |
| Offline CLI raw simulator | [`demo_raw_camera.py`](../demo_raw_camera.py) | ✅ Complete | Synthetic Bayer capture → amplification → enhancement |
| Core PyTorch model + loss + data | [`model/`](../model/) | ✅ Complete | Generator, AttentionGate, FiLM, PatchGAN, MS-SSIM, SID loader with `.npy` cache |
| Cloud training notebooks | [`notebooks/`](../notebooks/) | ✅ Complete | Kaggle P100 (`train_lumacam_kaggle.ipynb`) & Colab T4 (`train_lumacam_colab.ipynb`) |
| ONNX export + INT8 QDQ + LiteRT converter | [`edge_opt/`](../edge_opt/) | ✅ Complete | `export_onnx.py`, `quantize_int8.py`, `export_tflite.py`, `benchmark_onnx.py`, `benchmark_pixel7.ps1` |
| Flutter + Camera2 + ORT Android app | [`mobile/`](../mobile/) | ✅ Complete | Zoom, tap-to-focus, PRO ISO/shutter, real telemetry, gallery nav, `LumaCamOnnxEngine`, `RawBayerPacker` |
| Automated test suites | `tests/unit/` & `mobile/test/` | ✅ Complete | 71 Python unit tests passing; Flutter analyze clean & 2/2 widget tests passing |

---

## 2. Verified Measurements vs Targets

| Metric | Phase 1 / Phase 2 Target | Verified Current Measurement | Source |
|---|:---:|:---:|---|
| Python unit test suite | 100% pass | **71/71 passed** (49.55s) | `pytest tests/unit -v` |
| Flutter analyze & widget tests | 0 issues, 100% pass | **0 issues, 2/2 passed**, debug APK built | `mobile/` |
| FP32 ONNX model size | — | **31.16 MB** | `edge_opt/models/lumacam_generator.onnx` |
| INT8 QDQ ONNX model size | ~75% reduction | **7.94 MB (-74.5%)** | `edge_opt/models/lumacam_generator_int8.onnx` |
| Host CPU ONNX latency (512×512) | — | **122.97 ms** FP32 / **125.91 ms** INT8 (0.98× x86 CPU) | `results/onnx_desktop_benchmark.json` |
| Validation / test PSNR (converged) | ≥ 28.0 dB | Pending 150-epoch Colab/Kaggle run *(Epoch 5: 10.8–12.1 dB)* | `results/benchmark_report.md` |
| INT8 PSNR drop vs FP32 | < 0.5 dB | Pending converged weights *(Epoch 5 delta: -0.05 dB)* | `results/benchmark_report.md` |
| Pixel 7 on-device latency | ≤ 33.33 ms (30 FPS) | Pending USB Pixel 7 run via `benchmark_pixel7.ps1` | — |

> **Important before final submission:** `Report/contents.md` and `Report/Assets/metrics_and_values.json` currently contain Phase 1 target/literature figures (`24.8 ms`, `28.88 dB`, `0.812`). Replace them with measured converged SID `test`-split and Pixel 7 ADB benchmark outputs before final Phase 2 submission.

---

## 3. Remaining Phase 2 Execution Items

1. Run full 150–200 epoch training on Google Colab T4 ([`notebooks/train_lumacam_colab.ipynb`](../notebooks/train_lumacam_colab.ipynb)) or Kaggle P100.
2. Re-export ONNX FP32/INT8 with real SID calibration patches (`--extract-calibration --data-root ...`) and audit `< 0.5 dB` PSNR drop on `split=test`.
3. Optionally run `edge_opt/export_tflite.py` on Colab/Linux if comparing LiteRT GPU/NPU delegates against ONNX Runtime NNAPI.
4. Stage `lumacam_generator_int8.onnx` and `onnxruntime_perf_test` on a connected Pixel 7, run `edge_opt/benchmark_pixel7.ps1`, and record real ms/frame, RAM, and thermal delta.
5. Wire live `RAW_SENSOR` still capture into `LumaCamOnnxEngine.enhanceRaw()` using the signed-off **OD-1** formula (`alpha = clamp(alpha_base * 2^EV, 100, 300)`).
6. Add custom launcher icon and configure release APK signing.
