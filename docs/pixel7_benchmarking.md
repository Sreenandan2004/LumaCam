# Google Pixel 7 On-Device Benchmarking Guide
> **Device**: Google Pixel 7 (Chipset: Google Tensor G2 / GS201 with EdgeTPU / NPU)  
> **Model Targets**: `edge_opt/models/lumacam_generator_int8.onnx` (7.94 MB QDQ INT8) or `edge_opt/models/lumacam_int8.tflite`  
> **Real-Time Target**: `<= 33.33 ms / frame` (**30 FPS** live viewfinder)

---

## 1. Choosing the Android Edge Runtime

| Path | Artifact | Converter | Best Used When |
|---|---|---|---|
| **Option A — ONNX Runtime Android (Recommended immediate path)** | `lumacam_generator_int8.onnx` (7.94 MB, already built) | `edge_opt/quantize_int8.py` (works on Windows/Linux/macOS) | Fastest route to Pixel 7 profiling and Android integration — zero TF conversion loss |
| **Option B — LiteRT (`.tflite`)** | `lumacam_int8.tflite` (generate on Linux/Colab) | `edge_opt/export_tflite.py` (requires Linux/macOS: `onnx2tf`, `tensorflow`, `ai-edge-litert`) | When targeting LiteRT GPU Delegate / Tensor G2 NPU flatbuffers |

> **Windows note:** `ai-edge-litert` publishes Linux/macOS wheels only. Run `edge_opt/export_tflite.py` in Google Colab, Kaggle, or WSL2 Ubuntu:
> ```bash
> pip install onnx2tf tensorflow ai-edge-litert sng4onnx onnxsim
> python edge_opt/export_tflite.py --input edge_opt/models/lumacam_generator.onnx --json-out results/tflite_export_summary.json
> ```
> Check local readiness anytime with:
> ```powershell
> python edge_opt/export_tflite.py --check-env
> ```

---

## 2. Desktop Baseline & Compression Audit

Measured on host CPU (`CPUExecutionProvider`, batch size 1, 512×512 output / 256×256×4 packed Bayer input, 3 warmup / 10 timed runs via `edge_opt/benchmark_onnx.py`):

| Model Format | Precision | File Size | Size vs FP32 ONNX | Host CPU Mean (ms) | Host CPU P95 (ms) | Host CPU FPS |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| `lumacam_generator.onnx` | FP32 | 31.16 MB | Baseline | 122.97 ms | 131.83 ms | 8.1 FPS |
| `lumacam_generator_int8.onnx` | INT8 (QDQ) | 7.94 MB | **-74.5%** | 125.91 ms | 135.26 ms | 7.9 FPS |

*Note: QDQ INT8 yields massive memory-bandwidth savings (-74.5%) and unlocks Tensor G2 NPU/SIMD acceleration on-device, even though desktop x86 CPU shows ~0.98× speedup (no INT8 NPU).*

Reproduce desktop comparison:
```powershell
python edge_opt/benchmark_onnx.py --compare --runs 50 --warmup 10 --json-out results/onnx_desktop_benchmark.json
```

---

## 3. On-Device Pixel 7 Profiling via ADB

### Step 1: Enable USB Debugging on Pixel 7
1. **Settings** → **About phone** → tap **Build number** 7 times.
2. **Settings** → **System** → **Developer options** → enable **USB debugging**.
3. Connect over USB and accept the RSA authorization prompt.

### Step 2: Stage the Native Benchmark Binary (`arm64-v8a`)
`edge_opt/benchmark_pixel7.ps1` auto-detects `adb.exe` from `PATH` or `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe`, stages the model, executes real benchmarks across delegates, records before/after RAM + battery temperature + thermal status, and writes `results/pixel7_benchmark.json` and `results/pixel7_benchmark.md`.

Place the arm64-v8a binary under `edge_opt/tools/` (gitignored):
- **Option A (ONNX Runtime):** `edge_opt/tools/onnxruntime_perf_test` (from ONNX Runtime Android arm64 release/build).
- **Option B (LiteRT / TFLite):** `edge_opt/tools/benchmark_model` (from LiteRT / TensorFlow Lite Android `arm64-v8a` benchmark tools).

### Step 3: Run the Automated Profiler

```powershell
# Auto-detects .tflite if present, otherwise uses lumacam_generator_int8.onnx
powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1

# Explicit ONNX Runtime (CPU + NNAPI)
powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1 -Runtime onnx -Model edge_opt/models/lumacam_generator_int8.onnx -Runs 50 -Warmup 10

# Explicit LiteRT (CPU + GPU + NNAPI)
powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1 -Runtime litert -Model edge_opt/models/lumacam_int8.tflite -Runs 50 -Warmup 10

# Dry-run without a device attached (verifies planned ADB commands)
powershell -ExecutionPolicy Bypass -File edge_opt/benchmark_pixel7.ps1 -Runtime onnx -DryRun
```

> If no native binary is staged yet, the script still pushes the model to `/data/local/tmp/lumacam/` and exits with code `2` and setup instructions — it never fabricates latency numbers.

---

## 4. Staging the INT8 ONNX Model for the Flutter Android App

`LumaCamOnnxEngine.kt` loads `lumacam_generator_int8.onnx` from app internal storage first, falling back to APK assets (`mobile/android/app/src/main/assets/models/`). Both keep `*.onnx` out of git (per `.gitignore`).

```powershell
# Option 1: Push directly into app filesDir (no APK rebuild needed)
adb shell "run-as com.lumacam.lumacam mkdir -p files/models"
adb push edge_opt/models/lumacam_generator_int8.onnx /data/local/tmp/lumacam_generator_int8.onnx
adb shell "run-as com.lumacam.lumacam cp /data/local/tmp/lumacam_generator_int8.onnx files/models/lumacam_generator_int8.onnx"

# Option 2: Bundle locally before `flutter build apk` (still gitignored)
New-Item -ItemType Directory -Force mobile/android/app/src/main/assets/models | Out-Null
Copy-Item edge_opt/models/lumacam_generator_int8.onnx mobile/android/app/src/main/assets/models/
```
