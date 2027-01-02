# LumaCam Model Training, Export & Quantization Guide

> **Complete End-to-End Playbook for Team 21 & AI Assistants**  
> Architecture: **Exposure-Conditioned Attention U-Net GAN** (`4`-channel Packed Bayer $\rightarrow$ `3`-channel Gamma sRGB)  
> Target Dataset: **See-in-the-Dark (SID) Sony $\alpha$7S II** (`0xxxx` train / `2xxxx` val / `1xxxx` test)  
> Contract Reference: [`docs/api_specifications.md`](docs/api_specifications.md)

---

## 0. Critical Rules & Compatibility Warnings (Read First!)

1. **Start Fresh from Epoch 1 (Do NOT resume old Epoch-5 `checkpoints/lumacam_best.pt`):** The legacy `checkpoints/lumacam_best.pt` in `checkpoints/` predates commit `f56bf4c` (missing all 8 `ag1.norm`–`ag4.norm` `GroupNorm` weights, pre-`log2` FiLM scaling, and discriminator/optimizer states). Always begin Chunk 1 cleanly from **Epoch 1** on the current `dev` / `main` architecture, then chain `lumacam_latest.pt` from those new runs onward.
2. **Always enforce official SID splits:** Never mix scenes when scanning directories. [`SIDSonyDataset`](model/datasets/sid_dataset.py) uses `SID_SPLIT_PREFIXES = {"train": "0", "test": "1", "val": "2"}`:
   - Training: `split="train"` (`0xxxx`)
   - Validation / Calibration: `split="val"` (`2xxxx`)
   - Final Unseen Evaluation: `split="test"` (`1xxxx`)
3. **Dataset layout:** `data_root` must always point to the **`Sony/`** folder containing `short/` and `long/` subdirectories (with `.ARW` files).
4. **Input & Output Contract (signed off `OD-1`–`OD-6`):**
   - `input_bayer`: `(B, 4, 256, 256)` float32, RGGB order `[R, G1, B, G2]`, black pedestal `512`, white level `16383`, multiplied by `alpha` and clipped to `AMPLIFIED_INPUT_CEILING = 1.0`.
   - `alpha_exposure`: `(B, 1)` float32 raw exposure ratio (`100`–`300` in SID; FiLM internally normalizes via `log2(max(alpha, 1)) / 10`).
   - `enhanced_rgb`: `(B, 3, 512, 512)` float32 gamma-encoded sRGB in `[0, 1]` (`output_bps=8`).
5. **Stability Best Practices (Verified from Cloud Runs):**
   - **Pure FP32 (`use_amp=False`) on T4/P100/GTX1650:** Eliminates float16 PatchGAN underflow/overflow `NaN` spikes around Epochs 15–20 while using ~4 GB VRAM (`batch_size=4` on 15–16 GB GPU, `batch_size=2` on 4 GB GPU).
   - **5-Epoch Reconstruction Warmup (`warmup_epochs=5`):** Epochs 1–5 train pure $L_1 + \text{MS-SSIM}$ (`lambda_l1=100.0`, `lambda_ms_ssim=10.0`) before turning on the $70 \times 70$ PatchGAN Discriminator (`lambda_adv=1.0`) at Epoch 6.
   - **SSD Disk Caching (`cache_dir`):** `rawpy.postprocess()` decoding of 24 MB `.ARW` files takes ~5 minutes per epoch if repeated every epoch. Using `cache_dir` caches decoded `short/*.npy` (`uint16`) and `long/*.npy` (`uint8`) atomically on first read, cutting subsequent epochs down by ~5–10x.
   - **Spawn Workers:** On Linux/cloud runtimes, use `multiprocessing_context="spawn"` with `persistent_workers=True` when `num_workers > 0` to avoid `rawpy`/OpenMP `fork` deadlocks.
6. **Never commit binaries to Git (`OD-4`):** `.pt`, `.pth`, `.onnx`, `.tflite`, `.ARW`, and `.npz` calibration patches are gitignored. Share converged weights via Google Drive or GitHub Releases.

---

## 1. Prerequisites (Local or Any Environment)

### Dataset (`moodoki/sid-sony`, ~29.2 GB)
Download from Kaggle using your Kaggle API token (`~/.kaggle/kaggle.json` on Linux/macOS or `C:\Users\<USER>\.kaggle\kaggle.json` on Windows — generate via **Kaggle Settings $\rightarrow$ Legacy API Credentials $\rightarrow$ Create Legacy API Key**):

```bash
pip install kaggle
kaggle datasets download -d moodoki/sid-sony -p data_zip
unzip data_zip/sid-sony.zip -d data
# Verify structure: data/Sony/short/ and data/Sony/long/ must exist
```

### Python Environment
```bash
git clone -b dev https://github.com/Sreenandan2004/LumaCam.git
cd LumaCam
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install rawpy torchmetrics onnx onnxruntime
```

Verify the environment before training (all tests must pass):
```bash
python -m pytest tests/unit -v
```

---

## 2. Option A — Train on Google Colab (Recommended Cloud Path)

Use [`notebooks/train_lumacam_colab.ipynb`](notebooks/train_lumacam_colab.ipynb). It allocates a free **Tesla T4 (15 GB)** GPU quickly and writes every checkpoint directly to **Google Drive** so disconnects never lose completed epochs.

### Step-by-Step:
1. **Open in Colab:**
   - Upload `notebooks/train_lumacam_colab.ipynb` or open directly via GitHub:
     `https://colab.research.google.com/github/Sreenandan2004/LumaCam/blob/main/notebooks/train_lumacam_colab.ipynb`
2. **Select GPU:** `Runtime -> Change runtime type -> T4 GPU`.
3. **Prepare `kaggle.json`:** Place your `kaggle.json` once in **`Google Drive/MyDrive/LumaCam/kaggle.json`** (or upload when Cell 3 prompts you; it will copy it to Drive automatically).
4. **Configure Hyperparameters (Cell 4 defaults):**
   - `EPOCHS = 150`, `WARMUP_EPOCHS = 5`, `BATCH_SIZE = 4`, `PATCH_SIZE = 512`, `use_amp = False`, `MAX_TRAIN_MINUTES = 180`.
   - `SID_CACHE_DIR = Path("/content/sid_cache")` caches all decoded `.ARW` frames in Epoch 1.
5. **Run All (`Ctrl+F9`):**
   - **Keep the browser tab open** and prevent your PC from sleeping until the run finishes (Colab Free disconnects closed tabs).
   - After every epoch, `MyDrive/LumaCam/checkpoints/lumacam_latest.pt` and `lumacam_best.pt` (plus milestone snapshots every 25 epochs) are saved atomically.
   - If Colab disconnects mid-run, simply reconnect and click **Run all**—Cell 5 auto-resumes from `lumacam_latest.pt` (restoring generator, discriminator, Adam states, CosineAnnealing schedulers, and loss history).
6. **Automatic Post-Training Outputs (Cells 6–7):**
   - Plots `training_curves.png`, `enhancement_comparison.png`, and `attention_maps.png` into `MyDrive/LumaCam/results/`.
   - Exports `lumacam_generator.onnx` (FP32), extracts 10 real `train` calibration patches, quantizes `lumacam_generator_int8.onnx` (QDQ INT8), and runs `model/evaluate.py --split test` saving `benchmark_report.md` and `benchmark_summary.json` into `MyDrive/LumaCam/results/`.

---

## 3. Option B — Train on Kaggle T4 (Single or Multi-Account Workflow)

Use [`notebooks/train_lumacam_kaggle.ipynb`](notebooks/train_lumacam_kaggle.ipynb). All run settings (`GIT_REF`, `EPOCHS`, `STOP_EPOCH`, `MAX_TRAIN_MINUTES`, `EXPORT_NOW`) are at the top of Cell 1. Set `STOP_EPOCH = 3` for a first timing trial: total training time depends on how much of the ~58 GB train + val cache fits in `/tmp`, so measure it before planning sessions.

### Part 1: Fresh Run (Chunk 1 — Starting at Epoch 1)
1. **Account Requirements:** Ensure the Kaggle account is **phone-verified** in Kaggle **Settings** (each teammate uses their own verified account).
2. **Import Notebook:** Click **Create $\rightarrow$ New Notebook $\rightarrow$ File $\rightarrow$ Import Notebook** and upload [`notebooks/train_lumacam_kaggle.ipynb`](notebooks/train_lumacam_kaggle.ipynb) (Cell 2 clones `-b dev` from GitHub automatically).
3. **Attach Dataset Only (Do NOT attach old Epoch-5 weights):** Under **Input $\rightarrow$ + Add Input**, attach **`moodoki/sid-sony`**. Leave any legacy `lumacam_best.pt` unattached so Chunk 1 starts cleanly at Epoch 1.
4. **Configure Session Settings:**
   - **Internet:** **ON**
   - **Accelerator:** Select **`GPU T4 x2`** (the notebook uses one of the two; Kaggle no longer offers the P100). If batch **Commit** sits `Queued...`, click **Start Session** (power icon) and run **Interactive** (`Run All`).
5. **Run & Save Backups:**
   - Cell 4 stops safely at **`MAX_TRAIN_MINUTES = 110`** (~1.8 hrs max per session) or Epoch 150, saving both `checkpoints/lumacam_latest.pt` (full G/D/optimizers/schedulers/history) and `checkpoints/lumacam_best.pt`.
   - When the session finishes (or before closing an Interactive session), download **`checkpoints/lumacam_latest.pt`** and **`checkpoints/lumacam_best.pt`** from Output.

### Part 2: Relay-Chaining Remaining Epochs (Same Account or Second Kaggle Account)
*Note: You cannot split Epoch 1–75 and Epoch 76–150 simultaneously—Epoch 76 depends sequentially on Epoch 75's weights. Chain chunks sequentially using `lumacam_latest.pt`:*
1. On the **second Kaggle account** (or same account), click **Create $\rightarrow$ New Dataset** (Private), upload **both `lumacam_latest.pt` and `lumacam_best.pt`** from the finished Chunk 1, and name it e.g. `lumacam-resume-ckpt`.
2. Import [`notebooks/train_lumacam_kaggle.ipynb`](notebooks/train_lumacam_kaggle.ipynb), turn **Internet ON** + **GPU** on.
3. Under **+ Add Input**, attach **both** `moodoki/sid-sony` **and** `lumacam-resume-ckpt`.
4. Run All — **Cell 5 automatically scans `/kaggle/input` for `lumacam_latest.pt`**, carries over the best model, restores generator, discriminator, Adam states, CosineAnnealing schedulers, and loss history, and continues at **`completed_epoch + 1`**.
   It stops with an error if `lumacam_best.pt` is missing or several checkpoints are attached. On the same account you can attach the previous notebook's output instead of creating a dataset.
5. Repeat until `EPOCHS = 150` finishes and Cell 9 exports ONNX FP32/INT8 + `results/benchmark_report.md`.

### Part 3: Running 2 Accounts Simultaneously (Recommended Team Setup)
Since both accounts clone `-b dev` read-only and isolate outputs in their own `/kaggle/working/`, two teammates can run **simultaneously with zero conflicts**:
- **Parallel Hyperparameter Tuning (Epochs 1–40):** Run default config on **Account 1** (`BATCH_SIZE = 4`, `lr = 1e-4`, `lambda_ms_ssim = 10.0`, `lambda_adv = 1.0`), and test a structural variant on **Account 2** (e.g. `BATCH_SIZE = 8`, `lr = 2e-4`, or `lambda_ms_ssim = 20.0`, `lambda_adv = 0.5`). Around Epoch 40, compare `Val PSNR`, `Val SSIM`, and `enhancement_comparison.png`, and relay-chain **only the winner's `lumacam_latest.pt`** to Epoch 150.
- **Parallel Ablation Study (For Report Chapter 6):** Run the full GAN on **Account 1** while **Account 2** runs a non-adversarial baseline (`WARMUP_EPOCHS = 150` / `lambda_adv = 0.0`) on the exact same SID splits to measure PatchGAN's true perceptual/PSNR impact.

---

## 4. Option C — Train Locally on NVIDIA GPU (GTX 1650 / Desktop GPU)

Use [`model/train.py`](model/train.py) + [`model/configs/train_config.yaml`](model/configs/train_config.yaml). Zero cloud queues or weekly hour limits.

### Key Settings in `model/configs/train_config.yaml`:
- `data.data_root`: `"data/Sony"` (must contain `short/` and `long/`)
- `data.patch_size`: `512`
- `data.num_workers`: `0` (safe on Windows)
- `training.epochs`: `200` (or `150`)
- `training.batch_size`: `2` (fits comfortably inside 4 GB GTX 1650 VRAM; use `4`–`8` on >=8 GB GPUs)
- `training.use_amp`: `false` (GTX 1650 TU117 has no Tensor Cores; keeps GAN gradients stable)

### Commands:
```bash
# 1. Pipeline dry-run check (uses synthetic DummySIDDataset, ~10 seconds)
python model/train.py --config model/configs/train_config.yaml --dry-run --epochs 2 --batch-size 1

# 2. Full training on real Sony SID dataset
python model/train.py --config model/configs/train_config.yaml --epochs 150 --batch-size 2

# 3. Resume an interrupted local run (restores D, G, optimizers, LR schedulers, AMP scalers)
python model/train.py --config model/configs/train_config.yaml --resume checkpoints/lumacam_latest.pt
```

> **Note:** `model/train.py` writes `checkpoints/lumacam_latest.pt`, `checkpoints/lumacam_best.pt`, and every 10 epochs `checkpoints/lumacam_epoch_XXX.pt`.

---

## 5. Post-Training Export, INT8 Quantization & Benchmark Audit

Once you have a converged `checkpoints/lumacam_best.pt`, run these steps locally (works on CPU or GPU in `< 1` minute):

### Step 1: Export FP32 ONNX (Opset 17, Fixed `(1, 4, 256, 256)` $\rightarrow$ `(1, 3, 512, 512)`)
```bash
python model/export_onnx.py \
  --checkpoint checkpoints/lumacam_best.pt \
  --output edge_opt/models/lumacam_generator.onnx \
  --test
```
*Confirm `onnx.checker` passes and PyTorch vs ONNX Runtime `max |diff| < 1e-4`.*

### Step 2: Extract Real `train` Calibration Patches & Quantize to INT8 (QDQ)
```bash
python edge_opt/quantize_int8.py \
  --input edge_opt/models/lumacam_generator.onnx \
  --output edge_opt/models/lumacam_generator_int8.onnx \
  --calibration-dir edge_opt/calibration_samples \
  --extract-calibration \
  --samples 10 \
  --split train \
  --data-root data/Sony
```
*(If `data/Sony` is not available locally, omit `--data-root data/Sony` to extract synthetic calibration patches for smoke testing, though real `train` patches are required for final accuracy numbers.)*

### Step 3: Quantitative Benchmark on Unseen `test` Split (`1xxxx`)
```bash
python model/evaluate.py \
  --checkpoint checkpoints/lumacam_best.pt \
  --data-root data/Sony \
  --split test \
  --samples 0 \
  --lpips \
  --onnx-fp32 edge_opt/models/lumacam_generator.onnx \
  --onnx-int8 edge_opt/models/lumacam_generator_int8.onnx \
  --output-dir results
```
`--samples 0` evaluates the whole test split, minus the three scenes the SID authors list as misaligned. A smaller number is spread evenly over the scenes.

Check `results/benchmark_report.md` and `results/benchmark_summary.json` to verify:
- Validation / Test PSNR reaches target ($\ge 28.0\text{ dB}$).
- INT8 quantization degradation `quantization_delta_psnr_db` is small ($< 0.5\text{ dB}$ drop vs FP32).

### Step 4: Desktop ONNX Runtime Latency Check
```bash
python edge_opt/benchmark_onnx.py \
  --compare \
  --runs 50 \
  --warmup 10 \
  --json-out results/onnx_desktop_benchmark.json
```

### Step 5 (Optional, Linux / Colab / WSL2 only): Export LiteRT `.tflite`
```bash
python edge_opt/export_tflite.py --check-env
python edge_opt/export_tflite.py \
  --input edge_opt/models/lumacam_generator.onnx \
  --fp32-out edge_opt/models/lumacam_fp32.tflite \
  --int8-out edge_opt/models/lumacam_int8.tflite \
  --calibration-dir edge_opt/calibration_samples
```

---

## 6. Deploying Trained Weights to Demo & Pixel 7 Mobile App

1. **Streamlit Demo (`app.py`):**
   Ensure converged weights are at `checkpoints/lumacam_best.pt`, then launch:
   ```bash
   streamlit run app.py
   ```
2. **Android / Pixel 7 (`mobile/`):**
   Per `OD-4`, keep `.onnx` out of Git and stage `edge_opt/models/lumacam_generator_int8.onnx` onto the phone (see [`docs/pixel7_benchmarking.md`](docs/pixel7_benchmarking.md)):
   ```powershell
   # Option 1: Push directly to Pixel 7 app storage (no APK rebuild needed)
   adb push edge_opt/models/lumacam_generator_int8.onnx /data/local/tmp/lumacam_generator_int8.onnx
   adb shell "run-as com.lumacam.lumacam mkdir -p files/models && cp /data/local/tmp/lumacam_generator_int8.onnx files/models/lumacam_generator_int8.onnx"

   # Option 2: Bundle locally inside APK assets (gitignored) and build APK
   mkdir -p mobile/android/app/src/main/assets/models
   cp edge_opt/models/lumacam_generator_int8.onnx mobile/android/app/src/main/assets/models/
   cd mobile && flutter build apk --debug
   ```
3. **Final Report & Metrics Sync:**
   Update [`evaluations/benchmark_data.json`](evaluations/benchmark_data.json), [`Report/Assets/metrics_and_values.json`](Report/Assets/metrics_and_values.json), [`Report/contents.md`](Report/contents.md), and [`README.md`](README.md) with your final measured `split=test` and Pixel 7 ADB benchmark numbers (`edge_opt/benchmark_pixel7.ps1`).
