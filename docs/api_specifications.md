# LumaCam API & Data Contract Specification

> **Owner:** Sreelakshmi A (docs). **Last updated:** 2026-12-29.
> This is the single source of truth for the tensors exchanged between the dataset, the model, the
> ONNX/LiteRT artifacts, and the Android app. Any change here is a **cross-team contract change**:
> record it in [`CHANGELOG.md`](../CHANGELOG.md) and get sign-off from the affected owners first
> ([AGENTS.md § 0](../AGENTS.md)).

---

## 1. End-to-End Data Flow

```
Bayer RAW (H, W) uint16
  └─ pack_raw_bayer_*          → (H/2, W/2, 4) float32 in [0, 1]   (black/white level normalized)
       └─ × alpha, min(·, 1.0) → input_bayer (B, 4, H/2, W/2)     (AMPLIFIED_INPUT_CEILING)
            └─ Generator(input_bayer, alpha_exposure)
                 └─ enhanced_rgb (B, 3, H, W) gamma-encoded sRGB in [0, 1]
                      └─ apply_color_pipeline (optional) → display / JPEG
```

---

## 2. Model Inputs

### 2.1 `input_bayer` — amplified packed Bayer

| Property | Value |
|---|---|
| Shape | `(B, 4, H/2, W/2)`, NCHW, float32 |
| Channel order | `[R, G1, B, G2]`. Note: channel 2 is **Blue** and channel 3 is the second green (`model/datasets/raw_processing.py`) |
| Normalization | `max(raw - black_level, 0) / (white_level - black_level)` |
| Amplification | `min(packed × alpha, 1.0)`, where the 1.0 ceiling is `AMPLIFIED_INPUT_CEILING` |
| Value range | `[0, 1]` |
| Spatial constraint | `H/2` and `W/2` must be multiples of **16** (4 MaxPool(2) stages). Pad or crop on device. |
| Bayer phase | Crops must start at **even** `(row, col)` in the RAW mosaic, or R/G/B channels get swapped |

**Sensor constants:**
- Training uses Sony α7S II values: `black_level = 512`, `white_level = 16383` (14-bit), RGGB.
- On Android, read the deployment sensor's values from Camera2 `CameraCharacteristics`:
  - `SENSOR_BLACK_LEVEL_PATTERN` / `CaptureResult.SENSOR_DYNAMIC_BLACK_LEVEL`
  - `SENSOR_INFO_WHITE_LEVEL`
  - `SENSOR_INFO_COLOR_FILTER_ARRANGEMENT`

  Do not hard-code the Sony values on the phone. `pack_raw_bayer_np` currently supports only RGGB and BGGR.

### 2.2 `alpha_exposure` — exposure conditioning

| Property | Value |
|---|---|
| Shape | `(B, 1)` float32 |
| Current meaning | Exposure ratio `t_long / t_short` (SID Sony ratios are 100, 250, 300) |
| Trained range | ~100–300. Values outside this range are **out of distribution** for the FiLM MLP. |
| Used twice | It multiplies the input (§ 2.1) **and** conditions the bottleneck through FiLM. |
| FiLM normalization | Since `f56bf4c` (Nandan), FiLM feeds its MLP `log2(max(α, 1)) / 10`, **inside the model**. The trained ratios 100 / 250 / 300 become 0.66 / 0.80 / 0.82. Callers still pass the **raw ratio**; the ONNX/LiteRT input is unchanged. |

> ✅ **Resolved (OD-1, 2026-12-29):** The mobile app slider moves **EV**; the device computes
> `alpha = clamp(alpha_base * 2^EV, 100, 300)` where `alpha_base` comes from metering (`target / actual` exposure).

> ✅ **Resolved (OD-7, 2027-01-02), phone captures only:** Phone RAW frames are usually far brighter than SID's, so a 100x
> minimum gain would clip them to white. The app separates the two uses of α: the **input gain** is
> `clamp(target / metered mean × 2^EV, 1, 300)`, and **`alpha_exposure`** receives that gain clamped to `[100, 300]`.
> Training, evaluation and the ONNX input/output contract are unchanged.

---

## 3. Model Output — `enhanced_rgb`

| Property | Value |
|---|---|
| Shape | `(B, 3, H, W)`, NCHW, float32 (PixelShuffle(2) doubles `H/2, W/2`) |
| Value range | `[0, 1]` (Sigmoid head) |
| Color encoding | **Gamma-encoded sRGB with camera white balance already applied.** Training targets come from `rawpy.postprocess(use_camera_wb=True, no_auto_bright=True)`, which applies a BT.709-style ~1/2.2 gamma. |
| Do **not** | Apply another `I^(1/2.2)` gamma (that would double-encode and wash out the image). |

---

## 4. Checkpoint Format (`*.pt`)

Produced by `model/train.py` and `notebooks/train_lumacam_kaggle.ipynb`:

```python
{
    "generator_state_dict": OrderedDict,      # required
    "config": {"model": {"in_channels": 4, "out_channels": 3, "base_channels": 32,
                         "cond_dim": 1, "use_pixel_shuffle": True}},   # used to rebuild the generator
    "epoch": int, "val_psnr": float, "val_ssim": float,             # metadata
    # train.py also stores discriminator / optimizer states for --resume
}
```

> ⚠️ **Checkpoints from before `f56bf4c` (2026-10-12) are incompatible.** That commit adds a GroupNorm
> (`norm.weight` / `norm.bias`) to every Attention Gate and changes what the FiLM MLP sees (§ 2.2), so older
> state dicts fail a strict load and would be miscalibrated anyway. Retrain before exporting.

`model/export_onnx.py::load_generator` also accepts `{"state_dict": ...}` and bare state dicts.
If no config is stored, it uses the defaults above. Checkpoints are loaded with
`weights_only=False` (they contain the config dict), so **only load checkpoints from trusted sources**.

---

## 5. ONNX Artifact (`model/export_onnx.py`)

| Property | Value |
|---|---|
| Inputs | `input_bayer` (§ 2.1), `alpha_exposure` (§ 2.2) |
| Output | `enhanced_rgb` (§ 3) |
| Opset | 17 (TorchScript exporter, pinned with `dynamo=False`) |
| Default shape | **Fixed** `(1, 4, 256, 256)` → `(1, 3, 512, 512)`. Fixed shapes turn the Attention Gate resizes into constants, which is what LiteRT conversion and INT8 PTQ need. |
| Dynamic option | `--dynamic` → symbolic batch/height/width (desktop evaluation only) |
| Default path | `edge_opt/models/lumacam_fp32.onnx` |
| Verification | `onnx.checker` + PyTorch↔ONNX Runtime parity, max \|diff\| < 1e-4 (`--test`) |

```bash
python model/export_onnx.py --checkpoint checkpoints/lumacam_best.pt --test
python model/export_onnx.py --random-init --test        # smoke test without trained weights
```

---

## 6. Post-Processing (`model/postprocess/color_science.py`)

`apply_color_pipeline(img, awb_strength=0.5, saturation=1.15, input_is_linear=False)`

| Step | Space | Default |
|---|---|---|
| sRGB → linear decode | IEC 61966-2-1 | Only when AWB runs. Skipped otherwise. |
| Gray-World AWB | **linear** | Strength 0.5, gains capped to [0.5, 2], clipped pixels (≥ 0.98) ignored |
| linear → sRGB encode | IEC 61966-2-1 | Once. Linear inputs (`input_is_linear=True`) are always encoded. |
| Saturation | display sRGB | ×1.15, hue- and value-preserving, gamut-safe |

With `awb_strength=0` and `saturation=1`, sRGB input passes through unchanged (tested).
NumPy `(H, W, 3)` callers use `apply_color_pipeline_np`.

---

## 7. Decision Log (Resolved)

All cross-team decisions previously listed as open have been signed off (2026-12-29):

| ID | Decision | Owners | Resolution |
|---|---|---|---|
| **OD-1** ✅ | **Units and range of `alpha_exposure` from the app.** | Veni, Nandan | **Resolved 2026-12-29:** Model normalizes `log2(max(α, 1)) / 10` inside FiLM (`f56bf4c`). App slider moves EV and computes `alpha = clamp(alpha_base × 2^EV, 100, 300)` before calling `enhanceRaw`. |
| **OD-2** ✅ | **α is applied twice** (input amplification + FiLM). | Nandan | **Resolved 2026-12-29:** Keep current design — `alpha` amplifies `input_bayer` (clamped to `1.0`) and conditions FiLM via `log2` scaling. |
| **OD-3** ✅ | **Owner of INT8 quantization (Task 7) and edge benchmarks (Task 8).** | Nandan | **Resolved 2026-10-12:** Lakshmi is *Edge Optimization & LiteRT Runtime Lead* (`report.md` § 5); color science moves to Veni. |
| **OD-4** ✅ | **Model binaries vs `.gitignore`.** | Nandan | **Resolved 2026-12-29:** Keep `.onnx`/`.tflite` gitignored; distribute artifacts via GitHub Releases / Google Drive (`AGENTS.md` § 6.3 updated to match). |
| **OD-5** ✅ | **Ground-truth bit depth.** | Nandan | **Resolved 2026-12-29:** Keep `output_bps=8` for now to preserve SSD cache speed and disk footprint compatibility. |
| **OD-6** ✅ | **Name of the second ONNX input & default shape.** | Nandan, Lakshmi | **Resolved 2026-12-29:** Standardize on `alpha_exposure` with fixed default `(1, 4, 256, 256)` → `(1, 3, 512, 512)` (matches `export_onnx.py` and `LumaCamOnnxEngine.kt`; `--dynamic` remains optional for desktop eval). |
| **OD-7** ✅ | **Input gain on phone captures.** | Nandan, Veni | **Resolved 2027-01-02:** Gain is what the photo needs (1–300x); the conditioning value stays within 100–300 (§ 2.2). Amends OD-1 and OD-2 for the app only. |
