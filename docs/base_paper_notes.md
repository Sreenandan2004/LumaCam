# LumaCam — Base Paper & Literature Notes

> **Status:** Active reference (synthesized from `report.md`, `Report/contents.md`, and implemented code).  
> **Reference PDFs:** `Final Project/Resources/` (`Base paper.pdf`, `abstract_Project.pdf`, `Phase1 Presentation .pdf`, gitignored).

---

## 1. Core Papers & What LumaCam Adopts

| Paper | Domain / Role | Key Mechanism Adopted by LumaCam | Difference / LumaCam Extension |
|---|---|---|---|
| **Chen et al. (2018)** — *Learning to See in the Dark* (CVPR) | Raw Bayer LLIE baseline (SID Sony α7S II) | Black-level subtraction (`512` for Sony), normalization by `(white - black)`, packing Bayer quad `(H, W) -> (H/2, W/2, 4)`, input amplification `min(packed * alpha, 1.0)` (`AMPLIFIED_INPUT_CEILING = 1.0`), `PixelShuffle(2)` full-res output | Replaces static L1-only U-Net with Attention Gates, FiLM bottleneck conditioning, MS-SSIM + PatchGAN loss, and mobile INT8 quantization |
| **Thesia & Suthar (2026)** — *Base Paper* | Single-pass Attention U-Net GAN for LLIE | Spatial Attention Gates on skip connections + `70x70` PatchGAN discriminator to avoid "waxy" L1/L2 over-smoothing | Adds interactive FiLM exposure scalar `alpha`, raw Bayer pipeline, and on-device ONNX/LiteRT INT8 profiling for Pixel 7 |
| **Oktay et al. (2018)** — *Attention U-Net* | Medical segmentation skip filtering | Soft spatial mask `alpha^l = sigmoid(psi(LeakyReLU(W_x x + W_g g)))` suppressing noisy dark encoder features before decoder concatenation | Includes GroupNorm stabilization in `model/networks/attention_gate.py` (added in `f56bf4c`; invalidates pre-`f56bf4c` checkpoints) |
| **Perez et al. (2018)** — *FiLM* | Conditional feature modulation | `FiLM(F) = (1 + gamma(alpha)) * F + beta(alpha)` at U-Net bottleneck, zero-initialized final linear layer for identity start | Feeds `log2(max(alpha, 1)) / 10` inside the model so ratios `100 / 250 / 300` map cleanly to `0.66 / 0.80 / 0.82` |
| **Isola et al. (2017)** — *pix2pix PatchGAN* | High-frequency texture realism | 5-layer convolutional Markovian discriminator with `70x70` receptive field evaluating `(condition, target)` patches | Supports 7-channel input (4 packed Bayer + 3 sRGB) or 6-channel RGB pairs |
| **Wang et al. (2003)** — *MS-SSIM* | Multi-scale perceptual fidelity | 5-scale Gaussian pyramid with weights `[0.0448, 0.2856, 0.3001, 0.2363, 0.1333]` (`L_ms = 1 - MS-SSIM`) | Combined with L1 (`lambda=100`) and adversarial loss (`lambda=1`) via `lambda_ms=10` |
| **Shi et al. (2016)** — *Sub-Pixel Conv* | Artifact-free upsampling | `PixelShuffle(2)` from `(B, 12, H/2, W/2)` to `(B, 3, H, W)` + Sigmoid | Eliminates transposed-convolution checkerboard artifacts on mobile |

---

## 2. Literature Benchmarks (Reference Targets — NOT Measured LumaCam Results)

| Method | PSNR (dB) | SSIM | LPIPS | Reported Latency |
|---|:---:|:---:|:---:|:---:|
| SID Base U-Net (Chen et al., 2018) | 28.88 | 0.787 | — | ~150 ms (~6.6 FPS desktop) |
| Base Paper Target (Thesia & Suthar, 2026) | 28.96 | 0.788 | 0.112 | ~60 ms desktop |
| Diffusion LLIE (e.g., DiffLight) | — | — | — | 2,000–4,000 ms (non-realtime) |

> **Academic honesty rule:** Always label the numbers above as **published literature / Phase 2 targets** until our own 150-epoch SID `test`-split evaluation (`model/evaluate.py --split test`) completes. Current local measurements on the early Epoch-5 checkpoint are in [`results/benchmark_report.md`](../results/benchmark_report.md).

---

## 3. Implementation Details Where Code Must Stay Aligned

1. **Channel order:** `[R, G1, B, G2]` in `model/datasets/raw_processing.py` **and** `mobile/android/.../RawBayerPacker.kt` (channel 2 is Blue, channel 3 is second Green).
2. **Input clipping:** `AMPLIFIED_INPUT_CEILING = 1.0` applied on both Python training and Android `RawBayerPacker.kt`.
3. **Output color space:** Generator outputs **gamma-encoded sRGB** (matching `rawpy.postprocess(use_camera_wb=True, no_auto_bright=True)`). Never apply a second `1/2.2` gamma.
4. **Leak-free split:** Official SID Sony prefix split (`0xxxx` train, `2xxxx` val, `1xxxx` test) enforced by `SIDSonyDataset(split=...)`.
5. **Cross-team contract:** Single source of truth is [`docs/api_specifications.md`](api_specifications.md).
