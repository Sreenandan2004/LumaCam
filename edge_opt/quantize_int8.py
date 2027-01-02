"""
LumaCam Post-Training INT8 Quantization (PTQ) Pipeline
======================================================
Quantizes the FP32 ONNX model to INT8 precision for mobile NPU/GPU deployment
(Google Pixel 7 Tensor G2, Qualcomm Snapdragon, MediaTek Dimensity).

Background (Edge AI & Computational Photography):
- FP32 models consume 4 bytes per weight parameter. In a 31+ MB model, loading and
  memory bandwidth saturate mobile bus limits, draining battery and generating heat.
- INT8 Post-Training Quantization compresses 32-bit floating point weights into 8-bit
  integers, shrinking the memory footprint by ~75% (to ~7.8 MB) and unlocking hardware
  SIMD / Tensor NPU instructions with minimal numerical degradation (< 0.5 dB PSNR drop).
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.datasets.sid_dataset import DummySIDDataset, SIDSonyDataset, spread_pairs

DEFAULT_INPUT_MODEL = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator.onnx"
DEFAULT_OUTPUT_MODEL = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator_int8.onnx"
DEFAULT_CALIBRATION_DIR = PROJECT_ROOT / "edge_opt" / "calibration_samples"

# Kept in FP32: the two highest-resolution levels hold the faint low-light detail, and 8-bit
# activations round it away. They hold few weights, so the file grows by only ~0.7 MB.
FLOAT_BLOCKS = (
    "/enc1/", "/enc2/", "/ag1/", "/ag2/", "/up1/", "/up2/", "/dec1/", "/dec2/", "/head/", "/Concat_3",
)
# MinMax lets a few outlier activations stretch the range and coarsen every 8-bit step
CALIBRATION_PERCENTILE = 99.999


def extract_calibration_samples(
    output_dir: Path = DEFAULT_CALIBRATION_DIR,
    num_samples: int = 30,
    patch_size: int = 512,
    data_root: Optional[Path] = None,
    split: str = "val",
) -> List[Path]:
    """Extracts packed Bayer calibration patches (.npz) for static INT8 PTQ calibration.

    Args:
        output_dir: Destination folder for saved ``calib_*.npz`` archives.
        num_samples: Maximum number of calibration samples to export.
        patch_size: Full-resolution target patch size (packed Bayer is ``patch_size // 2``).
        data_root: Optional path to the SID ``Sony/`` folder. When ``None``, falls back to
            ``DummySIDDataset`` so offline CI/local environments can generate deterministic patches.
        split: Official SID split to draw patches from (default ``"val"``).

    Returns:
        Sorted list of written ``.npz`` calibration file paths.

    Raises:
        FileNotFoundError: If ``data_root`` is explicitly supplied but does not exist.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if data_root is not None:
        data_root = Path(data_root)
        if not data_root.exists():
            raise FileNotFoundError(f"SID data_root does not exist: {data_root}")
        dataset = SIDSonyDataset(
            data_root=data_root,
            patch_size=patch_size,
            is_train=False,
            split=split,
        )
        dataset.file_pairs = spread_pairs(dataset.file_pairs, num_samples)
        source_label = f"SIDSonyDataset (split={split})"
    else:
        dataset = DummySIDDataset(num_samples=num_samples, patch_size=patch_size, seed=2026)
        source_label = "DummySIDDataset (synthetic offline fallback)"

    saved_paths: List[Path] = []
    limit = min(num_samples, len(dataset))
    for idx in range(limit):
        bayer_t, target_t, alpha_t = dataset[idx]
        bayer_np = bayer_t.unsqueeze(0).numpy().astype(np.float32)
        target_np = target_t.unsqueeze(0).numpy().astype(np.float32)
        alpha_np = alpha_t.unsqueeze(0).numpy().astype(np.float32)

        out_path = output_dir / f"calib_{idx:03d}.npz"
        np.savez_compressed(
            out_path,
            input_bayer=bayer_np,
            alpha_exposure=alpha_np,
            target_rgb=target_np,
        )
        saved_paths.append(out_path)

    print(f"[Calibration] Extracted {len(saved_paths)} patches from {source_label} -> {output_dir}")
    return saved_paths


class SIDCalibrationDataReader(CalibrationDataReader):
    """Feeds representative low-light Bayer raw patches for static INT8 calibration."""

    def __init__(
        self,
        num_samples: int = 30,
        height: int = 256,
        width: int = 256,
        calibration_dir: Optional[Path] = None,
    ):
        self.num_samples = num_samples
        self.height = height
        self.width = width
        self.current_idx = 0
        self.using_saved_patches = False
        self.data: List[Dict[str, np.ndarray]] = []

        if calibration_dir is not None and Path(calibration_dir).exists():
            npz_files = sorted(Path(calibration_dir).glob("*.npz"))[:num_samples]
            for npz_path in npz_files:
                with np.load(npz_path) as archive:
                    bayer = archive["input_bayer"].astype(np.float32)
                    alpha = archive["alpha_exposure"].astype(np.float32)
                    expected_bayer = (1, 4, height, width)
                    if bayer.shape != expected_bayer or alpha.shape != (1, 1):
                        raise ValueError(
                            f"Calibration patch {npz_path} has shape {(bayer.shape, alpha.shape)}, "
                            f"expected {(expected_bayer, (1, 1))}"
                        )
                    self.data.append({"input_bayer": bayer, "alpha_exposure": alpha})
            if self.data:
                self.using_saved_patches = True
                print(
                    f"[Calibration] Loaded {len(self.data)} saved patches from {calibration_dir}"
                )

        if not self.data:
            # Fallback: representative synthetic dark Bayer distributions
            np.random.seed(42)
            for _ in range(num_samples):
                clean = np.random.uniform(0.001, 0.03, size=(1, 4, height, width)).astype(np.float32)
                noise = np.random.normal(0, 0.005, size=clean.shape).astype(np.float32)
                alpha_val = float(np.random.choice([50.0, 100.0, 200.0, 300.0]))
                amplified = np.clip((clean + noise) * alpha_val, 0.0, 1.0).astype(np.float32)
                alpha_tensor = np.array([[alpha_val]], dtype=np.float32)

                self.data.append({
                    "input_bayer": amplified,
                    "alpha_exposure": alpha_tensor,
                })

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self.current_idx < len(self.data):
            batch = self.data[self.current_idx]
            self.current_idx += 1
            return batch
        return None

    def rewind(self):
        self.current_idx = 0


def audit_fp32_vs_int8(
    fp32_model_path: Path,
    int8_model_path: Path,
    calibration_dir: Optional[Path] = None,
    num_samples: int = 8,
    height: int = 256,
    width: int = 256,
) -> Dict[str, Any]:
    """Measures output agreement and CPU latency between FP32 and INT8 ONNX models."""
    fp32_sess = ort.InferenceSession(str(fp32_model_path), providers=["CPUExecutionProvider"])
    int8_sess = ort.InferenceSession(str(int8_model_path), providers=["CPUExecutionProvider"])

    reader = SIDCalibrationDataReader(
        num_samples=num_samples,
        height=height,
        width=width,
        calibration_dir=calibration_dir,
    )

    psnr_agreement: List[float] = []
    maes: List[float] = []
    max_diffs: List[float] = []
    fp32_latencies_ms: List[float] = []
    int8_latencies_ms: List[float] = []

    while True:
        batch = reader.get_next()
        if batch is None:
            break

        t0 = time.perf_counter()
        out_fp32 = fp32_sess.run(None, batch)[0]
        fp32_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        out_int8 = int8_sess.run(None, batch)[0]
        int8_latencies_ms.append((time.perf_counter() - t1) * 1000.0)

        diff = np.abs(out_fp32 - out_int8)
        mse = float(np.mean((out_fp32 - out_int8) ** 2))
        psnr_val = 100.0 if mse <= 1e-10 else float(20.0 * np.log10(1.0 / np.sqrt(mse)))
        psnr_agreement.append(psnr_val)
        maes.append(float(np.mean(diff)))
        max_diffs.append(float(np.max(diff)))

    audit = {
        "samples_audited": len(psnr_agreement),
        "agreement_psnr_db": float(np.mean(psnr_agreement)),
        "mae": float(np.mean(maes)),
        "max_abs_diff": float(np.max(max_diffs)),
        "fp32_cpu_ms": float(np.mean(fp32_latencies_ms)),
        "int8_cpu_ms": float(np.mean(int8_latencies_ms)),
    }
    print(
        f"[Quantization Audit] FP32 vs INT8 Agreement PSNR: {audit['agreement_psnr_db']:.2f} dB | "
        f"MAE: {audit['mae']:.5f} | CPU Latency: {audit['fp32_cpu_ms']:.1f} ms -> {audit['int8_cpu_ms']:.1f} ms"
    )
    return audit


def quantize_lumacam_onnx(
    input_model_path: Path,
    output_model_path: Path,
    use_static: bool = True,
    num_calibration_samples: int = 20,
    calibration_dir: Optional[Path] = None,
    run_audit: bool = True,
) -> Dict[str, Any]:
    if not input_model_path.exists():
        raise FileNotFoundError(f"Source FP32 model not found: {input_model_path}")

    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    fp32_size_mb = input_model_path.stat().st_size / (1024 * 1024)

    print(f"\n[Quantization] Starting INT8 Post-Training Quantization...")
    print(f"[Quantization] Input Model:  {input_model_path.name} ({fp32_size_mb:.2f} MB)")
    print(f"[Quantization] Output Model: {output_model_path.name}")

    t0 = time.perf_counter()

    if use_static:
        print(f"[Quantization] Mode: Static PTQ with {num_calibration_samples} representative calibration patches...")
        data_reader = SIDCalibrationDataReader(
            num_samples=num_calibration_samples,
            calibration_dir=calibration_dir,
        )
        names = [node.name for node in onnx.load(str(input_model_path)).graph.node]
        missing = [block for block in FLOAT_BLOCKS if not any(block in name for name in names)]
        if missing:
            raise ValueError(f"No {missing} nodes in {input_model_path}; was the generator renamed?")
        float_nodes = [name for name in names if any(block in name for block in FLOAT_BLOCKS)]
        quantize_static(
            model_input=str(input_model_path),
            model_output=str(output_model_path),
            calibration_data_reader=data_reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QInt8,
            weight_type=QuantType.QInt8,
            calibrate_method=CalibrationMethod.Percentile,
            extra_options={"CalibPercentile": CALIBRATION_PERCENTILE},
            nodes_to_exclude=float_nodes,
        )
    else:
        print("[Quantization] Mode: Dynamic INT8 PTQ (Weights to QInt8)...")
        quantize_dynamic(
            model_input=str(input_model_path),
            model_output=str(output_model_path),
            weight_type=QuantType.QInt8,
        )

    t1 = time.perf_counter()
    int8_size_mb = output_model_path.stat().st_size / (1024 * 1024)
    compression_ratio = (1.0 - (int8_size_mb / fp32_size_mb)) * 100.0

    print(f"[Quantization] Completed in {t1 - t0:.2f} seconds.")
    print("\n" + "=" * 65)
    print("             INT8 QUANTIZATION COMPRESSION AUDIT             ")
    print("=" * 65)
    print(f"Original FP32 Model Size:      {fp32_size_mb:.2f} MB")
    print(f"Quantized INT8 Model Size:     {int8_size_mb:.2f} MB")
    print(f"Memory Footprint Reduction:    {compression_ratio:.1f}%")
    print(f"Mobile Hardware Target:        Google Pixel 7 (Tensor G2 NPU/GPU)")
    print("=" * 65)

    # Sanity check: Run a test inference on the INT8 model
    session = ort.InferenceSession(str(output_model_path), providers=["CPUExecutionProvider"])
    dummy_bayer = np.random.uniform(0.0, 1.0, size=(1, 4, 256, 256)).astype(np.float32)
    dummy_alpha = np.array([[100.0]], dtype=np.float32)
    out = session.run(None, {"input_bayer": dummy_bayer, "alpha_exposure": dummy_alpha})[0]

    assert out.shape == (1, 3, 512, 512), f"Expected (1, 3, 512, 512), got {out.shape}"
    print(f"[Quantization Verification] INT8 inference sanity check PASSED. Output shape: {out.shape}")

    metrics: Dict[str, Any] = {
        "fp32_size_mb": fp32_size_mb,
        "int8_size_mb": int8_size_mb,
        "compression_percent": compression_ratio,
        "output_shape": list(out.shape),
    }
    if run_audit:
        metrics["audit"] = audit_fp32_vs_int8(
            input_model_path,
            output_model_path,
            calibration_dir=calibration_dir,
            num_samples=min(8, num_calibration_samples),
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="LumaCam INT8 Post-Training Quantizer")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_MODEL), help="Path to FP32 ONNX model")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_MODEL), help="Path to save INT8 model")
    parser.add_argument("--dynamic", action="store_true", help="Use dynamic quantization instead of static QDQ")
    parser.add_argument("--samples", type=int, default=20, help="Number of calibration samples")
    parser.add_argument(
        "--calibration-dir",
        type=str,
        default=str(DEFAULT_CALIBRATION_DIR),
        help="Directory containing saved calib_*.npz patches",
    )
    parser.add_argument(
        "--extract-calibration",
        action="store_true",
        help="Extract calibration .npz patches before quantizing",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Optional Sony SID dataset folder when extracting real calibration patches",
    )
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument("--no-audit", action="store_true", help="Skip FP32 vs INT8 output agreement audit")
    args = parser.parse_args()

    calib_dir = Path(args.calibration_dir) if args.calibration_dir else None
    if args.extract_calibration:
        extract_calibration_samples(
            output_dir=calib_dir or DEFAULT_CALIBRATION_DIR,
            num_samples=args.samples,
            data_root=Path(args.data_root) if args.data_root else None,
            split=args.split,
        )

    quantize_lumacam_onnx(
        Path(args.input),
        Path(args.output),
        use_static=not args.dynamic,
        num_calibration_samples=args.samples,
        calibration_dir=calib_dir,
        run_audit=not args.no_audit,
    )


if __name__ == "__main__":
    main()
