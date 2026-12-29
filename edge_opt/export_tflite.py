"""
LumaCam ONNX -> LiteRT (.tflite) Converter & INT8 PTQ Pipeline
==============================================================
Converts the exported FP32 ONNX generator (`edge_opt/models/lumacam_generator.onnx`)
into LiteRT / TensorFlow Lite flatbuffers for Android GPU/NNAPI/NPU deployment:
  - FP32: `edge_opt/models/lumacam_fp32.tflite`
  - INT8: `edge_opt/models/lumacam_int8.tflite` (Post-Training Quantization via
    representative SID low-light calibration patches)

Background (Why NCHW -> NHWC matters for mobile edge runtimes):
- PyTorch and ONNX Runtime use NCHW layout: (1, 4, H/2, W/2) -> (1, 3, H, W).
- LiteRT (TFLite) and Android GPU/NNAPI delegates optimize for NHWC layout:
  (1, H/2, W/2, 4) -> (1, H, W, 3). `onnx2tf` inserts the transpose mapping during
  SavedModel generation so convolutions run natively on mobile hardware.
- Platform note: `ai-edge-litert` / `onnx2tf` require Linux/macOS (no Windows wheel
  for `ai-edge-litert`). Run this script on Google Colab, Kaggle, or WSL2 Ubuntu.
  On Windows, use `edge_opt/quantize_int8.py` for ONNX QDQ INT8 and ONNX Runtime Android.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from edge_opt.quantize_int8 import (
    DEFAULT_CALIBRATION_DIR,
    DEFAULT_INPUT_MODEL,
    SIDCalibrationDataReader,
)

DEFAULT_FP32_TFLITE = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_fp32.tflite"
DEFAULT_INT8_TFLITE = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_int8.tflite"

# Cross-team contract tensor names (see docs/api_specifications.md).
INPUT_BAYER_NAME = "input_bayer"
INPUT_ALPHA_NAME = "alpha_exposure"
OUTPUT_RGB_NAME = "enhanced_rgb"


def nchw_to_nhwc(tensor: np.ndarray) -> np.ndarray:
    """Converts a 4D image tensor from NCHW ``(B, C, H, W)`` to NHWC ``(B, H, W, C)``.

    Args:
        tensor: 4D NumPy array in NCHW layout.

    Returns:
        Contiguous float32 array in NHWC layout.
    """
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D NCHW tensor, got shape {tensor.shape}")
    return np.ascontiguousarray(np.transpose(tensor, (0, 2, 3, 1)))


def nhwc_to_nchw(tensor: np.ndarray) -> np.ndarray:
    """Converts a 4D image tensor from NHWC ``(B, H, W, C)`` to NCHW ``(B, C, H, W)``.

    Args:
        tensor: 4D NumPy array in NHWC layout.

    Returns:
        Contiguous float32 array in NCHW layout.
    """
    if tensor.ndim != 4:
        raise ValueError(f"Expected 4D NHWC tensor, got shape {tensor.shape}")
    return np.ascontiguousarray(np.transpose(tensor, (0, 3, 1, 2)))


def check_litert_environment() -> Dict[str, Any]:
    """Probes installed conversion/runtime packages without importing heavy frameworks.

    Returns:
        Dictionary describing platform, available packages, and missing requirements.
    """
    packages = {
        "onnx2tf": importlib.util.find_spec("onnx2tf") is not None,
        "tensorflow": importlib.util.find_spec("tensorflow") is not None,
        "ai_edge_litert": importlib.util.find_spec("ai_edge_litert") is not None,
        "sng4onnx": importlib.util.find_spec("sng4onnx") is not None,
    }
    missing = [pkg for pkg in ("onnx2tf", "tensorflow") if not packages[pkg]]
    return {
        "platform": platform.system(),
        "python": platform.python_version(),
        "packages": packages,
        "missing": missing,
        "ready": len(missing) == 0,
    }


def _require_conversion_deps() -> Tuple[Any, Any]:
    """Imports ``onnx2tf`` and ``tensorflow``, failing fast with actionable instructions."""
    status = check_litert_environment()
    if not status["ready"]:
        missing_str = ", ".join(status["missing"])
        hint = (
            "LiteRT (.tflite) conversion requires Linux/macOS (Google Colab, Kaggle, or WSL2).\n"
            "Install dependencies in that environment with:\n"
            "  pip install onnx2tf tensorflow ai-edge-litert sng4onnx onnxsim\n"
            "Then run:\n"
            "  python edge_opt/export_tflite.py --input edge_opt/models/lumacam_generator.onnx\n"
            "Alternatively, ship `edge_opt/models/lumacam_generator_int8.onnx` directly via "
            "ONNX Runtime Android (no TF conversion required)."
        )
        raise RuntimeError(
            f"Missing required LiteRT conversion package(s) on {status['platform']}: "
            f"{missing_str}.\n{hint}"
        )

    import onnx2tf  # type: ignore[import-not-found]
    import tensorflow as tf  # type: ignore[import-not-found]

    return onnx2tf, tf


def load_calibration_batches(
    num_samples: int = 30,
    height: int = 256,
    width: int = 256,
    calibration_dir: Optional[Path] = DEFAULT_CALIBRATION_DIR,
    nhwc: bool = True,
) -> List[Dict[str, np.ndarray]]:
    """Loads representative calibration patches reusing ``SIDCalibrationDataReader``.

    Args:
        num_samples: Maximum number of calibration samples to load.
        height: Packed Bayer height (``H/2``).
        width: Packed Bayer width (``W/2``).
        calibration_dir: Directory containing ``calib_*.npz`` patches.
        nhwc: If True, transposes ``input_bayer`` from ``(1, 4, H, W)`` to ``(1, H, W, 4)``.

    Returns:
        List of input dicts ready for TFLite/LiteRT calibration or parity auditing.
    """
    reader = SIDCalibrationDataReader(
        num_samples=num_samples,
        height=height,
        width=width,
        calibration_dir=calibration_dir,
    )
    batches: List[Dict[str, np.ndarray]] = []
    while True:
        batch = reader.get_next()
        if batch is None:
            break
        bayer = batch[INPUT_BAYER_NAME].astype(np.float32)
        alpha = batch[INPUT_ALPHA_NAME].astype(np.float32)
        if nhwc:
            bayer = nchw_to_nhwc(bayer)
        batches.append({INPUT_BAYER_NAME: bayer, INPUT_ALPHA_NAME: alpha})
    return batches


def build_representative_dataset(
    batches: List[Dict[str, np.ndarray]],
    input_names: Optional[List[str]] = None,
) -> Callable[[], Iterator[Dict[str, np.ndarray]]]:
    """Creates a TFLite ``representative_dataset`` callable matching signature input keys.

    Args:
        batches: Calibration dictionaries containing ``input_bayer`` and ``alpha_exposure``.
        input_names: Optional ordered list of SavedModel signature input names.

    Returns:
        Zero-argument generator factory accepted by ``TFLiteConverter.representative_dataset``.
    """
    if not batches:
        raise ValueError("Calibration batches list is empty; cannot calibrate INT8 TFLite.")

    def _generator() -> Iterator[Dict[str, np.ndarray]]:
        for batch in batches:
            if input_names is None:
                yield dict(batch)
                continue
            mapped: Dict[str, np.ndarray] = {}
            for name in input_names:
                lower = name.lower()
                if name in batch:
                    mapped[name] = batch[name]
                elif "bayer" in lower:
                    mapped[name] = batch[INPUT_BAYER_NAME]
                elif "alpha" in lower:
                    mapped[name] = batch[INPUT_ALPHA_NAME]
                else:
                    raise KeyError(
                        f"Cannot map SavedModel signature input '{name}' to calibration keys "
                        f"{list(batch.keys())}."
                    )
            yield mapped

    return _generator


def _load_tflite_interpreter(model_path: Path) -> Any:
    """Loads a LiteRT/TFLite interpreter from ``ai_edge_litert`` or ``tensorflow.lite``."""
    if importlib.util.find_spec("ai_edge_litert") is not None:
        from ai_edge_litert.interpreter import Interpreter  # type: ignore[import-not-found]
    elif importlib.util.find_spec("tensorflow") is not None:
        import tensorflow as tf  # type: ignore[import-not-found]

        Interpreter = tf.lite.Interpreter
    else:
        raise RuntimeError(
            "Neither 'ai_edge_litert' nor 'tensorflow' is installed; cannot run TFLite parity audit."
        )
    interpreter = Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    return interpreter


def _match_interpreter_inputs(
    interpreter: Any,
    batch_nchw: Dict[str, np.ndarray],
) -> None:
    """Sets interpreter input tensors, adapting NCHW->NHWC and quantized dtypes when needed."""
    for detail in interpreter.get_input_details():
        name = detail["name"].lower()
        shape = tuple(int(d) for d in detail["shape"])
        dtype = detail["dtype"]

        if "bayer" in name or len(shape) == 4:
            tensor = batch_nchw[INPUT_BAYER_NAME]
            if shape == (1, tensor.shape[2], tensor.shape[3], tensor.shape[1]):
                tensor = nchw_to_nhwc(tensor)
            elif shape != tensor.shape:
                raise ValueError(
                    f"TFLite input '{detail['name']}' shape {shape} does not match "
                    f"input_bayer NCHW {tensor.shape} or NHWC."
                )
        elif "alpha" in name or len(shape) == 2:
            tensor = batch_nchw[INPUT_ALPHA_NAME]
            if shape != tensor.shape:
                raise ValueError(
                    f"TFLite input '{detail['name']}' shape {shape} does not match "
                    f"alpha_exposure {tensor.shape}."
                )
        else:
            raise KeyError(f"Unrecognized TFLite input tensor: {detail['name']} {shape}")

        if dtype in (np.int8, np.uint8):
            scale, zero_point = detail.get("quantization", (0.0, 0))
            if scale == 0.0:
                raise ValueError(f"Quantized input '{detail['name']}' has invalid scale=0.0")
            info = np.iinfo(dtype)
            tensor = np.clip(np.round(tensor / scale + zero_point), info.min, info.max).astype(dtype)
        else:
            tensor = tensor.astype(dtype)

        interpreter.set_tensor(detail["index"], tensor)


def audit_onnx_vs_tflite(
    onnx_model_path: Path,
    tflite_model_path: Path,
    calibration_dir: Optional[Path] = DEFAULT_CALIBRATION_DIR,
    num_samples: int = 8,
    height: int = 256,
    width: int = 256,
) -> Dict[str, Any]:
    """Compares ONNX FP32 vs LiteRT/TFLite output agreement (PSNR, MAE, latency).

    Returns:
        Dictionary with ``agreement_psnr_db``, ``mae``, ``max_abs_diff``,
        ``onnx_cpu_ms``, and ``tflite_cpu_ms``.
    """
    onnx_sess = ort.InferenceSession(str(onnx_model_path), providers=["CPUExecutionProvider"])
    interpreter = _load_tflite_interpreter(tflite_model_path)
    out_detail = interpreter.get_output_details()[0]

    batches_nchw = load_calibration_batches(
        num_samples=num_samples,
        height=height,
        width=width,
        calibration_dir=calibration_dir,
        nhwc=False,
    )

    psnrs: List[float] = []
    maes: List[float] = []
    max_diffs: List[float] = []
    onnx_ms: List[float] = []
    tflite_ms: List[float] = []

    for batch in batches_nchw:
        t0 = time.perf_counter()
        ref = onnx_sess.run(None, batch)[0]  # (1, 3, H, W)
        onnx_ms.append((time.perf_counter() - t0) * 1000.0)

        _match_interpreter_inputs(interpreter, batch)
        t1 = time.perf_counter()
        interpreter.invoke()
        out = interpreter.get_tensor(out_detail["index"])
        tflite_ms.append((time.perf_counter() - t1) * 1000.0)

        if out_detail["dtype"] in (np.int8, np.uint8):
            scale, zero_point = out_detail.get("quantization", (0.0, 0))
            out = (out.astype(np.float32) - zero_point) * scale
        else:
            out = out.astype(np.float32)

        if out.shape == (ref.shape[0], ref.shape[2], ref.shape[3], ref.shape[1]):
            out = nhwc_to_nchw(out)
        if out.shape != ref.shape:
            raise ValueError(f"Output shape mismatch: ONNX {ref.shape} vs TFLite {out.shape}")

        diff = np.abs(ref - out)
        mse = float(np.mean((ref - out) ** 2))
        psnr_val = 100.0 if mse <= 1e-10 else float(20.0 * np.log10(1.0 / np.sqrt(mse)))
        psnrs.append(psnr_val)
        maes.append(float(np.mean(diff)))
        max_diffs.append(float(np.max(diff)))

    audit = {
        "tflite_model": tflite_model_path.name,
        "samples_audited": len(psnrs),
        "agreement_psnr_db": float(np.mean(psnrs)),
        "mae": float(np.mean(maes)),
        "max_abs_diff": float(np.max(max_diffs)),
        "onnx_cpu_ms": float(np.mean(onnx_ms)),
        "tflite_cpu_ms": float(np.mean(tflite_ms)),
    }
    print(
        f"[LiteRT Audit] {tflite_model_path.name}: PSNR vs ONNX FP32 = "
        f"{audit['agreement_psnr_db']:.2f} dB | MAE = {audit['mae']:.5f} | "
        f"CPU = {audit['tflite_cpu_ms']:.1f} ms (ONNX: {audit['onnx_cpu_ms']:.1f} ms)"
    )
    return audit


def convert_onnx_to_tflite(
    input_model_path: Path = DEFAULT_INPUT_MODEL,
    fp32_output_path: Path = DEFAULT_FP32_TFLITE,
    int8_output_path: Path = DEFAULT_INT8_TFLITE,
    calibration_dir: Optional[Path] = DEFAULT_CALIBRATION_DIR,
    num_calibration_samples: int = 30,
    int8_io: bool = False,
    run_audit: bool = True,
    keep_saved_model: Optional[Path] = None,
) -> Dict[str, Any]:
    """Converts FP32 ONNX -> SavedModel -> FP32 & INT8 LiteRT (.tflite) flatbuffers.

    Args:
        input_model_path: Path to source FP32 ONNX model.
        fp32_output_path: Output path for FP32 ``.tflite`` model.
        int8_output_path: Output path for INT8 PTQ ``.tflite`` model.
        calibration_dir: Folder with ``calib_*.npz`` representative patches.
        num_calibration_samples: Number of calibration patches to use for INT8 PTQ.
        int8_io: If True, sets TFLite INT8 model input/output tensors to ``tf.int8``
            (strict NPU/EdgeTPU delegates). Default False keeps float32 I/O for easier
            Android integration with raw exposure ratios ``alpha_exposure`` in [100, 300].
        run_audit: Whether to run ONNX-vs-TFLite numerical parity audit after export.
        keep_saved_model: Optional directory to retain the intermediate TF SavedModel.

    Returns:
        Summary dictionary with model sizes, compression percentage, and parity audits.
    """
    input_model_path = Path(input_model_path)
    if not input_model_path.exists():
        raise FileNotFoundError(f"Source FP32 ONNX model not found: {input_model_path}")

    onnx2tf, tf = _require_conversion_deps()

    fp32_output_path = Path(fp32_output_path)
    int8_output_path = Path(int8_output_path)
    fp32_output_path.parent.mkdir(parents=True, exist_ok=True)
    int8_output_path.parent.mkdir(parents=True, exist_ok=True)

    onnx_size_mb = input_model_path.stat().st_size / (1024 * 1024)
    print(f"\n[LiteRT Export] Source ONNX: {input_model_path} ({onnx_size_mb:.2f} MB)")

    temp_dir: Optional[Path] = None
    try:
        if keep_saved_model is not None:
            saved_model_dir = Path(keep_saved_model)
            saved_model_dir.mkdir(parents=True, exist_ok=True)
        else:
            temp_dir = Path(tempfile.mkdtemp(prefix="lumacam_savedmodel_"))
            saved_model_dir = temp_dir

        print(f"[LiteRT Export] Step 1/3: Converting ONNX -> TF SavedModel (NHWC) via onnx2tf...")
        t0 = time.perf_counter()
        onnx2tf.convert(
            input_onnx_file_path=str(input_model_path),
            output_folder_path=str(saved_model_dir),
            output_signaturedefs=True,
            non_verbose=True,
        )
        print(f"[LiteRT Export] SavedModel created in {time.perf_counter() - t0:.2f}s")

        # 2. Export FP32 .tflite
        print(f"[LiteRT Export] Step 2/3: Exporting FP32 LiteRT -> {fp32_output_path.name}...")
        fp32_converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        fp32_tflite = fp32_converter.convert()
        fp32_output_path.write_bytes(fp32_tflite)
        fp32_size_mb = fp32_output_path.stat().st_size / (1024 * 1024)

        # 3. Export INT8 PTQ .tflite
        print(
            f"[LiteRT Export] Step 3/3: Exporting INT8 PTQ LiteRT -> {int8_output_path.name} "
            f"({num_calibration_samples} patches, int8_io={int8_io})..."
        )
        loaded = tf.saved_model.load(str(saved_model_dir))
        sig_key = "serving_default" if "serving_default" in loaded.signatures else next(iter(loaded.signatures))
        sig_inputs = list(loaded.signatures[sig_key].structured_input_signature[1].keys())

        calib_batches = load_calibration_batches(
            num_samples=num_calibration_samples,
            calibration_dir=calibration_dir,
            nhwc=True,
        )
        int8_converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
        int8_converter.optimizations = [tf.lite.Optimize.DEFAULT]
        int8_converter.representative_dataset = build_representative_dataset(
            calib_batches, input_names=sig_inputs
        )
        int8_converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        if int8_io:
            int8_converter.inference_input_type = tf.int8
            int8_converter.inference_output_type = tf.int8
        else:
            int8_converter.inference_input_type = tf.float32
            int8_converter.inference_output_type = tf.float32

        int8_tflite = int8_converter.convert()
        int8_output_path.write_bytes(int8_tflite)
        int8_size_mb = int8_output_path.stat().st_size / (1024 * 1024)
        compression_pct = (1.0 - (int8_size_mb / fp32_size_mb)) * 100.0

        print("\n" + "=" * 65)
        print("              LITERT (.TFLITE) CONVERSION AUDIT              ")
        print("=" * 65)
        print(f"Source ONNX FP32:          {onnx_size_mb:.2f} MB")
        print(f"Exported LiteRT FP32:      {fp32_size_mb:.2f} MB ({fp32_output_path.name})")
        print(f"Exported LiteRT INT8:      {int8_size_mb:.2f} MB ({int8_output_path.name})")
        print(f"INT8 Size Reduction:       {compression_pct:.1f}% vs LiteRT FP32")
        print("=" * 65)

        summary: Dict[str, Any] = {
            "onnx_size_mb": onnx_size_mb,
            "fp32_tflite_path": str(fp32_output_path),
            "fp32_size_mb": fp32_size_mb,
            "int8_tflite_path": str(int8_output_path),
            "int8_size_mb": int8_size_mb,
            "compression_percent": compression_pct,
            "int8_io": int8_io,
            "calibration_samples": len(calib_batches),
        }
        if run_audit:
            audit_n = min(8, len(calib_batches))
            summary["fp32_audit"] = audit_onnx_vs_tflite(
                input_model_path,
                fp32_output_path,
                calibration_dir=calibration_dir,
                num_samples=audit_n,
            )
            summary["int8_audit"] = audit_onnx_vs_tflite(
                input_model_path,
                int8_output_path,
                calibration_dir=calibration_dir,
                num_samples=audit_n,
            )
        return summary
    finally:
        if temp_dir is not None and temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="LumaCam ONNX -> LiteRT (.tflite) Converter")
    parser.add_argument("--input", type=str, default=str(DEFAULT_INPUT_MODEL), help="Source FP32 ONNX model")
    parser.add_argument("--fp32-out", type=str, default=str(DEFAULT_FP32_TFLITE), help="Output FP32 .tflite path")
    parser.add_argument("--int8-out", type=str, default=str(DEFAULT_INT8_TFLITE), help="Output INT8 .tflite path")
    parser.add_argument(
        "--calibration-dir",
        type=str,
        default=str(DEFAULT_CALIBRATION_DIR),
        help="Directory containing saved calib_*.npz patches",
    )
    parser.add_argument("--samples", type=int, default=30, help="Number of calibration patches for INT8 PTQ")
    parser.add_argument(
        "--int8-io",
        action="store_true",
        help="Force INT8 input/output tensors (default keeps float32 I/O for easier Android integration)",
    )
    parser.add_argument("--no-audit", action="store_true", help="Skip ONNX vs TFLite parity audit")
    parser.add_argument("--keep-saved-model", type=str, default=None, help="Keep intermediate TF SavedModel directory")
    parser.add_argument("--json-out", type=str, default=None, help="Optional path to save conversion summary JSON")
    parser.add_argument("--check-env", action="store_true", help="Check installed LiteRT dependencies and exit")
    args = parser.parse_args()

    if args.check_env:
        status = check_litert_environment()
        print(json.dumps(status, indent=2))
        sys.exit(0 if status["ready"] else 1)

    summary = convert_onnx_to_tflite(
        input_model_path=Path(args.input),
        fp32_output_path=Path(args.fp32_out),
        int8_output_path=Path(args.int8_out),
        calibration_dir=Path(args.calibration_dir) if args.calibration_dir else None,
        num_calibration_samples=args.samples,
        int8_io=args.int8_io,
        run_audit=not args.no_audit,
        keep_saved_model=Path(args.keep_saved_model) if args.keep_saved_model else None,
    )
    if args.json_out:
        out_json = Path(args.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[LiteRT Export] Saved summary -> {out_json}")


if __name__ == "__main__":
    main()
