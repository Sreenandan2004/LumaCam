"""
LumaCam ONNX Runtime Edge Benchmark
===================================
Benchmarks the exported ONNX model (`lumacam_generator.onnx`) using ONNX Runtime.
Measures latency statistics (mean, median, P95) and throughput (FPS) across
available execution providers (CPU, CUDA, DirectML).
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator.onnx"
DEFAULT_INT8_MODEL = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator_int8.onnx"
TARGET_LATENCY_MS = 33.33  # 30 FPS real-time viewfinder target


def benchmark_onnx_model(
    model_path: Path,
    num_runs: int = 50,
    warmup_runs: int = 10,
    height: int = 256,
    width: int = 256,
    provider: Optional[str] = None,
) -> Dict[str, Any]:
    """Profiles an ONNX model's latency and throughput using ONNX Runtime.

    Args:
        model_path: Path to the ``.onnx`` model file.
        num_runs: Number of timed inference iterations.
        warmup_runs: Number of untimed warmup iterations before timing.
        height: Packed Bayer height (``H/2``).
        width: Packed Bayer width (``W/2``).
        provider: Optional single ONNX Runtime execution provider name. When ``None``,
            uses all available providers reported by ``ort.get_available_providers()``.

    Returns:
        Dictionary of latency statistics (mean, median, P95, min, max), FPS, and size.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX model not found: {model_path}")

    available = ort.get_available_providers()
    if provider is not None:
        if provider not in available:
            raise ValueError(f"Requested provider '{provider}' not available. Available: {available}")
        providers = [provider]
    else:
        providers = available

    session = ort.InferenceSession(str(model_path), providers=providers)
    active_providers = session.get_providers()

    size_mb = model_path.stat().st_size / (1024 * 1024)
    print(f"[ONNX Benchmark] Model: {model_path.name} ({size_mb:.2f} MB)")
    print(f"[ONNX Benchmark] Active Providers: {active_providers}")

    # Prepare dummy inputs matching contract: input_bayer: (1, 4, H, W), alpha_exposure: (1, 1)
    input_bayer = np.random.uniform(0.0, 1.0, size=(1, 4, height, width)).astype(np.float32)
    alpha_exposure = np.array([[100.0]], dtype=np.float32)
    inputs = {"input_bayer": input_bayer, "alpha_exposure": alpha_exposure}

    # Warmup
    print(f"[ONNX Benchmark] Running {warmup_runs} warmup iterations...")
    for _ in range(warmup_runs):
        _ = session.run(None, inputs)

    # Benchmark loop
    print(f"[ONNX Benchmark] Timing {num_runs} timed iterations...")
    latencies_ms: List[float] = []
    for _ in range(num_runs):
        t0 = time.perf_counter()
        _ = session.run(None, inputs)
        t1 = time.perf_counter()
        latencies_ms.append((t1 - t0) * 1000.0)

    mean_lat = float(np.mean(latencies_ms))
    median_lat = float(np.median(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    min_lat = float(np.min(latencies_ms))
    max_lat = float(np.max(latencies_ms))
    fps = 1000.0 / mean_lat if mean_lat > 0 else 0.0
    meets_30fps = mean_lat <= TARGET_LATENCY_MS

    print("\n" + "=" * 60)
    print("             ONNX RUNTIME BENCHMARK RESULTS                 ")
    print("=" * 60)
    print(f"Model File:          {model_path.name}")
    print(f"Model Size:          {size_mb:.2f} MB")
    print(f"Input Resolution:    {width*2}x{height*2} (Packed: {width}x{height}x4)")
    print(f"Execution Provider:  {active_providers[0]}")
    print(f"Mean Latency:        {mean_lat:.2f} ms (Target <= {TARGET_LATENCY_MS:.2f} ms: {'PASS' if meets_30fps else 'MISS'})")
    print(f"Median Latency:      {median_lat:.2f} ms")
    print(f"P95 Latency:         {p95_lat:.2f} ms")
    print(f"Min / Max Latency:   {min_lat:.2f} ms / {max_lat:.2f} ms")
    print(f"Throughput:          {fps:.1f} FPS")
    print("=" * 60)

    return {
        "model_name": model_path.name,
        "size_mb": size_mb,
        "mean_latency_ms": mean_lat,
        "median_latency_ms": median_lat,
        "p95_latency_ms": p95_lat,
        "min_latency_ms": min_lat,
        "max_latency_ms": max_lat,
        "fps": fps,
        "meets_30fps_target": meets_30fps,
        "provider": active_providers[0],
        "runs": num_runs,
        "warmup": warmup_runs,
    }


def main():
    parser = argparse.ArgumentParser(description="LumaCam ONNX Benchmark")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL), help="Path to ONNX model")
    parser.add_argument(
        "--compare",
        type=str,
        default=None,
        nargs="?",
        const=str(DEFAULT_INT8_MODEL),
        help="Optional second ONNX model (defaults to INT8 graph) to benchmark side-by-side",
    )
    parser.add_argument("--provider", type=str, default=None, help="Execution provider override")
    parser.add_argument("--runs", type=int, default=50, help="Number of timed runs")
    parser.add_argument("--warmup", type=int, default=10, help="Number of warmup runs")
    parser.add_argument("--json-out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    results = [
        benchmark_onnx_model(
            Path(args.model),
            num_runs=args.runs,
            warmup_runs=args.warmup,
            provider=args.provider,
        )
    ]
    if args.compare:
        results.append(
            benchmark_onnx_model(
                Path(args.compare),
                num_runs=args.runs,
                warmup_runs=args.warmup,
                provider=args.provider,
            )
        )
        base, other = results[0], results[1]
        speedup = base["mean_latency_ms"] / other["mean_latency_ms"] if other["mean_latency_ms"] > 0 else 0.0
        size_delta_pct = (1.0 - (other["size_mb"] / base["size_mb"])) * 100.0
        print(
            f"\n[Comparison] {other['model_name']} vs {base['model_name']}: "
            f"Size {size_delta_pct:+.1f}% smaller | Speedup {speedup:.2f}x"
        )

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Any = results[0] if len(results) == 1 else {"models": results}
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"[ONNX Benchmark] Saved JSON report -> {out_path}")


if __name__ == "__main__":
    main()
