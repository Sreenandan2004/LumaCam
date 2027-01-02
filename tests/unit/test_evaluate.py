"""
Unit Tests for LumaCam Evaluation Suite
=======================================
Verifies:
1. PSNR computation against known values and edge cases (identical tensors, zero MSE).
2. SSIM computation bounds in [0, 1].
3. Table formatting functions (Markdown, LaTeX, summary dictionary).
4. Full evaluate pipeline on DummySIDDataset with checkpoint loading.
"""

import math
from pathlib import Path
import pytest
import torch

from model.evaluate import (
    calculate_psnr,
    calculate_ssim,
    evaluate_onnx_model,
    format_tables,
    load_generator,
    run_benchmarks,
)
from model.networks.generator import ExposureConditionedAttentionUNet
from model.datasets.sid_dataset import DummySIDDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FP32_ONNX = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator.onnx"
INT8_ONNX = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator_int8.onnx"


class TestEvaluationMetrics:
    def test_psnr_identical_tensors(self):
        t = torch.rand((1, 3, 64, 64))
        psnr = calculate_psnr(t, t)
        assert psnr == 100.0

    def test_psnr_known_noise(self):
        # Target = zeros, Pred = constant error of 0.1 -> MSE = 0.01 -> PSNR = 20 dB
        target = torch.zeros((1, 3, 32, 32))
        pred = torch.full((1, 3, 32, 32), 0.1)
        psnr = calculate_psnr(pred, target)
        assert math.isclose(psnr, 20.0, rel_tol=1e-3)

    def test_ssim_identical_tensors(self):
        t = torch.rand((1, 3, 64, 64))
        ssim_val = calculate_ssim(t, t)
        assert ssim_val > 0.999

    def test_ssim_inverted_tensors(self):
        t = torch.ones((1, 3, 32, 32))
        inv = torch.zeros((1, 3, 32, 32))
        ssim_val = calculate_ssim(t, inv)
        assert 0.0 <= ssim_val <= 1.0

    def test_ssim_detects_lost_structure(self):
        # Blurring keeps the global mean and trend, so a whole-image formula scores this 0.76
        torch.manual_seed(0)
        t = torch.linspace(0, 1, 64).repeat(1, 3, 64, 1)
        noisy = t + 0.2 * torch.randn_like(t)
        blurred = torch.nn.functional.avg_pool2d(noisy, 9, stride=1, padding=4)
        assert calculate_ssim(noisy, blurred) < 0.5


class TestBenchmarkPipeline:
    def test_format_tables(self):
        dummy_results = {
            "raw_psnr": [10.0, 11.0],
            "raw_ssim": [0.2, 0.25],
            "lumacam_psnr": [25.0, 26.0],
            "lumacam_ssim": [0.8, 0.85],
            "lumacam_color_psnr": [25.5, 26.2],
            "lumacam_color_ssim": [0.82, 0.86],
            "latencies_ms": [20.0, 22.0],
        }
        md_table, latex_table, summary = format_tables(dummy_results, "TestGPU", has_color_science=True)
        assert "Quantitative Metric Comparison" in md_table
        assert "\\begin{table}" in latex_table
        assert summary["lumacam_psnr_mean"] == 25.5
        assert summary["throughput_fps"] > 0

    def test_run_benchmarks_end_to_end(self):
        generator = ExposureConditionedAttentionUNet(
            in_channels=4,
            out_channels=3,
            base_channels=16,
            cond_dim=1,
            use_pixel_shuffle=True,
        )
        generator.eval()
        dataset = DummySIDDataset(num_samples=2, patch_size=128, seed=42)
        device = torch.device("cpu")
        results = run_benchmarks(
            generator,
            dataset,
            device,
            num_samples=2,
            warmup_runs=1,
            enable_color_science=True,
            lpips_fn=lambda pred, gt: (pred - gt).abs().mean(),
        )
        assert len(results["lumacam_lpips"]) == 2
        md_table, _, summary = format_tables(results, "cpu")
        assert "LPIPS" in md_table and summary["lumacam_lpips_mean"] > 0
        assert len(results["lumacam_psnr"]) == 2
        assert len(results["latencies_ms"]) == 2
        assert len(results["lumacam_color_psnr"]) == 2
        assert all(lat > 0 for lat in results["latencies_ms"])

    def test_format_tables_includes_onnx_quantization_delta(self):
        dummy_results = {
            "raw_psnr": [10.0],
            "raw_ssim": [0.2],
            "lumacam_psnr": [25.0],
            "lumacam_ssim": [0.8],
            "lumacam_color_psnr": [25.5],
            "lumacam_color_ssim": [0.82],
            "latencies_ms": [20.0],
        }
        fp32_m = {"size_mb": 32.0, "psnr_mean": 25.0, "psnr_std": 0.1, "ssim_mean": 0.80, "ssim_std": 0.01, "latency_mean_ms": 40.0, "throughput_fps": 25.0}
        int8_m = {"size_mb": 8.0, "psnr_mean": 24.7, "psnr_std": 0.1, "ssim_mean": 0.79, "ssim_std": 0.01, "latency_mean_ms": 20.0, "throughput_fps": 50.0}
        md_table, latex_table, summary = format_tables(
            dummy_results,
            "TestGPU",
            has_color_science=True,
            onnx_fp32_metrics=fp32_m,
            onnx_int8_metrics=int8_m,
        )
        assert "LumaCam ONNX FP32" in md_table
        assert "LumaCam ONNX INT8" in md_table
        assert "LumaCam ONNX INT8" in latex_table
        assert math.isclose(summary["quantization_delta_psnr_db"], -0.3, abs_tol=1e-6)

    @pytest.mark.skipif(not (FP32_ONNX.exists() and INT8_ONNX.exists()), reason="ONNX artifacts must exist")
    def test_evaluate_onnx_model_runs_on_dataset(self):
        dataset = DummySIDDataset(num_samples=2, patch_size=512, seed=123)
        fp32_m = evaluate_onnx_model(FP32_ONNX, dataset, num_samples=2, warmup_runs=1)
        int8_m = evaluate_onnx_model(INT8_ONNX, dataset, num_samples=2, warmup_runs=1)
        assert fp32_m["latency_mean_ms"] > 0
        assert int8_m["latency_mean_ms"] > 0
        assert int8_m["size_mb"] < fp32_m["size_mb"]

    def test_load_generator_fails_loudly_on_incompatible_checkpoint(self, tmp_path):
        ckpt_path = tmp_path / "legacy_ckpt.pt"
        # Save state dict from base_channels=16 (incompatible with default base_channels=32)
        wrong_model = ExposureConditionedAttentionUNet(
            in_channels=4, out_channels=3, base_channels=16, cond_dim=1, use_pixel_shuffle=True
        )
        torch.save({"generator_state_dict": wrong_model.state_dict(), "epoch": 1}, ckpt_path)
        with pytest.raises(RuntimeError, match="incompatible"):
            load_generator(ckpt_path, torch.device("cpu"), allow_legacy=False)
