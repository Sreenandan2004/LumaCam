"""
Unit Tests for LumaCam INT8 Post-Training Quantization
======================================================
Verifies:
1. CalibrationDataReader yields correctly shaped dictionaries with expected keys.
2. CalibrationDataReader rewinds correctly.
3. Quantization pipeline generates smaller INT8 model and passes sanity check.
"""

from pathlib import Path
import pytest
import numpy as np
import onnx
from onnx import TensorProto, helper

from edge_opt.quantize_int8 import (
    SIDCalibrationDataReader,
    audit_fp32_vs_int8,
    extract_calibration_samples,
    quantize_lumacam_onnx,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FP32_MODEL = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator.onnx"


class TestCalibrationDataReader:
    def test_reader_yields_valid_batches(self):
        reader = SIDCalibrationDataReader(num_samples=3, height=64, width=64)
        batch = reader.get_next()
        assert batch is not None
        assert "input_bayer" in batch
        assert "alpha_exposure" in batch
        assert batch["input_bayer"].shape == (1, 4, 64, 64)
        assert batch["alpha_exposure"].shape == (1, 1)

    def test_reader_rewind(self):
        reader = SIDCalibrationDataReader(num_samples=2, height=32, width=32)
        _ = reader.get_next()
        _ = reader.get_next()
        assert reader.get_next() is None
        reader.rewind()
        assert reader.get_next() is not None

    def test_extract_and_load_calibration_npz(self, tmp_path):
        saved = extract_calibration_samples(
            output_dir=tmp_path,
            num_samples=3,
            patch_size=128,
            data_root=None,
        )
        assert len(saved) == 3
        assert all(p.exists() for p in saved)

        reader = SIDCalibrationDataReader(
            num_samples=3,
            height=64,
            width=64,
            calibration_dir=tmp_path,
        )
        assert reader.using_saved_patches is True
        batch = reader.get_next()
        assert batch is not None
        assert batch["input_bayer"].shape == (1, 4, 64, 64)
        assert batch["alpha_exposure"].shape == (1, 1)

    def test_extract_missing_data_root_fails_loudly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            extract_calibration_samples(
                output_dir=tmp_path,
                num_samples=2,
                patch_size=128,
                data_root=tmp_path / "nonexistent_sony",
            )


class TestQuantizationExecution:
    @pytest.mark.skipif(not FP32_MODEL.exists(), reason="FP32 ONNX model must exist")
    def test_quantize_creates_smaller_model_and_audits(self, tmp_path):
        calib_dir = tmp_path / "calib"
        extract_calibration_samples(output_dir=calib_dir, num_samples=2, patch_size=512, data_root=None)
        out_int8 = tmp_path / "lumacam_test_int8.onnx"
        res = quantize_lumacam_onnx(
            FP32_MODEL,
            out_int8,
            use_static=True,
            num_calibration_samples=2,
            calibration_dir=calib_dir,
            run_audit=True,
        )
        assert out_int8.exists()
        assert res["int8_size_mb"] < res["fp32_size_mb"]
        assert res["compression_percent"] > 50.0
        assert res["output_shape"] == [1, 3, 512, 512]
        assert "audit" in res
        assert res["audit"]["samples_audited"] == 2
        assert res["audit"]["agreement_psnr_db"] > 0.0
        assert res["audit"]["int8_cpu_ms"] > 0.0

        # The dark input must reach the network unrounded: enc1 reads it in FP32, later blocks are INT8
        nodes = {node.name: node for node in onnx.load(str(out_int8)).graph.node}
        enc1_convs = [n for name, n in nodes.items() if "/enc1/" in name and n.op_type == "Conv"]
        enc2_convs = [n for name, n in nodes.items() if "/enc2/" in name and n.op_type == "Conv"]
        assert enc1_convs and enc2_convs
        assert "input_bayer" in enc1_convs[0].input
        assert not any("quantized" in i.lower() for n in enc1_convs for i in n.input)
        assert all("DequantizeLinear_Output" in n.input[1] for n in enc2_convs)

    def test_renamed_first_block_fails_loudly(self, tmp_path):
        value = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [1])
        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"], name="/other/Relu")], "g", [value("x")], [value("y")]
        )
        model_path = tmp_path / "renamed.onnx"
        onnx.save(helper.make_model(graph), str(model_path))
        with pytest.raises(ValueError, match="/enc1/"):
            quantize_lumacam_onnx(model_path, tmp_path / "out.onnx", num_calibration_samples=1)
