"""
Unit Tests for LumaCam ONNX -> LiteRT (.tflite) Conversion Helpers
==================================================================
Verifies platform-independent logic on Windows, Linux, and macOS:
1. NCHW <-> NHWC layout conversions are exact inverses and validate dimensions.
2. Calibration batch loading reuses SIDCalibrationDataReader and transposes layout.
3. Representative dataset generator maps SavedModel signature keys properly.
4. Missing conversion dependencies fail loudly with actionable instructions.
5. Environment check returns expected diagnostic schema.
"""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from edge_opt.export_tflite import (
    INPUT_ALPHA_NAME,
    INPUT_BAYER_NAME,
    build_representative_dataset,
    check_litert_environment,
    convert_onnx_to_tflite,
    load_calibration_batches,
    nchw_to_nhwc,
    nhwc_to_nchw,
)
from edge_opt.quantize_int8 import extract_calibration_samples

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FP32_ONNX = PROJECT_ROOT / "edge_opt" / "models" / "lumacam_generator.onnx"


class TestLayoutTransforms:
    def test_nchw_nhwc_roundtrip(self):
        rng = np.random.default_rng(7)
        x = rng.random((1, 4, 16, 24), dtype=np.float32)
        y = nchw_to_nhwc(x)
        assert y.shape == (1, 16, 24, 4)
        assert y.flags["C_CONTIGUOUS"]
        z = nhwc_to_nchw(y)
        assert z.shape == x.shape
        np.testing.assert_array_equal(z, x)

    def test_rejects_non_4d_tensor(self):
        with pytest.raises(ValueError, match="4D NCHW"):
            nchw_to_nhwc(np.zeros((4, 16, 16), dtype=np.float32))
        with pytest.raises(ValueError, match="4D NHWC"):
            nhwc_to_nchw(np.zeros((1, 16), dtype=np.float32))


class TestCalibrationAndRepresentativeDataset:
    def test_load_calibration_batches_nhwc_and_nchw(self, tmp_path):
        extract_calibration_samples(
            output_dir=tmp_path,
            num_samples=2,
            patch_size=64,
            data_root=None,
        )
        nhwc_batches = load_calibration_batches(
            num_samples=2,
            height=32,
            width=32,
            calibration_dir=tmp_path,
            nhwc=True,
        )
        nchw_batches = load_calibration_batches(
            num_samples=2,
            height=32,
            width=32,
            calibration_dir=tmp_path,
            nhwc=False,
        )
        assert len(nhwc_batches) == 2
        assert nhwc_batches[0][INPUT_BAYER_NAME].shape == (1, 32, 32, 4)
        assert nhwc_batches[0][INPUT_ALPHA_NAME].shape == (1, 1)
        np.testing.assert_array_equal(
            nhwc_to_nchw(nhwc_batches[0][INPUT_BAYER_NAME]),
            nchw_batches[0][INPUT_BAYER_NAME],
        )

    def test_representative_dataset_maps_signature_keys(self):
        batches = [
            {
                INPUT_BAYER_NAME: np.ones((1, 8, 8, 4), dtype=np.float32),
                INPUT_ALPHA_NAME: np.array([[100.0]], dtype=np.float32),
            }
        ]
        gen_fn = build_representative_dataset(
            batches, input_names=["serving_bayer_input", "serving_alpha_input"]
        )
        yielded = list(gen_fn())
        assert len(yielded) == 1
        assert yielded[0]["serving_bayer_input"].shape == (1, 8, 8, 4)
        assert yielded[0]["serving_alpha_input"].shape == (1, 1)

    def test_representative_dataset_rejects_empty_batches(self):
        with pytest.raises(ValueError, match="empty"):
            build_representative_dataset([])


class TestEnvironmentChecks:
    def test_check_litert_environment_schema(self):
        status = check_litert_environment()
        for key in ("platform", "python", "packages", "missing", "ready"):
            assert key in status
        assert isinstance(status["ready"], bool)
        assert isinstance(status["missing"], list)

    def test_missing_deps_fail_loudly(self, tmp_path):
        fake_onnx = tmp_path / "model.onnx"
        fake_onnx.write_bytes(b"dummy")
        with patch(
            "edge_opt.export_tflite.check_litert_environment",
            return_value={
                "platform": "Windows",
                "python": "3.10.0",
                "packages": {"onnx2tf": False, "tensorflow": False},
                "missing": ["onnx2tf", "tensorflow"],
                "ready": False,
            },
        ):
            with pytest.raises(RuntimeError, match="onnx2tf"):
                convert_onnx_to_tflite(input_model_path=fake_onnx)

    def test_missing_input_model_fails_loudly(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            convert_onnx_to_tflite(input_model_path=tmp_path / "does_not_exist.onnx")
