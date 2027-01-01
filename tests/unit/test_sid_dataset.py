"""
SID Dataset Loader Regression Tests
===================================
Covers the loader fixes recorded in CHANGELOG.md:
1. Official list files ('... ISO200 F8') parse without crashing; exposure comes from filenames.
2. `data_root` means the 'Sony/' folder in both list-file and directory-scan modes.
3. `split=` enforces the official SID scene-ID split (0 = train, 1 = test, 2 = val).
4. Amplified Bayer inputs are clipped to AMPLIFIED_INPUT_CEILING (1.0), as in Chen et al.

Pair discovery never opens the raw files, so empty placeholder .ARW files are sufficient here.
"""

import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from unittest import mock

import torch

from model.datasets.raw_processing import AMPLIFIED_INPUT_CEILING, apply_exposure_amplification
from model.datasets.sid_dataset import DummySIDDataset, SIDSonyDataset, _parse_exposure_time, spread_pairs

# (short, long) filename pairs: two train scenes, one test scene, one val scene
_PAIRS = [
    ("00001_00_0.1s.ARW", "00001_00_10s.ARW"),
    ("00002_00_0.04s.ARW", "00002_00_10s.ARW"),
    ("10003_00_0.1s.ARW", "10003_00_10s.ARW"),
    ("20004_00_0.033s.ARW", "20004_00_10s.ARW"),
]


class _FakeSonyTree(unittest.TestCase):
    """Creates <tmp>/Sony/{short,long}/ with placeholder raw files and an official-style list."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.sony = self.root / "Sony"
        (self.sony / "short").mkdir(parents=True)
        (self.sony / "long").mkdir(parents=True)
        lines = []
        for short, long in _PAIRS:
            (self.sony / "short" / short).touch()
            (self.sony / "long" / long).touch()
            lines.append(f"./Sony/short/{short} ./Sony/long/{long} ISO200 F8")
        self.list_file = self.root / "Sony_all_list.txt"
        self.list_file.write_text("\n".join(lines) + "\n")

    def tearDown(self):
        self._tmp.cleanup()


class TestListFileParsing(_FakeSonyTree):
    def test_official_list_with_iso_and_aperture_columns(self):
        """'ISO200 F8' columns must not be parsed as exposure times (previously a ValueError)."""
        dataset = SIDSonyDataset(self.sony, list_file=self.list_file)
        self.assertEqual(len(dataset), len(_PAIRS))
        short_p, long_p, short_exp, long_exp = dataset.file_pairs[0]
        self.assertEqual((short_exp, long_exp), (0.1, 10.0))

    def test_list_paths_resolve_against_sony_folder(self):
        """'./Sony/short/x.ARW' resolves to '<data_root>/short/x.ARW', not '<data_root>/Sony/short/...'."""
        dataset = SIDSonyDataset(self.sony, list_file=self.list_file)
        for short_p, long_p, _, _ in dataset.file_pairs:
            self.assertTrue(short_p.is_file(), short_p)
            self.assertTrue(long_p.is_file(), long_p)

    def test_missing_list_file_fails_loudly(self):
        with self.assertRaises(FileNotFoundError):
            SIDSonyDataset(self.sony, list_file=self.root / "does_not_exist.txt")


class TestOfficialSplit(_FakeSonyTree):
    def test_directory_scan_split_has_no_overlap(self):
        """Train/val/test scene IDs must be disjoint (previously val was a subset of train)."""
        splits = {
            name: {pair[0].name for pair in SIDSonyDataset(self.sony, split=name).file_pairs}
            for name in ("train", "val", "test")
        }
        self.assertEqual(splits["train"], {"00001_00_0.1s.ARW", "00002_00_0.04s.ARW"})
        self.assertEqual(splits["test"], {"10003_00_0.1s.ARW"})
        self.assertEqual(splits["val"], {"20004_00_0.033s.ARW"})

    def test_split_applies_to_list_files_too(self):
        dataset = SIDSonyDataset(self.sony, list_file=self.list_file, split="test")
        self.assertEqual([p[0].name for p in dataset.file_pairs], ["10003_00_0.1s.ARW"])

    def test_unknown_split_rejected(self):
        with self.assertRaises(ValueError):
            SIDSonyDataset(self.sony, split="training")

    def test_wrong_data_root_fails_loudly(self):
        """Pointing data_root at the parent of 'Sony/' finds nothing and must raise, not train on 0 pairs."""
        with self.assertRaises(ValueError):
            SIDSonyDataset(self.root, split="train")


class TestScenePairing(_FakeSonyTree):
    def test_all_short_frames_of_a_scene_are_paired(self):
        """Frames _01, _02... share the scene's single _00 long exposure (previously dropped: 85% of SID)."""
        for name in ("00001_01_0.1s.ARW", "00001_02_0.04s.ARW"):
            (self.sony / "short" / name).touch()
        pairs = SIDSonyDataset(self.sony, split="train").file_pairs
        self.assertEqual(
            [(short.name, long.name) for short, long, _, _ in pairs],
            [
                ("00001_00_0.1s.ARW", "00001_00_10s.ARW"),
                ("00001_01_0.1s.ARW", "00001_00_10s.ARW"),
                ("00001_02_0.04s.ARW", "00001_00_10s.ARW"),
                ("00002_00_0.04s.ARW", "00002_00_10s.ARW"),
            ],
        )

    def test_short_frame_without_long_exposure_fails_loudly(self):
        (self.sony / "short" / "00005_00_0.1s.ARW").touch()
        with self.assertRaises(ValueError):
            SIDSonyDataset(self.sony, split="train")


class TestSpreadPairs(unittest.TestCase):
    def test_samples_cover_the_whole_list(self):
        self.assertEqual(spread_pairs(list(range(100)), 4), [0, 25, 50, 75])

    def test_asking_for_more_than_available_returns_all_once(self):
        self.assertEqual(spread_pairs([1, 2, 3], 10), [1, 2, 3])


class TestExposureParsing(unittest.TestCase):
    def test_parses_fractional_and_integer_exposures(self):
        self.assertEqual(_parse_exposure_time("00001_00_0.1s.ARW"), 0.1)
        self.assertEqual(_parse_exposure_time("10003_00_10s.ARW"), 10.0)

    def test_unparseable_name_raises(self):
        """A silent 1.0 default would corrupt the amplification ratio."""
        with self.assertRaises(ValueError):
            _parse_exposure_time("ISO200")


class TestInputClipping(unittest.TestCase):
    def test_dummy_dataset_inputs_are_clipped(self):
        bayer_in, _, _ = DummySIDDataset(num_samples=2, patch_size=64)[0]
        self.assertLessEqual(float(bayer_in.max()), AMPLIFIED_INPUT_CEILING)

    def test_apply_exposure_amplification_clamps_and_broadcasts(self):
        packed = torch.full((2, 4, 8, 8), 0.004)
        ratio = torch.tensor([[100.0], [300.0]])  # (B, 1): previously broadcast against (H, W)
        out = apply_exposure_amplification(packed, ratio)
        self.assertEqual(out.shape, (2, 4, 8, 8))
        self.assertAlmostEqual(float(out[0].max()), 0.4, places=5)
        self.assertEqual(float(out[1].max()), AMPLIFIED_INPUT_CEILING)  # 1.2 clipped to 1.0

    def test_apply_exposure_amplification_unclamped(self):
        out = apply_exposure_amplification(torch.full((1, 4, 2, 2), 0.01), 300.0, max_value=None)
        self.assertAlmostEqual(float(out.max()), 3.0, places=5)


class TestDiskCache(_FakeSonyTree):
    def test_cache_dir_serves_npy_without_rawpy(self):
        import numpy as np

        cache_dir = self.root / "sid_cache"
        dataset = SIDSonyDataset(self.sony, split="train", patch_size=64, is_train=False, cache_dir=cache_dir)
        self.assertTrue((cache_dir / "short").is_dir())
        self.assertTrue((cache_dir / "long").is_dir())

        short_p, long_p, _, _ = dataset.file_pairs[0]
        np.save(cache_dir / "short" / f"{short_p.stem}.npy", np.full((128, 128), 600, dtype=np.uint16))
        np.save(cache_dir / "long" / f"{long_p.stem}.npy", np.full((128, 128, 3), 128, dtype=np.uint8))

        bayer_in, target_rgb, alpha = dataset[0]
        self.assertEqual(bayer_in.shape, (4, 32, 32))
        self.assertEqual(target_rgb.shape, (3, 64, 64))
        self.assertAlmostEqual(float(alpha.item()), 100.0, places=4)

    def test_cached_patch_values_match_source_frame(self):
        """Cropping before the float conversion must return exactly the centre patch."""
        import numpy as np

        cache_dir = self.root / "sid_cache"
        dataset = SIDSonyDataset(self.sony, split="train", patch_size=64, is_train=False, cache_dir=cache_dir)
        short_p, long_p, _, _ = dataset.file_pairs[0]
        rng = np.random.default_rng(0)
        short = rng.integers(512, 700, (128, 128), dtype=np.uint16)
        long = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
        np.save(cache_dir / "short" / f"{short_p.stem}.npy", short)
        np.save(cache_dir / "long" / f"{long_p.stem}.npy", long)

        self.assertIsInstance(dataset._read_short_raw(short_p), np.memmap)  # not read whole
        self.assertIsInstance(dataset._read_long_srgb(long_p), np.memmap)
        bayer_in, target_rgb, _ = dataset[0]
        expected_red = np.minimum((short[32:96:2, 32:96:2] - 512.0) / (16383.0 - 512.0) * 100.0, 1.0)
        np.testing.assert_allclose(bayer_in[0].numpy(), expected_red, rtol=1e-5)
        np.testing.assert_allclose(
            target_rgb.numpy(), long[32:96, 32:96].transpose(2, 0, 1) / 255.0, rtol=1e-5
        )

    def test_low_disk_space_keeps_long_frames_and_skips_short(self):
        """A full disk must slow training down, not crash it."""
        import numpy as np

        cache_dir = self.root / "sid_cache"
        dataset = SIDSonyDataset(self.sony, split="train", cache_dir=cache_dir)
        short_npy, long_npy = cache_dir / "short" / "a.npy", cache_dir / "long" / "a.npy"
        usage = namedtuple("usage", "total used free")
        frame = np.zeros((4, 4), dtype=np.uint8)

        for free_gb, short_cached, long_cached in ((1, False, False), (5, False, True), (50, True, True)):
            with mock.patch("shutil.disk_usage", return_value=usage(0, 0, free_gb * 1e9)):
                dataset._atomic_save_npy(short_npy, frame)
                dataset._atomic_save_npy(long_npy, frame)
            self.assertEqual((short_npy.exists(), long_npy.exists()), (short_cached, long_cached), free_gb)


if __name__ == "__main__":
    unittest.main()
