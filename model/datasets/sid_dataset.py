"""
LumaCam See-in-the-Dark (SID) Dataset Loader & Synthetic Pipeline
=================================================================
Implements PyTorch Dataset classes for training the Exposure-Conditioned Attention U-Net GAN:
1. `SIDSonyDataset`: Loads paired Sony Alpha 7S II (.ARW) raw sensor files (Chen et al., 2018).
2. `DummySIDDataset`: Fast synthetic data generator for offline testing, dry-runs, and CI.

Background (Computational Photography):
1. CFA Phase Alignment:
   Bayer raw data contains repeating 2x2 color filter quads (RGGB). When extracting random spatial
   crops from raw images, crop origin (top, left) coordinates MUST be even integers (crop_y % 2 == 0,
   crop_x % 2 == 0). An odd offset shifts the Bayer phase (e.g. Red becomes Green), completely
   scrambling channel interpretations!
2. Exposure Amplification Factor (alpha):
   In the SID dataset, dark images are captured with short exposure (e.g., 0.1s or 0.04s) and
   ground truth is captured with long exposure (e.g., 10s or 30s). The physical amplification ratio:
       alpha = exposure_time_long / exposure_time_short (often 100x to 300x)
   LumaCam feeds alpha both as an analytical input multiplier and as a conditioning vector to FiLM.
   The amplified input is clipped to 1.0 exactly as in Chen et al. (see AMPLIFIED_INPUT_CEILING).
3. Official Train / Val / Test Split:
   SID encodes the split in the first digit of the scene ID: '0xxxx' = train, '1xxxx' = test,
   '2xxxx' = validation. Mixing them leaks test scenes into training and inflates reported PSNR,
   so pass `split=` whenever the dataset is built by directory scanning.

Directory Layout (`data_root` always points at the `Sony/` folder):
    <data_root>/short/00001_00_0.1s.ARW
    <data_root>/long/00001_00_10s.ARW
Official list files (e.g. Sony_train_list.txt) contain lines of the form
    ./Sony/short/00001_00_0.1s.ARW ./Sony/long/00001_00_10s.ARW ISO200 F8
and are resolved against the same `data_root`.
"""

import os
import re
import shutil
from pathlib import Path
from typing import Dict, Tuple, List, Optional, Union
import numpy as np
import torch
from torch.utils.data import Dataset

from .raw_processing import AMPLIFIED_INPUT_CEILING, pack_raw_bayer_np

# First digit of the SID scene ID -> official split name (Chen et al., 2018).
SID_SPLIT_PREFIXES = {"train": "0", "test": "1", "val": "2"}

# Free space the cache always leaves on the disk.
CACHE_MIN_FREE_GB = 2.0
# Short frames stop being cached earlier, so the long frames (~8 GB for train + val) still fit.
# Long frames come first because demosaicing them is the slow step; unpacking a short one is cheap.
CACHE_LONG_RESERVE_GB = 10.0

# Test scenes whose short/long frames are misaligned; the SID authors say to drop them from metrics.
SID_MISALIGNED_SCENES = ("10034", "10045", "10172")


def spread_pairs(pairs: list, count: int) -> list:
    """
    Picks `count` evenly spaced items. Pairs are sorted by scene with ~12 each, so taking the
    first N would cover only one or two scenes.
    """
    count = min(count, len(pairs))
    return [pairs[i * len(pairs) // count] for i in range(count)]


def _parse_exposure_time(filename: str) -> float:
    """
    Extracts exposure time in seconds from Sony SID filenames.
    Example: '00001_00_0.1s.ARW' -> 0.1, '10003_00_10s.ARW' -> 10.0

    Raises:
        ValueError: If the filename does not end with an '<number>s' exposure tag. Failing loudly
            here is deliberate: a silent default would produce a wrong amplification ratio.
    """
    stem = Path(filename).stem
    match = re.search(r"(\d+(?:\.\d+)?)s$", stem)
    if match is None:
        raise ValueError(f"Cannot parse exposure time from SID filename: '{filename}'")
    return float(match.group(1))


def _resolve_list_path(data_root: Path, list_entry: str) -> Path:
    """
    Maps a list-file entry like './Sony/short/00001_00_0.1s.ARW' to '<data_root>/short/00001_00_0.1s.ARW'.

    Only the last two path components (exposure folder + filename) are kept, so the result does not
    depend on how the list file prefixes paths ('./Sony/...', 'Sony/...', or none).
    """
    entry = Path(list_entry)
    return data_root / entry.parent.name / entry.name


class SIDSonyDataset(Dataset):
    """
    Dataset loader for the See-in-the-Dark (SID) Sony dataset.

    Each item yields:
        - input_bayer: Amplified packed Bayer tensor (4, H/2, W/2) in [0, 1].
        - target_rgb: Ground-truth sRGB tensor (3, H, W) in [0, 1].
        - alpha: Exposure amplification scalar tensor (1,).
    """

    def __init__(
        self,
        data_root: Union[str, Path],
        list_file: Optional[Union[str, Path]] = None,
        patch_size: int = 512,
        is_train: bool = True,
        black_level: float = 512.0,
        white_level: float = 16383.0,
        max_samples: Optional[int] = None,
        split: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Args:
            data_root: The SID 'Sony/' directory, containing 'short/' and 'long/'.
            list_file: Optional official pair list (e.g. Sony_train_list.txt). If omitted, pairs are
                discovered by scanning 'short/' and 'long/'.
            patch_size: Height/width of cropped training patch (must be divisible by 2).
            is_train: If True, performs random crops and augmentations; otherwise center crop.
            black_level: Sony Alpha 7S II black pedestal (512).
            white_level: Sony Alpha 7S II 14-bit ceiling (16383).
            max_samples: Optional limit on dataset size for fast validation/debugging.
            split: Optional official SID split ('train', 'val' or 'test'). Keeps only scenes whose
                ID starts with that split's digit. Required for leak-free directory scanning.
            cache_dir: Optional SSD cache directory where decoded short Bayer (.npy uint16) and
                demosaiced long sRGB (.npy uint8) arrays are stored atomically after first load,
                cutting subsequent epoch I/O by ~5-10x on cloud GPUs. Caching train + val needs
                ~58 GB; when the disk runs low, remaining frames are decoded from .ARW each time.

        Raises:
            FileNotFoundError: If `list_file` is given but does not exist.
            ValueError: If `split` is unknown, or no image pairs are found.
        """
        super().__init__()
        self.data_root = Path(data_root)
        self.patch_size = patch_size
        self.is_train = is_train
        self.black_level = black_level
        self.white_level = white_level
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        if self.cache_dir is not None:
            (self.cache_dir / "short").mkdir(parents=True, exist_ok=True)
            (self.cache_dir / "long").mkdir(parents=True, exist_ok=True)

        if patch_size % 2 != 0:
            raise ValueError(f"patch_size must be even to preserve Bayer 2x2 phase, got {patch_size}")
        if split is not None and split not in SID_SPLIT_PREFIXES:
            raise ValueError(f"split must be one of {sorted(SID_SPLIT_PREFIXES)}, got '{split}'")

        self.file_pairs = self._load_file_pairs(list_file)
        if split is not None:
            prefix = SID_SPLIT_PREFIXES[split]
            self.file_pairs = [pair for pair in self.file_pairs if pair[0].name.startswith(prefix)]
        if max_samples is not None:
            self.file_pairs = self.file_pairs[:max_samples]
        if not self.file_pairs:
            raise ValueError(
                f"No SID image pairs found (data_root='{self.data_root}', list_file='{list_file}', "
                f"split='{split}'). data_root must point at the 'Sony/' folder."
            )

    def _load_file_pairs(
        self, list_file: Optional[Union[str, Path]]
    ) -> List[Tuple[Path, Path, float, float]]:
        """Parses image pairs and exposure metadata."""
        if list_file is not None:
            return self._load_pairs_from_list(Path(list_file))
        return self._scan_pairs_from_directories()

    def _load_pairs_from_list(self, list_file: Path) -> List[Tuple[Path, Path, float, float]]:
        """
        Reads an official SID list file. Columns 3+ ('ISO200', 'F8') are camera metadata, not
        exposure times, so exposure is always parsed from the filenames.
        """
        if not list_file.is_file():
            raise FileNotFoundError(f"SID list file not found: '{list_file}'")

        pairs = []
        with open(list_file, "r") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 2:
                    continue  # Blank or malformed line
                short_p = _resolve_list_path(self.data_root, parts[0])
                long_p = _resolve_list_path(self.data_root, parts[1])
                pairs.append(
                    (short_p, long_p, _parse_exposure_time(short_p.name), _parse_exposure_time(long_p.name))
                )
        return pairs

    def _scan_pairs_from_directories(self) -> List[Tuple[Path, Path, float, float]]:
        """
        Pairs every '<data_root>/short/*.ARW' with the one long exposure of the same scene ID. The frame
        number differs: 00001_00_0.1s ... 00001_09_0.1s all belong to 00001_00_10s.

        Raises:
            ValueError: If a short frame's scene does not have exactly one long exposure.
        """
        pairs = []
        short_dir = self.data_root / "short"
        long_dir = self.data_root / "long"
        if short_dir.is_dir() and long_dir.is_dir():
            short_files = sorted(set(short_dir.glob("*.ARW")) | set(short_dir.glob("*.arw")))
            longs_by_scene: Dict[str, List[Path]] = {}
            for l_path in sorted(set(long_dir.glob("*.ARW")) | set(long_dir.glob("*.arw"))):
                longs_by_scene.setdefault(l_path.name.split("_")[0], []).append(l_path)
            for s_path in short_files:
                matches = longs_by_scene.get(s_path.name.split("_")[0], [])
                if len(matches) != 1:
                    raise ValueError(f"Expected one long exposure for {s_path.name}, found {len(matches)}")
                l_path = matches[0]
                pairs.append(
                    (s_path, l_path, _parse_exposure_time(s_path.name), _parse_exposure_time(l_path.name))
                )
        return pairs

    def __len__(self) -> int:
        return len(self.file_pairs)

    def _atomic_save_npy(self, target_path: Path, arr: np.ndarray) -> None:
        """
        Writes an .npy array atomically so multi-worker loaders never read partial files.
        Skips the write when the disk is nearly full: a slower epoch beats a crashed run.
        """
        reserve_gb = CACHE_MIN_FREE_GB
        if target_path.parent.name == "short":
            reserve_gb += CACHE_LONG_RESERVE_GB
        if shutil.disk_usage(target_path.parent).free < reserve_gb * 1e9 + arr.nbytes:
            return
        tmp_path = target_path.with_name(f"{target_path.stem}.{os.getpid()}.tmp.npy")
        np.save(tmp_path, arr)
        os.replace(tmp_path, target_path)

    def _read_short_raw(self, short_path: Path) -> np.ndarray:
        """
        Returns the short-exposure Bayer frame (H, W) uint16. Cached frames are memory-mapped, so
        only the patch that is later cropped is read from disk.
        """
        if self.cache_dir is not None:
            cached = self.cache_dir / "short" / f"{short_path.stem}.npy"
            if cached.exists():
                return np.load(cached, mmap_mode="r")

        try:
            import rawpy
        except ImportError as e:
            raise ImportError(
                "rawpy is required to read .ARW raw files. Install with: pip install rawpy"
            ) from e

        with rawpy.imread(str(short_path)) as raw:
            raw_u16 = raw.raw_image_visible.copy()  # (H, W) uint16

        if self.cache_dir is not None:
            self._atomic_save_npy(self.cache_dir / "short" / f"{short_path.stem}.npy", raw_u16)

        return raw_u16

    def _read_long_srgb(self, long_path: Path) -> np.ndarray:
        """
        Returns the long-exposure frame as sRGB (H, W, 3) uint8: demosaiced once, then
        memory-mapped from the SSD cache in later epochs.
        """
        if self.cache_dir is not None:
            cached = self.cache_dir / "long" / f"{long_path.stem}.npy"
            if cached.exists():
                return np.load(cached, mmap_mode="r")

        try:
            import rawpy
        except ImportError as e:
            raise ImportError(
                "rawpy is required to read .ARW raw files. Install with: pip install rawpy"
            ) from e

        with rawpy.imread(str(long_path)) as raw_gt:
            gt_u8 = raw_gt.postprocess(
                use_camera_wb=True,
                half_size=False,
                no_auto_bright=True,
                output_bps=8,
            )  # (H, W, 3) uint8

        if self.cache_dir is not None:
            self._atomic_save_npy(self.cache_dir / "long" / f"{long_path.stem}.npy", gt_u8)

        return gt_u8

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        short_path, long_path, short_exp, long_exp = self.file_pairs[idx]
        ratio = long_exp / max(short_exp, 1e-4)

        raw_visible = self._read_short_raw(short_path)  # (H, W) uint16
        gt_rgb = self._read_long_srgb(long_path)        # (H, W, 3) uint8

        h, w = raw_visible.shape
        p = self.patch_size

        # 3. Spatial Crop (Origin must be even to preserve RGGB Bayer phase)
        if self.is_train and h > p and w > p:
            max_y = (h - p) // 2
            max_x = (w - p) // 2
            top = np.random.randint(0, max_y + 1) * 2
            left = np.random.randint(0, max_x + 1) * 2
        else:
            top = ((h - p) // 4) * 2
            left = ((w - p) // 4) * 2

        # Convert to float only after cropping: a 512 patch is ~2% of the 12 MP frame.
        raw_patch = raw_visible[top : top + p, left : left + p].astype(np.float32)
        gt_patch = gt_rgb[top : top + p, left : left + p, :].astype(np.float32) / 255.0

        # 4. Pack Bayer (p, p) -> (p/2, p/2, 4)
        packed_bayer = pack_raw_bayer_np(
            raw_patch,
            black_level=self.black_level,
            white_level=self.white_level,
            bayer_pattern="RGGB",
        )

        # Apply analytical exposure ratio amplification, saturating at 1.0 as in SID
        amplified_bayer = np.minimum(packed_bayer * ratio, AMPLIFIED_INPUT_CEILING)

        # 5. Data Augmentations (Preserving 2x2 Bayer CFA macro-pixel subpixel phase)
        if self.is_train:
            if np.random.rand() > 0.5:  # Horizontal macro-pixel flip
                amplified_bayer = np.flip(amplified_bayer, axis=1)
                gt_patch = gt_patch.reshape(p, p // 2, 2, 3)[:, ::-1, :, :].reshape(p, p, 3)
            if np.random.rand() > 0.5:  # Vertical macro-pixel flip
                amplified_bayer = np.flip(amplified_bayer, axis=0)
                gt_patch = gt_patch.reshape(p // 2, 2, p, 3)[::-1, :, :, :].reshape(p, p, 3)

        # Convert to PyTorch format: (4, H/2, W/2) and (3, H, W)
        input_tensor = torch.from_numpy(amplified_bayer.transpose((2, 0, 1)).copy()).float()
        target_tensor = torch.from_numpy(gt_patch.transpose((2, 0, 1)).copy()).float()
        alpha_tensor = torch.tensor([ratio], dtype=torch.float32)

        return input_tensor, target_tensor, alpha_tensor


class DummySIDDataset(Dataset):
    """
    Synthetic Low-Light Dataset for offline testing, CI verification, and dry-runs.
    Generates realistic synthetic underexposed Bayer pairs with Poisson-Gaussian noise.
    """

    def __init__(
        self,
        num_samples: int = 16,
        patch_size: int = 512,
        seed: int = 42,
    ):
        """
        Args:
            num_samples: Number of synthetic pairs to simulate.
            patch_size: Spatial resolution of full RGB image (default: 512).
            seed: Random seed for deterministic reproducibility.
        """
        super().__init__()
        self.num_samples = num_samples
        self.patch_size = patch_size
        self.bayer_h = patch_size // 2
        self.bayer_w = patch_size // 2
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Generate clean synthetic ground truth (textured patterns & gradients)
        grid_y, grid_x = np.meshgrid(
            np.linspace(0, 1, self.patch_size),
            np.linspace(0, 1, self.patch_size),
            indexing="ij",
        )
        freq = (idx % 4 + 1) * 2.0
        r_chan = 0.5 + 0.4 * np.sin(freq * np.pi * grid_x) * np.cos(freq * np.pi * grid_y)
        g_chan = 0.5 + 0.4 * np.sin((freq + 1) * np.pi * grid_x)
        b_chan = 0.5 + 0.4 * np.cos((freq + 2) * np.pi * grid_y)
        clean_rgb = np.stack([r_chan, g_chan, b_chan], axis=0).astype(np.float32)  # (3, H, W)
        clean_rgb = np.clip(clean_rgb, 0.0, 1.0)

        # Realistic exposure amplification factor (e.g. 100x to 300x)
        ratio = float(100.0 + (idx % 5) * 50.0)

        # Downsample clean RGB to Bayer quad channels (4, H/2, W/2)
        r_quad = clean_rgb[0, 0::2, 0::2]
        g1_quad = clean_rgb[1, 0::2, 1::2]
        b_quad = clean_rgb[2, 1::2, 1::2]
        g2_quad = clean_rgb[1, 1::2, 0::2]
        bayer_clean = np.stack([r_quad, g1_quad, b_quad, g2_quad], axis=0)  # (4, H/2, W/2)

        # Simulate severe underexposure: divide by ratio
        bayer_dark = bayer_clean / ratio

        # Add physical sensor noise:
        # 1. Shot noise (Poisson, signal-dependent)
        # 2. Read noise (Gaussian, dark current / ADC noise)
        shot_noise = self.rng.normal(0, np.sqrt(np.maximum(bayer_dark, 0.0) / 100.0 + 1e-6)) * 0.01
        read_noise = self.rng.normal(0, 0.005, size=bayer_dark.shape)
        noisy_dark = np.clip(bayer_dark + shot_noise + read_noise, 0.0, 1.0)

        # Scale by amplification ratio (matches SID preprocessing pipeline)
        amplified_input = np.clip(noisy_dark * ratio, 0.0, AMPLIFIED_INPUT_CEILING).astype(np.float32)

        input_tensor = torch.from_numpy(amplified_input).float()
        target_tensor = torch.from_numpy(clean_rgb).float()
        alpha_tensor = torch.tensor([ratio], dtype=torch.float32)

        return input_tensor, target_tensor, alpha_tensor
