"""CCINet density preprocessing with centered clips for the Bus and Mall layouts."""

from __future__ import annotations

import math
import random
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter
from torch.utils.data import DataLoader, Dataset, Subset


def _read_points(path):
    info = loadmat(path, squeeze_me=True, struct_as_record=False, variable_names=["image_info"])[
        "image_info"
    ]
    points = np.asarray(info.location, dtype=np.float64).reshape(-1, 2)
    if len(points) != int(info.number) or not np.isfinite(points).all():
        raise ValueError(f"Inconsistent point annotations in {path}")
    return points


class _ClipDataset(Dataset):
    """CCINet targets with shared crop/flip and split-local temporal clips.

    Crop, flip, bicubic density resizing, ROI resizing and count definitions are
    taken from CCINet-main/dataset/dataset.py, Crowd.__getitem__. Raw RGB stays
    in [0,1] because ImageNet normalisation is applied only in the RGB backbone.
    """

    def __init__(
        self,
        root,
        split,
        clip_length=3,
        crop_size=None,
        augment=False,
        photometric_gain=(1.0, 1.0),
        photometric_bias=(0.0, 0.0),
        holdout_validation=False,
    ):
        self.root = Path(root)
        self.holdout_validation = bool(holdout_validation)
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split {split!r}")
        if not isinstance(clip_length, int) or clip_length < 1 or clip_length % 2 != 1:
            raise ValueError("clip_length must be a positive odd integer")
        if augment and split != "train":
            raise ValueError("Random augmentation is only supported for training")
        if (
            len(tuple(photometric_gain)) != 2
            or not 0.0 < photometric_gain[0] <= photometric_gain[1]
            or not math.isfinite(photometric_gain[0])
            or not math.isfinite(photometric_gain[1])
        ):
            raise ValueError("photometric_gain must be an ordered finite pair of positive numbers")
        if (
            len(tuple(photometric_bias)) != 2
            or not -1.0 < photometric_bias[0] <= photometric_bias[1] < 1.0
            or not math.isfinite(photometric_bias[0])
            or not math.isfinite(photometric_bias[1])
        ):
            raise ValueError("photometric_bias must be an ordered finite pair within (-1,1)")
        self.clip_length = clip_length
        self.split = split
        self.augment = augment
        self.photometric_gain = tuple(float(v) for v in photometric_gain)
        self.photometric_bias = tuple(float(v) for v in photometric_bias)
        self.frames, frame_ids, expected_step, self.roi = self._read_split()
        boundaries = [0]
        for i in range(1, len(frame_ids)):
            if frame_ids[i] - frame_ids[i - 1] != expected_step:
                boundaries.append(i)
        boundaries.append(len(frame_ids))
        self.bounds = [(a, b - 1) for a, b in zip(boundaries, boundaries[1:]) for _ in range(b - a)]
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        self.crop_size = tuple(crop_size) if crop_size is not None else self.roi.shape
        if (
            len(self.crop_size) != 2
            or any(not isinstance(s, int) or s < 32 or s % 32 for s in self.crop_size)
            or any(s > n for s, n in zip(self.crop_size, self.roi.shape))
        ):
            raise ValueError(f"Use crop (H,W) divisible by 32 within ROI shape {self.roi.shape}")

    def __len__(self):
        return len(self.frames)

    def _density_path(self, path):
        return path.with_suffix(".h5")

    def _density_for(self, path, points):
        density_path = self._density_path(path)
        if density_path.is_file():
            with h5py.File(density_path, "r") as source:
                density = np.asarray(source["density"])
        else:
            # Mall's existing SR layout supplies point NPYs rather than H5 maps.
            # CCINet only ships an H5 reader, so generate the missing full-size
            # field here using sigma=8 pixels, constant padding, no renormalisation.
            h, w = self.roi.shape
            impulse = np.zeros((h, w), np.float32)
            np.add.at(impulse, (points[:, 1].astype(np.int64), points[:, 0].astype(np.int64)), 1.0)
            density = gaussian_filter(impulse, 8.0, mode="constant")
        if density.shape != self.roi.shape or not np.isfinite(density).all():
            raise ValueError(
                f"Expected finite density with shape {self.roi.shape} at {density_path}"
            )
        return density

    def sample_geometry(self):
        h, w = self.roi.shape
        ch, cw = self.crop_size
        if self.augment:
            # CCINet draws horizontal crop, vertical crop, then one shared flip.
            # The photometric pair is added here rather than in the pixel loop so
            # that the labels stay byte-identical to CCINet's geometry path and a
            # single geometry tuple still reproduces one sample exactly.
            left, top = random.randint(0, w - cw), random.randint(0, h - ch)
            flip = random.random() > 0.5
            if self.photometric_gain != (1.0, 1.0) or self.photometric_bias != (0.0, 0.0):
                # Drawn from random.random() rather than random.uniform(): the module
                # helper is a bound method whose internal `self.random()` cannot be
                # patched, so using it would make the augmentation sequence untestable.
                # Nothing is drawn when the ranges are neutral, so the historical
                # 2 crop + 1 flip draw order is unchanged when photometric is off.
                gain = (
                    self.photometric_gain[0]
                    + (self.photometric_gain[1] - self.photometric_gain[0]) * random.random()
                )
                bias = (
                    self.photometric_bias[0]
                    + (self.photometric_bias[1] - self.photometric_bias[0]) * random.random()
                )
            else:
                gain, bias = 1.0, 0.0
        else:
            top, left, flip = (h - ch) // 2, (w - cw) // 2, False
            gain, bias = 1.0, 0.0
        return left, top, flip, gain, bias

    def __getitem__(self, index):
        return self.item_at_geometry(index, self.sample_geometry())

    def labels_at_geometry(self, index, geometry):
        """Read stride-8 targets using exactly the training crop/flip/ROI path.

        This helper keeps label processing independent of RGB loading. The
        photometric part of the geometry is ignored here: a brightness change
        cannot change a count.
        """
        if not 0 <= index < len(self):
            raise IndexError(index)
        h, w = self.roi.shape
        ch, cw = self.crop_size
        left, top, flip = geometry[:3]
        path = self.frames[index]
        points = np.clip(self._points_for(path), (0, 0), (w - 1, h - 1))
        full_density = self._density_for(path, points)
        target_ori = full_density[top : top + ch, left : left + cw]
        mask = self.roi[top : top + ch, left : left + cw].astype(np.float32)
        shifted = points - (left, top)
        kept = (
            (shifted[:, 0] >= 0)
            & (shifted[:, 0] < cw)
            & (shifted[:, 1] >= 0)
            & (shifted[:, 1] < ch)
        )
        inside = shifted[kept]
        point_map = np.zeros((ch // 8, cw // 8), np.float32)
        if len(inside):
            px, py = inside[:, 0].astype(np.int64), inside[:, 1].astype(np.int64)
            valid = mask[py, px] > 0
            np.add.at(point_map, (py[valid] // 8, px[valid] // 8), 1.0)
        if flip:
            target_ori = np.fliplr(target_ori)
            mask = np.fliplr(mask)
            point_map = np.fliplr(point_map)
        # CCINet-main/dataset/dataset.py, lines 76-93: crop and flip first,
        # INTER_CUBIC followed by the input/output area ratio, then resized ROI.
        target = cv2.resize(
            target_ori,
            (target_ori.shape[1] // 32 * 4, target_ori.shape[0] // 32 * 4),
            interpolation=cv2.INTER_CUBIC,
        ) * (
            (target_ori.shape[0] * target_ori.shape[1])
            / ((target_ori.shape[1] // 32 * 4) * (target_ori.shape[0] // 32 * 4))
        )
        mask = cv2.resize(mask, (target.shape[1], target.shape[0]))
        target = target * mask
        if self.split == "train":
            count = np.sum(target)
        else:
            # CCINet validation uses the original-resolution H5 map's mass,
            # including its original-resolution ROI, before any downsampling.
            count = np.sum(full_density * self.roi)
        item = {
            "density": torch.from_numpy(target.copy()).float().unsqueeze(0),
            "point_map": torch.from_numpy(point_map.copy()).float().unsqueeze(0),
            "roi": torch.from_numpy(mask.copy()).float().unsqueeze(0),
            "count": torch.tensor(float(count), dtype=torch.float32),
            "frame_id": path.stem,
        }
        return item

    def item_at_geometry(self, index, geometry, frame_cache=None):
        item = self.labels_at_geometry(index, geometry)
        h, w = self.roi.shape
        ch, cw = self.crop_size
        left, top, flip = geometry[:3]
        gain, bias = geometry[3], geometry[4]
        crop_box = (left, top, left + cw, top + ch)
        first, last = self.bounds[index]
        radius = self.clip_length // 2
        pixels = []
        for off in range(-radius, radius + 1):
            neighbour = self.frames[min(last, max(first, index + off))]
            frame = frame_cache.get(neighbour) if frame_cache is not None else None
            if frame is None:
                with Image.open(neighbour) as im:
                    if im.size != (w, h):
                        raise ValueError(f"Incompatible frame/ROI sizes at {neighbour}")
                    frame = np.asarray(im.convert("RGB").crop(crop_box), dtype=np.uint8)
                if frame_cache is not None:
                    frame_cache[neighbour] = frame
            pixels.append(frame[:, ::-1] if flip else frame)
        item["frames"] = (
            torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float().div_(255)
        )
        if gain != 1.0 or bias != 0.0:
            # One shared photometric transform for the whole clip, applied in
            # [0,1] after the /255 conversion the model expects.
            item["frames"] = (item["frames"].mul_(gain).add_(bias)).clamp_(0.0, 1.0)
        return item


class BusDataset(_ClipDataset):
    """Native DSTI Bus layout and the existing 15% validation holdout with a six-frame gap."""

    def _read_split(self):
        self.split_dir = self.root / ("test" if self.split == "test" else "train")
        frames = sorted(
            (self.split_dir / "images").glob("bus_*.jpg"), key=lambda p: int(p.stem[4:])
        )
        if self.split in {"train", "val"}:
            cut = len(frames) - math.ceil(0.15 * len(frames))
            if cut <= 6:
                raise ValueError(f"Too few frames for the Bus train/val split: {self.split_dir}")
            frames = frames[: cut - 6] if self.split == "train" else frames[cut:]
        if not frames:
            raise FileNotFoundError(f"No Bus frames in {self.split_dir / 'images'}")
        roi_path = self.root / "bus_roi.npy"
        roi = np.load(roi_path, allow_pickle=False)
        if roi.ndim != 2 or not np.isin(roi, [0, 1]).all() or not roi.any():
            raise ValueError(f"Expected a nonempty binary HxW mask at {roi_path}")
        return frames, [int(path.stem[4:]) for path in frames], 10, roi.astype(np.float32)

    def _density_path(self, path):
        return self.split_dir / "ground_truth" / (path.stem + ".h5")

    def _points_for(self, path):
        return _read_points(self.split_dir / "ground_truth" / f"GT_IMG_{path.stem[4:]}.mat")


class MallDataset(_ClipDataset):
    """SR Mall layout, 1-800 train and 801-2000 test by default.

    Frames 1-800 train and 801-2000 test, which is the standard Mall split and the
    default here. `--mall-holdout-validation` opts into the historical
    holdout instead: 1-718 train, 719-720 held out, 721-800 validation. The two
    held-out frames keep a clip window from reaching across the gap. Holding out
    a validation split is the only way to select `best` without scoring on test,
    but it shrinks the training set by 10.25%.
    """

    def _read_split(self):
        if self.split == "val" and not self.holdout_validation:
            raise ValueError(
                "Mall frames 1-800 are all training data; pass "
                "--mall-holdout-validation to hold out 721-800 as validation "
                "(training then ends at 718)"
            )
        directory = self.root / ("test_data/2" if self.split == "test" else "train_data/1")
        train_end = 718 if self.holdout_validation else 800
        start, end = {"train": (1, train_end), "val": (721, 800), "test": (801, 2000)}[self.split]
        indexed = sorted(
            (int(path.stem), path)
            for path in directory.glob("*.jpg")
            if path.stem.isdecimal() and start <= int(path.stem) <= end
        )
        if not indexed:
            raise FileNotFoundError(
                f"No numbered Mall JPG frames with IDs {start}..{end} in {directory}"
            )
        ids, frames = zip(*indexed)
        with Image.open(frames[0]) as image:
            width, height = image.size
        return frames, ids, 1, np.ones((height, width), dtype=np.float32)

    def _points_for(self, path):
        label = path.parent / "gt_points" / (path.stem + ".npy")
        coords = np.asarray(np.load(label, allow_pickle=False), dtype=np.float64)
        if coords.size == 0:
            return np.empty((0, 2), dtype=np.float64)
        if coords.shape == (2,):
            coords = coords[None, :]
        if coords.ndim != 2 or coords.shape[1] != 2 or not np.isfinite(coords).all():
            raise ValueError(f"Expected finite Nx2 coordinates in {label}")
        return coords


DATASETS = {"bus": BusDataset, "mall": MallDataset}


def build_loader(root, split, config, workers, limit=None):
    """Build the existing split-specific dataset and batching policy.

    Training uses its configured crop, synchronized augmentation and shuffled
    centers. Evaluation always uses unaugmented full frames in temporal order.
    """
    training = split == "train"
    dataset = DATASETS[config.get("dataset", "bus")](
        root,
        split,
        clip_length=config["clip_length"],
        crop_size=config["crop"] if training else None,
        augment=training,
        photometric_gain=config.get("photometric_gain", (1.0, 1.0)),
        photometric_bias=config.get("photometric_bias", (0.0, 0.0)),
        holdout_validation=config.get("mall_holdout_validation", False),
    )
    if limit:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    if not len(dataset):
        raise ValueError(f"empty {split} dataset")
    return DataLoader(
        dataset,
        batch_size=config["batch_size"] if training else 1,
        shuffle=training,
        num_workers=workers,
    )
