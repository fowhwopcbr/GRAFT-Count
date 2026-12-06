import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
import torch
from PIL import Image
from scipy.io import savemat
from scipy.ndimage import gaussian_filter

from graftcount.data import BusDataset, MallDataset


class MallFlipCheck(unittest.TestCase):
    def test_h5_crop_flip_and_bicubic_target_match_ccinet(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "train_data" / "1"
            labels = directory / "gt_points"
            labels.mkdir(parents=True)
            image = np.tile(np.arange(96, dtype=np.uint8), (64, 1))
            Image.fromarray(image).save(directory / "0001.jpg")
            points = np.array([[31.75, 32.0]], dtype=np.float32)
            np.save(labels / "0001.npy", points)
            # Deliberately distinct from the point-generated field: H5 must win.
            full_density = np.arange(64 * 96, dtype=np.float32).reshape(64, 96) / 100000
            with h5py.File(directory / "0001.h5", "w") as target_file:
                target_file["density"] = full_density
            dataset = MallDataset(tmp, "train", crop_size=64, augment=True)
            # Two samples, one flip each: the historical draw order (crop, crop, flip).
            with (
                patch("graftcount.data.random.randint", side_effect=[8, 0, 8, 0]),
                patch("graftcount.data.random.random", side_effect=[0.0, 1.0]),
            ):
                original, mirrored = dataset[0], dataset[0]
            cropped = full_density[:, 8:72]
            expected = cv2.resize(np.fliplr(cropped), (8, 8), interpolation=cv2.INTER_CUBIC) * 64
            np.testing.assert_array_equal(
                mirrored["density"][0].numpy(), expected.astype(np.float32)
            )
            self.assertAlmostEqual(mirrored["count"].item(), float(expected.sum()), places=4)
            self.assertAlmostEqual(original["count"].item(), mirrored["count"].item(), places=4)
            for field in ("point_map", "density", "roi", "frames"):
                torch.testing.assert_close(
                    original[field].flip([-1]), mirrored[field], rtol=1e-6, atol=1e-6
                )
            with Image.open(directory / "0001.jpg") as source:
                expected_frame = np.asarray(source.convert("RGB"))[:, 8:72, :][:, ::-1]
            np.testing.assert_array_equal(
                mirrored["frames"][1].permute(1, 2, 0).numpy(),
                expected_frame.astype(np.float32) / 255,
            )

    def test_npy_fallback_keeps_full_field_before_crop(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "train_data" / "1"
            (directory / "gt_points").mkdir(parents=True)
            Image.new("RGB", (96, 64)).save(directory / "0001.jpg")
            # The first point is outside the crop but its Gaussian leaks inside.
            points = np.array([[6.0, 32.0], [31.75, 32.0]], dtype=np.float32)
            np.save(directory / "gt_points" / "0001.npy", points)
            dataset = MallDataset(tmp, "train", crop_size=64, augment=True)
            with (
                patch("graftcount.data.random.randint", side_effect=[8, 0]),
                patch("graftcount.data.random.random", return_value=0.0),
            ):
                item = dataset[0]
            impulse = np.zeros((64, 96), np.float32)
            np.add.at(impulse, (points[:, 1].astype(int), points[:, 0].astype(int)), 1)
            full_density = gaussian_filter(impulse, 8.0, mode="constant")
            expected = cv2.resize(full_density[:, 8:72], (8, 8), interpolation=cv2.INTER_CUBIC) * 64
            np.testing.assert_array_equal(item["density"][0].numpy(), expected.astype(np.float32))
            self.assertEqual(item["point_map"].sum().item(), 1)
            self.assertGreater(item["count"].item(), 1.1)

    def test_bus_eval_keeps_continuous_roi_and_original_h5_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "test"
            (directory / "images").mkdir(parents=True)
            (directory / "ground_truth").mkdir()
            Image.new("RGB", (96, 64)).save(directory / "images" / "bus_0.jpg")
            roi = np.zeros((64, 96), np.float32)
            roi[:, :44] = 1
            np.save(root / "bus_roi.npy", roi)
            points = np.array([[31.0, 32.0], [60.0, 32.0]])
            savemat(
                directory / "ground_truth" / "GT_IMG_0.mat",
                {"image_info": {"location": points, "number": len(points)}},
            )
            full_density = np.arange(64 * 96, dtype=np.float32).reshape(64, 96) / 100000
            with h5py.File(directory / "ground_truth" / "bus_0.h5", "w") as target_file:
                target_file["density"] = full_density
            item = BusDataset(root, "test")[0]
            mask = cv2.resize(roi, (12, 8))
            expected = cv2.resize(full_density, (12, 8), interpolation=cv2.INTER_CUBIC) * 64 * mask
            np.testing.assert_array_equal(item["roi"][0].numpy(), mask)
            np.testing.assert_array_equal(item["density"][0].numpy(), expected.astype(np.float32))
            self.assertTrue(((mask > 0) & (mask < 1)).any())
            self.assertEqual(item["count"].item(), float(np.float32(np.sum(full_density * roi))))
            self.assertEqual(item["point_map"].sum().item(), 1)

    def test_photometric_augmentation_is_opt_in_and_leaves_labels_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "train_data" / "1"
            labels = directory / "gt_points"
            labels.mkdir(parents=True)
            Image.fromarray(np.full((64, 96), 128, np.uint8)).save(directory / "0001.jpg")
            np.save(labels / "0001.npy", np.asarray([[31.0, 32.0]], np.float32))
            # Off by default: the historical 2 crop + 1 flip draw order is unchanged.
            default = MallDataset(tmp, "train", crop_size=64, augment=True)
            self.assertEqual(default.photometric_gain, (1.0, 1.0))
            with (
                patch("graftcount.data.random.randint", side_effect=[8, 0]),
                patch("graftcount.data.random.random", side_effect=[0.0]),
            ):
                plain = default[0]
            torch.testing.assert_close(
                plain["frames"][0], torch.full((3, 64, 64), 128 / 255.0, dtype=torch.float32)
            )
            dataset = MallDataset(
                tmp,
                "train",
                crop_size=64,
                augment=True,
                photometric_gain=(0.85, 1.15),
                photometric_bias=(-0.05, 0.05),
            )
            with (
                patch("graftcount.data.random.randint", side_effect=[8, 0]),
                patch("graftcount.data.random.random", side_effect=[0.0, 0.5, 0.5]),
            ):
                neutral = dataset[0]
            with (
                patch("graftcount.data.random.randint", side_effect=[8, 0]),
                patch("graftcount.data.random.random", side_effect=[0.0, 0.0, 0.0]),
            ):
                shifted = dataset[0]
            gain, bias = dataset.photometric_gain[0], dataset.photometric_bias[0]
            self.assertNotEqual((gain, bias), (1.0, 0.0))
            expected = torch.clamp(
                torch.full((3, 64, 64), 128 / 255.0, dtype=torch.float32) * gain + bias, 0.0, 1.0
            )
            torch.testing.assert_close(shifted["frames"][1], expected)
            for field in ("density", "point_map", "roi", "count"):
                torch.testing.assert_close(shifted[field], neutral[field])
                torch.testing.assert_close(shifted[field], plain[field])
            self.assertLess(shifted["frames"].max().item(), plain["frames"].max().item())

    def test_full_frame_training_keeps_the_non_square_roi(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "train_data" / "1"
            labels = directory / "gt_points"
            labels.mkdir(parents=True)
            for i in range(3):
                Image.fromarray(np.zeros((64, 96, 3), np.uint8)).save(directory / f"{i:04d}.jpg")
                np.save(labels / f"{i:04d}.npy", np.zeros((0, 2), np.float32))
            dataset = MallDataset(Path(tmp), "train", clip_length=3, crop_size=None, augment=True)
            self.assertEqual(tuple(dataset.crop_size), (64, 96))
            item = dataset[0]
            self.assertEqual(tuple(item["frames"].shape), (3, 3, 64, 96))
            self.assertEqual(tuple(item["density"].shape), (1, 8, 12))
            self.assertEqual(tuple(item["roi"].shape), (1, 8, 12))
            self.assertEqual(item["count"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
