"""Diagnostic exports must use the exact checkpoint split and fixed conditions."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from graftcount.data import MallDataset
from graftcount.diagnostics.export import checkpoint_conditions, diagnostic_dataset, run_checkpoint
from graftcount.metrics import game_error as grid_error
from graftcount.models.attention import _token_coordinates
from graftcount.models.counter import GRAFTCount


def build_mall(root):
    for split, frames in [
        ("train_data/1", (1, 718, 719, 720, 721, 800)),
        ("test_data/2", (801, 2000)),
    ]:
        directory = root / split
        (directory / "gt_points").mkdir(parents=True)
        for frame in frames:
            Image.new("RGB", (64, 64), (70, 100, 130)).save(directory / f"{frame:04d}.jpg")
            np.save(directory / "gt_points" / f"{frame:04d}.npy", np.empty((0, 2)))


class ExportIntegrationChecks(unittest.TestCase):
    def test_holdout_dataset_membership_and_expected_coverage_follow_checkpoint(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            build_mall(root)
            cfg = {"dataset": "mall", "clip_length": 3, "mall_holdout_validation": True}
            train, size, ids = diagnostic_dataset(root, "train", cfg, MallDataset)
            self.assertEqual(size, 718)
            self.assertEqual(ids, {f"{i:04d}" for i in range(1, 719)})
            self.assertEqual([p.stem for p in train.frames], ["0001", "0718"])
            val, size, ids = diagnostic_dataset(root, "val", cfg, MallDataset)
            self.assertEqual(size, 80)
            self.assertEqual(ids, {f"{i:04d}" for i in range(721, 801)})
            self.assertEqual([p.stem for p in val.frames], ["0721", "0800"])
            test, size, ids = diagnostic_dataset(root, "test", cfg, MallDataset)
            self.assertEqual(size, 1200)
            self.assertEqual(ids, {f"{i:04d}" for i in range(801, 2001)})
            cfg["mall_holdout_validation"] = False
            train, size, ids = diagnostic_dataset(root, "train", cfg, MallDataset)
            self.assertEqual(size, 800)
            self.assertEqual(len(train), 6)
            with self.assertRaisesRegex(ValueError, "checkpoint trained with holdout"):
                diagnostic_dataset(root, "val", cfg, MallDataset)

    def test_best_last_allow_own_background_reference_but_require_same_experiment(self):
        state = {
            "architecture": {"implementation": "current"},
            "config": {
                "dataset": "mall",
                "clip_length": 3,
                "use_prior": False,
                "mall_holdout_validation": True,
                "crop": None,
                "background_calibration": {"epoch": 1, "block_bias_persons": [[0.1]]},
            },
        }
        other = deepcopy(state)
        other["config"]["background_calibration"] = {"epoch": 20, "block_bias_persons": [[-0.2]]}
        self.assertEqual(checkpoint_conditions(state), checkpoint_conditions(other))
        for key, value in [("mall_holdout_validation", False), ("use_prior", True), ("crop", 64)]:
            changed = deepcopy(other)
            changed["config"][key] = value
            self.assertNotEqual(checkpoint_conditions(state), checkpoint_conditions(changed))

    def test_limited_real_export_keeps_calibrated_holdout_train_and_val_full_frames(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            build_mall(root)
            model = GRAFTCount(
                widths=(8, 8, 8, 8),
                depths=(1, 1, 1, 1),
                freq_width=8,
                local_width=8,
                attention_dim=8,
                state_width=4,
                decoder_width=8,
                grids=((4, 4), (2, 2)),
                dropout=0.0,
            ).eval()
            model.background.set_reference(torch.full((4, 4), -0.01), torch.ones(1, 1, 8, 8))
            cfg = {
                "dataset": "mall",
                "clip_length": 3,
                "use_prior": False,
                "mall_holdout_validation": True,
            }
            state = {
                "architecture": model.architecture,
                "model": model.state_dict(),
                "config": cfg,
                "epoch": 7,
            }
            args = SimpleNamespace(
                device="cpu",
                reference_dir=root,
                data=root,
                splits=["train", "val"],
                limit=1,
                detail_frames=None,
                workers=0,
                skip_interventions=True,
                reference_atol=1e-4,
            )
            output = root / "diagnostics"
            with redirect_stdout(io.StringIO()):
                summaries = run_checkpoint(
                    args,
                    "last",
                    root / "unused.pt",
                    state,
                    output,
                    MallDataset,
                    grid_error,
                    GRAFTCount,
                    _token_coordinates,
                )
            self.assertEqual(
                {key: value["centers"] for key, value in summaries.items()}, {"train": 1, "val": 1}
            )
            for split, expected in [("train", "0001"), ("val", "0721")]:
                with (output / "last" / split / "frames.csv").open() as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual([row["frame"] for row in rows], [expected])
                self.assertEqual(float(rows[0]["background_correction_enabled"]), 1.0)
                path = output / "inputs" / split / f"{expected}.npz"
                with np.load(path, allow_pickle=False) as tensors:
                    self.assertEqual(tensors["frames_rgb_uint8"].shape, (3, 64, 64, 3))
                    np.testing.assert_array_equal(tensors["clip_ids"], [int(expected)] * 3)


if __name__ == "__main__":
    unittest.main()
