import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image

from graftcount.checkpoints import MODEL_PROTOCOL as RECIPE
from graftcount.workflows import predict


class PredictionScopeCheck(unittest.TestCase):
    def test_bus_prediction_uses_ccinet_linear_roi_unless_full_frame_requested(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "test" / "images"
            images.mkdir(parents=True)
            frame = images / "bus_0.jpg"
            Image.new("RGB", (32, 32)).save(frame)
            mask = np.zeros((32, 32), dtype=bool)
            mask[3, 3] = True
            roi_path = root / "bus_roi.npy"
            np.save(roi_path, mask)

            class ConstantDensity(torch.nn.Module):
                def __init__(self, **kwargs):
                    super().__init__()
                    self.value = torch.nn.Parameter(torch.tensor(1.0))

                def forward(self, frames, use_prior=True, roi=None):
                    return self.value.expand(
                        frames.shape[0], 1, frames.shape[-2] // 8, frames.shape[-1] // 8
                    ).clone()

            model = ConstantDensity()
            args = SimpleNamespace(
                checkpoint=root / "weights.pt",
                frames=[frame],
                roi=None,
                full_frame=False,
                out=root / "density.npy",
            )
            torch.save(
                {
                    "architecture": {"implementation": RECIPE},
                    "model": model.state_dict(),
                    "config": {
                        "dataset": "bus",
                        "recipe": RECIPE,
                        "use_prior": True,
                        "clip_length": 1,
                    },
                },
                args.checkpoint,
            )
            resized = cv2.resize(mask.astype(np.float32), (4, 4), interpolation=cv2.INTER_LINEAR)
            for roi, full, expected in (
                (None, False, 0.25),
                (roi_path, False, 0.25),
                (None, True, 16),
            ):
                args.roi, args.full_frame = roi, full
                stdout = io.StringIO()
                with (
                    patch("graftcount.workflows.GRAFTCount", ConstantDensity),
                    redirect_stdout(stdout),
                ):
                    predict(args, torch.device("cpu"))
                report = json.loads(stdout.getvalue())
                self.assertEqual(report["count_scope"], "full_frame" if full else "roi")
                self.assertEqual(report["predicted_count"], expected)
                self.assertEqual(np.load(args.out).sum(), expected)
                np.testing.assert_array_equal(
                    np.load(args.out), np.ones((4, 4)) if full else resized
                )
            args.full_frame = False
            args.out = roi_path
            with self.assertRaisesRegex(ValueError, "distinct"):
                predict(args, torch.device("cpu"))

    def test_wrong_clip_length_rejected_before_model_or_image_loading(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "weights.pt"
            torch.save(
                {
                    "architecture": {"implementation": RECIPE},
                    "model": {},
                    "config": {
                        "dataset": "mall",
                        "recipe": RECIPE,
                        "use_prior": True,
                        "clip_length": 3,
                    },
                },
                checkpoint,
            )
            for count in (1, 2, 5):
                args = SimpleNamespace(
                    checkpoint=checkpoint,
                    frames=[root / "missing.jpg"] * count,
                    roi=None,
                    full_frame=True,
                    out=root / "density.npy",
                )
                with (
                    patch(
                        "graftcount.workflows.GRAFTCount",
                        side_effect=AssertionError("model constructed"),
                    ),
                    patch(
                        "graftcount.workflows.Image.open",
                        side_effect=AssertionError("image loaded"),
                    ),
                    self.assertRaisesRegex(ValueError, "checkpoint clip_length is 3"),
                ):
                    predict(args, torch.device("cpu"))

    def test_matching_clip_uses_exactly_the_saved_context(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = []
            for index in range(3):
                p = root / f"{index}.png"
                Image.new("RGB", (32, 32), (index * 50, 0, 0)).save(p)
                paths.append(p)

            # A plain callable model avoids invoking the real encoder in an IO test.
            class Predictor(torch.nn.Module):
                def __init__(self, **kwargs):
                    super().__init__()

                def forward(self, frames, use_prior=True, roi=None):
                    self.context = frames.clone()
                    return torch.ones(1, 1, 4, 4)

            predictor = Predictor()
            checkpoint = root / "weights.pt"
            torch.save(
                {
                    "architecture": {"implementation": RECIPE},
                    "model": {},
                    "config": {
                        "dataset": "mall",
                        "recipe": RECIPE,
                        "use_prior": True,
                        "clip_length": 3,
                    },
                },
                checkpoint,
            )
            args = SimpleNamespace(
                checkpoint=checkpoint,
                frames=paths,
                roi=None,
                full_frame=True,
                out=root / "density.npy",
            )
            with (
                patch("graftcount.workflows.GRAFTCount", return_value=predictor),
                redirect_stdout(io.StringIO()),
            ):
                predict(args, torch.device("cpu"))
            self.assertEqual(tuple(predictor.context.shape), (1, 3, 3, 32, 32))
            torch.testing.assert_close(
                predictor.context[0, :, 0, 0, 0], torch.tensor([0.0, 50 / 255, 100 / 255])
            )
            self.assertEqual(float(np.load(args.out).sum()), 16.0)
