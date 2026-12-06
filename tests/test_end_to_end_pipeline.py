"""Exercise the complete lifecycle with the real modules on a tiny synthetic scene."""

import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from graftcount import checkpoints as checkpoint_io
from graftcount import cli, workflows
from graftcount.models.counter import GRAFTCount


class EndToEndPipelineCheck(unittest.TestCase):
    def test_synthetic_scene_train_calibrate_save_evaluate_predict(self):
        # This fixture is generated in a temporary directory, never real data.
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, output = root / "scene", root / "run"
            images = data / "train_data/1"
            (images / "gt_points").mkdir(parents=True)
            yy, xx = np.mgrid[:64, :96]
            for frame in (1, 2, 3, 721, 722):
                rgb = np.stack(
                    ((xx * 2 + frame) % 256, (yy * 3 + frame) % 256, (xx + yy + frame) % 256),
                    axis=-1,
                ).astype(np.uint8)
                Image.fromarray(rgb).save(images / f"{frame:04d}.jpg")
                np.save(
                    images / "gt_points" / f"{frame:04d}.npy", np.array([[20.0 + frame % 3, 24.0]])
                )
            argv = [
                "graftcount",
                "train",
                "--dataset",
                "mall",
                "--data",
                str(data),
                "--out",
                str(output),
                "--epochs",
                "2",
                "--workers",
                "0",
                "--crop",
                "64",
                "--batch-size",
                "2",
                "--stage2-blocks",
                "1",
                "--no-frequency-prior",
                "--mall-holdout-validation",
            ]
            with patch("sys.argv", argv):
                args = cli.arguments()
            args.backbone_weights = None

            def compact(**kwargs):
                for key, value in dict(
                    widths=(8, 8, 8, 8),
                    freq_width=8,
                    local_width=8,
                    attention_dim=8,
                    state_width=4,
                    decoder_width=8,
                ).items():
                    kwargs.setdefault(key, value)
                return GRAFTCount(**kwargs)

            with (
                patch.object(workflows, "GRAFTCount", side_effect=compact),
                redirect_stdout(io.StringIO()),
            ):
                workflows.train_model(args, torch.device("cpu"))
            history = json.loads((output / "history.json").read_text(encoding="utf-8"))
            self.assertEqual(len(history), 2)
            self.assertTrue(all(row["eval_split"] == "val" for row in history))
            for name in ("best", "last"):
                state = checkpoint_io.load_checkpoint(output / f"{name}.pt")
                config = checkpoint_io.checkpoint_settings(state, "mall")
                calibration = config["background_calibration"]
                self.assertEqual(calibration["epoch"], state["epoch"])
                self.assertEqual(calibration["split"], "train")
                self.assertEqual(calibration["geometry"]["sampling"], "full_frame")
                self.assertTrue(all(int(frame) < 719 for frame in calibration["frame_ids"]))
                protocol = config["background_protocol"]
                self.assertEqual(
                    protocol["estimator"], "cross_fitted_shrunk_gated_bounded_least_squares"
                )
                self.assertEqual(calibration["estimator"], protocol["estimator"])
                self.assertEqual(
                    calibration["bias_limit_multiplier"], protocol["bias_limit_multiplier"]
                )
                self.assertEqual(protocol["bias_limit_multiplier"], 2.0)
                np.testing.assert_array_equal(
                    calibration["block_bias_persons"],
                    state["model"]["background.bias"][0, 0].numpy(),
                )
                self.assertGreaterEqual(calibration["shrinkage"], 0.0)
                self.assertLessEqual(calibration["shrinkage"], 1.0)
                for section in ("oof_metrics", "refit_metrics"):
                    checks = calibration[section]
                    tolerance = calibration["nonincrease_tolerance"]
                    for metric in (
                        "count_error_mse",
                        "known_block_error_mse",
                        "foreground_block_error_mse",
                    ):
                        if checks["before"][metric] is not None:
                            self.assertLessEqual(
                                checks["after"][metric],
                                checks["before"][metric]
                                + tolerance["mse_atol"]
                                + tolerance["mse_rtol"] * checks["before"][metric],
                            )
                references = config["reference_calibration"]
                self.assertEqual(
                    references["passes"],
                    ["descriptor_and_raw_score", "final_routing_scoring_amplitude"],
                )
                np.testing.assert_array_equal(
                    references["amplitude_scale"], state["model"]["density.amplitude_scale"].numpy()
                )
                self.assertTrue(bool(state["model"]["local.router_reference_set"]))
                for level in range(2):
                    self.assertTrue(bool(state["model"][f"fusions.{level}.content_reference_set"]))
                    self.assertAlmostEqual(
                        float(state["model"][f"fusions.{level}.content_scale"]),
                        references["content_score_scale"][level],
                        places=6,
                    )
                damaged = {**state, "config": deepcopy(state["config"])}
                damaged["config"]["reference_calibration"]["amplitude_scale"][0] += 0.1
                with self.assertRaisesRegex(ValueError, "training references do not match"):
                    checkpoint_io.checkpoint_settings(damaged, "mall")
                self.assertGreater(calibration["elapsed_seconds"], 0.0)
                self.assertEqual(
                    tuple(state["model"]["background.reference_roi"].shape), (1, 1, 8, 12)
                )
                self.assertTrue(
                    all(torch.isfinite(value).all() for value in state["model"].values())
                )

            evaluation = SimpleNamespace(
                checkpoint=output / "last.pt",
                dataset="mall",
                data=data,
                split="val",
                workers=0,
                limit=None,
                csv=root / "val.csv",
            )
            with redirect_stdout(io.StringIO()):
                workflows.evaluate(evaluation, torch.device("cpu"))
            with evaluation.csv.open() as handle:
                first = next(csv.DictReader(handle))
            self.assertEqual(first["frame"], "0721")
            prediction = SimpleNamespace(
                checkpoint=output / "last.pt",
                frames=[images / "0721.jpg", images / "0721.jpg", images / "0722.jpg"],
                roi=None,
                full_frame=True,
                out=root / "density.npy",
            )
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                workflows.predict(prediction, torch.device("cpu"))
            report = json.loads(stdout.getvalue())
            self.assertAlmostEqual(
                report["predicted_count"], float(first["prediction_roi"]), places=6
            )
            density = np.load(prediction.out)
            self.assertEqual(density.shape, (8, 12))
            self.assertTrue(np.isfinite(density).all())


if __name__ == "__main__":
    unittest.main()
