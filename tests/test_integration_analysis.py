"""The lightweight report must analyze the same checkpoint conditions as evaluation."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from graftcount.calibration import calibrate_background, calibrate_references
from graftcount.data import build_loader as loader
from graftcount.diagnostics import analysis
from graftcount.diagnostics.observer import Observer
from graftcount.models.counter import MODEL_PROTOCOL, GRAFTCount


class OneFrame(torch.utils.data.Dataset):
    def __len__(self):
        return 1

    def __getitem__(self, index):
        return {
            "frames": torch.full((3, 3, 64, 64), 0.4),
            "density": torch.zeros(1, 8, 8),
            "point_map": torch.zeros(1, 8, 8),
            "roi": torch.ones(1, 8, 8),
            "count": torch.tensor(0.0),
            "frame_id": "0721",
        }


class AnalysisIntegrationChecks(unittest.TestCase):
    def test_constant_truth_has_undefined_slope_and_finite_json(self):
        for rows in (
            [{"truth": 0.0, "pred": 1.0}],
            [{"truth": 2.0, "pred": 1.0}, {"truth": 2.0, "pred": 3.0}],
        ):
            statistics = analysis.count_relationships(rows)
            self.assertTrue(all(value is None for value in statistics.values()))
            json.dumps(statistics, allow_nan=False)
        statistics = analysis.count_relationships(
            [{"truth": 1.0, "pred": 3.0}, {"truth": 2.0, "pred": 5.0}, {"truth": 3.0, "pred": 7.0}]
        )
        self.assertEqual(
            statistics,
            {"slope_error_vs_truth": 1.0, "slope_pred_vs_truth": 2.0, "corr_pred_truth": 1.0},
        )

    def test_per_frame_pass_propagates_disabled_prior_and_clears_observer(self):
        class CheckedCounter(GRAFTCount):
            def forward(self, *args, use_prior=None, **kwargs):
                if use_prior is not False:
                    raise AssertionError("analysis dropped the disabled-prior setting")
                return super().forward(*args, use_prior=use_prior, **kwargs)

        model = CheckedCounter(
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
        observer = Observer(model)
        try:
            rows = analysis.per_frame_pass(
                model, OneFrame(), {}, torch.device("cpu"), "val", 0, None, observer, False
            )
            self.assertEqual(len(rows), 1)
            self.assertFalse(observer.active)
            self.assertEqual(observer.cache, {})
            self.assertIn("region.0.0", rows[0])
        finally:
            observer.close()

    def test_representative_density_uses_roi_and_prior(self):
        class Constant(torch.nn.Module):
            def forward(self, frames, *, roi, use_prior):
                self.called_prior = use_prior
                return torch.ones_like(roi)

        class MaskedFrame(OneFrame):
            def __getitem__(self, index):
                item = super().__getitem__(index)
                item["roi"][:, :4] = 0
                return item

        model = Constant()
        captured = []

        def capture(fig, path):
            captured.append(np.asarray(fig.axes[0].images[0].get_array()).copy())
            analysis.plt.close(fig)

        with patch.object(analysis, "save", side_effect=capture):
            analysis.figure_representatives(
                model, MaskedFrame(), {}, torch.device("cpu"), Path("unused"), "val", False
            )
        self.assertFalse(model.called_prior)
        np.testing.assert_array_equal(captured[0], MaskedFrame()[0]["roi"][0].numpy())

    def test_limited_last_report_keeps_holdout_and_checkpoint_identity(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "mall"
            images = data / "train_data/1"
            (images / "gt_points").mkdir(parents=True)
            for frame in (1, 718, 719, 720, 721, 800):
                Image.new("RGB", (64, 64), (80, 100, 120)).save(images / f"{frame:04d}.jpg")
                np.save(images / "gt_points" / f"{frame:04d}.npy", np.empty((0, 2)))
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
            cfg = {
                "recipe": MODEL_PROTOCOL,
                "dataset": "mall",
                "clip_length": 3,
                "use_prior": False,
                "mall_holdout_validation": True,
                "eval_split": "val",
                "depths": (1, 1, 1, 1),
                "batch_size": 1,
                "crop": None,
                "background_protocol": {"estimator": "gated_bounded_least_squares"},
            }
            train_data = loader(data, "train", cfg, 0)
            cfg["reference_calibration"] = calibrate_references(
                model, train_data, torch.device("cpu"), False
            )
            run = root / "run"
            run.mkdir()
            (run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            history = []
            for epoch, name in [(1, "best"), (2, "last")]:
                if epoch == 2:
                    with torch.no_grad():
                        model.density.density_head[-1].weight.mul_(1.5)
                calibration = calibrate_background(model, train_data, torch.device("cpu"), False)
                calibration["epoch"] = epoch
                history.append(
                    {
                        "epoch": epoch,
                        "val": {"rmse": float(epoch), "mae": float(epoch)},
                        "background_calibration": calibration,
                    }
                )
                torch.save(
                    {
                        "architecture": model.architecture,
                        "model": model.state_dict(),
                        "config": {**cfg, "background_calibration": calibration},
                        "epoch": epoch,
                    },
                    run / (name + ".pt"),
                )
            (run / "history.json").write_text(json.dumps(history), encoding="utf-8")
            out = root / "report"
            argv = [
                "graftcount-analyze",
                "--run",
                str(run),
                "--data",
                str(data),
                "--out",
                str(out),
                "--device",
                "cpu",
                "--workers",
                "0",
                "--checkpoint",
                "last",
                "--split",
                "val",
                "--limit",
                "1",
                "--no-figures",
            ]
            with patch("sys.argv", argv), redirect_stdout(io.StringIO()):
                analysis.main()
            summary = json.loads((out / "tables/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(
                (
                    summary["frames"],
                    summary["checkpoint"],
                    summary["checkpoint_epoch"],
                    summary["best_epoch"],
                    summary["selection_split"],
                ),
                (1, "last", 2, 1, "val"),
            )
            self.assertIsNone(summary["headline"]["corr_pred_truth"])
            self.assertEqual(summary["recipe"], MODEL_PROTOCOL)
            self.assertEqual(summary["architecture"], json.loads(json.dumps(model.architecture)))
            self.assertEqual(summary["reference_calibration"], cfg["reference_calibration"])
            self.assertEqual(summary["background_protocol"], cfg["background_protocol"])
            self.assertEqual(
                summary["background_calibration"], history[1]["background_calibration"]
            )
            self.assertEqual(
                summary["checkpoints"]["last"]["background_calibration"],
                history[1]["background_calibration"],
            )
            with (out / "tables/epochs.csv").open() as handle:
                epochs = list(__import__("csv").DictReader(handle))
            self.assertEqual([row["background_calibration.epoch"] for row in epochs], ["1", "2"])
            self.assertEqual(
                float(epochs[1]["background_calibration.block_bias_persons.0.0"]),
                history[1]["background_calibration"]["block_bias_persons"][0][0],
            )
            report = (out / "report.html").read_text(encoding="utf-8")
            self.assertIn("last.pt / epoch 2", report)
            with (out / "tables/frames_last.csv").open() as handle:
                self.assertEqual(list(__import__("csv").DictReader(handle))[0]["frame"], "0721")
            sentinel = out / "keep.txt"
            sentinel.write_text("keep")
            with (
                patch("sys.argv", argv),
                redirect_stdout(io.StringIO()),
                patch("sys.stderr", io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                analysis.main()
            self.assertEqual(sentinel.read_text(), "keep")
            both_argv = argv[:]
            both_out = root / "both"
            both_argv[both_argv.index("--out") + 1] = str(both_out)
            both_argv[both_argv.index("--checkpoint") + 1] = "best"
            both_argv.append("--last")
            with patch("sys.argv", both_argv), redirect_stdout(io.StringIO()):
                analysis.main()
            both = json.loads((both_out / "tables/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(both["background_calibration"], history[0]["background_calibration"])
            for index, name in enumerate(("best", "last")):
                self.assertEqual(
                    both["checkpoints"][name]["background_calibration"],
                    history[index]["background_calibration"],
                )


if __name__ == "__main__":
    unittest.main()
