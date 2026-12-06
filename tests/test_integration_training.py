"""Checkpoint-specific metadata, diagnostic cleanup and aggregation contracts."""

import io
import unittest
import warnings
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_background_training import SnapshotCounter
from test_checkpoint_blocks import history
from test_training_dynamics import TinyCounter

from graftcount import checkpoints as checkpoint_io
from graftcount import engine as epoch_engine
from graftcount import io as records
from graftcount import workflows
from graftcount.losses import OBJECTIVE_SETTINGS, CountingObjective
from graftcount.models.counter import GRAFTCount


def small_model():
    return GRAFTCount(
        widths=(8, 8, 8, 8),
        depths=(1, 1, 1, 1),
        freq_width=8,
        local_width=8,
        attention_dim=8,
        state_width=4,
        decoder_width=8,
        grids=((4, 4), (2, 2)),
    )


def sample(batch_size=1):
    return {
        "frames": torch.zeros(batch_size, 3, 3, 32, 32),
        "density": torch.zeros(batch_size, 1, 4, 4),
        "point_map": torch.zeros(batch_size, 1, 4, 4),
        "roi": torch.ones(batch_size, 1, 4, 4),
        "count": torch.zeros(batch_size),
        "frame_id": ["fixture"] * batch_size,
    }


class TrainingIntegrationChecks(unittest.TestCase):
    def test_observer_hooks_are_removed_after_forward_or_loss_failure(self):
        model = small_model()
        batch = sample()
        batch["frames"] = torch.zeros(1, 3, 3, 64, 64)
        batch["roi"] = torch.ones(1, 1, 8, 8)
        batch["density"] = torch.zeros(1, 1, 7, 8)

        def hooks():
            return sum(
                len(module._forward_hooks) + len(module._forward_pre_hooks)
                for module in model.modules()
            )

        self.assertEqual(hooks(), 0)
        with warnings.catch_warnings(), self.assertRaises(RuntimeError):
            warnings.simplefilter("ignore", UserWarning)
            epoch_engine.run_epoch(model, [batch], torch.device("cpu"), True, instrument=True)
        self.assertEqual(hooks(), 0)

    def test_background_block_counts_are_per_center_at_any_batch_size(self):
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["final_chf_weight"] = 0.0
        for batch_size in (1, 2):
            model = SnapshotCounter()
            result = epoch_engine.run_epoch(
                model,
                [sample(batch_size)],
                torch.device("cpu"),
                True,
                torch.optim.SGD(model.parameters(), lr=0.0),
                objective=CountingObjective(settings),
            )
            self.assertEqual(result["background_valid_blocks"], 16.0)
            self.assertEqual(result["background_empty_blocks"], 16.0)
            self.assertEqual(result["background_foreground_blocks"], 0.0)

    def test_zero_gradient_direction_is_undefined_for_final_and_auxiliary(self):
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["aux_chf_weight"] = settings["final_chf_weight"] = 0.0
        model = TinyCounter()
        result = epoch_engine.run_epoch(
            model,
            [sample()],
            torch.device("cpu"),
            True,
            torch.optim.SGD(model.parameters(), lr=0.0),
            objective=CountingObjective(settings),
        )
        for gradients in result["loss_gradients_first_batch"].values():
            self.assertIsNone(gradients["aux_primary_cosine"])
            self.assertIsNone(gradients["final_primary_cosine"])

    def test_target_integral_gap_is_recorded_without_changing_metric_truth(self):
        batch = sample()
        batch["density"].fill_(0.125)  # stride-8 target mass 2, original truth 3.
        batch["count"].fill_(3.0)
        result = epoch_engine.run_epoch(TinyCounter(), [batch], torch.device("cpu"), True)
        self.assertEqual(result["target_mass_mean"], 2.0)
        self.assertEqual(result["target_count_delta_mean"], -1.0)
        self.assertEqual(result["target_count_delta_abs_max"], 1.0)
        self.assertEqual(result["mean_truth"], 3.0)
        self.assertAlmostEqual(result["mae"], abs(result["mean_prediction"] - 3.0))


class BlockCalibrationIntegrationChecks(unittest.TestCase):
    def fixture(self, root):
        (root / "block_best").mkdir()
        cfg = {
            "dataset": "bus",
            "recipe": checkpoint_io.MODEL_PROTOCOL,
            "clip_length": 3,
            "crop": 512,
            "batch_size": 1,
            "use_prior": True,
            "checkpoint_block": 10,
            "selection_metric": "2*rmse+mae",
            "depths": (1, 1, 1, 1),
            "patch_grid": (4, 4),
            "photometric_gain": (1.0, 1.0),
            "photometric_bias": (0.0, 0.0),
            "background_protocol": {"timing": "after_each_epoch_before_evaluation"},
        }
        rows = history(10)
        (choice,) = checkpoint_io.block_choices(rows, 10)
        model = small_model().eval()
        model.background.set_reference(torch.full((4, 4), -0.2), torch.ones(1, 1, 8, 8))
        calibration = {
            "split": "train",
            "epoch": choice["selected_epoch"],
            "block_bias_persons": model.background.bias[0, 0].tolist(),
            "geometry": {"image_size": [64, 64]},
        }
        state = {
            "model": model.state_dict(),
            "architecture": model.architecture,
            "config": {**cfg, "background_calibration": calibration},
            "epoch": choice["selected_epoch"],
            "selection_block": choice,
        }
        records.write_json(root / "config.json", {**cfg, "architecture": model.architecture})
        records.write_json(root / "history.json", rows)
        records.write_json(
            root / "block_best/index.json",
            {
                "block_size": 10,
                "selection_metric": "2*rmse+mae",
                "completed_epochs": 10,
                "blocks": [choice],
            },
        )
        checkpoint_io.write_checkpoint(root / choice["checkpoint"], state)
        return state, choice

    def evaluate(self, root):
        args = SimpleNamespace(
            run=root, out=None, data=root, dataset="bus", workers=0, expected_blocks=1
        )
        metrics = {
            "centers": 1,
            "mae": 0.0,
            "rmse": 0.0,
            "game1": 0.0,
            "game2": 0.0,
            "loss_density": 0.0,
        }
        with (
            patch.object(workflows, "build_loader", return_value=[None]),
            patch.object(workflows, "run_epoch", return_value=metrics),
            redirect_stdout(io.StringIO()),
        ):
            workflows.evaluate_blocks(args, torch.device("cpu"))

    def test_per_checkpoint_calibration_is_not_compared_as_static_run_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            self.evaluate(root)
            self.assertTrue((root / "block_tests/summary.json").is_file())

    def test_static_configuration_mismatch_is_still_rejected(self):
        import json

        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.fixture(root)
            cfg = json.loads((root / "config.json").read_text(encoding="utf-8"))
            cfg["use_prior"] = False
            records.write_json(root / "config.json", cfg)
            with self.assertRaisesRegex(ValueError, "selection/config metadata"):
                self.evaluate(root)

    def test_shared_checkpoint_loader_requires_snapshot_calibration(self):
        with TemporaryDirectory() as directory:
            state, _ = self.fixture(Path(directory))
            cfg = checkpoint_io.checkpoint_settings(state, "bus")
            self.assertEqual(cfg["background_calibration"]["epoch"], state["epoch"])
            del state["config"]["background_calibration"]
            with self.assertRaisesRegex(ValueError, "missing its background calibration"):
                checkpoint_io.checkpoint_settings(state, "bus")

    def test_background_metadata_must_match_selected_epoch_and_saved_buffer(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            state, choice = self.fixture(root)
            for modification in ("epoch", "bias", "calibrated", "geometry"):
                damaged = deepcopy(state)
                calibration = damaged["config"]["background_calibration"]
                if modification == "epoch":
                    calibration["epoch"] += 1
                elif modification == "bias":
                    calibration["block_bias_persons"][0][0] += 0.1
                elif modification == "calibrated":
                    damaged["model"]["background.calibrated"].fill_(False)
                else:
                    calibration["geometry"]["image_size"] = [64, 96]
                checkpoint_io.write_checkpoint(root / choice["checkpoint"], damaged)
                with (
                    self.subTest(modification=modification),
                    self.assertRaisesRegex(ValueError, "background calibration does not match"),
                ):
                    self.evaluate(root)


if __name__ == "__main__":
    unittest.main()
