"""Regression tests for the training-dynamics fixes.

The pathology these lock down: the metric reads only the summed mass, so if the
count penalty's gradient along that one direction is much larger than the density
term's, training converges on the metric within a few epochs while the density
itself is still untrained. The count penalty is therefore per-cell, and its
gradient along the count direction must not depend on the image size.
"""

import unittest
from copy import deepcopy

import torch

from graftcount import calibration as calibration_api
from graftcount import checkpoints as checkpoint_io
from graftcount import cli
from graftcount import config as experiment_config
from graftcount import engine as epoch_engine
from graftcount import workflows
from graftcount.losses import OBJECTIVE_SETTINGS, CountingObjective


def isolated_objective():
    """Density + count only, so a measured gradient can be attributed exactly."""
    settings = deepcopy(OBJECTIVE_SETTINGS)
    settings["aux_chf_weight"] = 0.0
    settings["final_chf_weight"] = 0.0
    settings["loss_uncertainty"] = False
    return CountingObjective(settings)


def count_direction_gradient(grid, delta=3.0):
    """dLoss/d(count) measured by shifting every cell by shift/cells."""
    height, width = grid
    cells = height * width
    objective = isolated_objective()
    target = torch.full((1, 1, height, width), delta / cells)
    prediction = torch.zeros(1, 1, height, width)
    auxiliary = (
        torch.zeros(1, 1, height // 2, width // 2),
        torch.zeros(1, 1, height // 4, width // 4),
    )
    shift = torch.zeros((), requires_grad=True)
    total, _, terms = objective(prediction + shift / cells, target, auxiliary, return_terms=True)
    total.backward()
    return shift.grad.item(), terms, cells


class CountPenaltyScaleCheck(unittest.TestCase):
    def test_count_penalty_is_per_cell(self):
        weight = OBJECTIVE_SETTINGS["count_weight"]
        for grid in ((4, 4), (8, 8)):
            _, terms, cells = count_direction_gradient(grid)
            # SmoothL1(3, beta=1) = 3 - 0.5; per cell and times the weight.
            self.assertAlmostEqual(terms["count"].item(), weight * 2.5 / cells, places=7)

    def test_count_gradient_along_the_metric_does_not_depend_on_image_size(self):
        weight = OBJECTIVE_SETTINGS["count_weight"]
        # prediction 0, target sums to `delta`, so the signed count error is -delta.
        # density contributes -2*delta/cells, the count penalty -w*min(delta,beta)/cells.
        for grid in ((4, 4), (8, 8)):
            gradient, _, cells = count_direction_gradient(grid, delta=3.0)
            self.assertAlmostEqual(gradient, -(2 * 3.0 + weight * 1.0) / cells, places=7)
            # Share of the count term along the metric direction, at any grid size.
            self.assertAlmostEqual(
                (weight * 1.0 / cells) / ((2 * 3.0 + weight * 1.0) / cells),
                weight / (6.0 + weight),
                places=12,
            )
            # The shipped weight is an equipartition, not a domination:
            # w*H'(1.5) == 2*1.5, whereas sqrt(cells) gave 23x.
            self.assertAlmostEqual(weight / (2 * 1.5), 1.0, places=6)
            self.assertGreater((4800**0.5) / (2 * 3.0), 10.0)

    def test_gradient_measured_by_autograd_matches_the_closed_form(self):
        weight = OBJECTIVE_SETTINGS["count_weight"]
        for delta in (0.5, 1.5, 4.0):
            gradient, _, cells = count_direction_gradient((8, 8), delta)
            slope = delta if delta < 1.0 else 1.0  # SmoothL1 derivative magnitude
            self.assertAlmostEqual(gradient, -(2.0 * delta + weight * slope) / cells, places=6)


class ObjectiveMutationCheck(unittest.TestCase):
    def test_objective_does_not_mutate_its_inputs(self):
        # CharacteristicFunctionLoss adds 1e-20 in place, so every call site must pass a clone.
        objective = CountingObjective()
        prediction = torch.rand(1, 1, 8, 8) * 0.1
        target = torch.rand(1, 1, 8, 8) * 0.1
        auxiliary = (torch.rand(1, 1, 4, 4) * 0.1, torch.rand(1, 1, 2, 2) * 0.1)
        saved = [prediction.clone(), target.clone(), auxiliary[0].clone(), auxiliary[1].clone()]
        objective(prediction, target, auxiliary)
        for value, reference in zip((prediction, target, auxiliary[0], auxiliary[1]), saved):
            torch.testing.assert_close(value, reference)


class ConstantRateCheck(unittest.TestCase):
    def test_removed_strategy_flags_are_rejected(self):
        import io
        import sys
        from unittest.mock import patch

        argv = ["graftcount", "train", "--dataset", "mall", "--data", "data", "--out", "unused"]
        for flag, value in (
            ("--lr-decay", "none"),
            ("--lr-decay", "cosine"),
            ("--min-lr-ratio", "0.05"),
            ("--ema-decay", "0"),
            ("--ema-decay", "0.999"),
        ):
            with (
                self.subTest(flag=flag, value=value),
                patch.object(sys, "argv", argv + [flag, value]),
                patch.object(sys, "stderr", io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                cli.arguments()
            self.assertEqual(error.exception.code, 2)

    def test_optimizer_uses_the_configured_constant_rate(self):
        model = TinyCounter()
        cfg = {"lr": 2e-5, "weight_decay": 1e-4, "frequency_weight_decay": 0.0}
        optimizer = epoch_engine.make_optimizer(model, cfg)
        actual = epoch_engine.optimizer_settings(optimizer, cfg)
        self.assertEqual({group["group"] for group in actual}, {"remaining", "frequency_content"})
        self.assertTrue(all(group["lr"] == cfg["lr"] for group in actual))
        optimizer.param_groups[0]["lr"] = 2e-6
        with self.assertRaisesRegex(ValueError, "optimizer/config mismatch"):
            epoch_engine.optimizer_settings(optimizer, cfg)


class WeightFlagCheck(unittest.TestCase):
    def test_weight_flags_reach_the_objective(self):
        import sys
        from unittest.mock import patch

        argv = [
            "graftcount",
            "train",
            "--dataset",
            "mall",
            "--data",
            "data",
            "--out",
            "unused",
            "--count-weight",
            "0",
            "--aux-chf-weight",
            "0.25",
        ]
        with patch.object(sys, "argv", argv):
            cfg = experiment_config.settings(cli.arguments())
        self.assertEqual(cfg["objective"]["count_weight"], 0.0)
        self.assertEqual(cfg["objective"]["aux_chf_weight"], 0.25)
        self.assertEqual(cfg["objective"]["final_chf_weight"], 0.2)
        for key in ("lr_decay", "min_lr_ratio", "ema_decay"):
            self.assertNotIn(key, cfg)
        with (
            patch.object(sys, "argv", argv + ["--count-weight", "-1"]),
            self.assertRaises(ValueError),
        ):
            experiment_config.settings(cli.arguments())


class TinyHead(torch.nn.Module):
    """The only part of the decoder one_pass reads directly (density_head[-1].bias)."""

    def __init__(self):
        super().__init__()
        self.density_head = torch.nn.Sequential(torch.nn.Conv2d(1, 1, 1))


class TinyCounter(torch.nn.Module):
    """Minimal stand-in with the interface one_pass and train_model require."""

    def __init__(self, **kwargs):
        super().__init__()
        self.architecture = {"implementation": checkpoint_io.MODEL_PROTOCOL}
        self.chf_gate = True
        self.chf_conditioning = "gate"
        self.chf_conditioners = torch.nn.ModuleList()
        self.loss_uncertainty = torch.nn.Parameter(torch.zeros(2))
        self.scale = torch.nn.Parameter(torch.tensor(0.5))
        self.density = TinyHead()
        # loss_gradient_diagnostics reads these parameter names; they stay unused,
        # which it already handles through allow_unused=True.
        self.frequency = torch.nn.Module()
        self.frequency.projection = torch.nn.Linear(2, 2, bias=False)
        self.fusions = torch.nn.ModuleList()
        for _ in range(2):
            fusion = torch.nn.Module()
            fusion.value = torch.nn.Linear(2, 2, bias=False)
            self.fusions.append(fusion)

    def forward(self, frames, use_prior=True, return_aux=False, roi=None):
        batch, steps, _, height, width = frames.shape
        density = self.scale.expand(batch, 1, height // 8, width // 8) * 0.01
        auxiliary = (
            torch.nn.functional.avg_pool2d(density, 2, 2),
            torch.nn.functional.avg_pool2d(density, 4, 4),
        )
        return (density, auxiliary) if return_aux else density


class NoObserver:
    """Instrumentation reads the real module tree; this test targets dynamics only."""

    def __init__(self, model):
        self.metrics = {}
        self.active = False

    def begin(self, frames, detail=False, use_prior=True):
        self.active = False


class ReferenceDataset(torch.utils.data.Dataset):
    """Deterministic training samples with an observable augmentation switch."""

    def __init__(self, empty=()):
        self.split, self.augment = "train", True
        self.roi = torch.ones(64, 96)
        self.crop_size = (64, 64)
        self.empty, self.reads = set(empty), []

    def __len__(self):
        return 8

    def __getitem__(self, index):
        if self.augment:
            raise AssertionError("reference sampling must disable augmentation")
        self.reads.append(index)
        image = torch.linspace(0.0, 0.8, 3 * 64 * 96).reshape(1, 3, 64, 96)
        frames = image[:, :, :, 16:80] + (index + 1) * 0.01
        roi = torch.zeros(1, 8, 8) if index in self.empty else torch.ones(1, 8, 8)
        return {"frames": frames, "roi": roi, "frame_id": str(index)}


class ReferenceCalibrationCheck(unittest.TestCase):
    def small_model(self):
        from graftcount.models.counter import GRAFTCount

        return GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
            backbone_levels=4,
        )

    def test_training_references_use_equivalent_router_units_and_roundtrip(self):
        import tempfile
        from pathlib import Path

        from torch.utils.data import DataLoader, Subset

        from graftcount.models.counter import GRAFTCount

        base = ReferenceDataset(empty=(5,))
        nested = Subset(Subset(base, [7, 6, 5, 4, 3, 2, 1, 0]), [0, 1, 2, 3, 4, 5])
        data = DataLoader(nested, batch_size=2, shuffle=True)
        model = self.small_model().train()
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        identities = {name: id(value) for name, value in model.named_parameters()}
        random_state = torch.random.get_rng_state()
        info = calibration_api.calibrate_references(
            model, data, torch.device("cpu"), True, max_centers=3
        )
        self.assertEqual(info["indices"], [0, 2, 5])
        self.assertEqual(info["base_indices"], [7, 5, 2])
        self.assertEqual(base.reads, [7, 5, 2] * 2)
        self.assertEqual(info["used_indices"], [0, 5])
        self.assertEqual(info["frame_ids"], ["7", "2"])
        self.assertEqual(info["valid_centers"], 2)
        self.assertEqual(info["skipped_empty_roi_centers"], 1)
        self.assertEqual(info["geometry"]["sampling"], "center_crop")
        self.assertTrue(base.augment)
        self.assertTrue(model.training)
        torch.testing.assert_close(torch.random.get_rng_state(), random_state, rtol=0, atol=0)
        for name, value in model.named_parameters():
            self.assertEqual(id(value), identities[name])
            if not name.startswith("local.router."):
                torch.testing.assert_close(value, before[name], rtol=0, atol=0)
            self.assertIsNone(value.grad)
        scale = model.local.router_scale
        mean = model.local.router_mean
        torch.testing.assert_close(
            model.local.router.weight, before["local.router.weight"] * scale[None, :, None, None]
        )
        torch.testing.assert_close(
            model.local.router.bias,
            before["local.router.bias"] + before["local.router.weight"][:, :, 0, 0] @ mean,
        )
        self.assertEqual(info["optimizer_steps"], 0)
        self.assertEqual(
            info["passes"], ["descriptor_and_raw_score", "final_routing_scoring_amplitude"]
        )
        self.assertTrue(bool(model.reference_calibrated))
        torch.testing.assert_close(
            model.density.amplitude_reference,
            torch.tensor(info["log_rms_mean"]),
            rtol=1e-6,
            atol=1e-6,
        )
        torch.testing.assert_close(
            model.density.amplitude_scale, torch.tensor(info["amplitude_scale"])
        )
        self.assertTrue((model.density.amplitude_scale >= 0.1).all())
        for fusion, scale in zip(model.fusions, info["content_score_scale"]):
            self.assertTrue(bool(fusion.content_reference_set))
            self.assertAlmostEqual(float(fusion.content_scale), scale, places=6)
        fixed = {
            name: value.clone()
            for name, value in model.named_buffers()
            if "reference" in name or "value_scale" in name
        }
        frames, roi = torch.full((1, 1, 3, 64, 64), 0.25), torch.ones(1, 1, 8, 8)
        model.eval()
        with torch.no_grad():
            expected = model(frames, roi=roi)
            model(frames * 0.5, roi=roi)
        for name, value in fixed.items():
            torch.testing.assert_close(dict(model.named_buffers())[name], value, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "already fixed"):
            calibration_api.calibrate_references(model, data, torch.device("cpu"), True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reference.pt"
            checkpoint_io.write_checkpoint(
                path, {"model": model.state_dict(), "architecture": model.architecture}
            )
            saved = checkpoint_io.load_checkpoint(path)
            restored = GRAFTCount(**saved["architecture"]).eval()
            restored.load_state_dict(saved["model"], strict=True)
            self.assertTrue(bool(restored.reference_calibrated))
            for name, value in fixed.items():
                torch.testing.assert_close(
                    dict(restored.named_buffers())[name], value, rtol=0, atol=0
                )
            with torch.no_grad():
                torch.testing.assert_close(restored(frames, roi=roi), expected, rtol=0, atol=0)

    def test_calibration_rejects_empty_roi_and_restores_state_after_failure(self):
        from unittest.mock import patch

        from torch.utils.data import DataLoader

        base = ReferenceDataset(empty=range(8))
        model = self.small_model().eval()
        hook_count = len(model.density._forward_pre_hooks)
        with self.assertRaisesRegex(ValueError, "no training center with ROI support"):
            calibration_api.calibrate_references(
                model, DataLoader(base, batch_size=2), torch.device("cpu"), True
            )
        self.assertTrue(base.augment)
        self.assertFalse(model.training)
        self.assertFalse(bool(model.reference_calibrated))
        self.assertEqual(len(model.density._forward_pre_hooks), hook_count)
        base.empty.clear()
        with (
            patch.object(model, "forward", side_effect=RuntimeError("forward failed")),
            self.assertRaisesRegex(RuntimeError, "forward failed"),
        ):
            calibration_api.calibrate_references(
                model, DataLoader(base, batch_size=2), torch.device("cpu"), True
            )
        self.assertTrue(base.augment)
        self.assertFalse(model.training)
        self.assertFalse(bool(model.reference_calibrated))
        self.assertEqual(len(model.density._forward_pre_hooks), hook_count)

    def test_calibration_rejects_non_training_split_before_reading(self):
        from torch.utils.data import DataLoader

        base = ReferenceDataset()
        base.split = "test"
        with self.assertRaisesRegex(ValueError, "training split only"):
            calibration_api.calibrate_references(
                self.small_model(), DataLoader(base), torch.device("cpu"), True
            )
        self.assertEqual(base.reads, [])
        self.assertTrue(base.augment)

    def test_second_reference_pass_failure_rolls_back_reparameterization_and_all_units(self):
        from unittest.mock import patch

        from torch.utils.data import DataLoader

        base = ReferenceDataset()
        model = self.small_model().train()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        original = model.density.forward

        def fail_in_final_reference_pass(*args, **kwargs):
            if bool(model.local.router_reference_set):
                raise RuntimeError("second pass failed")
            return original(*args, **kwargs)

        with (
            patch.object(model.density, "forward", side_effect=fail_in_final_reference_pass),
            self.assertRaisesRegex(RuntimeError, "second pass failed"),
        ):
            calibration_api.calibrate_references(
                model, DataLoader(base, batch_size=2), torch.device("cpu"), True, max_centers=2
            )
        self.assertTrue(model.training)
        self.assertTrue(base.augment)
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0, msg=name)
        for module in model.modules():
            self.assertFalse(module._forward_hooks)
            self.assertFalse(module._forward_pre_hooks)


class EndToEndTrainingCheck(unittest.TestCase):
    def run_training(self, root, tag, extra=()):
        import json
        import sys
        from unittest.mock import patch

        out = root / tag
        # 32x32 fixtures: full-frame training, so the crop default does not apply.
        argv = [
            "graftcount",
            "train",
            "--dataset",
            "mall",
            "--data",
            str(root),
            "--out",
            str(out),
            "--epochs",
            "2",
            "--train-full-frame",
        ] + list(extra)
        with (
            patch.object(sys, "argv", argv),
            patch.object(workflows, "GRAFTCount", TinyCounter),
            patch("graftcount.engine.Observer", NoObserver),
        ):
            workflows.train_model(cli.arguments(), torch.device("cpu"))
        history = json.loads((out / "history.json").read_text(encoding="utf-8"))
        return out, history

    def build_dataset(self, root):
        from pathlib import Path

        import numpy as np
        from PIL import Image

        train = Path(root) / "train_data" / "1"
        test = Path(root) / "test_data" / "2"
        for directory in (train, test):
            (directory / "gt_points").mkdir(parents=True)
        for stem in ("0717", "0718", "0721"):
            Image.fromarray(np.full((32, 32), 60, np.uint8)).save(train / (stem + ".jpg"))
            np.save(train / "gt_points" / (stem + ".npy"), np.array([[16.0, 16.0]], np.float32))
        for stem in ("0801", "0802"):
            Image.fromarray(np.full((32, 32), 60, np.uint8)).save(test / (stem + ".jpg"))
            np.save(test / "gt_points" / (stem + ".npy"), np.array([[16.0, 16.0]], np.float32))

    def test_defaults_keep_the_constant_rate_and_the_raw_weights(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_dataset(root)
            _, history = self.run_training(root, "run_defaults")
            # Without --mall-holdout-validation Mall trains on all 800 frames and the
            # per-epoch score is the test split, which the history records explicitly.
            self.assertEqual([row["eval_split"] for row in history], ["test", "test"])
            # Every epoch uses the configured constant rate and raw weights.
            self.assertAlmostEqual(history[0]["lr"], 1e-5, places=12)
            self.assertAlmostEqual(history[1]["lr"], 1e-5, places=12)
            for row in history:
                self.assertNotIn("ema_decay", row)
                self.assertTrue(all(group["lr"] == row["lr"] for group in row["optimizer"]))
            self.assertEqual(history[0]["train"]["centers"], 3)
            self.assertEqual(history[0]["val"]["centers"], 2)  # the test split here

    def test_holdout_validation_removes_the_mall_frames_from_training(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_dataset(root)
            _, history = self.run_training(root, "run_holdout", ["--mall-holdout-validation"])
            self.assertEqual([row["eval_split"] for row in history], ["val", "val"])
            self.assertEqual(history[0]["train"]["centers"], 2)  # 0717, 0718
            self.assertEqual(history[0]["val"]["centers"], 1)  # 0721

    def test_reference_calibration_is_recorded_before_training(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        metadata = {"split": "train", "valid_centers": 3, "frame_ids": ["0717", "0718", "0721"]}
        calibrated = []
        original_pass = epoch_engine.run_epoch

        def calibrate(model, data, device, use_prior):
            self.assertEqual(data.dataset.split, "train")
            calibrated.append(model)
            return metadata

        def observed_pass(model, *args, **kwargs):
            self.assertEqual(calibrated, [model])
            return original_pass(model, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_dataset(root)
            with (
                patch.object(workflows, "calibrate_references", side_effect=calibrate) as reference,
                patch.object(workflows, "run_epoch", side_effect=observed_pass),
            ):
                out, _ = self.run_training(root, "run_reference")
            reference.assert_called_once()
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["reference_calibration"], metadata)
            self.assertEqual(
                checkpoint_io.load_checkpoint(out / "last.pt")["config"]["reference_calibration"],
                metadata,
            )

    def test_evaluation_and_checkpoints_use_the_raw_training_weights(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        trained_states = []
        evaluate_count = 0
        original_pass = epoch_engine.run_epoch

        def observe_pass(model, batches, device, use_prior, optimizer=None, **kwargs):
            nonlocal evaluate_count
            if optimizer is None and trained_states:
                for name, value in model.state_dict().items():
                    torch.testing.assert_close(value, trained_states[-1][name], rtol=0, atol=0)
                evaluate_count += 1
            result = original_pass(model, batches, device, use_prior, optimizer, **kwargs)
            if optimizer is not None:
                trained_states.append(
                    {name: value.detach().clone() for name, value in model.state_dict().items()}
                )
            return result

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.build_dataset(root)
            with patch.object(workflows, "run_epoch", side_effect=observe_pass):
                out, history = self.run_training(root, "run_raw", ["--lr", "2e-5"])
            self.assertEqual(len(trained_states), 2)
            self.assertEqual(evaluate_count, 2)
            self.assertTrue(all(row["lr"] == 2e-5 for row in history))
            for checkpoint in ("best.pt", "last.pt"):
                state = checkpoint_io.load_checkpoint(out / checkpoint)
                expected = trained_states[state["epoch"] - 1]
                for name, value in state["model"].items():
                    torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
                for key in ("lr_decay", "min_lr_ratio", "ema_decay"):
                    self.assertNotIn(key, state["config"])
            # The checks must exercise updated weights, not the untouched initializer.
            self.assertNotAlmostEqual(trained_states[-1]["scale"].item(), 0.5, places=6)


if __name__ == "__main__":
    unittest.main()
