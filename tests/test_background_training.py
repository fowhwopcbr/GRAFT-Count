"""Synthetic checks for checkpoint-local, training-only background calibration."""

import math
import random
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import test_training_dynamics as dynamics
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from graftcount import calibration as calibration_api
from graftcount import checkpoints as checkpoint_io
from graftcount import cli
from graftcount import engine as epoch_engine
from graftcount import workflows
from graftcount.losses import OBJECTIVE_SETTINGS, CountingObjective
from graftcount.models.background import ReliabilityGatedBackgroundCorrection
from graftcount.models.counter import GRAFTCount


class BackgroundDataset(Dataset):
    def __init__(self):
        self.split, self.augment = "train", True
        self.roi = torch.ones(64, 96)
        self.crop_size = (64, 64)
        self.reads = []

    def __len__(self):
        return 5

    def __getitem__(self, index):
        if self.augment or self.crop_size != tuple(self.roi.shape):
            raise AssertionError("background calibration must use unaugmented full frames")
        self.reads.append(index)
        density = torch.zeros(1, 8, 12)
        density[0, 0, 0] = 1.0
        density[0, 0, 3] = 0.1  # Gaussian-tail-like mass: not reliable empty background.
        points = torch.zeros_like(density)
        points[0, 0, 0] = 1.0
        return {
            "frames": torch.full((3, 3, 64, 96), index / 10.0),
            "density": density,
            "point_map": points,
            "roi": torch.ones_like(density),
            "frame_id": str(index),
        }


class CalibrationCounter(torch.nn.Module):
    def __init__(self, alpha_values=None, error_values=None):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.1))
        self.background = ReliabilityGatedBackgroundCorrection(3)
        self.calls = []
        self.alpha_values = alpha_values
        self.error_values = error_values
        if alpha_values is not None:
            # A deterministic classifier fixture indexed by the encoded frame
            # intensity. Keep the actual background correction and its sigmoid;
            # do not change any parameter while sampling the fixed snapshot.
            self.background.head.register_forward_hook(self.fixed_alpha)

    def fixed_alpha(self, module, args, output):
        alpha = self.alpha_values[self.current_index]
        logit = (
            math.log(alpha / (1 - alpha)) if 0 < alpha < 1 else (-1000.0 if alpha == 0 else 1000.0)
        )
        return torch.full_like(output, logit)

    def forward(
        self, frames, use_prior=True, roi=None, apply_background=True, return_background=False
    ):
        self.calls.append((self.training, apply_background, tuple(frames.shape)))
        self.current_index = round(float(frames[0, 0, 0, 0, 0]) * 10)
        raw = self.scale.expand(frames.shape[0], 1, frames.shape[-2] // 8, frames.shape[-1] // 8)
        if self.error_values is not None:
            # Each reliable-background block has six cells in this fixture.
            raw = raw * 0 + self.error_values[self.current_index] / 6
        semantic = frames[:, frames.shape[1] // 2]
        prediction, logits = self.background(
            raw, semantic, torch.zeros_like(semantic), roi, apply_correction=apply_background
        )
        return (prediction, logits) if return_background else prediction


class BackgroundCalibrationChecks(unittest.TestCase):
    def test_full_frame_train_only_sampling_is_frozen_and_restores_all_states(self):
        dataset = BackgroundDataset()
        nested = Subset(Subset(dataset, [4, 3, 2, 1, 0]), [0, 2, 3, 4])
        batches = DataLoader(nested, batch_size=2, shuffle=True)
        model = CalibrationCounter().train()
        before = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.scale.grad = torch.tensor(7.0)
        random_before = random.getstate()
        numpy_before = np.random.get_state()
        torch_before = torch.random.get_rng_state()
        metadata = calibration_api.calibrate_background(
            model, batches, torch.device("cpu"), True, max_centers=3
        )
        self.assertEqual(metadata["indices"], [0, 1, 3])
        self.assertEqual(metadata["base_indices"], [4, 2, 0])
        self.assertEqual(metadata["frame_ids"], ["4", "2", "0"])
        self.assertEqual(dataset.reads, [4, 2, 0])
        self.assertEqual(metadata["geometry"]["sampling"], "full_frame")
        self.assertEqual(metadata["estimator"], "cross_fitted_shrunk_gated_bounded_least_squares")
        self.assertEqual(metadata["candidate_estimator"], "gated_bounded_least_squares")
        self.assertEqual(metadata["shrinkage"], 1.0)
        self.assertTrue(
            all(not training and not correction for training, correction, _ in model.calls)
        )
        self.assertTrue(
            all(shape[-2:] == (64, 96) and shape[0] == 1 for _, _, shape in model.calls)
        )
        self.assertTrue(dataset.augment)
        self.assertEqual(dataset.crop_size, (64, 64))
        self.assertTrue(model.training)
        self.assertEqual(random.getstate(), random_before)
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], numpy_before[0])
        np.testing.assert_array_equal(after_numpy[1], numpy_before[1])
        self.assertEqual(after_numpy[2:], numpy_before[2:])
        torch.testing.assert_close(torch.random.get_rng_state(), torch_before, rtol=0, atol=0)
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)
        self.assertEqual(model.scale.grad.item(), 7.0)
        self.assertTrue(bool(model.background.calibrated))
        self.assertEqual(metadata["unknown_blocks"], 2)
        self.assertEqual(metadata["block_sample_counts"][0], [0, 0, 3, 3])
        torch.testing.assert_close(
            model.background.bias[0, 0, 0, :2], torch.zeros(2), rtol=0, atol=0
        )
        self.assertAlmostEqual(model.background.bias[0, 0, 1, 1].item(), -1.2, places=6)
        self.assertAlmostEqual(metadata["block_error_std"][1][1], 0.0, places=6)
        torch.testing.assert_close(
            torch.tensor(metadata["block_bias_persons"]), model.background.bias[0, 0]
        )
        self.assertAlmostEqual(metadata["block_error_mse_before"][1][1], 0.36, places=6)
        self.assertAlmostEqual(metadata["block_error_mse_after"][1][1], 0.0, places=6)
        self.assertAlmostEqual(metadata["block_error_mse_legacy"][1][1], 0.09, places=6)

    def test_each_new_fixed_snapshot_gets_its_own_reference_without_using_the_previous_correction(
        self,
    ):
        model, dataset = CalibrationCounter().eval(), BackgroundDataset()
        batches = DataLoader(dataset)
        first = calibration_api.calibrate_background(model, batches, torch.device("cpu"), True)
        with torch.no_grad():
            model.scale.fill_(0.2)
        second = calibration_api.calibrate_background(model, batches, torch.device("cpu"), True)
        self.assertAlmostEqual(first["block_bias_persons"][1][1], -1.2, places=6)
        self.assertAlmostEqual(second["block_bias_persons"][1][1], -2.4, places=6)
        self.assertTrue(all(not correction for _, correction, _ in model.calls))
        restored = CalibrationCounter().eval()
        restored.load_state_dict(model.state_dict(), strict=True)
        sample = BackgroundDataset()
        sample.augment, sample.crop_size = False, (64, 96)
        batch = next(iter(DataLoader(sample)))
        with torch.no_grad():
            actual = model(batch["frames"], roi=batch["roi"])
            torch.testing.assert_close(
                restored(batch["frames"], roi=batch["roi"]), actual, rtol=0, atol=0
            )
            residual = model.background.block_sums(actual * batch["roi"] - batch["density"])
            background, _ = model.background.reference_masks(
                batch["density"], batch["point_map"], batch["roi"]
            )
            torch.testing.assert_close(
                residual[background], torch.zeros_like(residual[background]), atol=1e-6, rtol=0
            )
            # Foreground and Gaussian-tail blocks have no calibration evidence.
            before = model(batch["frames"], roi=batch["roi"], apply_background=False)
            untouched = model.background.block_sums((actual - before) * batch["roi"])
            torch.testing.assert_close(
                untouched[~background], torch.zeros_like(untouched[~background]), rtol=0, atol=0
            )

    @staticmethod
    def corrected_residuals(model):
        dataset = BackgroundDataset()
        dataset.augment, dataset.crop_size = False, (64, 96)
        errors, alphas = [], []
        with torch.no_grad():
            for batch in DataLoader(dataset):
                prediction, logits = model(
                    batch["frames"], roi=batch["roi"], return_background=True
                )
                residual = model.background.block_sums(prediction * batch["roi"] - batch["density"])
                errors.append(float(residual[0, 0, 1, 1]))
                alphas.append(float(logits[0, 0, 1, 1].sigmoid()))
        return torch.tensor(errors, dtype=torch.float64), torch.tensor(alphas, dtype=torch.float64)

    def test_varying_gate_calibration_minimizes_actual_gated_background_error(self):
        # A stable gated residual generalizes to a left-out center, so the
        # new checks retain the old LS optimum rather than disabling useful BG.
        errors = [0.5, 1.0, 1.5, 2.0, 0.0]
        requested_alpha = [0.25, 0.5, 0.75, 1.0, 0.0]
        model = CalibrationCounter(requested_alpha, errors).eval()
        metadata = calibration_api.calibrate_background(
            model, DataLoader(BackgroundDataset()), torch.device("cpu"), True
        )
        actual, alpha = self.corrected_residuals(model)
        uncorrected = torch.tensor(errors, dtype=torch.float64)
        expected = -(alpha * uncorrected).sum() / alpha.square().sum()
        fitted = float(model.background.bias[0, 0, 1, 1])
        self.assertEqual(metadata["shrinkage"], 1.0)
        self.assertAlmostEqual(fitted, float(expected), places=6)
        torch.testing.assert_close(actual, uncorrected + alpha * fitted, atol=3e-7, rtol=1e-6)
        # Compare actual forward passes with the former ungated mean rule.
        saved = model.background.bias.clone()
        with torch.no_grad():
            model.background.bias[0, 0, 1, 1] = -uncorrected.mean()
        old_actual, _ = self.corrected_residuals(model)
        with torch.no_grad():
            model.background.bias.copy_(saved)
        self.assertLess(float(actual.square().mean()), float(old_actual.square().mean()))
        self.assertAlmostEqual(
            metadata["block_error_mse_before"][1][1], float(uncorrected.square().mean()), places=5
        )
        self.assertAlmostEqual(
            metadata["block_error_mse_after"][1][1], float(actual.square().mean()), places=5
        )
        self.assertAlmostEqual(
            metadata["block_error_mse_legacy"][1][1], float(old_actual.square().mean()), places=5
        )
        # Moving the fitted value either way cannot improve this interior optimum.
        for offset in (-0.2, 0.2):
            with torch.no_grad():
                model.background.bias[0, 0, 1, 1] = fitted + offset
            perturbed, _ = self.corrected_residuals(model)
            self.assertGreater(float(perturbed.square().mean()), float(actual.square().mean()))
        with torch.no_grad():
            model.background.bias.copy_(saved)
        torch.testing.assert_close(torch.tensor(metadata["block_bias_persons"]), saved[0, 0])

    def test_small_gate_bounds_the_base_and_preserves_suppression_as_alpha_vanishes(self):
        corrections = []
        for alpha in (0.01, 1e-8):
            model = CalibrationCounter([alpha] * 5, [1.0] * 5).eval()
            metadata = calibration_api.calibrate_background(
                model, DataLoader(BackgroundDataset()), torch.device("cpu"), True
            )
            residual, actual_alpha = self.corrected_residuals(model)
            base = float(model.background.bias[0, 0, 1, 1])
            self.assertLessEqual(abs(base), 2.0 + 1e-6)
            if alpha == 0.01:
                self.assertAlmostEqual(base, -2.0, places=6)
                self.assertTrue(metadata["block_bias_clipped"][1][1])
                torch.testing.assert_close(
                    residual, torch.full_like(residual, 0.98), atol=3e-7, rtol=1e-6
                )
            self.assertAlmostEqual(metadata["block_bias_bound_persons"][1][1], 2.0, places=6)
            correction = (1 - residual).abs().max().item()
            self.assertLessEqual(correction, 2 * float(actual_alpha.max()) + 3e-7)
            corrections.append(correction)
        self.assertLess(corrections[1], corrections[0] * 1e-4)

    def test_zero_gate_and_unobserved_blocks_have_zero_finite_base(self):
        model = CalibrationCounter([0.0] * 5, [1.0] * 5).eval()
        metadata = calibration_api.calibrate_background(
            model, DataLoader(BackgroundDataset()), torch.device("cpu"), True
        )
        self.assertTrue(torch.isfinite(model.background.bias).all())
        torch.testing.assert_close(
            model.background.bias, torch.zeros_like(model.background.bias), rtol=0, atol=0
        )
        residual, alpha = self.corrected_residuals(model)
        torch.testing.assert_close(alpha, torch.zeros_like(alpha), rtol=0, atol=0)
        torch.testing.assert_close(residual, torch.ones_like(residual), atol=3e-7, rtol=1e-6)
        self.assertEqual(metadata["block_sample_counts"][0][:2], [0, 0])
        self.assertEqual(metadata["zero_alpha_blocks"], 14)

    def test_non_train_and_failure_leave_mode_geometry_and_references_intact(self):
        dataset, model = BackgroundDataset(), CalibrationCounter().eval()
        dataset.split = "test"
        with self.assertRaisesRegex(ValueError, "training split only"):
            calibration_api.calibrate_background(
                model, DataLoader(dataset), torch.device("cpu"), True
            )
        self.assertEqual(dataset.reads, [])
        dataset.split = "train"
        with (
            patch.object(model, "forward", side_effect=RuntimeError("failed")),
            self.assertRaisesRegex(RuntimeError, "failed"),
        ):
            calibration_api.calibrate_background(
                model, DataLoader(dataset), torch.device("cpu"), True
            )
        self.assertTrue(dataset.augment)
        self.assertEqual(dataset.crop_size, (64, 64))
        self.assertFalse(model.training)
        self.assertFalse(bool(model.background.calibrated))

    def test_inconsistent_roi_fails_atomically(self):
        class ChangingROI(BackgroundDataset):
            def __getitem__(self, index):
                result = super().__getitem__(index)
                if index == 1:
                    result["roi"][0, -1, -1] = 0.0
                return result

        dataset, model = ChangingROI(), CalibrationCounter()
        with self.assertRaisesRegex(ValueError, "same full-frame ROI"):
            calibration_api.calibrate_background(
                model, DataLoader(dataset), torch.device("cpu"), True
            )
        self.assertFalse(bool(model.background.calibrated))
        self.assertTrue(dataset.augment)
        self.assertEqual(dataset.crop_size, (64, 64))


class SnapshotCounter(dynamics.TinyCounter):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.background = ReliabilityGatedBackgroundCorrection(3)

    def forward(
        self,
        frames,
        use_prior=True,
        return_aux=False,
        roi=None,
        return_background=False,
        apply_background=True,
    ):
        raw, auxiliary = super().forward(frames, use_prior, True, roi)
        semantic = frames[:, frames.shape[1] // 2]
        raw, logits = self.background(
            raw, semantic, torch.zeros_like(semantic), roi, apply_correction=apply_background
        )
        result = (raw, auxiliary) if return_aux else raw
        return (result, logits) if return_background else result


class BackgroundTrainingChecks(unittest.TestCase):
    def test_smoke_checks_calibrated_full_frame_checkpoint_roundtrip(self):
        import io
        import json
        import sys

        def tiny_model(**kwargs):
            kwargs.update(
                widths=(8, 8, 8, 8),
                depths=(1, 1, 1, 1),
                freq_width=8,
                local_width=8,
                attention_dim=8,
                state_width=4,
                decoder_width=8,
                grids=((4, 4), (2, 2)),
                dropout=0.0,
                backbone_weights=None,
            )
            return GRAFTCount(**kwargs)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dynamics.EndToEndTrainingCheck().build_dataset(root)
            from PIL import Image

            for image in root.rglob("*.jpg"):
                Image.fromarray(np.full((64, 96), 60, np.uint8)).save(image)
            argv = [
                "graftcount",
                "smoke",
                "--dataset",
                "mall",
                "--data",
                str(root),
                "--crop",
                "64",
                "--device",
                "cpu",
            ]
            output = io.StringIO()
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "stdout", output),
                patch.object(workflows, "GRAFTCount", side_effect=tiny_model),
            ):
                workflows.smoke(cli.arguments(), torch.device("cpu"))
            metadata = json.loads(output.getvalue())
            self.assertEqual(metadata["train_shape"][-2:], [64, 64])
            self.assertEqual(metadata["reload_shape"][-2:], [64, 96])
            self.assertEqual(
                metadata["background_calibration"]["geometry"]["sampling"], "full_frame"
            )
            self.assertEqual(metadata["background_calibration"]["split"], "train")
            self.assertGreater(metadata["head_update_max"], 0.0)
            self.assertEqual(metadata["reload_max_error"], 0.0)

    def test_alpha_supervision_does_not_change_main_gradients_or_primary_loss(self):
        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
        )
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["final_chf_weight"] = 0.0
        objective = CountingObjective(settings)
        sample = {
            "frames": torch.rand(1, 3, 3, 64, 64),
            "density": torch.zeros(1, 1, 8, 8),
            "roi": torch.ones(1, 1, 8, 8),
            "point_map": torch.zeros(1, 1, 8, 8),
            "count": torch.zeros(1),
            "frame_id": ["fixture"],
        }
        model.train()
        torch.manual_seed(110)
        raw, auxiliary = model(sample["frames"], return_aux=True, roi=sample["roi"])
        primary_loss, primary_logs = objective(
            raw, sample["density"], auxiliary, uncertainty=model.loss_uncertainty
        )
        names, parameters = zip(
            *[
                (name, parameter)
                for name, parameter in model.named_parameters()
                if not name.startswith("background.")
            ]
        )
        expected = torch.autograd.grad(primary_loss, parameters, allow_unused=True)
        torch.manual_seed(110)
        result = epoch_engine.run_epoch(
            model,
            [sample],
            torch.device("cpu"),
            True,
            torch.optim.SGD(model.parameters(), lr=0.0),
            objective=objective,
        )
        self.assertGreater(result["alpha_loss"], 0.0)
        self.assertAlmostEqual(
            result["total_loss"], primary_logs["total_loss"] + result["alpha_loss"], places=5
        )
        for name, parameter, gradient in zip(names, parameters, expected):
            if gradient is None:
                self.assertIsNone(parameter.grad, name)
            else:
                torch.testing.assert_close(parameter.grad, gradient, rtol=1e-5, atol=1e-6, msg=name)
        self.assertGreater(model.background.head[-1].bias.grad.abs().sum().item(), 0.0)

    def test_calibration_runs_between_updates_and_evaluation_and_is_saved_per_snapshot(self):
        import json
        import sys

        order, states = [], []
        helper = dynamics.EndToEndTrainingCheck()
        original_pass = epoch_engine.run_epoch

        def observed_pass(model, *args, **kwargs):
            is_train = kwargs.get("optimizer") is not None or len(args) > 3 and args[3] is not None
            order.append("train" if is_train else "eval")
            return original_pass(model, *args, **kwargs)

        def calibrate(model, data, device, use_prior):
            order.append("calibrate")
            self.assertEqual(data.dataset.split, "train")
            number = order.count("calibrate")
            model.background.set_reference(
                torch.full((4, 4), -0.01 * number), torch.ones(1, 1, 4, 4)
            )
            states.append(model.scale.detach().clone())
            return {"split": "train", "snapshot": number}

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            helper.build_dataset(root)
            out = root / "snapshots"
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
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(workflows, "GRAFTCount", SnapshotCounter),
                patch("graftcount.engine.Observer", dynamics.NoObserver),
                patch.object(workflows, "calibrate_background", side_effect=calibrate),
                patch.object(workflows, "run_epoch", side_effect=observed_pass),
            ):
                workflows.train_model(cli.arguments(), torch.device("cpu"))
            self.assertEqual(order, ["train", "calibrate", "eval"] * 2)
            history = json.loads((out / "history.json").read_text(encoding="utf-8"))
            for index, row in enumerate(history, 1):
                self.assertEqual(
                    row["background_calibration"],
                    {"split": "train", "snapshot": index, "epoch": index},
                )
            for name in ("best.pt", "last.pt"):
                state = checkpoint_io.load_checkpoint(out / name)
                self.assertEqual(
                    state["config"]["background_calibration"]["snapshot"], state["epoch"]
                )
                torch.testing.assert_close(
                    state["model"]["scale"], states[state["epoch"] - 1], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    state["model"]["background.bias"],
                    torch.full((1, 1, 4, 4), -0.01 * state["epoch"]),
                )


if __name__ == "__main__":
    unittest.main()
