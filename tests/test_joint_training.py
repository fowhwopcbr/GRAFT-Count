"""Current-center joint loss, label mass and single-forward training checks."""

import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch.utils.data import RandomSampler

from graftcount import data as dataset_api
from graftcount import engine as epoch_engine
from graftcount.chf import CharacteristicFunctionLoss
from graftcount.losses import OBJECTIVE_SETTINGS, CountingObjective, sum_pool_density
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
    )


class JointTrainingChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_uncertainty_cannot_reduce_a_zero_error_objective_below_zero(self):
        objective = CountingObjective()
        prediction = torch.zeros(1, 1, 8, 8)
        auxiliary = (torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 2, 2))
        for value in (-100.0, -5.0, -1.0, 0.0, 2.0, 100.0):
            uncertainty = torch.tensor([value, value], requires_grad=True)
            total, logs = objective(
                prediction, prediction.clone(), auxiliary, uncertainty=uncertainty
            )
            self.assertTrue(torch.isfinite(total))
            self.assertGreaterEqual(total.item(), 0.0)
            (gradient,) = torch.autograd.grad(total, uncertainty)
            self.assertTrue(gradient.isfinite().all())
            self.assertGreaterEqual(
                logs["aux_chf_weight"],
                OBJECTIVE_SETTINGS["aux_chf_weight"]
                * OBJECTIVE_SETTINGS["uncertainty_min_multiplier"]
                - 1e-7,
            )
            self.assertLessEqual(
                logs["aux_chf_weight"], OBJECTIVE_SETTINGS["aux_chf_weight"] + 1e-6
            )

    def test_projection_keeps_uncertainty_trainable_at_both_boundaries(self):
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["aux_chf_weight"] = 0.4
        objective = CountingObjective(settings)
        uncertainty = torch.nn.Parameter(torch.tensor([-5.0, 20.0]))
        objective.project_uncertainty_(uncertainty)
        torch.testing.assert_close(uncertainty, torch.tensor([0.0, objective.max_log_sigma]))
        prediction = torch.zeros(1, 1, 8, 8)
        auxiliary = (torch.zeros(1, 1, 4, 4), torch.zeros(1, 1, 2, 2))
        total, _ = objective(prediction, prediction.clone(), auxiliary, uncertainty=uncertainty)
        (gradient,) = torch.autograd.grad(total, uncertainty)
        # A zero-error loss should prefer the lower boundary, and the upper
        # boundary must still have a gradient that can move it back inward.
        torch.testing.assert_close(gradient, torch.ones(2))

    def test_joint_losses_match_author_chf_and_preserve_inputs(self):
        prediction = torch.randn(2, 1, 8, 8, requires_grad=True)
        target = torch.rand_like(prediction)
        auxiliary = (
            torch.randn(2, 1, 4, 4, requires_grad=True),
            torch.randn(2, 1, 2, 2, requires_grad=True),
        )
        before = target.clone()
        fine_target = sum_pool_density(target)
        expected_fine = CharacteristicFunctionLoss(15, 0.01, 16, 0)(
            auxiliary[0].clone(), fine_target.clone()
        )
        expected_coarse = CharacteristicFunctionLoss(7, 0.01, 32, 0)(
            auxiliary[1].clone(), sum_pool_density(fine_target).clone()
        )
        expected_final = CharacteristicFunctionLoss(15, 0.01, 8, 0)(
            prediction.clone(), target.clone()
        )
        per_sample = torch.stack(
            [
                CharacteristicFunctionLoss(15, 0.01, 8, 0)(p.clone(), g.clone())
                for p, g in zip(prediction.split(1), target.split(1))
            ]
        )
        expected_smoothed = torch.nn.functional.smooth_l1_loss(
            per_sample, torch.zeros_like(per_sample), beta=0.125
        )
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["aux_chf_weight"] = 0.4
        loss, logs = CountingObjective(settings)(prediction, target, auxiliary)
        self.assertAlmostEqual(logs["aux_chf_fine"], expected_fine.item(), places=6)
        self.assertAlmostEqual(logs["aux_chf_coarse"], expected_coarse.item(), places=6)
        self.assertAlmostEqual(logs["final_chf_raw"], expected_final.item(), places=6)
        self.assertAlmostEqual(logs["final_chf_loss"], expected_smoothed.item(), places=6)
        self.assertAlmostEqual(
            logs["total_loss"],
            logs["loss_density"]
            + OBJECTIVE_SETTINGS["count_weight"] * logs["count_loss"]
            + settings["aux_chf_weight"] * (logs["aux_chf_fine"] + logs["aux_chf_coarse"]) / 2
            + 0.2 * logs["final_chf_loss"],
            places=4,
        )
        torch.testing.assert_close(target, before, rtol=0, atol=0)
        torch.testing.assert_close(fine_target.sum((-2, -1)), target.sum((-2, -1)))
        loss.backward()
        for tensor in (prediction, *auxiliary):
            self.assertTrue(tensor.grad.isfinite().all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)
        self.assertFalse(any("temporal" in key or "sr_" in key for key in logs))

    def test_disabled_auxiliary_skips_criteria_gradients_and_sigma_penalty(self):
        objective = CountingObjective()
        self.assertEqual(objective.settings["aux_chf_weight"], 0.0)
        prediction = torch.randn(1, 1, 8, 8, requires_grad=True)
        target = torch.rand_like(prediction)
        auxiliary = (
            torch.randn(1, 1, 4, 4, requires_grad=True),
            torch.randn(1, 1, 2, 2, requires_grad=True),
        )
        uncertainty = torch.tensor([0.7, 0.1], requires_grad=True)
        with (
            patch.object(objective.chf, "forward", side_effect=AssertionError("aux fine called")),
            patch.object(
                objective.chf_coarse, "forward", side_effect=AssertionError("aux coarse called")
            ),
            patch.object(
                objective.chf_final, "forward", wraps=objective.chf_final.forward
            ) as final,
        ):
            loss, logs, terms = objective(
                prediction, target, auxiliary, return_terms=True, uncertainty=uncertainty
            )
            final.assert_called()
        self.assertEqual(logs["aux_chf_loss"], 0.0)
        self.assertEqual(logs["aux_chf_weight"], 0.0)
        self.assertAlmostEqual(logs["uncertainty_penalty"], 0.1, places=6)
        self.assertGreater(terms["final_chf"].item(), 0)
        changed, _ = objective(prediction, target, auxiliary, uncertainty=torch.tensor([1.3, 0.1]))
        torch.testing.assert_close(loss, changed)
        gradients = torch.autograd.grad(
            loss, (*auxiliary, uncertainty), allow_unused=True, retain_graph=True
        )
        self.assertEqual(gradients[:2], (None, None))
        self.assertEqual(gradients[2][0].item(), 0.0)
        (zero_gradient,) = torch.autograd.grad(terms["auxiliary"], prediction)
        self.assertEqual(zero_gradient.count_nonzero().item(), 0)

    def test_return_aux_does_not_change_density_output(self):
        model = small_model().eval()
        # Exercise a learned conditioner too; zero initialization alone would
        # conceal an accidental return_aux-dependent gate bypass.
        with torch.no_grad():
            for conditioner in model.chf_conditioners:
                for parameter in conditioner.parameters():
                    parameter.data.normal_(std=0.1)
        frames = torch.rand(1, 3, 3, 64, 64)
        with torch.no_grad():
            baseline = model(frames)
            prediction, auxiliary = model(frames, return_aux=True)
        torch.testing.assert_close(prediction, baseline, rtol=0, atol=0)
        self.assertEqual([tuple(x.shape) for x in auxiliary], [(1, 1, 4, 4), (1, 1, 2, 2)])

    def test_training_step_has_only_one_model_forward_and_no_neighbor_input(self):
        model = small_model()
        before = {name: value.clone() for name, value in model.state_dict().items()}
        sample = {
            "frames": torch.rand(1, 3, 3, 64, 64),
            "density": torch.rand(1, 1, 8, 8),
            "roi": torch.ones(1, 1, 8, 8),
            "point_map": torch.zeros(1, 1, 8, 8),
            "count": torch.tensor([1.0]),
            "frame_id": ["0001"],
        }
        optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
        rows = []
        with patch.object(model, "forward", wraps=model.forward) as forward:
            result = epoch_engine.run_epoch(
                model,
                [sample],
                torch.device("cpu"),
                True,
                optimizer,
                rows,
                objective=CountingObjective(),
            )
        self.assertEqual(forward.call_count, 1)
        self.assertEqual(result["optimizer_steps"], 1)
        self.assertEqual(result["model_forward_calls"], 1)
        self.assertEqual(result["centers"], 1)
        self.assertEqual(rows[0][0], "0001")
        self.assertGreater(
            result["loss_gradients_first_batch"]["density_head"]["final_to_primary_ratio"], 0
        )
        for group in result["loss_gradients_first_batch"].values():
            self.assertEqual(group["weighted_gradient_norms"]["auxiliary"], 0.0)
            self.assertEqual(group["aux_to_primary_ratio"], 0.0)
            self.assertIsNone(group["aux_primary_cosine"])
        self.assertAlmostEqual(
            result["final_chf_to_density_ratio"],
            result["final_chf_weighted"] / result["loss_density"],
        )
        self.assertFalse(any("temporal" in key or "sr_" in key for key in result))
        for name, value in model.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_training_loader_keeps_independent_shuffled_centers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "train_data/1"
            (folder / "gt_points").mkdir(parents=True)
            for frame in (1, 2, 3):
                Image.new("RGB", (64, 64)).save(folder / f"{frame:04d}.jpg")
                np.save(folder / "gt_points" / f"{frame:04d}.npy", [[20.0, 20.0]])
            cfg = {"dataset": "mall", "clip_length": 3, "crop": 64, "batch_size": 1}
            batches = dataset_api.build_loader(root, "train", cfg, 0)
            self.assertIsInstance(batches.sampler, RandomSampler)
            self.assertEqual(len(batches), 3)
            batch = next(iter(batches))
            self.assertEqual(tuple(batch["frames"].shape), (1, 3, 3, 64, 64))
            self.assertNotIn("temporal_valid", batch)

    def test_objective_uses_its_saved_config_instead_of_global_defaults(self):
        cfg = deepcopy(OBJECTIVE_SETTINGS)
        cfg["final_frequency"]["step"], cfg["final_frequency"]["tik"] = 3, 0.02
        cfg["final_chf_weight"], cfg["count_weight"], cfg["aux_chf_weight"] = 0.37, 0.4, 0.6
        cfg["final_chf_beta"] = 0.25
        objective = CountingObjective(cfg)
        cfg["final_frequency"]["step"] = 99  # Caller mutations must not change this instance.
        self.assertEqual(objective.chf_final.chf_step, 3)
        self.assertEqual(objective.chf_final.chf_tik, 0.02)
        self.assertEqual(objective.settings["final_frequency"]["step"], 3)
        prediction, target = torch.randn(2, 1, 8, 8, requires_grad=True), torch.rand(2, 1, 8, 8)
        aux = (torch.randn(2, 1, 4, 4), torch.randn(2, 1, 2, 2))
        loss, logs = objective(prediction, target, aux)
        expected = (
            logs["loss_density"]
            + 0.4 * logs["count_loss"]
            + 0.6 * logs["aux_chf_loss"]
            + 0.37 * logs["final_chf_loss"]
        )
        self.assertAlmostEqual(loss.item(), expected, places=4)
        invalid = deepcopy(OBJECTIVE_SETTINGS)
        invalid["final_frequency"]["sample_step"] = 16
        with self.assertRaisesRegex(ValueError, "actual stride 8"):
            CountingObjective(invalid)

    def test_gradient_logging_does_not_change_the_optimizer_update(self):
        first = small_model()
        second = deepcopy(first)
        sample = {
            "frames": torch.rand(1, 3, 3, 64, 64),
            "density": torch.rand(1, 1, 8, 8),
            "roi": torch.ones(1, 1, 8, 8),
            "point_map": torch.zeros(1, 1, 8, 8),
            "count": torch.tensor([1.0]),
            "frame_id": ["0001"],
        }
        first_optimizer = torch.optim.SGD(first.parameters(), lr=0.001)
        torch.manual_seed(11)
        epoch_engine.run_epoch(
            first,
            [sample],
            torch.device("cpu"),
            True,
            first_optimizer,
            objective=CountingObjective(),
        )
        second.train()
        second_optimizer = torch.optim.SGD(second.parameters(), lr=0.001)
        torch.manual_seed(11)
        prediction, auxiliary = second(sample["frames"], return_aux=True)
        loss, _ = CountingObjective()(
            prediction, sample["density"], auxiliary, uncertainty=second.loss_uncertainty
        )
        second_optimizer.zero_grad()
        loss.backward()
        second_optimizer.step()
        CountingObjective().project_uncertainty_(second.loss_uncertainty)
        for name, parameter in first.named_parameters():
            torch.testing.assert_close(
                parameter, dict(second.named_parameters())[name], rtol=0, atol=0
            )

    def test_final_chf_smooths_each_sample_and_its_gradient_vanishes_near_target(self):
        objective = CountingObjective()
        target = torch.zeros(2, 1, 8, 8)
        prediction = target.clone()
        prediction[0, 0, 2, 3], prediction[1, 0, 4, 5] = 0.01, 2.0
        raw, smoothed = objective.final_chf_terms(prediction, target)
        individual = [
            objective.final_chf_terms(p, g)[1] for p, g in zip(prediction.split(1), target.split(1))
        ]
        torch.testing.assert_close(smoothed, torch.stack(individual).mean())
        direction = torch.randn(1, 1, 8, 8)
        norms = []
        for scale in (0.001, 0.0001, 0.0):
            value = (direction * scale).requires_grad_()
            _, loss = objective.final_chf_terms(value, torch.zeros_like(value))
            (gradient,) = torch.autograd.grad(loss, value)
            self.assertTrue(gradient.isfinite().all())
            norms.append(gradient.norm().item())
        self.assertAlmostEqual(norms[0] / norms[1], 10.0, places=4)
        self.assertEqual(norms[2], 0.0)


if __name__ == "__main__":
    unittest.main()
