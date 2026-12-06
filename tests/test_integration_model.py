"""Module boundaries: fixed RGB widths and inference-cache reuse in ChF training."""

import unittest
from copy import deepcopy

import torch

from graftcount.losses import OBJECTIVE_SETTINGS, CountingObjective
from graftcount.models.counter import GRAFTCount


def small_model(**options):
    return GRAFTCount(
        widths=(8, 8, 8, 16),
        depths=(1, 1, 1, 1),
        freq_width=8,
        local_width=8,
        attention_dim=8,
        state_width=4,
        decoder_width=8,
        **options,
    )


class ModelBoundaryChecks(unittest.TestCase):
    def test_four_stage_width_override_is_validated_before_forward(self):
        with self.assertRaisesRegex(ValueError, "coarse_width must match"):
            small_model(backbone_levels=4, coarse_width=8)
        with torch.no_grad():
            frames = torch.rand(1, 3, 3, 64, 64)
            for levels, width in ((4, 16), (3, 12)):
                model = small_model(backbone_levels=levels, coarse_width=width).eval()
                prediction = model(frames)
                self.assertEqual(prediction.shape, (1, 1, 8, 8))
                self.assertTrue(prediction.isfinite().all())


class ChFCacheChecks(unittest.TestCase):
    def test_joint_objective_inference_then_training_matches_fresh_gradients(self):
        settings = deepcopy(OBJECTIVE_SETTINGS)
        settings["aux_chf_weight"] = 0.4
        reused, fresh = CountingObjective(settings), CountingObjective(settings)
        target = torch.rand(2, 1, 8, 8)
        values = (torch.rand_like(target), torch.rand(2, 1, 4, 4), torch.rand(2, 1, 2, 2))
        with torch.inference_mode():
            reused(values[0], target, values[1:])
        for criterion in (reused.chf, reused.chf_coarse, reused.chf_final):
            self.assertTrue(criterion.real_template.is_inference())
        inputs = [[value.clone().requires_grad_() for value in values] for _ in range(2)]
        results, gradients = [], []
        for objective, batch in zip((reused, fresh), inputs):
            total, _ = objective(batch[0], target, batch[1:])
            results.append(total.detach())
            gradients.append(torch.autograd.grad(total, batch))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)
        for actual, expected in zip(*gradients):
            self.assertTrue(actual.isfinite().all())
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        for criterion in (reused.chf, reused.chf_coarse, reused.chf_final):
            self.assertFalse(criterion.real_template.is_inference())

    def test_direct_final_chf_terms_rebuilds_inference_cache_for_backward(self):
        objective = CountingObjective()
        target = torch.rand(1, 1, 8, 8)
        value = torch.rand_like(target)
        with torch.inference_mode():
            objective.final_chf_terms(value, target)
        prediction = value.clone().requires_grad_()
        _, smoothed = objective.final_chf_terms(prediction, target)
        smoothed.backward()
        self.assertTrue(prediction.grad.isfinite().all())
        self.assertFalse(objective.chf_final.real_template.is_inference())


if __name__ == "__main__":
    unittest.main()
