"""The cost probe must include the same independent alpha update as training."""

import unittest
from unittest.mock import patch

import torch

from graftcount import engine as epoch_engine
from graftcount.diagnostics import profiling
from graftcount.models.counter import GRAFTCount


class ProfileIntegrationChecks(unittest.TestCase):
    def test_synthetic_step_updates_alpha_and_allocates_its_real_adam_state(self):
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
        )
        original_optimizer = epoch_engine.make_optimizer
        optimizers = []

        def capture_optimizer(model, cfg):
            optimizer = original_optimizer(model, cfg)
            optimizers.append(optimizer)
            return optimizer

        with (
            patch("graftcount.models.counter.GRAFTCount", return_value=model),
            patch("graftcount.engine.make_optimizer", side_effect=capture_optimizer),
        ):
            result = profiling.measure((64, 64), 1, 1, torch.device("cpu"), None)
        self.assertEqual(len(optimizers), 1)
        optimizer = optimizers[0]
        for name, parameter in model.background.head.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertIn(parameter, optimizer.state, name)
            state = optimizer.state[parameter]
            self.assertEqual(float(state["step"]), 1.0)
            self.assertEqual(state["exp_avg"].shape, parameter.shape)
            self.assertEqual(state["exp_avg_sq"].shape, parameter.shape)
        self.assertGreater(float(model.background.head[-1].bias.detach().abs().sum()), 0.0)
        self.assertFalse(bool(model.background.calibrated))
        self.assertEqual(result["profile_scope"], "synthetic_optimizer_step")
        self.assertTrue(result["includes_alpha_supervision"])
        self.assertEqual(result["implementation"], model.architecture["implementation"])
        self.assertIn("per_checkpoint_background_calibration", result["excludes"])
        groups = {item["group"]: item for item in result["optimizer"]}
        self.assertEqual(groups["frequency_content"]["weight_decay"], 0.0)
        self.assertEqual(groups["remaining"]["weight_decay"], 1e-4)
        self.assertTrue(all(item["lr"] == 1e-5 for item in groups.values()))


if __name__ == "__main__":
    unittest.main()
