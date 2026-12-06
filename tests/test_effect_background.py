"""ROI-external semantic amplitude must not set the alpha normalization units."""

import unittest

import torch

from graftcount.models.background import ReliabilityGatedBackgroundCorrection


class BackgroundEffectChecks(unittest.TestCase):
    @staticmethod
    def active_module(channels=1):
        module = ReliabilityGatedBackgroundCorrection(channels).eval()
        with torch.no_grad():
            # Exercise a non-identity learned classifier; the zero initialized
            # last layer would otherwise hide the normalization dependency.
            module.head[0].weight.fill_(0.25)
            module.head[0].bias.zero_()
            module.head[-1].weight.fill_(0.5)
            module.head[-1].bias.zero_()
        return module

    def test_outside_feature_amplitude_does_not_change_roi_alpha_or_count(self):
        module = self.active_module()
        support = torch.zeros(1, 1, 8, 8)
        support[:, :, :, :4] = 1
        module.set_reference(-torch.ones(4, 4), support)
        semantic = torch.ones(1, 1, 8, 8)
        change = torch.full_like(semantic, 0.2)
        outside_changed = semantic.clone()
        outside_changed[:, :, :, 4:] = 100
        density = torch.ones_like(support)
        with torch.no_grad():
            first, a = module(density, semantic, change, support)
            second, b = module(density, outside_changed, change, support)
        torch.testing.assert_close(a, b, rtol=0, atol=0)
        torch.testing.assert_close(first * support, second * support, rtol=0, atol=0)
        self.assertEqual(float((first * support).sum()), float((second * support).sum()))

    def test_all_ones_support_matches_full_frame_normalization(self):
        torch.manual_seed(74)
        module = self.active_module(3)
        semantic = torch.randn(2, 3, 4, 6)
        change = torch.rand_like(semantic)
        density = torch.ones(2, 1, 8, 12)
        with torch.no_grad():
            _, without_roi = module(density, semantic, change)
            _, all_roi = module(density, semantic, change, torch.ones_like(density))
        torch.testing.assert_close(without_roi, all_roi, rtol=1e-6, atol=1e-6)

    def test_empty_roi_has_finite_logits_and_no_correction(self):
        module = self.active_module(3)
        density = torch.randn(2, 1, 8, 12)
        semantic = torch.randn(2, 3, 4, 6)
        change = torch.rand_like(semantic)
        module.set_reference(torch.ones(4, 4), torch.ones(1, 1, 8, 12))
        empty = torch.zeros_like(density)
        with torch.no_grad():
            output, logits = module(density, semantic, change, empty)
        self.assertTrue(bool(logits.isfinite().all()))
        torch.testing.assert_close(output, density, rtol=0, atol=0)

    def test_change_input_can_control_only_the_fixed_count_correction(self):
        module = self.active_module()
        support = torch.ones(1, 1, 8, 8)
        semantic = torch.ones(1, 1, 8, 8)
        density = torch.full_like(support, 0.1)
        module.set_reference(-torch.ones(4, 4) * 0.1, support)
        with torch.no_grad():
            static, a = module(density, semantic, torch.zeros_like(semantic), support)
            changing, b = module(density, semantic, torch.ones_like(semantic), support)
            bypass, _ = module(
                density, semantic, torch.ones_like(semantic), support, apply_correction=False
            )
        self.assertGreater(float((a - b).abs().max()), 1e-4)
        self.assertGreater(float(((static - changing) * support).sum().abs()), 1e-4)
        torch.testing.assert_close(bypass, density, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
