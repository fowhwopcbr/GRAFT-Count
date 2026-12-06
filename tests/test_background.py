"""Absolute temporal evidence, independent alpha supervision and count-unit correction."""

import unittest

import torch

from graftcount.models.background import ReliabilityGatedBackgroundCorrection
from graftcount.models.counter import GRAFTCount
from graftcount.models.temporal import BidirectionalTemporalReadout


class BackgroundChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def test_change_takes_absolute_value_before_averaging(self):
        x = torch.randn(1, 8, 4, 4)
        delta = torch.randn_like(x)
        static = torch.stack((x, x, x), 1)
        moving = torch.stack((x - delta, x, x + delta), 1)
        module = BidirectionalTemporalReadout(8, 4)
        torch.testing.assert_close(module(static), module(moving), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(module.absolute_change(static), torch.zeros_like(x))
        torch.testing.assert_close(module.absolute_change(moving), delta.abs())
        torch.testing.assert_close(module.absolute_change(moving.flip(1)), delta.abs())
        torch.testing.assert_close(module.absolute_change(x[:, None]), torch.zeros_like(x))

    def test_alpha_loss_cannot_update_semantics_or_motion(self):
        module = ReliabilityGatedBackgroundCorrection(8).train()
        # Nonzero weights exercise the input gradient path rather than hiding it
        # behind the zero-initialized classifier.
        torch.nn.init.normal_(module.head[-1].weight, std=0.1)
        density = torch.randn(1, 1, 8, 8, requires_grad=True)
        semantic = torch.randn(1, 8, 4, 4, requires_grad=True)
        change = torch.rand_like(semantic, requires_grad=True)
        roi = torch.ones_like(density)
        module.set_reference(torch.ones(4, 4), roi)
        output, logits = module(density, semantic, change, roi)
        torch.testing.assert_close(output, density, rtol=0, atol=0)
        loss, logs = module.supervision(
            logits, torch.zeros_like(density), torch.zeros_like(density), roi
        )
        loss.backward()
        self.assertIsNone(density.grad)
        self.assertIsNone(semantic.grad)
        self.assertIsNone(change.grad)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0)
        self.assertEqual(logs["background_empty_blocks"], 16)
        self.assertNotIn("bias", dict(module.named_parameters()))

    def test_signed_tails_and_empty_roi_are_not_background_labels(self):
        target = torch.zeros(1, 1, 8, 8)
        points = torch.zeros_like(target)
        roi = torch.ones_like(target)
        target[0, 0, 0, 0] = 0.01
        target[0, 0, 0, 1] = -0.01  # Signed cancellation must not produce an empty label.
        points[0, 0, 2, 2] = 1  # A still person is foreground, regardless of motion.
        roi[0, 0, 4:6, 4:6] = 0
        background, foreground = ReliabilityGatedBackgroundCorrection.reference_masks(
            target, points, roi
        )
        self.assertFalse(background[0, 0, 0, 0])
        self.assertTrue(foreground[0, 0, 1, 1])
        self.assertFalse(background[0, 0, 2, 2])
        logits = torch.zeros(1, 1, 4, 4, requires_grad=True)
        loss, _ = ReliabilityGatedBackgroundCorrection.supervision(logits, target, points, roi)
        loss.backward()
        self.assertEqual(float(logits.grad[0, 0, 0, 0]), 0)
        self.assertEqual(float(logits.grad[0, 0, 2, 2]), 0)
        self.assertGreater(float(logits.grad[0, 0, 1, 1]), 0)

    def test_correction_is_in_persons_and_does_not_scale_with_grid_size(self):
        module = ReliabilityGatedBackgroundCorrection(8).eval()
        for shape in ((8, 8), (12, 20), (9, 13)):
            density = torch.ones(1, 1, *shape)
            module.set_reference(torch.full((4, 4), -0.25), torch.ones_like(density))
            output, logits = module(density, torch.ones(1, 8, 4, 4), torch.zeros(1, 8, 4, 4))
            self.assertAlmostEqual(float((output - density).sum()), -2.0, places=5)
            torch.testing.assert_close(logits.sigmoid(), torch.full_like(logits, 0.5))
            bypass, _ = module(
                density, torch.ones(1, 8, 4, 4), torch.zeros(1, 8, 4, 4), apply_correction=False
            )
            torch.testing.assert_close(bypass, density, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "full-frame density geometry"):
            module(torch.ones(1, 1, 8, 8), torch.ones(1, 8, 4, 4), torch.zeros(1, 8, 4, 4))

    def test_correction_respects_fractional_and_changed_roi_support(self):
        module = ReliabilityGatedBackgroundCorrection(8).eval()
        reference = torch.ones(1, 1, 8, 8)
        reference[:, :, :, 4:] = 0
        reference[:, :, :2, :4] = 0.5
        module.set_reference(torch.full((4, 4), -1.0), reference)
        density = torch.zeros_like(reference)
        args = (density, torch.ones(1, 8, 4, 4), torch.zeros(1, 8, 4, 4))
        full, _ = module(*args, reference)
        # 8 supported blocks, alpha=.5, each contributes -.5 people.
        self.assertAlmostEqual(float((full * reference).sum()), -4.0, places=5)
        reduced = reference * 0.5
        partial, _ = module(*args, reduced)
        self.assertAlmostEqual(float((partial * reduced).sum()), -2.0, places=5)
        expanded, _ = module(*args, torch.ones_like(reference))
        self.assertAlmostEqual(float(expanded.sum()), -4.0, places=5)
        self.assertEqual(float(expanded[:, :, :, 4:].abs().sum()), 0)
        empty, _ = module(*args, torch.zeros_like(reference))
        self.assertTrue(torch.isfinite(empty).all())
        self.assertEqual(float(empty.abs().sum()), 0)

    def test_reference_roundtrip_and_atomic_validation(self):
        first = ReliabilityGatedBackgroundCorrection(8).eval()
        first.set_reference(torch.arange(16.0).reshape(4, 4), torch.ones(1, 1, 8, 12))
        second = ReliabilityGatedBackgroundCorrection(8).eval()
        second.load_state_dict(first.state_dict())
        torch.testing.assert_close(second.reference_roi, first.reference_roi)
        self.assertTrue(bool(second.calibrated))
        saved = second.bias.clone()
        with self.assertRaises(ValueError):
            second.set_reference(torch.zeros(4, 4), torch.zeros(1, 1, 8, 12))
        torch.testing.assert_close(second.bias, saved)

    def test_full_model_classifier_has_no_gradient_into_content(self):
        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
            backbone_levels=4,
        ).train()
        (density, auxiliary), logits = model(
            torch.rand(1, 3, 3, 64, 64), return_aux=True, return_background=True
        )
        loss, _ = model.background.supervision(
            logits, torch.zeros_like(density), torch.zeros_like(density), torch.ones_like(density)
        )
        loss.backward()
        for name, parameter in model.named_parameters():
            if not name.startswith("background."):
                self.assertIsNone(parameter.grad, name)
        self.assertGreater(float(model.background.head[-1].bias.grad.abs().sum()), 0)

    def test_observer_reconstructs_calibrated_output_and_roi_count(self):
        from graftcount.diagnostics.observer import Observer

        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
            backbone_levels=4,
        ).eval()
        frames = torch.rand(1, 3, 3, 64, 96)
        roi = torch.ones(1, 1, 8, 12)
        roi[:, :, :, 6:] = 0.5
        model.background.set_reference(torch.linspace(-0.2, 0.1, 16).reshape(4, 4), roi)
        with torch.no_grad():
            expected = model(frames, roi=roi)
            uncorrected = model(frames, roi=roi, apply_background=False)
        observer = Observer(model)
        try:
            with torch.no_grad():
                observer.begin(frames, True, True)
                output = model(frames, roi=roi)
                statistics, tensors = observer.finish()
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
            torch.testing.assert_close(tensors["final_density_raw"], output)
            torch.testing.assert_close(tensors["before_background_density"], uncorrected)
            self.assertLess(statistics["background_reconstruction_maxdiff"], 1e-6)
            self.assertLess(statistics["background_count_reconstruction_maxdiff"], 1e-6)
            torch.testing.assert_close(
                tensors["background.actual_roi_count_correction"],
                tensors["background.expected_roi_count_correction"],
                atol=1e-6,
                rtol=1e-5,
            )
        finally:
            observer.close()


if __name__ == "__main__":
    unittest.main()
