"""Amplitude transport, terminal count gain, ROI and fixed reference checks."""

import math
import unittest

import torch

from graftcount.models.attention import SpectralResidualGate
from graftcount.models.counter import GRAFTCount
from graftcount.models.decoder import DensityDecoder


def small_model():
    return GRAFTCount(
        widths=(8, 8, 8, 8),
        depths=(1, 1, 1, 1),
        freq_width=8,
        local_width=8,
        attention_dim=8,
        state_width=4,
        decoder_width=8,
        backbone_levels=4,
    ).eval()


class AmplitudeChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_gate_keeps_rgb_and_raw_amplitude_with_fixed_units(self):
        gate = SpectralResidualGate(8).eval()
        with torch.no_grad():
            gate.value_scale.fill_(100.0)
            gate.scores.weight.normal_(std=0.1)
        spatial = torch.randn(1, 8, 4, 4) * 10
        readout = torch.randn_like(spatial) * 0.1
        first = gate(spatial, readout)
        doubled = gate(spatial, 2 * readout)
        torch.testing.assert_close(doubled - spatial, 2 * (first - spatial), atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(
            gate(spatial, torch.zeros_like(readout)), spatial, rtol=0, atol=0
        )
        gate.scores.weight.data.zero_()
        bias = torch.full((1, 1, 1, 1), math.log(3.0))
        expected = spatial + 100 * 0.1 * 0.75 * readout
        torch.testing.assert_close(gate(spatial, readout, chf_bias=bias), expected)

    def test_density_gain_preserves_shape_zero_and_roi_mass(self):
        decoder = DensityDecoder((8, 8, 8, 8), 8).eval()
        base = torch.arange(64, dtype=torch.float32).reshape(1, 1, 8, 8) / 100
        handle = decoder.density_head.register_forward_hook(lambda m, a, o: base)
        inputs = (torch.zeros(1, 8, 8, 8), torch.zeros(1, 8, 4, 4), torch.zeros(1, 8, 2, 2))
        z = torch.tensor([[math.log(2.0), 0.0, 0.0, 0.0]])
        try:
            baseline = decoder(*inputs, scalars=z)
            torch.testing.assert_close(baseline, base, rtol=0, atol=0)
            mask = torch.linspace(0, 1, 64).reshape_as(base)
            count = (baseline * mask).sum()
            (gradient,) = torch.autograd.grad(count, decoder.amplitude_weight)
            torch.testing.assert_close(gradient, 0.5 * (base * mask).sum() * z[0])
            with torch.no_grad():
                decoder.amplitude_weight[0] = 1.0
            scaled = decoder(*inputs, scalars=z)
            torch.testing.assert_close(scaled, base * (4 / 3))
            self.assertEqual(scaled[0, 0, 0, 0].item(), 0.0)
            torch.testing.assert_close((scaled * mask).sum(), (4 / 3) * (base * mask).sum())
        finally:
            handle.remove()

    def test_roi_rms_excludes_outside_query_statistics(self):
        feature = torch.ones(1, 2, 4, 4, requires_grad=True)
        roi = torch.zeros(1, 1, 4, 4)
        roi[:, :, :2] = 1
        changed = feature.detach().clone()
        changed[:, :, 2:] = 100
        torch.testing.assert_close(
            GRAFTCount.log_rms(feature, roi), GRAFTCount.log_rms(changed, roi), rtol=0, atol=0
        )
        torch.testing.assert_close(
            GRAFTCount.log_rms(feature, torch.ones_like(roi)),
            GRAFTCount.log_rms(feature),
            rtol=0,
            atol=0,
        )
        empty = GRAFTCount.log_rms(feature, torch.zeros_like(roi))
        empty.sum().backward()
        self.assertTrue(empty.isfinite().all())
        self.assertTrue(feature.grad.isfinite().all())

    def test_fixed_references_are_parameter_free_and_roundtrip(self):
        model = small_model()
        before = {n: p.clone() for n, p in model.named_parameters()}
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            model.set_reference_stats([0.0, 1000.0, 0.0, 0.0])
        self.assertFalse(model.reference_calibrated.item())
        torch.testing.assert_close(model.density.amplitude_reference, torch.zeros(4))
        reference = torch.tensor([math.log(0.05), math.log(20), math.log(0.02), math.log(3)])
        model.set_reference_stats(reference)
        torch.testing.assert_close(model.fusions[0].gate.value_scale, torch.tensor(400.0))
        torch.testing.assert_close(model.fusions[1].gate.value_scale, torch.tensor(150.0))
        for n, p in model.named_parameters():
            torch.testing.assert_close(p, before[n], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "already fixed"):
            model.set_reference_stats(reference)
        reloaded = small_model()
        reloaded.load_state_dict(model.state_dict())
        self.assertTrue(reloaded.reference_calibrated.item())
        torch.testing.assert_close(reloaded.density.amplitude_reference, reference)
        torch.testing.assert_close(reloaded.fusions[0].gate.value_scale, torch.tensor(400.0))

    def test_amplitude_reaches_final_count_through_terminal_route(self):
        model = small_model()
        for fusion in model.fusions:
            fusion.gate.residual_gain.data.zero_()  # isolate the terminal route
        frames = torch.rand(1, 3, 3, 64, 96)
        captured = []
        capture = model.density.register_forward_pre_hook(
            lambda m, a, k: captured.append(k["scalars"].detach()), with_kwargs=True
        )
        with torch.no_grad():
            model(frames)
        capture.remove()
        model.set_reference_stats(captured[0].mean(0))
        model.density.amplitude_weight.data[0] = 1.0
        with torch.no_grad():
            base = model(frames)
        double = model.fusions[0].value.register_forward_hook(lambda m, a, o: 2 * o)
        try:
            with torch.no_grad():
                changed = model(frames)
        finally:
            double.remove()
        torch.testing.assert_close(changed, base * (4 / 3), rtol=2e-5, atol=1e-7)

    def test_terminal_control_uses_fixed_training_units_without_scaling_values(self):
        model = small_model()
        mean = torch.tensor([-3.0, 2.0, -4.0, 1.0])
        raw_std = torch.tensor([0.02, 0.2, 0.0, 0.4])
        model.set_reference_stats(mean, raw_std)
        expected_scale = torch.tensor([0.1, 0.2, 0.1, 0.4])
        torch.testing.assert_close(model.density.amplitude_scale, expected_scale)
        evidence = (mean + expected_scale).requires_grad_()
        # Standardization preserves the exact initial identity multiplier.
        torch.testing.assert_close(model.density.amplitude_gain(evidence[None]), torch.ones(1, 1))
        (gradient,) = torch.autograd.grad(
            model.density.amplitude_gain(evidence[None]).sum(), model.density.amplitude_weight
        )
        torch.testing.assert_close(gradient, torch.full((4,), 0.5))
        with torch.no_grad():
            model.density.amplitude_weight.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]))
        torch.testing.assert_close(
            model.density.amplitude_gain(evidence[None]),
            2 * torch.sigmoid(model.density.amplitude_weight.sum()).reshape(1, 1),
        )
        model.density.amplitude_gain(evidence[None]).sum().backward()
        self.assertTrue(torch.isfinite(evidence.grad).all())
        # No content or Value tensor is standardized by this control route.
        self.assertTrue((model.density.amplitude_scale >= 0.1).all())


if __name__ == "__main__":
    unittest.main()
