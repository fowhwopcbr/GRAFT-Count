"""Synthetic regression checks for fixed routing units and bounded score tails."""

import copy
import math
import unittest

import torch

from graftcount.models.attention import RegionalSpectralFusion
from graftcount.models.gabor import GaborRouter
from graftcount.models.spectrum import RegionalSpectrumEncoder


class AttentionReferenceChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_reference_floor_preserves_weak_dense_evidence_without_amplifying_spikes(self):
        encoder = RegionalSpectrumEncoder(4, ((16, 16), (8, 8)))
        for cells in (256, 64):
            fusion = RegionalSpectralFusion(4, 4, 4, 8, regions=17)
            fusion.set_content_reference(0.008)
            args = (None, (1, 1), 17, cells, encoder.region_centers, encoder.region_half_sizes)
            for epsilon in (1e-4, 1e-3, 1e-2):
                raw = torch.zeros(1, 1, 17 * cells)
                raw[..., 0] = epsilon
                probabilities = fusion.attention_logits(raw, *args)[0].softmax(-1)
                self.assertLess(probabilities.max().item(), 0.2)
            dense = torch.randn(1, 1, 17 * cells)
            dense *= 0.008 / dense.std(unbiased=False)
            logits, content, _, _ = fusion.attention_logits(dense, *args)
            self.assertAlmostEqual(content.std(unbiased=False).item(), 1.0, places=5)
            self.assertGreater(
                (
                    logits.softmax(-1)
                    - fusion.attention_logits(torch.zeros_like(dense), *args)[0].softmax(-1)
                )
                .abs()
                .max()
                .item(),
                0.005,
            )

    def test_uniform_prior_offsets_and_neutral_groups(self):
        encoder = RegionalSpectrumEncoder(4, ((8, 8),))
        fusion = RegionalSpectralFusion(4, 4, 4, 8, regions=17)
        fusion.set_content_reference(0.008)
        raw = torch.randn(1, 4, 17 * 64) * 0.008
        args = ((2, 2), 17, 64, encoder.region_centers, encoder.region_half_sizes)
        baseline = fusion.attention_logits(raw, None, *args)[0]
        uniform = fusion.attention_logits(raw, torch.full_like(raw, 1 / 64), *args)[0]
        torch.testing.assert_close(uniform, baseline, rtol=0, atol=0)
        shifted = fusion.attention_logits(raw + torch.arange(4).reshape(1, 4, 1) / 8, None, *args)[
            0
        ]
        torch.testing.assert_close(shifted, baseline, rtol=2e-5, atol=1e-5)
        neutral = fusion.attention_logits(torch.zeros_like(raw), None, *args)[0].softmax(-1)
        torch.testing.assert_close(neutral[..., :64].sum(-1), torch.full((1, 4), 0.5))
        with torch.no_grad():
            fusion.region_bias[0].fill_(math.log(3))
        biased = fusion.attention_logits(torch.zeros_like(raw), None, *args)[0].softmax(-1)
        torch.testing.assert_close(biased[..., :64].sum(-1), torch.full((1, 4), 0.75))

    def test_degenerate_scores_and_extreme_prior_scales_have_finite_gradients(self):
        for cells in (1, 64):
            for value in (0.0, 0.2, 1e-12):
                for gamma in (-100.0, 100.0):
                    fusion = RegionalSpectralFusion(4, 4, 4, 8)
                    fusion.set_content_reference(0.008)
                    with torch.no_grad():
                        fusion.raw_gamma.fill_(gamma)
                    raw = torch.full((1, 2, cells), value, requires_grad=True)
                    prior = torch.full_like(raw, 1 / cells, requires_grad=True)
                    logits = fusion.attention_logits(raw, prior, (1, 2), 1, cells)[0]
                    logits.square().sum().backward()
                    self.assertTrue(logits.isfinite().all())
                    self.assertTrue(raw.grad.isfinite().all())
                    self.assertTrue(prior.grad.isfinite().all())
                    self.assertTrue(fusion.raw_gamma.grad.isfinite().all())

    def test_content_reference_is_fixed_and_serialized_without_changing_rng(self):
        fusion = RegionalSpectralFusion(4, 4, 4, 8)
        self.assertAlmostEqual(fusion.content_scale.item(), 1 / math.sqrt(8), places=6)
        for invalid in (0.0, -1.0, float("nan"), float("inf"), [1.0]):
            with self.assertRaises(ValueError):
                fusion.set_content_reference(invalid)
        state = torch.get_rng_state().clone()
        fusion.set_content_reference(0.008)
        torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            fusion.set_content_reference(0.02)
        restored = RegionalSpectralFusion(4, 4, 4, 8)
        restored.load_state_dict(copy.deepcopy(fusion.state_dict()))
        raw = torch.randn(1, 2, 64) * 0.008
        args = (None, (1, 2), 1, 64)
        torch.testing.assert_close(
            restored.attention_logits(raw, *args)[0],
            fusion.attention_logits(raw, *args)[0],
            rtol=0,
            atol=0,
        )
        self.assertTrue(restored.content_reference_set)

    def test_content_observation_point_is_the_actual_read_score(self):
        fusion = RegionalSpectralFusion(4, 4, 4, 8, dropout=0).eval()
        raw_scores = []
        hook = fusion.content_scores.register_forward_hook(
            lambda module, inputs, output: raw_scores.append(output)
        )
        try:
            spatial = torch.randn(1, 4, 2, 3, requires_grad=True)
            evidence = (torch.randn_like(spatial), torch.ones(1, 2, 2, 3) / 2, torch.ones(2, 4) / 4)
            output = fusion.read(spatial, torch.randn(1, 4, 2, 2), evidence)
        finally:
            hook.remove()
        self.assertEqual(len(raw_scores), 1)
        self.assertEqual(tuple(raw_scores[0].shape), (1, 6, 4))
        self.assertLessEqual(raw_scores[0].abs().max().item(), 1.000001)
        output.square().sum().backward()
        self.assertTrue(spatial.grad.isfinite().all())


class RouterReferenceChecks(unittest.TestCase):
    def test_reparameterization_preserves_routing_query_and_prior_in_both_modes(self):
        for mixing in ("position", "global"):
            bank = GaborRouter((4, 8), 2, 4, mixing=mixing).double()
            count = len(bank.filters)
            parameter_ids = tuple(id(p) for p in bank.parameters())
            image = torch.rand(1, 3, 32, 32, dtype=torch.float64)
            args = (((4, 4), (2, 2)), ((8, 8), (4, 4)))
            original = bank(image, *args)
            amplitudes = torch.rand(2, count, 4, 5, dtype=torch.float64)
            source = torch.rand(2, count, dtype=torch.float64)
            original_alpha = bank.mixing_weights(amplitudes, source)
            state = torch.get_rng_state().clone()
            bank.set_router_reference(
                torch.linspace(0.1, 1.0, count, dtype=torch.float64),
                torch.linspace(0.0, 2.0, count, dtype=torch.float64),
            )
            self.assertEqual(tuple(id(p) for p in bank.parameters()), parameter_ids)
            torch.testing.assert_close(torch.get_rng_state(), state, rtol=0, atol=0)
            torch.testing.assert_close(
                bank.mixing_weights(amplitudes, source), original_alpha, rtol=1e-12, atol=1e-12
            )
            for before, after in zip(original, bank(image, *args)):
                for x, y in zip(before, after):
                    torch.testing.assert_close(x, y, rtol=1e-11, atol=1e-12)
            self.assertEqual(bank.router_scale[0].item(), 0.01)

    def test_router_keeps_spatial_adaptation_and_finite_trainable_gradients(self):
        bank = GaborRouter((4, 8), 2, 4)
        bank.set_router_reference(torch.linspace(0.1, 0.4, 4), torch.tensor([0.0, 0.02, 0.2, 2.0]))
        amplitudes = torch.rand(2, 4, 4, 5, requires_grad=True)
        alpha = bank.mixing_weights(amplitudes)
        self.assertGreater(alpha.std((-2, -1), unbiased=False).mean().item(), 0.001)
        (alpha * torch.arange(4)[None, :, None, None]).sum().backward()
        for gradient in (amplitudes.grad, bank.router.weight.grad, bank.router.bias.grad):
            self.assertTrue(gradient.isfinite().all())
            self.assertGreater(gradient.abs().sum().item(), 0)

    def test_router_reference_validation_and_state_roundtrip(self):
        for mixing in ("position", "global"):
            bank = GaborRouter((4, 8), 2, 4, mixing=mixing)
            for mean, std in [
                ([0.0], [1.0]),
                ([0.0] * 4, [-1.0] * 4),
                ([float("nan")] * 4, [1.0] * 4),
                ([0.0] * 4, [float("inf")] * 4),
            ]:
                with self.assertRaises(ValueError):
                    bank.set_router_reference(mean, std)
            bank.set_router_reference(torch.ones(4), torch.zeros(4))
            with self.assertRaises(ValueError):
                bank.set_router_reference(torch.ones(4), torch.ones(4))
            restored = GaborRouter((4, 8), 2, 4, mixing=mixing)
            restored.load_state_dict(copy.deepcopy(bank.state_dict()))
            inputs = torch.rand(2, 4, 3, 4)
            torch.testing.assert_close(
                bank.mixing_weights(inputs), restored.mixing_weights(inputs), rtol=0, atol=0
            )
            self.assertTrue(restored.router_reference_set)


if __name__ == "__main__":
    unittest.main()
