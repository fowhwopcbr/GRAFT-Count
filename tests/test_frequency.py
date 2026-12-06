"""Synthetic checks for filter identity, signed FFT coordinates and temporal readout."""

import math
import unittest

import torch
from torch.nn import functional as F

from graftcount.models.attention import RegionalSpectralFusion, SpectralResidualGate
from graftcount.models.counter import GRAFTCount
from graftcount.models.decoder import DensityDecoder
from graftcount.models.gabor import GaborRouter
from graftcount.models.spectrum import RegionalSpectrumEncoder
from graftcount.models.temporal import BidirectionalTemporalReadout


class ArchitectureChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_decoder_add_matches_scale_without_changing_patterns(self):
        coarse = torch.randn(2, 8, 4, 4, requires_grad=True)
        fine = (torch.randn_like(coarse) * 48).requires_grad_()
        captured = []
        decoder = DensityDecoder((8, 8, 8, 8), 8)
        handle = decoder.upsample2_f.register_forward_pre_hook(
            lambda module, args: captured.append(args[0])
        )
        # Exercise the actual decoder call site with a controlled upsampled branch.
        stub = decoder.upsample1_f.register_forward_hook(lambda module, args, value: coarse)
        try:
            output = decoder(torch.randn(2, 8, 8, 8), fine, torch.randn(2, 8, 2, 2))
        finally:
            handle.remove()
            stub.remove()
        a = coarse.square().mean((1, 2, 3), keepdim=True).sqrt()
        b = fine.square().mean((1, 2, 3), keepdim=True).sqrt()
        torch.testing.assert_close(captured[0], coarse * (b / a) + fine)
        normalized_coarse = captured[0] - fine
        torch.testing.assert_close(
            normalized_coarse.square().mean((1, 2, 3)).sqrt(), fine.square().mean((1, 2, 3)).sqrt()
        )
        output.square().mean().backward()
        for value in (coarse, fine):
            self.assertTrue(value.grad.isfinite().all())
            self.assertGreater(value.grad.abs().sum().item(), 0)

    def test_decoder_balanced_add_handles_aligned_and_zero_sources(self):
        feature = torch.randn(2, 8, 4, 4)
        add = DensityDecoder._sum_with_matched_rms
        torch.testing.assert_close(add(feature, feature), 2 * feature, rtol=0, atol=0)
        torch.testing.assert_close(add(feature, torch.zeros_like(feature)), feature, rtol=0, atol=0)
        for zero_first, zero_second in ((True, False), (False, True), (True, True)):
            first = (torch.zeros_like(feature) if zero_first else feature.clone()).requires_grad_()
            second = (
                torch.zeros_like(feature) if zero_second else feature.clone()
            ).requires_grad_()
            result = add(first, second)
            self.assertTrue(result.isfinite().all())
            result.square().sum().backward()
            self.assertTrue(first.grad.isfinite().all())
            self.assertTrue(second.grad.isfinite().all())

    def test_uniform_rgb_has_zero_frequency_bias(self):
        bank = GaborRouter((4, 8, 16), 4, 24)
        images = torch.tensor([[1.0, 1.0, 1.0], [0.13, 0.47, 0.83]])[:, :, None, None].expand(
            -1, -1, 64, 64
        )
        for _, weights, _ in bank(images, ((4, 4), (2, 2)), ((16, 16), (8, 8))):
            self.assertEqual(torch.count_nonzero(weights).item(), 0)

    def test_texture_weights_use_only_the_filter_neighbourhood(self):
        bank = GaborRouter((4, 8, 16), 4, 24)
        image = torch.full((1, 3, 128, 192), 0.83)
        image[..., 96:] = 0.25
        image[..., 0, 0] = 0
        shapes = ((8, 12), (4, 6))
        grids = ((16, 16), (8, 8))
        for _, weights, _ in bank(image, shapes, grids):
            # Both edge columns see uniform patches in this middle row. The
            # vertical step and changed corner lie beyond all kernel supports.
            row = weights.shape[-2] // 2
            self.assertEqual(weights[0, :, row, [0, -1]].count_nonzero().item(), 0)

        image[..., ::4] += 1e-5
        for _, weights, _ in bank(image, shapes, grids):
            self.assertEqual(weights[0, :, weights.shape[-2] // 2, -1].argmax().item(), 0)
            self.assertGreater(weights[0, 0, weights.shape[-2] // 2, -1].item(), 0)

    def test_difference_filter_matches_replicate_padded_complex_kernel(self):
        bank = GaborRouter((4, 16), 4, 8)
        image = torch.rand(1, 1, 32, 40)
        dx = image[..., 1:] - image[..., :-1]
        dy = image[..., 1:, :] - image[..., :-1, :]
        for filt in bank.filters:
            r = filt.radius
            kernel = torch.einsum(
                "oiy,ix->oyx", filt.vertical.double()[..., 0], filt.horizontal.double()[:, 0, 0, :]
            )
            padded = F.pad(image.double(), (r, r, r, r), mode="replicate")
            magnitude = F.conv2d(padded, kernel[:, None]).norm(dim=1)
            torch.testing.assert_close(filt(dx, dy), magnitude.float(), rtol=1e-5, atol=2e-6)

    def test_local_texture_bias_points_to_correct_fourier_tokens(self):
        n = 96
        axis = torch.arange(n, dtype=torch.float32)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        left = torch.exp(-((x - 24) ** 2 + (y - 48) ** 2) / (2 * 12**2))
        right = torch.exp(-((x - 72) ** 2 + (y - 48) ** 2) / (2 * 12**2))
        image = 0.5 + 0.4 * (
            left * torch.cos(2 * math.pi * y / 12) + right * torch.cos(2 * math.pi * x / 4)
        )
        image = image[None, None].expand(1, 3, n, n)
        grids = ((24, 24), (12, 12))
        bank = GaborRouter((4, 12), 2, 8)
        # Filter indices run (period 4, x/y), (period 12, x/y).
        (local, weights, template), _ = bank(image, ((12, 12), (6, 6)), grids)
        self.assertEqual(weights[0, :, 6, 3].argmax().item(), 3)
        self.assertEqual(weights[0, :, 6, 9].argmax().item(), 0)
        signed = torch.fft.fftshift(torch.fft.fftfreq(n)).reshape(24, 4).mean(-1)
        fy, fx = torch.meshgrid(signed, signed, indexing="ij")
        for col, expected_x, expected_y in ((3, 0, 1 / 12), (9, 1 / 4, 0)):
            bias = weights[0, :, 6, col] @ template
            index = bias.argmax()
            self.assertLess(abs(fx.flatten()[index].abs().item() - expected_x), 1 / 24)
            self.assertLess(abs(fy.flatten()[index].abs().item() - expected_y), 1 / 24)
        # The same graph must provide gradients to the learnable bias and router.
        encoder = RegionalSpectrumEncoder(8, grids)
        spectrum = encoder(image)[0]
        gate = RegionalSpectralFusion(8, encoder.out_width, 8, 8).eval()
        rgb = torch.randn(1, 8, 12, 12)
        evidence = (local, weights, template)
        out = gate(rgb, spectrum, evidence)
        off = gate(rgb, spectrum, evidence, use_prior=False)
        self.assertGreater((out - off).abs().max().item(), 0)
        out.square().mean().backward()
        for grad in (gate.raw_gamma.grad, bank.router.weight.grad):
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    def test_shared_recurrence_reverses_symmetrically(self):
        read = BidirectionalTemporalReadout(8, 4)
        seq = torch.randn(2, 5, 8, 3, 4, requires_grad=True)
        out = read(seq)
        torch.testing.assert_close(out, read(seq.flip(1)))
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(seq.grad).all())
        self.assertGreater(seq.grad[:, 0].abs().sum().item(), 0)
        self.assertGreater(seq.grad[:, -1].abs().sum().item(), 0)

    def test_frequency_prior_is_normalized_and_flat_regions_are_neutral(self):
        bank = GaborRouter((4, 8, 16), 4, 8)
        fusion = RegionalSpectralFusion(8, 8, 8, 8)
        for image in (torch.ones(1, 3, 64, 64), torch.rand(1, 3, 64, 64)):
            local, weights, template = bank(image, ((4, 4),), ((8, 8),))[0]
            prior = fusion.frequency_prior(weights, template)
            torch.testing.assert_close(template.sum(-1), torch.ones(len(bank.filters)))
            torch.testing.assert_close(prior.sum(-1), torch.ones(1, 16))
            self.assertTrue(torch.isfinite(prior.log()).all())
            self.assertGreaterEqual(prior.min().item(), 0.05 / 64)
            if torch.count_nonzero(weights) == 0:
                torch.testing.assert_close(prior, torch.full_like(prior, 1 / 64))
                self.assertEqual(torch.count_nonzero(local).item(), 0)

    def test_uniform_gabor_router_preserves_the_amplitude_prior(self):
        image = torch.rand(1, 3, 64, 64)
        for mixing in ("position", "global"):
            with self.subTest(mixing=mixing):
                bank = GaborRouter((4, 12), 2, 8, mixing=mixing)
                with torch.no_grad():
                    bank.router.weight.zero_()
                    bank.router.bias.zero_()
                channels = image.reshape(3, 1, 64, 64)
                dx = channels[..., 1:] - channels[..., :-1]
                dy = channels[..., 1:, :] - channels[..., :-1, :]
                amplitudes = torch.cat(
                    [
                        F.adaptive_avg_pool2d(
                            filt(dx, dy).reshape(1, 3, 64, 64).mean(1, keepdim=True), (4, 4)
                        )
                        for filt in bank.filters
                    ],
                    dim=1,
                )
                expected_weights = amplitudes / (amplitudes.sum(1, keepdim=True) + 1e-6)
                evidence = bank(image, ((4, 4),), ((8, 8),))[0]
                torch.testing.assert_close(evidence.weights, expected_weights)
                torch.testing.assert_close(evidence.local, bank.local_mix(amplitudes))

    def test_gabor_router_controls_the_prior_without_the_query_path(self):
        image = torch.rand(1, 3, 64, 64)
        fusion = RegionalSpectralFusion(8, 8, 8, 8)
        for mixing in ("position", "global"):
            with self.subTest(mixing=mixing):
                bank = GaborRouter((4, 12), 2, 8, mixing=mixing)
                with torch.no_grad():
                    bank.router.weight.zero_()
                    bank.router.bias.zero_()
                evidence = bank(image, ((4, 4),), ((8, 8),))[0]
                prior = fusion.frequency_prior(evidence.weights, evidence.template)
                # Only the prior participates: local_mix/query cannot supply
                # the router gradient and hide a disconnected prior route.
                probe = torch.linspace(0, 1, prior.shape[-1]).square()
                (prior * probe).sum().backward()
                for parameter in (bank.router.weight, bank.router.bias):
                    self.assertIsNotNone(parameter.grad)
                    self.assertTrue(parameter.grad.isfinite().all())
                    self.assertGreater(parameter.grad.abs().sum().item(), 0)
                self.assertIsNone(bank.local_mix.weight.grad)
                with torch.no_grad():
                    bank.router.bias[0] = 4.0
                    changed = bank(image, ((4, 4),), ((8, 8),))[0]
                    changed_prior = fusion.frequency_prior(changed.weights, changed.template)
                self.assertGreater((changed_prior - prior.detach()).abs().max().item(), 1e-4)
                torch.testing.assert_close(changed_prior.sum(-1), torch.ones(1, 16))

    def test_source_scale_does_not_silence_local_attention(self):
        fusion = RegionalSpectralFusion(8, 8, 8, 8).eval()
        spatial, frequency, local = (torch.randn(1, 8, 4, 4) for _ in range(3))
        weights = torch.ones(1, 2, 4, 4) / 2
        template = torch.ones(2, 16) / 16
        recorded = []
        handle = fusion.dropout.register_forward_pre_hook(
            lambda module, args: recorded.append(args[0].detach())
        )
        try:
            fusion(spatial, frequency, (local, weights, template), use_prior=False)
            fusion(100 * spatial, frequency, (local, weights, template), use_prior=False)
            fusion(spatial, frequency, (local.flip(-1), weights, template), use_prior=False)
        finally:
            handle.remove()
        torch.testing.assert_close(recorded[0], recorded[1], atol=2e-5, rtol=2e-4)
        self.assertGreater((recorded[0] - recorded[2]).abs().max().item(), 1e-3)

    def test_gate_keeps_a_small_readout_visible(self):
        # Regression for the two source-scale mismatches: a readout 2000x smaller
        # than the RGB feature must still change the gate output.
        gate = SpectralResidualGate(8)
        spatial = torch.randn(1, 8, 4, 4) * 45
        readout = torch.randn(1, 8, 4, 4) * 0.02
        gate.value_scale.fill_(2250.0)  # fixed reference units, not recomputed below
        merged = gate(spatial, readout)
        silenced = gate(spatial, torch.zeros_like(readout))
        change = (merged - silenced).norm() / silenced.norm()
        self.assertGreater(change.item(), 0.02)
        ratio = merged.pow(2).mean().sqrt().item() / spatial.pow(2).mean().sqrt().item()
        self.assertGreater(ratio, 0.3)
        self.assertLess(ratio, 3.0)

    def test_spectral_readout_reaches_the_density(self):
        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
        ).eval()
        frames = torch.rand(1, 3, 3, 64, 64)
        with torch.no_grad():
            base = model(frames)
            saved = model.frequency.projection.weight.detach().clone()
            model.frequency.projection.weight.zero_()
            without_spectrum = model(frames)
            model.frequency.projection.weight.copy_(saved)
        change = (without_spectrum - base).norm() / base.norm()
        self.assertGreater(change.item(), 1e-3)

    def test_zero_gate_sources_have_finite_gradients(self):
        for zero_spatial, zero_readout in ((False, True), (True, False), (True, True)):
            with self.subTest(zero_spatial=zero_spatial, zero_readout=zero_readout):
                gate = SpectralResidualGate(8)
                spatial = (
                    torch.zeros(1, 8, 4, 4) if zero_spatial else torch.randn(1, 8, 4, 4) * 45
                ).requires_grad_()
                readout = (
                    torch.zeros(1, 8, 4, 4) if zero_readout else torch.randn(1, 8, 4, 4) * 0.02
                ).requires_grad_()
                output = gate(spatial, readout)
                self.assertTrue(output.isfinite().all())
                output.square().sum().backward()
                for source in (spatial, readout):
                    self.assertIsNotNone(source.grad)
                    self.assertTrue(source.grad.isfinite().all())

    def test_black_input_and_zero_spectrum_have_finite_model_gradients(self):
        for black_input in (False, True):
            with self.subTest(black_input=black_input):
                model = GRAFTCount(
                    widths=(8, 8, 8, 8),
                    depths=(1, 1, 1, 1),
                    freq_width=8,
                    local_width=8,
                    attention_dim=8,
                    state_width=4,
                    decoder_width=8,
                ).eval()
                frames = (
                    torch.zeros(1, 3, 3, 64, 64) if black_input else torch.rand(1, 3, 3, 64, 64)
                )
                if not black_input:
                    with torch.no_grad():
                        model.frequency.projection.weight.zero_()
                prediction = model(frames)
                self.assertTrue(prediction.isfinite().all())
                prediction.square().mean().backward()
                self.assertIsNotNone(model.frequency.projection.weight.grad)
                for name, parameter in model.named_parameters():
                    if parameter.grad is not None:
                        self.assertTrue(parameter.grad.isfinite().all(), name)

    def test_position_mixing_is_spatially_adaptive(self):
        torch.manual_seed(0)
        position = GaborRouter((4, 8, 16), 4, 8, mixing="position")
        global_mix = GaborRouter((4, 8, 16), 4, 8, mixing="global")
        self.assertEqual(
            sum(p.numel() for p in position.parameters()),
            sum(p.numel() for p in global_mix.parameters()),
        )
        constant = torch.full((1, 12, 8, 8), 0.7)
        self.assertLess(
            position.mixing_weights(constant).std(dim=(-2, -1), unbiased=False).max().item(), 1e-7
        )
        varying = torch.rand(1, 12, 8, 8) + 0.1
        adaptive = position.mixing_weights(varying)
        fixed = global_mix.mixing_weights(varying)
        self.assertGreater(adaptive.std(dim=(-2, -1), unbiased=False).mean().item(), 1e-3)
        self.assertEqual(tuple(fixed.shape), (1, 12, 1, 1))
        image = torch.rand(1, 3, 64, 64)
        for bank in (position, global_mix):
            local, weights, template = bank(image, ((8, 8), (4, 4)), ((16, 16), (8, 8)))[0]
            self.assertEqual(tuple(local.shape), (1, 8, 8, 8))
            torch.testing.assert_close(weights.sum(1), torch.ones(1, 8, 8), rtol=0, atol=1e-4)

    def test_centered_value_removes_constant_readout_even_with_attention_dropout(self):
        fusion = RegionalSpectralFusion(
            8, 8, 8, 8, dropout=0.5, center_frequency_values=True
        ).train()
        spatial, local = torch.randn(1, 8, 4, 4), torch.randn(1, 8, 4, 4)
        frequency = torch.randn(1, 8, 1, 1).expand(1, 8, 4, 4)
        evidence = (local, torch.zeros(1, 2, 4, 4), torch.ones(2, 16) / 16)
        readouts = []
        handle = fusion.gate.register_forward_pre_hook(
            lambda module, args: readouts.append(args[1].detach())
        )
        try:
            fusion(spatial, frequency, evidence)
        finally:
            handle.remove()
        self.assertLess(readouts[0].abs().max().item(), 1e-6)

    def test_region_coordinates_are_separate_from_spectral_content(self):
        encoder = RegionalSpectrumEncoder(8, ((16, 16), (8, 8)), (4, 4), "complex")
        image = torch.rand(1, 3, 64, 64)
        before = encoder(image)
        self.assertEqual(encoder.num_regions, 17)
        self.assertEqual(encoder.out_width, 17 * 11)
        self.assertEqual(tuple(encoder.region_centers.shape), (17, 2))
        with torch.no_grad():
            encoder.region_centers.add_(0.1)
        after = encoder(image)
        for a, b in zip(before, after):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_complex_patch_width_tracks_the_configured_grid(self):
        encoder = RegionalSpectrumEncoder(8, ((16, 16), (8, 8)), (2, 2), "complex")
        self.assertEqual(encoder.out_width, 5 * 11)
        for token in encoder(torch.rand(1, 3, 64, 64)):
            self.assertEqual(token.shape[1], encoder.out_width)

    def test_energy_route_preserves_opposite_phase_texture(self):
        encoder = RegionalSpectrumEncoder(8, ((16, 16), (8, 8)), (4, 4), "complex")
        x = torch.arange(64, dtype=torch.float32)
        patch = (
            0.5
            + 0.2 * (torch.cos(2 * torch.pi * 9 * x / 64) - torch.cos(2 * torch.pi * 10 * x / 64))
        ).repeat(64, 1)
        image = patch.repeat(4, 4)[None, None].expand(1, 3, 256, 256).contiguous()
        blank = torch.full_like(image, 0.5)
        first = encoder.split_regions(encoder(image)[0])[:, 1:, -3:]
        second = encoder.split_regions(encoder(blank)[0])[:, 1:, -3:]
        self.assertGreater((first - second).square().mean().sqrt().item(), 0.05)

    def test_position_bias_selects_windows_without_changing_content(self):
        encoder = RegionalSpectrumEncoder(8, ((16, 16), (8, 8)), (4, 4), "complex")
        fusion = RegionalSpectralFusion(8, 11, 8, 8)
        scores = fusion.position_scores(
            (4, 4), encoder.region_centers, encoder.region_half_sizes, torch.device("cpu")
        )
        torch.testing.assert_close(scores[0, :, 0], torch.zeros(16))
        self.assertEqual(scores[0, 0, 1].item(), 0.0)
        # A query at the opposite patch center is five half-widths outside
        # along each axis: this should be a strong LOCAL penalty (global=0).
        self.assertAlmostEqual(scores[0, 0, -1].item(), -50.0)
        self.assertTrue(scores.isfinite().all())
        self.assertLessEqual(scores.max().item(), 0.0)
        coarser = fusion.position_scores(
            (8, 8), encoder.region_centers, encoder.region_half_sizes, torch.device("cpu")
        )
        self.assertTrue(coarser.isfinite().all())
        self.assertLessEqual(coarser.max().item(), 0.0)

    def test_region_prior_balances_groups_and_routes_to_nearby_patches(self):
        for patch_grid in ((1, 1), (2, 2), (4, 4)):
            with self.subTest(patch_grid=patch_grid):
                encoder = RegionalSpectrumEncoder(8, ((8, 8),), patch_grid)
                fusion = RegionalSpectralFusion(8, 11, 8, 8, regions=encoder.num_regions)
                queries = patch_grid[0] * patch_grid[1]
                raw = torch.zeros(1, queries, encoder.num_regions * 4)
                logits, _, _, _ = fusion.attention_logits(
                    raw,
                    None,
                    patch_grid,
                    encoder.num_regions,
                    4,
                    encoder.region_centers,
                    encoder.region_half_sizes,
                )
                regions = logits.softmax(-1).reshape(1, queries, encoder.num_regions, 4).sum(-1)
                torch.testing.assert_close(regions[..., 0], torch.full((1, queries), 0.5))
                if queries > 1:
                    self.assertGreater(
                        (regions[0, :, 1:].diagonal() / 0.5).mean().item(), 1 / queries
                    )
                    self.assertGreater(regions[0, 0, 1].item(), regions[0, 0, -1].item())
                (regions[..., 1:] * torch.arange(queries)).sum().backward()
                self.assertTrue(fusion.region_bias.grad.isfinite().all())
                self.assertTrue(fusion.raw_position_strength.grad.isfinite().all())

    def test_content_and_region_bias_can_change_the_group_choice(self):
        encoder = RegionalSpectrumEncoder(8, ((8, 8),), (4, 4))
        fusion = RegionalSpectralFusion(8, 11, 8, 8, regions=17)
        raw = torch.zeros(1, 16, 68)
        args = (None, (4, 4), 17, 4, encoder.region_centers, encoder.region_half_sizes)
        baseline = fusion.attention_logits(raw, *args)[0].softmax(-1)
        changed = raw.clone()
        changed[..., 0] = 1.0
        selected = fusion.attention_logits(changed, *args)[0].softmax(-1)
        self.assertGreater(selected[..., :4].sum(-1).mean().item(), 0.5)
        with torch.no_grad():
            fusion.region_bias[0] = math.log(3.0)
        biased = fusion.attention_logits(raw, *args)[0].softmax(-1)
        torch.testing.assert_close(biased[..., :4].sum(-1), torch.full((1, 16), 0.75))
        self.assertGreater((biased - baseline).abs().max().item(), 0)

    def test_unsupported_density_geometry_is_rejected_at_the_input(self):
        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
        )
        with self.assertRaisesRegex(ValueError, "multiples of 32"):
            model(torch.rand(1, 3, 3, 112, 128))

    def test_regional_temporal_reshape_preserves_clip_reversal(self):
        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
        ).eval()
        frames = torch.rand(2, 3, 3, 64, 64)
        with torch.no_grad():
            original = model(frames)
            reversed_clip = model(frames.flip(1))
        torch.testing.assert_close(original, reversed_clip, rtol=1e-5, atol=1e-7)


class DecoderScalarEvidenceCheck(unittest.TestCase):
    """The decoder's scalar path must start as an identity (ReZero)."""

    def test_scalar_path_is_an_identity_at_initialisation(self):
        from graftcount.models.decoder import DensityDecoder

        torch.manual_seed(0)
        decoder = DensityDecoder((8, 8, 8, 8), decoder_width=8).eval()
        shallow = torch.rand(2, 8, 8, 8)
        fine = torch.rand(2, 8, 4, 4)
        coarse = torch.rand(2, 8, 2, 2)
        scalars = torch.randn(2, 4)
        with torch.no_grad():
            plain = decoder(shallow, fine, coarse)
            with_scalars = decoder(shallow, fine, coarse, scalars=scalars)
        torch.testing.assert_close(plain, with_scalars, rtol=0, atol=0)
        self.assertTrue(torch.equal(decoder.amplitude_weight, torch.zeros(4)))

    def test_scalar_path_moves_the_density_once_the_gains_are_nonzero(self):
        from graftcount.models.decoder import DensityDecoder

        torch.manual_seed(0)
        decoder = DensityDecoder((8, 8, 8, 8), decoder_width=8).eval()
        shallow = torch.rand(2, 8, 8, 8)
        fine = torch.rand(2, 8, 4, 4)
        coarse = torch.rand(2, 8, 2, 2)
        scalars = torch.randn(2, 4)
        with torch.no_grad():
            plain = decoder(shallow, fine, coarse)
            decoder.amplitude_weight.fill_(0.5)
            moved = decoder(shallow, fine, coarse, scalars=scalars)
        self.assertGreater((moved - plain).abs().max().item(), 0.0)
        expected = plain * decoder.amplitude_gain(scalars)[:, :, None, None]
        torch.testing.assert_close(moved, expected, rtol=0, atol=0)

    def test_output_layer_is_bias_free(self):
        from graftcount.models.decoder import DensityDecoder

        decoder = DensityDecoder((8, 8, 8, 8), decoder_width=8)
        head = decoder.density_head[-1]
        # Preserve the existing head convention; it is not a drift guarantee.
        self.assertIsNone(head.bias)
        self.assertEqual(len(list(head.parameters())), 1)

    def test_decoder_rejects_a_wrong_scalar_width(self):
        from graftcount.models.decoder import DensityDecoder

        decoder = DensityDecoder((8, 8, 8, 8), decoder_width=8)
        with self.assertRaisesRegex(ValueError, "decoder scalars"):
            decoder(
                torch.rand(1, 8, 8, 8),
                torch.rand(1, 8, 4, 4),
                torch.rand(1, 8, 2, 2),
                scalars=torch.randn(1, 3),
            )


class AttentionScaleCheck(unittest.TestCase):
    """Normalize key differences without query coupling or constant offsets."""

    def test_standardise_is_scale_invariant_with_unit_spread(self):
        from graftcount.models.attention import RegionalSpectralFusion

        torch.manual_seed(0)
        scores = torch.randn(3, 5, 40)
        unit = RegionalSpectralFusion._standardise(scores)
        torch.testing.assert_close(unit.std(-1, unbiased=False), torch.ones(3, 5))
        torch.testing.assert_close(unit.mean(-1), torch.zeros(3, 5), atol=2e-7, rtol=0)
        for factor in (0.01, 0.5, 7.0, 1e3):
            torch.testing.assert_close(
                RegionalSpectralFusion._standardise(scores * factor), unit, rtol=1e-5, atol=1e-6
            )

    def test_uniform_prior_and_query_offsets_do_not_change_attention(self):
        fusion = RegionalSpectralFusion(8, 11, 8, 8)
        raw = torch.randn(2, 5, 4352)
        args = ((1, 5), 1, 4352)
        baseline = fusion.attention_logits(raw, None, *args)[0].softmax(-1)
        uniform = torch.full_like(raw, 1 / 256)
        with_prior = fusion.attention_logits(raw, uniform, *args)[0].softmax(-1)
        torch.testing.assert_close(with_prior, baseline, rtol=0, atol=0)
        offsets = torch.arange(10.0).reshape(2, 5, 1)
        torch.testing.assert_close(
            fusion._standardise(raw + offsets), fusion._standardise(raw), atol=2e-6, rtol=1e-5
        )
        other_queries = raw.clone()
        other_queries[:, 1:] *= 100
        torch.testing.assert_close(
            fusion._standardise(other_queries)[:, 0], fusion._standardise(raw)[:, 0], rtol=0, atol=0
        )
        for cells in (1, 4352):
            constant = torch.full((2, 5, cells), -5.545177, requires_grad=True)
            unit = fusion._standardise(constant)
            self.assertEqual(unit.count_nonzero().item(), 0)
            unit.square().sum().backward()
            self.assertTrue(constant.grad.isfinite().all())

    def test_temperature_is_bounded_away_from_zero(self):
        from graftcount.models.attention import RegionalSpectralFusion

        fusion = RegionalSpectralFusion(8, 11, 8, 8)
        with torch.no_grad():
            fusion.logit_scale.fill_(-100.0)
            self.assertAlmostEqual(fusion.temperature().item(), 2.2, places=5)
            fusion.logit_scale.fill_(100.0)
            self.assertAlmostEqual(fusion.temperature().item(), 3.4, places=5)
        fusion2 = RegionalSpectralFusion(8, 11, 8, 8)
        self.assertAlmostEqual(fusion2.temperature().item(), 2.8, places=5)
        # The prior keeps its own scale, independent of the content magnitude.
        self.assertAlmostEqual(fusion2.raw_gamma.sigmoid().item(), 0.25, places=5)


if __name__ == "__main__":
    unittest.main()
