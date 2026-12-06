"""The diagnostic observer must report the actual current forward unchanged."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from graftcount.diagnostics.export import frame_key, frame_number, save_npz
from graftcount.diagnostics.observer import Observer
from graftcount.models.counter import GRAFTCount


class DiagnosticChecks(unittest.TestCase):
    def test_observer_matches_region_bias_ablation_and_dropout_paths(self):
        for patches, local_query, use_prior, training in [
            (None, False, False, False),
            ((4, 4), False, True, False),
            ((4, 4), True, False, True),
        ]:
            with self.subTest(
                patches=patches, local_query=local_query, use_prior=use_prior, training=training
            ):
                model = GRAFTCount(
                    widths=(8, 8, 8, 8),
                    depths=(1, 1, 1, 1),
                    freq_width=8,
                    local_width=8,
                    attention_dim=8,
                    state_width=4,
                    decoder_width=8,
                    backbone_levels=4,
                    patch_grid=patches,
                    local_query=local_query,
                ).train(training)
                with torch.no_grad():
                    for fusion in model.fusions:
                        if fusion.region_bias is not None:
                            fusion.region_bias.copy_(torch.linspace(-1, 1, len(fusion.region_bias)))
                frames = torch.rand(1, 3, 3, 64, 96)
                torch.manual_seed(29)
                with torch.no_grad():
                    baseline = model(frames, use_prior=use_prior)
                observer = Observer(model)
                try:
                    torch.manual_seed(29)
                    with torch.no_grad():
                        observer.begin(frames, True, use_prior)
                        output = model(frames, use_prior=use_prior)
                        statistics, tensors = observer.finish()
                    torch.testing.assert_close(output, baseline, rtol=0, atol=0)
                    for level in (0, 1):
                        p = f"l{level}"
                        self.assertLess(statistics[p + ".attention_reconstruction_maxdiff"], 1e-6)
                        probabilities = tensors[p + ".attention_probabilities"]
                        torch.testing.assert_close(
                            probabilities.sum(-1), torch.ones_like(probabilities[..., 0])
                        )
                        self.assertIn(p + ".region_log_prior", tensors)
                        # log(softmax(logits)) differs only by a row constant;
                        # its key std includes both the softcap and region bias.
                        expected_std = probabilities.log().std(-1, unbiased=False).mean()
                        self.assertAlmostEqual(
                            statistics[p + ".logit_std"], float(expected_std), places=5
                        )
                        region = tensors[p + ".region_log_prior"]
                        self.assertAlmostEqual(
                            statistics[p + ".region_logit_std"],
                            float(region.std(-1, unbiased=False).mean()),
                            places=5,
                        )
                finally:
                    observer.close()

    def test_observer_reports_real_attention_gate_and_new_branches(self):
        torch.manual_seed(19)
        for mode, conditioning, enabled in [
            ("magnitude", "film", True),
            ("complex", "gate", True),
            ("complex", "film", False),
        ]:
            model = GRAFTCount(
                widths=(8, 8, 8, 8),
                depths=(1, 1, 1, 1),
                freq_width=8,
                local_width=8,
                attention_dim=8,
                state_width=4,
                decoder_width=8,
                patch_mode=mode,
                chf_conditioning=conditioning,
                chf_gate=enabled,
            ).eval()
            frames = torch.rand(1, 3, 3, 64, 64)
            # Exercise nontrivial conditioning, not only the identity initializer.
            with torch.no_grad():
                model.density.amplitude_weight.copy_(torch.tensor([0.15, -0.1, 0.07, -0.04]))
                model.density.amplitude_scale.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
                model.local.set_router_reference(
                    torch.linspace(0.1, 0.3, 12), torch.linspace(0.2, 0.6, 12)
                )
                for conditioner in model.chf_conditioners:
                    for parameter in conditioner.parameters():
                        parameter.normal_(std=0.1)
                baseline = model(frames)
            observer = Observer(model)
            try:
                with torch.inference_mode():
                    observer.begin(frames, True, True)
                    observed = model(frames)
                    statistics, tensors = observer.finish()
                torch.testing.assert_close(observed, baseline, rtol=0, atol=0)
                for level in (0, 1):
                    p = f"l{level}"
                    self.assertLess(statistics[p + ".attention_reconstruction_maxdiff"], 1e-6)
                    self.assertLess(statistics[p + ".gate_reconstruction_maxdiff"], 1e-6)
                    for suffix in [
                        "Q",
                        "K",
                        "V",
                        "attention",
                        "temporal_rgb.sequence",
                        "temporal_fft.sequence",
                        "fft_tokens.patch",
                        "gabor.alpha",
                        "region_attention",
                        "position_logits",
                    ]:
                        self.assertIn(p + "." + suffix, tensors)
                    if enabled:
                        self.assertIn(p + ".auxiliary_density", tensors)
                        self.assertIn(p + ".chf_condition", tensors)
                        self.assertIn(p + ".conditioning_density_roi", tensors)
                self.assertIn("final_density_raw", tensors)
                scalars = tensors["amplitude_log_rms"]
                standardized = (
                    scalars - model.density.amplitude_reference
                ) / model.density.amplitude_scale
                torch.testing.assert_close(tensors["amplitude_standardized"], standardized)
                torch.testing.assert_close(
                    tensors["gain_logit"], standardized @ model.density.amplitude_weight[:, None]
                )
                actual_increment = (
                    tensors["before_background_density"] - tensors["base_density"]
                ).sum()
                self.assertAlmostEqual(
                    statistics["density_gain_count_delta_mean"], float(actual_increment), places=5
                )
                for level in (0, 1):
                    p = f"l{level}"
                    raw = tensors[p + ".raw_readout"]
                    readout = tensors[p + ".readout"]
                    gate = tensors[p + ".frequency_gate"]
                    effective = (
                        gate * readout
                    ).square().mean().sqrt() / readout.square().mean().sqrt()
                    self.assertAlmostEqual(
                        statistics[p + ".fft_gate_energy_effective"], float(effective), places=6
                    )
                    if enabled and conditioning == "film":
                        relative = (readout - raw).square().sum().sqrt() / raw.square().sum().sqrt()
                        self.assertAlmostEqual(
                            statistics[p + ".chf_film_relative_l2"], float(relative), places=6
                        )
                        self.assertGreater(statistics[p + ".chf_film_relative_l2"], 0.0)
                    descriptor = (
                        tensors[p + ".gabor.router_standardized"]
                        * model.local.router_scale[None, :, None, None]
                        + model.local.router_mean[None, :, None, None]
                    )
                    torch.testing.assert_close(
                        tensors[p + ".gabor.router_amplitude"], descriptor.expm1()
                    )
            finally:
                observer.close()
            self.assertFalse(observer.active)

    def test_numeric_exports_create_parent_and_accept_both_frame_id_formats(self):
        self.assertEqual(frame_key("801"), "0801")
        self.assertEqual(frame_key("bus_14130"), "bus_14130")
        self.assertEqual(frame_number(Path("bus_14130.jpg")), 14130)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "density" / "0801.npz"
            save_npz(path, {"prediction": torch.ones(2, 2)})
            with np.load(path, allow_pickle=False) as data:
                np.testing.assert_array_equal(data["prediction"], np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
