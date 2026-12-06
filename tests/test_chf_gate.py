"""ChF formula, gradient reachability and exact gate-switch rollback checks."""

import sys
import unittest
from unittest.mock import patch

import torch

from graftcount import checkpoints as checkpoint_io
from graftcount import cli
from graftcount import config as experiment_config
from graftcount.chf import CharacteristicFunctionLoss
from graftcount.losses import CountingObjective
from graftcount.models.attention import SpectralResidualGate
from graftcount.models.conditioning import DensityCharacteristicConditioner
from graftcount.models.counter import GRAFTCount


def small_model(enabled=True, conditioning="gate"):
    return GRAFTCount(
        widths=(8, 8, 8, 8),
        depths=(1, 1, 1, 1),
        freq_width=8,
        local_width=8,
        attention_dim=8,
        state_width=4,
        decoder_width=8,
        chf_gate=enabled,
        chf_conditioning=conditioning,
    )


class ChFGateChecks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_coefficients_match_author_spatial_coordinates_and_keep_dc_mass(self):
        density = torch.randn(2, 1, 4, 6)
        for stride in (16, 32):
            conditioner = DensityCharacteristicConditioner(stride)
            author = CharacteristicFunctionLoss(3, 0.01, stride, 0)
            author.make_template(density)
            flat = density.transpose(-1, -2).flatten(1)
            real = (author.real_template[1:, 1:] * flat[:, None, None, :]).sum(-1).flatten(1)
            imaginary = (author.img_template[1:, 1:] * flat[:, None, None, :]).sum(-1).flatten(1)
            actual = conditioner.coefficients(density)
            torch.testing.assert_close(
                actual, torch.cat((real, imaginary), dim=1), rtol=2e-5, atol=2e-6
            )
            torch.testing.assert_close(actual[:, 12], density.flatten(1).sum(1))
            self.assertTrue(torch.equal(actual[:, 37], torch.zeros(2)))

    def test_zero_initialization_and_disabled_gate_preserve_shared_parameters_and_outputs(self):
        torch.manual_seed(17)
        off = small_model(False).eval()
        torch.manual_seed(17)
        on = small_model(True).eval()
        shared = off.state_dict()
        for name, value in shared.items():
            torch.testing.assert_close(on.state_dict()[name], value, rtol=0, atol=0)
        frames = torch.rand(1, 3, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(on(frames), off(frames), rtol=0, atol=0)
        self.assertEqual(len(off.chf_conditioners), 0)
        self.assertFalse(off.architecture["chf_gate"])
        self.assertTrue(on.architecture["chf_gate"])

    def test_bias_is_bounded_and_predicted_amplitude_can_control_the_gate(self):
        conditioner = DensityCharacteristicConditioner(16)
        with torch.no_grad():
            conditioner.count_projection.weight[0, 0] = 0.2
        spatial = torch.randn(1, 8, 4, 4)
        readout = torch.randn_like(spatial) * 0.02
        head = torch.nn.Conv2d(8, 1, 1, bias=False)
        auxiliary = head(readout)
        bias = conditioner(auxiliary)
        self.assertLessEqual(bias.abs().max().item(), 1.0)
        gate = SpectralResidualGate(8)
        first = gate(spatial, readout, chf_bias=bias)
        second = gate(spatial, 10 * readout, chf_bias=conditioner(head(10 * readout)))
        self.assertGreater((first - second).abs().max().item(), 1e-5)
        first.square().mean().backward()
        for parameter in (conditioner.count_projection.weight, head.weight):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_final_chf_alone_reaches_gate_decoder_and_spectral_path(self):
        model = small_model()
        prediction = model(torch.rand(1, 3, 3, 64, 64))
        target = torch.rand_like(prediction)
        _, loss = CountingObjective().final_chf_terms(prediction, target)
        loss.backward()
        for parameter in (
            model.fusions[0].gate.scores.weight,
            model.fusions[1].gate.scores.weight,
            model.chf_conditioners[0].count_projection.weight,
            model.chf_conditioners[0].shape_projection.weight,
            model.chf_conditioners[1].count_projection.weight,
            model.chf_conditioners[1].shape_projection.weight,
            model.density.density_head[-1].weight,
            model.frequency.projection.weight,
        ):
            self.assertTrue(parameter.grad.isfinite().all())
            self.assertGreater(parameter.grad.abs().sum().item(), 0)

    def test_spectral_auxiliary_is_computed_once_and_reused_for_supervision(self):
        model = small_model().eval()
        with patch.object(
            model.auxiliary_heads[0], "forward", wraps=model.auxiliary_heads[0].forward
        ) as head:
            _, aux = model(torch.rand(1, 3, 3, 64, 64), return_aux=True)
        self.assertEqual(head.call_count, 1)
        self.assertEqual(aux[0].shape, (1, 1, 4, 4))

    def test_gate_switch_is_saved_and_mismatched_checkpoints_are_rejected(self):
        for option in (None, "on", "off"):
            argv = ["graftcount", "train", "--dataset", "mall", "--data", "data", "--out", "unused"]
            if option:
                argv += ["--chf-gate", option]
            with patch.object(sys, "argv", argv):
                cfg = experiment_config.settings(cli.arguments())
            self.assertEqual(cfg["chf_gate"], option != "off")
        record = {
            "config": cfg,
            "architecture": {"implementation": checkpoint_io.MODEL_PROTOCOL, "chf_gate": True},
        }
        with self.assertRaisesRegex(ValueError, "disagree about --chf-gate"):
            checkpoint_io.checkpoint_settings(record, None)

    def test_shape_ignores_positive_scale_and_count_cannot_control_all_bias(self):
        conditioner = DensityCharacteristicConditioner(16)
        density = torch.randn(2, 1, 4, 6)
        count, shape = conditioner.descriptor(density)
        scaled_count, scaled_shape = conditioner.descriptor(density * 10)
        torch.testing.assert_close(shape, scaled_shape)
        self.assertGreater((count - scaled_count).abs().max().item(), 0.1)
        self.assertLessEqual(shape.abs().max().item(), 1.000001)
        with torch.no_grad():
            conditioner.count_projection.weight.fill_(100)
        self.assertLessEqual(conditioner(density).abs().max().item(), 0.5)
        with torch.no_grad():
            conditioner.shape_projection.weight.normal_()
        blank = torch.zeros(2, 1, 4, 6, requires_grad=True)
        conditioner(blank).sum().backward()
        self.assertTrue(blank.grad.isfinite().all())

    def test_film_conditioning_is_identity_at_init_and_has_a_feature_path(self):
        torch.manual_seed(17)
        off = small_model(False).eval()
        torch.manual_seed(17)
        film = small_model(True, "film").eval()
        for name, value in off.state_dict().items():
            torch.testing.assert_close(film.state_dict()[name], value, rtol=0, atol=0)
        frames = torch.rand(1, 3, 3, 64, 64)
        with torch.no_grad():
            torch.testing.assert_close(film(frames), off(frames), rtol=0, atol=0)
        conditioner = film.chf_conditioners[0]
        self.assertEqual(conditioner.mode, "film")
        gain = conditioner(film.auxiliary_heads[0](torch.randn(1, 8, 4, 4)))
        self.assertEqual(tuple(gain.shape), (1, 8, 1, 1))
        film(frames).square().mean().backward()
        self.assertTrue(conditioner.gain[-1].weight.grad is not None)
        self.assertGreater(conditioner.gain[-1].weight.grad.abs().sum().item(), 0)

    def test_crop_defaults_to_the_ccinet_square_and_full_frame_opts_out(self):
        argv = ["graftcount", "train", "--dataset", "mall", "--data", "data", "--out", "unused"]
        with patch.object(sys, "argv", argv):
            cfg = experiment_config.settings(cli.arguments())
        self.assertEqual(cfg["crop"], 480)  # random 480x480 crop, the chf-4 recipe
        self.assertFalse(cfg["mall_holdout_validation"])
        self.assertEqual(cfg["photometric_gain"], (1.0, 1.0))
        with patch.object(sys, "argv", argv + ["--train-full-frame"]):
            self.assertIsNone(experiment_config.settings(cli.arguments())["crop"])
        with patch.object(sys, "argv", argv + ["--crop", "128"]):
            self.assertEqual(experiment_config.settings(cli.arguments())["crop"], 128)
        with patch.object(
            sys,
            "argv",
            ["graftcount", "train", "--dataset", "bus", "--data", "data", "--out", "unused"],
        ):
            self.assertEqual(experiment_config.settings(cli.arguments())["crop"], 512)
        with patch.object(sys, "argv", argv + ["--train-full-frame", "--crop", "128"]):
            with self.assertRaisesRegex(ValueError, "conflicts"):
                experiment_config.settings(cli.arguments())

    def test_roi_outside_auxiliary_response_cannot_change_conditioning(self):
        model = small_model(True, "film").eval()
        with torch.no_grad():
            for conditioner in model.chf_conditioners:
                for parameter in conditioner.parameters():
                    parameter.normal_(std=0.1)
        frames = torch.rand(1, 3, 3, 64, 64)
        roi = torch.ones(1, 1, 8, 8)
        roi[:, :, :, :4] = 0
        captures = []
        observers = [
            m.register_forward_pre_hook(lambda m, args: captures.append(args[0].detach().clone()))
            for m in model.chf_conditioners
        ]
        with torch.no_grad():
            baseline = model(frames, roi=roi)
        original = captures[:]
        captures.clear()

        def perturb(module, args, output):
            support = torch.nn.functional.interpolate(roi, size=output.shape[-2:], mode="area")
            return output + (support == 0).float() * 100

        handles = [head.register_forward_hook(perturb) for head in model.auxiliary_heads]
        try:
            with torch.no_grad():
                changed = model(frames, roi=roi)
            torch.testing.assert_close(changed, baseline, rtol=0, atol=0)
            for a, b in zip(captures, original):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
        finally:
            for handle in handles + observers:
                handle.remove()


if __name__ == "__main__":
    unittest.main()
