"""Cached training-only checks for cross-fitted background coefficients."""

import unittest

import torch

from graftcount.models.background import fit_background_bias


def block_arrays(values, alpha=0.5):
    values = torch.tensor(values, dtype=torch.float64)
    errors = torch.zeros(len(values), 1, 4, 4, dtype=torch.float64)
    errors[:, 0, 0, : values.shape[1]] = values
    supported = torch.zeros_like(errors, dtype=torch.bool)
    supported[:, 0, 0, : values.shape[1]] = True
    return (
        errors,
        torch.full_like(errors, alpha),
        supported.clone(),
        torch.zeros_like(supported),
        supported,
    )


def fit(arrays):
    return fit_background_bias(*arrays, bias_limit_multiplier=2.0, storage_dtype=torch.float32)


class BackgroundShrinkageChecks(unittest.TestCase):
    def test_stable_empty_background_is_retained_and_all_metrics_use_saved_values(self):
        arrays = block_arrays([[2.0, 1.0]] * 4)
        saved, meta = fit(arrays)
        self.assertEqual(saved.dtype, torch.float32)
        self.assertEqual(meta["shrinkage"], 1.0)
        self.assertEqual(meta["shrinkage_status"], "accepted")
        torch.testing.assert_close(saved[0, 0, :2], torch.tensor([-4.0, -2.0]))
        error, alpha, _, _, support = arrays
        actual = error + alpha * saved.double()
        count_mse = (actual * support).flatten(1).sum(1).square().mean().item()
        self.assertEqual(meta["refit_metrics"]["after"]["count_error_mse"], count_mse)
        self.assertEqual(count_mse, 0.0)
        self.assertIsNone(meta["oof_metrics"]["after"]["foreground_block_error_mse"])

    def test_cross_center_instability_shrinks_an_in_sample_improvement(self):
        saved, meta = fit(block_arrays([[1.0], [1.0], [1.0], [4.0]]))
        self.assertAlmostEqual(meta["block_candidate_bias_persons"][0][0], -3.5)
        self.assertAlmostEqual(meta["shrinkage"], 10.0 / 13.0)
        self.assertEqual(meta["shrinkage_status"], "shrunk")
        self.assertIn("oof_count_optimum", meta["shrinkage_reasons"])
        self.assertAlmostEqual(saved[0, 0, 0].item(), -3.5 * 10 / 13, places=6)
        oof = meta["oof_metrics"]
        self.assertLess(oof["after"]["count_error_sse"], oof["candidate"]["count_error_sse"])
        self.assertLess(oof["after"]["count_error_sse"], oof["before"]["count_error_sse"])

    def test_foreground_gate_leakage_can_reject_a_perfect_background_fit(self):
        arrays = list(block_arrays([[0.2, -1.0], [-1.0, 0.2]] * 2))
        error, alpha, bg, fg, support = arrays
        bg.copy_(support & (error > 0))
        fg.copy_(support & ~bg)
        alpha[bg], alpha[fg] = 0.8, 0.2
        saved, meta = fit(arrays)
        self.assertAlmostEqual(meta["block_candidate_bias_persons"][0][0], -0.25)
        self.assertAlmostEqual(meta["block_candidate_bias_persons"][0][1], -0.25)
        self.assertGreater(
            meta["refit_metrics"]["candidate"]["count_error_mse"],
            meta["refit_metrics"]["before"]["count_error_mse"],
        )
        self.assertGreater(
            meta["oof_metrics"]["candidate"]["foreground_block_error_mse"],
            meta["oof_metrics"]["before"]["foreground_block_error_mse"],
        )
        self.assertEqual(meta["shrinkage"], 0.0)
        self.assertEqual(meta["shrinkage_status"], "rejected")
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)
        self.assertEqual(meta["refit_metrics"]["after"], meta["refit_metrics"]["before"])

    def test_one_center_cannot_supply_a_held_out_background_fit(self):
        saved, meta = fit(block_arrays([[2.0]]))
        self.assertEqual(meta["block_candidate_bias_persons"][0][0], -4.0)
        self.assertIn("insufficient_centers", meta["shrinkage_reasons"])
        self.assertEqual(meta["shrinkage"], 0.0)
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)

    def test_refitting_on_all_centers_must_pass_its_own_count_check(self):
        arrays = list(block_arrays([[-1.125, 1.0], [-0.375, 0.5]]))
        arrays[2][1, 0, 0, 1] = False
        arrays[3][1, 0, 0, 1] = True
        saved, meta = fit(arrays)
        # The LOO count optimum is positive (.2); the refit candidate shifts
        # both frames down although their mean raw count error is exactly zero.
        self.assertAlmostEqual(meta["shrinkage_limits"]["oof_count_mse"], 0.4)
        self.assertEqual(meta["shrinkage_limits"]["refit_count_mse"], 0.0)
        self.assertIn("refit_count_mse", meta["shrinkage_reasons"])
        self.assertEqual(meta["shrinkage"], 0.0)
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)

    def test_coefficient_that_overflows_checkpoint_dtype_falls_back_to_zero(self):
        saved, meta = fit(block_arrays([[2e38]] * 3))
        self.assertIn("nonfinite_storage", meta["shrinkage_reasons"])
        self.assertEqual(meta["shrinkage"], 0.0)
        self.assertTrue(torch.isfinite(saved).all())
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)

    def test_unobserved_background_and_zero_alpha_remain_zero(self):
        no_bg = list(block_arrays([[2.0]] * 3))
        no_bg[3].copy_(no_bg[2])
        no_bg[2].zero_()
        saved, meta = fit(no_bg)
        self.assertIn("no_observed_background", meta["shrinkage_reasons"])
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)
        saved, meta = fit(block_arrays([[2.0]] * 3, alpha=0.0))
        self.assertIn("zero_candidate", meta["shrinkage_reasons"])
        self.assertTrue(torch.isfinite(saved).all())
        self.assertEqual(meta["shrinkage"], 0.0)
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)

    def test_tiny_alpha_keeps_the_bound_without_cancelling_the_gate(self):
        arrays = block_arrays([[1.0]] * 3, alpha=1e-8)
        saved, meta = fit(arrays)
        self.assertEqual(meta["shrinkage"], 1.0)
        self.assertEqual(saved[0, 0, 0].item(), -2.0)
        self.assertLessEqual((arrays[1] * saved.double()).abs().max().item(), 2e-8)
        self.assertGreater(meta["refit_metrics"]["after"]["count_error_mse"], 0.9999999)

    def test_unclassified_density_tail_still_counts_in_the_image_check(self):
        arrays = list(block_arrays([[0.2, -1.0]] * 3))
        arrays[2][:, :, :, 1] = False  # Supported tail: neither reliable BG nor FG.
        saved, meta = fit(arrays)
        self.assertEqual(meta["shrinkage"], 0.0)
        self.assertIn("no_oof_count_improvement", meta["shrinkage_reasons"])
        self.assertAlmostEqual(meta["refit_metrics"]["before"]["count_error_mean"], -0.8)
        self.assertAlmostEqual(meta["refit_metrics"]["before"]["known_block_error_mse"], 0.04)
        torch.testing.assert_close(saved, torch.zeros_like(saved), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
