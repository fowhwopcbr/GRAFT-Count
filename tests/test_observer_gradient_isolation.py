"""Diagnostic hooks must neither retain a graph nor change the model's training gradient."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import torch

from graftcount.diagnostics.observer import Observer
from graftcount.models.counter import GRAFTCount


class ObserverGradientCheck(unittest.TestCase):
    def test_training_statistics_have_no_graph_and_preserve_parameter_gradients(self):
        torch.manual_seed(131)
        baseline = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
            grids=((4, 4), (2, 2)),
            dropout=0.2,
        ).train()
        observed = deepcopy(baseline)
        frames = torch.rand(1, 3, 3, 64, 96)
        roi = torch.ones(1, 1, 8, 12)
        roi[:, :, :, 6:] = 0.5
        torch.manual_seed(12)
        with patch("torch.bmm", wraps=torch.bmm) as product:
            expected = baseline(frames, roi=roi)
            baseline_products = product.call_count
        (expected * roi).square().sum().backward()
        observer = Observer(observed)
        try:
            torch.manual_seed(12)
            observer.begin(frames, True, True)
            with patch("torch.bmm", wraps=torch.bmm) as product:
                actual = observed(frames, roi=roi)
                self.assertEqual(
                    product.call_count,
                    baseline_products,
                    "observation must reuse the actual Q/K product",
                )
            self.assertTrue(actual.requires_grad)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            self.assertTrue(observer.metrics)
            for name, value in observer.metrics.items():
                self.assertFalse(value.requires_grad, name)
                self.assertIsNone(value.grad_fn, name)
            observer.finish()
            (actual * roi).square().sum().backward()
            for (name, left), (other, right) in zip(
                baseline.named_parameters(), observed.named_parameters()
            ):
                self.assertEqual(name, other)
                if left.grad is None:
                    self.assertIsNone(right.grad, name)
                else:
                    torch.testing.assert_close(left.grad, right.grad, rtol=0, atol=0, msg=name)
        finally:
            observer.close()

    def test_training_statistics_do_not_sort_full_attention_scores(self):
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
        ).train()
        frames = torch.rand(1, 3, 3, 64, 96)
        observer = Observer(model)
        original = torch.quantile

        def small_quantile(value, *args, **kwargs):
            self.assertLessEqual(value.numel(), 24, "full score quantile in a training step")
            return original(value, *args, **kwargs)

        try:
            observer.begin(frames, False, True)
            with patch("torch.quantile", side_effect=small_quantile):
                model(frames)
            statistics, detail = observer.finish()
            self.assertEqual(detail, {})
            self.assertNotIn("l0.raw_content_p99", statistics)
            self.assertIn("l0.content_tail_gt3_fraction", statistics)
        finally:
            observer.close()

    def test_autocast_observes_actual_scores_and_attention_conversion(self):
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
        ).eval()
        frames = torch.rand(1, 3, 3, 64, 96)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            expected = model(frames)
            observer = Observer(model)
            try:
                observer.begin(frames, True, True)
                actual = model(frames)
                statistics, detail = observer.finish()
            finally:
                observer.close()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual(detail["l0.raw_content_scores"].dtype, torch.bfloat16)
        for level in (0, 1):
            self.assertEqual(statistics[f"l{level}.attention_reconstruction_maxdiff"], 0.0)


if __name__ == "__main__":
    unittest.main()
