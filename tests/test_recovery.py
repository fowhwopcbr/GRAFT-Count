import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from graftcount import checkpoints as checkpoint_io
from graftcount import cli
from graftcount import config as experiment_config
from graftcount import engine as epoch_engine
from graftcount import workflows


class RecoveryCheck(unittest.TestCase):
    def test_fresh_training_defaults_to_bundled_22k_backbone(self):
        argv = ["graftcount", "train", "--dataset", "mall", "--data", "data", "--out", "runs/probe"]
        with patch.object(sys, "argv", argv):
            args = cli.arguments()
        expected = (
            Path(experiment_config.__file__).resolve().parents[1]
            / "weights"
            / "convnext_tiny_22k_224.pth"
        )
        self.assertEqual(args.backbone_weights, expected)
        self.assertEqual(experiment_config.settings(args)["backbone_weights"], str(expected))

    def test_ccinet_summed_loss_masks_the_output_once(self):
        class ConstantDensity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.value = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, frames, use_prior=True, roi=None):
                return self.value.expand(1, 1, 1, 2)

        model = ConstantDensity()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        batch = {
            "frames": torch.zeros(1, 1, 3, 1, 2),
            "density": torch.zeros(1, 1, 1, 2),
            "roi": torch.tensor([[[[0.5, 1.0]]]]),
            "point_map": torch.zeros(1, 1, 1, 2),
            "count": torch.zeros(1),
        }
        metrics = epoch_engine.run_epoch(model, [batch], torch.device("cpu"), True, optimizer)
        self.assertAlmostEqual(metrics["loss_density"], 1.25)
        self.assertAlmostEqual(metrics["mse_density"], 0.625)
        self.assertAlmostEqual(model.value.item(), 0.75)

    def test_ccinet_weighted_selection_and_last_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with patch.object(
                sys,
                "argv",
                [
                    "graftcount",
                    "train",
                    "--dataset",
                    "mall",
                    "--data",
                    tmp,
                    "--out",
                    tmp,
                    "--epochs",
                    "2",
                ],
            ):
                args = cli.arguments()

            def small_model(**kwargs):
                model = torch.nn.Linear(1, 1)
                model.architecture = {"implementation": checkpoint_io.MODEL_PROTOCOL}
                return model

            data = torch.utils.data.DataLoader([0])
            train = {"mae": 0, "rmse": 0}
            with (
                patch.object(workflows, "GRAFTCount", small_model),
                patch.object(workflows, "build_loader", return_value=data),
                patch.object(epoch_engine.torch.optim, "Adam", wraps=torch.optim.Adam) as adam,
                patch.object(
                    workflows,
                    "run_epoch",
                    side_effect=[train, {"mae": 1, "rmse": 4}, train, {"mae": 2, "rmse": 2}],
                ),
            ):
                workflows.train_model(args, torch.device("cpu"))
                self.assertEqual(adam.call_args.kwargs["lr"], 1e-5)
                self.assertEqual(adam.call_args.kwargs["weight_decay"], 1e-4)
            self.assertEqual(checkpoint_io.load_checkpoint(out / "best.pt")["epoch"], 2)
            config = json.loads((out / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                (config["optimizer"], config["loss"], config["selection_metric"]),
                (
                    "Adam",
                    "MSE+count+aux_ChF+smoothed_final_ChF+independent_background_BCE",
                    "2*rmse+mae",
                ),
            )
            last = checkpoint_io.load_checkpoint(out / "last.pt")
            self.assertEqual(last["epoch"], 2)
            self.assertNotIn("optimizer", last)
            self.assertNotIn("history", last)
            with (
                patch.object(
                    workflows, "GRAFTCount", side_effect=AssertionError("overwriting existing run")
                ),
                self.assertRaisesRegex(FileExistsError, "fresh --out"),
            ):
                workflows.train_model(args, torch.device("cpu"))

    def test_continuation_flag_is_not_an_entry_point(self):
        argv = ["graftcount", "train", "--data", "data", "--out", "unused", "--resume"]
        with patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            cli.arguments()

    def test_frequency_content_has_no_decay_and_parameter_groups_cover_model_once(self):
        from graftcount.models.counter import GRAFTCount

        model = GRAFTCount(
            widths=(8, 8, 8, 8),
            depths=(1, 1, 1, 1),
            freq_width=8,
            local_width=8,
            attention_dim=8,
            state_width=4,
            decoder_width=8,
        )
        cfg = {"lr": 1e-5, "weight_decay": 1e-4, "frequency_weight_decay": 0.0}
        optimizer = epoch_engine.make_optimizer(model, cfg)
        all_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(all_ids), len(set(all_ids)))
        self.assertEqual(set(all_ids), {id(p) for p in model.parameters()})
        decay_by_id = {
            id(p): group["weight_decay"]
            for group in optimizer.param_groups
            for p in group["params"]
        }
        self.assertEqual(decay_by_id[id(model.fusions[0].query_local.weight)], 0)
        self.assertEqual(decay_by_id[id(model.frequency.projection.weight)], 0)
        for parameter in model.chf_conditioners[0].parameters():
            self.assertEqual(decay_by_id[id(parameter)], 0)
        self.assertEqual(decay_by_id[id(model.fusions[0].gate.scores.weight)], 1e-4)
        self.assertEqual(decay_by_id[id(model.rgb.backbone.stages[0][0].dwconv.weight)], 1e-4)
        for group in optimizer.param_groups:
            group["lr"] = 1e-4
        with self.assertRaisesRegex(ValueError, "optimizer/config mismatch"):
            epoch_engine.optimizer_settings(optimizer, cfg)
