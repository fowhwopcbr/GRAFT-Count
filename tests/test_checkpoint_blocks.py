"""Disjoint validation selection and independent block tests."""

import csv
import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from scipy.io import savemat

from graftcount import checkpoints as checkpoint_io
from graftcount import cli
from graftcount import data as dataset_api
from graftcount import io as records
from graftcount import workflows
from graftcount.models.counter import GRAFTCount


def validation(epoch):
    # Epoch 7 wins, epoch 8 ties; the lowest MAE at epoch 1 must not win.
    position = (epoch - 1) % 10 + 1
    return {"mae": 5.0, "rmse": 1.0} if position in (7, 8) else {"mae": 1.0, "rmse": 9.0}


def history(epochs):
    return [
        {"epoch": epoch, "eval_split": "val", "val": validation(epoch)}
        for epoch in range(1, epochs + 1)
    ]


def toy_model(**kwargs):
    model = torch.nn.Linear(1, 1)
    model.architecture = {"implementation": checkpoint_io.MODEL_PROTOCOL}
    return model


class BlockCheckpointChecks(unittest.TestCase):
    def arguments(self, out, epochs):
        with patch.object(
            sys,
            "argv",
            [
                "graftcount",
                "train",
                "--dataset",
                "bus",
                "--data",
                str(out),
                "--out",
                str(out),
                "--epochs",
                str(epochs),
                "--checkpoint-block",
                "10",
            ],
        ):
            return cli.arguments()

    def test_hundred_epochs_keep_ten_disjoint_validation_winners(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            args = self.arguments(out, 100)
            data = torch.utils.data.DataLoader([0])
            calls = []

            def one_pass(model, batches, device, use_prior, optimizer=None, **kwargs):
                if optimizer is not None:
                    return {"mae": 0.0, "rmse": 0.0}
                calls.append(1)
                return validation(len(calls))

            with (
                patch.object(workflows, "GRAFTCount", toy_model),
                patch.object(workflows, "build_loader", return_value=data),
                patch.object(workflows, "run_epoch", side_effect=one_pass),
                redirect_stdout(io.StringIO()),
            ):
                workflows.train_model(args, torch.device("cpu"))
            index = json.loads((out / "block_best/index.json").read_text())
            self.assertEqual(len(list((out / "block_best").glob("*.pt"))), 10)
            self.assertEqual(index["completed_epochs"], 100)
            self.assertEqual(
                [row["selected_epoch"] for row in index["blocks"]], list(range(7, 100, 10))
            )
            for row in index["blocks"]:
                state = checkpoint_io.load_checkpoint(out / row["checkpoint"])
                self.assertEqual(state["epoch"], row["selected_epoch"])
                self.assertEqual(state["selection_block"], row)
            self.assertNotIn("optimizer", checkpoint_io.load_checkpoint(out / "last.pt"))
            with self.assertRaisesRegex(FileExistsError, "fresh --out"):
                workflows.train_model(args, torch.device("cpu"))

    def test_full_bus_test_loader_and_independent_real_model_outputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data, out = root / "data", root / "run"
            (data / "test/images").mkdir(parents=True)
            (data / "test/ground_truth").mkdir()
            np.save(data / "bus_roi.npy", np.ones((64, 64), dtype=np.float32))
            for identifier in (14130, 14140):
                Image.new("RGB", (64, 64), color=(80, 120, 160)).save(
                    data / f"test/images/bus_{identifier}.jpg"
                )
                savemat(
                    data / f"test/ground_truth/GT_IMG_{identifier}.mat",
                    {"image_info": {"location": np.array([[25.0, 30.0]]), "number": 1}},
                )
            (out / "block_best").mkdir(parents=True)
            cfg = {
                "dataset": "bus",
                "recipe": checkpoint_io.MODEL_PROTOCOL,
                "clip_length": 3,
                "crop": 512,
                "batch_size": 1,
                "use_prior": True,
                "checkpoint_block": 10,
                "selection_metric": "2*rmse+mae",
            }
            rows = history(100)
            selected = checkpoint_io.block_choices(rows, 10)
            model = GRAFTCount(
                widths=(8, 8, 8, 8),
                depths=(1, 1, 1, 1),
                freq_width=8,
                local_width=8,
                attention_dim=8,
                state_width=4,
                decoder_width=8,
            )
            records.write_json(
                out / "config.json", {**cfg, "architecture": model.architecture, "device": "cpu"}
            )
            records.write_json(out / "history.json", rows)
            records.write_json(
                out / "block_best/index.json",
                {
                    "block_size": 10,
                    "selection_metric": "2*rmse+mae",
                    "completed_epochs": 100,
                    "blocks": selected,
                },
            )
            for i, choice in enumerate(selected, 1):
                with torch.no_grad():
                    # chf-17 removed the output-layer bias, so perturb the 1x1
                    # weights instead. The step is chosen so adjacent blocks stay
                    # more than one person apart on the tiny test model.
                    model.density.density_head[-1].weight.fill_(i * 5.0)
                checkpoint_io.write_checkpoint(
                    out / choice["checkpoint"],
                    {
                        "model": model.state_dict(),
                        "architecture": model.architecture,
                        "config": cfg,
                        "epoch": choice["selected_epoch"],
                        "selection_block": choice,
                    },
                )
            args = SimpleNamespace(
                run=out, out=None, data=data, dataset="bus", workers=0, expected_blocks=10
            )
            with (
                patch.object(workflows, "build_loader", wraps=dataset_api.build_loader) as loader,
                redirect_stdout(io.StringIO()),
            ):
                workflows.evaluate_blocks(args, torch.device("cpu"))
            self.assertEqual(loader.call_count, 1)
            self.assertEqual(loader.call_args.args[1], "test")
            self.assertEqual(len(loader.call_args.args), 4)  # No --limit.
            summary = json.loads((out / "block_tests/summary.json").read_text())
            self.assertEqual(summary["completed_tests"], 10)
            self.assertEqual(
                [row["selected_epoch"] for row in summary["results"]], list(range(7, 100, 10))
            )
            self.assertEqual([row["centers"] for row in summary["results"]], [2] * 10)
            predictions = []
            for row in summary["results"]:
                with (out / "block_tests" / row["per_frame_csv"]).open() as stream:
                    frames = list(csv.DictReader(stream))
                self.assertEqual(len(frames), 2)
                predictions.append(float(frames[0]["prediction_roi"]))
            self.assertGreater(abs(predictions[1] - predictions[0]), 1.0)
            args.expected_blocks = 11
            with self.assertRaisesRegex(ValueError, "expected 11 complete blocks"):
                workflows.evaluate_blocks(args, torch.device("cpu"))

    def test_block_selection_rejects_test_metrics(self):
        rows = history(10)
        rows[0]["eval_split"] = "test"
        with self.assertRaisesRegex(ValueError, "validation metrics, not test"):
            checkpoint_io.block_choices(rows, 10)


if __name__ == "__main__":
    unittest.main()
