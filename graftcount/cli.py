"""Command-line interface for GRAFT-Count 1.0."""

import argparse
import math
from pathlib import Path

import torch

from .config import DEFAULT_BACKBONE
from .data import DATASETS
from .workflows import evaluate, evaluate_blocks, predict, smoke, train_model


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--data", type=Path, required=True, help="root of the selected dataset")
    shared.add_argument(
        "--dataset",
        choices=DATASETS,
        help="dataset format (fresh run default: bus; eval: from checkpoint)",
    )
    shared.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    training = argparse.ArgumentParser(add_help=False)
    training.add_argument("--clip-length", type=positive, default=3)
    training.add_argument(
        "--backbone-weights",
        type=Path,
        default=DEFAULT_BACKBONE,
        help="local ConvNeXt-T checkpoint (fresh runs default: bundled ImageNet-22K)",
    )
    training.add_argument(
        "--no-frequency-prior",
        "--no-frequency-bias",
        dest="no_frequency_prior",
        action="store_true",
        help="disable the Gabor frequency prior inside the spectral readout",
    )
    training.add_argument(
        "--center-frequency-values",
        action="store_true",
        help="separate experiment: remove the per-image frequency mean from Value (default: off)",
    )
    training.add_argument(
        "--gabor-mixing",
        choices=("position", "global"),
        default=None,
        help="Gabor routing: per-position dynamic (default) or per-image global",
    )
    training.add_argument(
        "--chf-conditioning",
        choices=("film", "gate"),
        default=None,
        help="ChF conditioning form: feature-level FiLM gain (default) or the scalar gate bias",
    )
    training.add_argument(
        "--loss-uncertainty",
        choices=("on", "off"),
        default=None,
        help="learn the auxiliary/final ChF weights from their uncertainty (default on)",
    )
    training.add_argument(
        "--chf-gate",
        choices=("on", "off"),
        default=None,
        help="ChF-conditioned SA gate (fresh run: on). "
        "off keeps final-density ChF supervision and the original gate",
    )
    training.add_argument(
        "--stage2-blocks",
        type=int,
        choices=tuple(range(1, 10)),
        default=None,
        help="ConvNeXt third-stage depth: 3 (default) keeps a stride-16 texture stack; 9 is the ImageNet recipe",
    )
    training.add_argument(
        "--patch-mode",
        choices=("magnitude", "complex"),
        default=None,
        help="regional content: complex real/imaginary plus band energy (default), or band energy only",
    )
    training.add_argument(
        "--no-local-query",
        action="store_true",
        help="ablate the Gabor query route only (the Gabor prior route stays)",
    )
    training.add_argument(
        "--no-patch-spectrum",
        action="store_true",
        help="disable the 4x4 regional spectra (diagnostic A/B only)",
    )
    training.add_argument(
        "--backbone-levels",
        type=int,
        choices=(3, 4),
        default=None,
        help="3 keeps stages up to stride 16 and learns stride 32 (default); "
        "4 keeps the pretrained stride-32 stage",
    )
    training.add_argument(
        "--no-widen-shallow",
        action="store_true",
        help="disable the wider stride-8 neck (diagnostic A/B only)",
    )
    training.add_argument(
        "--train-full-frame",
        action="store_true",
        help="train on the full ROI instead of a square crop (mall 480x640, bus 576x704)",
    )
    training.add_argument("--seed", type=int, default=42)
    train = commands.add_parser("train", parents=[shared, training])
    train.add_argument("--workers", type=int, help="loader processes (new run: 0)")
    train.add_argument("--out", type=Path, required=True)
    train.add_argument(
        "--epochs", type=positive, default=500, help="number of epochs in this fresh run"
    )
    train.add_argument("--batch-size", type=positive, default=1)
    train.add_argument(
        "--crop",
        type=positive,
        help="square training crop in pixels (default: bus 512, mall 480). "
        "Evaluation always uses the full frame",
    )
    train.add_argument("--lr", type=float, default=None, help="learning rate (default: 1e-5)")
    train.add_argument(
        "--count-weight",
        type=float,
        default=None,
        help="weight of the count penalty (default: objective 3.0)",
    )
    train.add_argument(
        "--aux-chf-weight",
        type=float,
        default=None,
        help="auxiliary ChF supervision weight (default: off at 0; use 0.4 to restore)",
    )
    train.add_argument(
        "--final-chf-weight",
        type=float,
        default=None,
        help="weight of the final-density ChF penalty (default: objective 0.2)",
    )
    train.add_argument(
        "--photometric",
        action="store_true",
        help="add a shared gain/bias perturbation (0.85-1.15, +-0.05) on top of "
        "crop and flip; off by default",
    )
    train.add_argument(
        "--no-photometric",
        dest="photometric",
        action="store_false",
        help="accepted for compatibility; photometric is already off by default",
    )
    train.add_argument(
        "--mall-holdout-validation",
        action="store_true",
        help="Mall only: train on 1-718 and select on 721-800 instead of using all "
        "800 frames for training. Costs 10.25%% of the training set but keeps "
        "`best` off the test split",
    )
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument(
        "--limit", type=positive, help="use only the first N centers per split for verification"
    )
    train.add_argument(
        "--checkpoint-block",
        type=positive,
        help="Bus only: keep validation-best weights in each disjoint block of N epochs",
    )
    ev = commands.add_parser("eval", parents=[shared])
    ev.add_argument("--checkpoint", type=Path, required=True)
    ev.add_argument(
        "--split",
        choices=["val", "test"],
        default="test",
        help="evaluation split; Mall has no validation frames unless the run used "
        "--mall-holdout-validation",
    )
    ev.add_argument("--limit", type=positive)
    ev.add_argument("--csv", type=Path, help="optional per-frame metrics")
    blocks = commands.add_parser(
        "eval-blocks", parents=[shared], help="test each completed validation-best epoch block"
    )
    blocks.add_argument("--run", type=Path, required=True, help="training run directory")
    blocks.add_argument("--out", type=Path, help="results directory (default: RUN/block_tests)")
    blocks.add_argument("--expected-blocks", type=positive, default=10)
    predict = commands.add_parser("predict", help="predict one ordered RGB clip without labels")
    predict.add_argument(
        "--frames",
        type=Path,
        nargs="+",
        required=True,
        help="ordered images; number must equal the checkpoint's clip_length",
    )
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument(
        "--out", type=Path, required=True, help="output density .npy, in persons per stride-8 cell"
    )
    region = predict.add_mutually_exclusive_group()
    region.add_argument(
        "--roi",
        type=Path,
        help="original-resolution binary ROI .npy (Bus layout default: bus_roi.npy)",
    )
    region.add_argument(
        "--full-frame",
        action="store_true",
        help="sum all cells, including cells outside the Bus ROI",
    )
    predict.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    smoke = commands.add_parser("smoke", parents=[shared, training])
    smoke.add_argument(
        "--crop",
        type=positive,
        default=None,
        help="optional verification crop; default: bus 512, mall 480; --train-full-frame uses the full frame",
    )
    for command in (ev, blocks, smoke):
        command.add_argument("--workers", type=int, default=0, help="loader processes")
    return cli.parse_args()


def main():
    args = arguments()
    if (getattr(args, "workers", None) or 0) < 0:
        raise ValueError("--workers must be nonnegative")
    if getattr(args, "clip_length", 1) % 2 != 1:
        raise ValueError("--clip-length must be odd")
    if getattr(args, "lr", None) is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        raise ValueError("--lr must be finite and positive")
    if getattr(args, "weight_decay", None) is not None and (
        not math.isfinite(args.weight_decay) or args.weight_decay < 0
    ):
        raise ValueError("--weight-decay must be finite and nonnegative")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable; run the local smoke test with --device cpu or check the GPU environment"
        )
    {
        "smoke": smoke,
        "train": train_model,
        "eval": evaluate,
        "eval-blocks": evaluate_blocks,
        "predict": predict,
    }[args.command](args, device)
