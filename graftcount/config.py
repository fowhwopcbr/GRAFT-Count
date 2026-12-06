"""Experiment settings and reproducible initialization; no runtime state."""

import math
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from .losses import OBJECTIVE_SETTINGS
from .models.counter import MODEL_PROTOCOL

DEFAULT_BACKBONE = Path(__file__).resolve().parents[1] / "weights" / "convnext_tiny_22k_224.pth"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def settings(args):
    dataset = args.dataset or "bus"
    if getattr(args, "train_full_frame", False) and args.crop is not None:
        raise ValueError("--train-full-frame conflicts with an explicit --crop")
    # Training uses the dataset-specific square crop unless full-frame is explicit.
    crop = args.crop if args.crop is not None else {"bus": 512, "mall": 480}[dataset]
    if getattr(args, "train_full_frame", False):
        crop = None
    objective = deepcopy(OBJECTIVE_SETTINGS)
    if getattr(args, "loss_uncertainty", None) is not None:
        objective["loss_uncertainty"] = args.loss_uncertainty == "on"
    for key, flag in (
        ("count_weight", "--count-weight"),
        ("aux_chf_weight", "--aux-chf-weight"),
        ("final_chf_weight", "--final-chf-weight"),
    ):
        value = getattr(args, key, None)
        if value is not None:
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{flag} must be finite and nonnegative")
            objective[key] = value
    photometric = bool(getattr(args, "photometric", False))
    holdout = bool(getattr(args, "mall_holdout_validation", False))
    if holdout and dataset != "mall":
        raise ValueError("--mall-holdout-validation applies to --dataset mall only")
    return {
        "dataset": dataset,
        "clip_length": args.clip_length,
        "crop": crop,
        "seed": args.seed,
        "recipe": MODEL_PROTOCOL,
        "optimizer": "Adam",
        "loss": "MSE+count+aux_ChF+smoothed_final_ChF+independent_background_BCE",
        "mall_holdout_validation": holdout,
        "objective": objective,
        "chf_conditioning": args.chf_conditioning or "film",
        "backbone_levels": args.backbone_levels or 3,
        "widen_shallow": not args.no_widen_shallow,
        "depths": (3, 3, args.stage2_blocks or 3, 3),
        "patch_grid": None if args.no_patch_spectrum else (4, 4),
        "patch_mode": args.patch_mode or "complex",
        "local_query": not args.no_local_query,
        "selection_metric": "2*rmse+mae",
        "batch_size": getattr(args, "batch_size", 1),
        "limit": getattr(args, "limit", None),
        "workers": args.workers or 0,
        "checkpoint_block": getattr(args, "checkpoint_block", None),
        "use_prior": not args.no_frequency_prior,
        "center_frequency_values": args.center_frequency_values,
        "chf_gate": args.chf_gate != "off",
        "gabor_mixing": args.gabor_mixing or "position",
        "lr": 1e-5 if getattr(args, "lr", None) is None else args.lr,
        "photometric_gain": (0.85, 1.15) if photometric else (1.0, 1.0),
        "photometric_bias": (-0.05, 0.05) if photometric else (0.0, 0.0),
        "frequency_weight_decay": 0.0,
        "weight_decay": getattr(args, "weight_decay", 1e-4),
        "backbone_weights": str(args.backbone_weights.resolve()) if args.backbone_weights else None,
    }


def architecture_from_config(cfg):
    """Use exactly the same architecture switches for training and smoke."""
    return {
        "center_frequency_values": cfg["center_frequency_values"],
        "chf_gate": cfg["chf_gate"],
        "gabor_mixing": cfg["gabor_mixing"],
        "chf_conditioning": cfg["chf_conditioning"],
        "backbone_levels": cfg["backbone_levels"],
        "widen_shallow": cfg["widen_shallow"],
        "depths": tuple(cfg["depths"]),
        "patch_grid": cfg["patch_grid"],
        "patch_mode": cfg["patch_mode"],
        "local_query": cfg["local_query"],
    }
