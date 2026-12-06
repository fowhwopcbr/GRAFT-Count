"""Checkpoint serialization, protocol identity and validation-block selection."""

import os

import torch

from .io import write_json
from .models.counter import MODEL_PROTOCOL


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_checkpoint(path, payload):
    pending = path.with_suffix(".tmp")
    torch.save(payload, pending)
    os.replace(pending, path)


def checkpoint_settings(state, requested_dataset):
    cfg = state["config"]
    recipe = cfg.get("recipe", "legacy")
    implementation = state.get("architecture", {}).get("implementation", "legacy")
    if recipe != MODEL_PROTOCOL or implementation != MODEL_PROTOCOL:
        raise ValueError(
            f"checkpoint recipe/implementation is {recipe!r}/{implementation!r}; "
            f"this build requires {MODEL_PROTOCOL!r}. Use the matching original code for old "
            "checkpoints, or start a fresh run with this implementation"
        )
    if cfg.get("backbone_levels", 3) != state.get("architecture", {}).get("backbone_levels", 3):
        raise ValueError("checkpoint config and architecture disagree about --backbone-levels")
    saved_depths = state.get("architecture", {}).get("depths")
    if saved_depths is not None and tuple(cfg.get("depths", saved_depths)) != tuple(saved_depths):
        raise ValueError("checkpoint config and architecture disagree about --stage2-blocks")
    if "patch_mode" in state.get("architecture", {}) and "patch_mode" in cfg:
        if cfg["patch_mode"] != state["architecture"]["patch_mode"]:
            raise ValueError("checkpoint config and architecture disagree about --patch-mode")
    if "patch_grid" in state.get("architecture", {}) and "patch_grid" in cfg:
        saved_grid = state["architecture"]["patch_grid"]
        config_grid = cfg.get("patch_grid")
        if (tuple(config_grid) if config_grid else None) != (
            tuple(saved_grid) if saved_grid else None
        ):
            raise ValueError(
                "checkpoint config and architecture disagree about --no-patch-spectrum"
            )
    if cfg.get("local_query", True) != state.get("architecture", {}).get("local_query", True):
        raise ValueError("checkpoint config and architecture disagree about --no-local-query")
    if cfg.get("widen_shallow", True) != state.get("architecture", {}).get("widen_shallow", True):
        raise ValueError("checkpoint config and architecture disagree about --no-widen-shallow")
    if cfg.get("chf_conditioning", "film") != state.get("architecture", {}).get(
        "chf_conditioning", "film"
    ):
        raise ValueError("checkpoint config and architecture disagree about --chf-conditioning")
    if cfg.get("gabor_mixing", "position") != state.get("architecture", {}).get(
        "gabor_mixing", "position"
    ):
        raise ValueError("checkpoint config and architecture disagree about --gabor-mixing")
    if cfg.get("chf_gate", True) != state.get("architecture", {}).get("chf_gate", True):
        raise ValueError("checkpoint config and architecture disagree about --chf-gate")
    reference = cfg.get("reference_calibration")
    saved = state["model"]
    if reference is not None and "reference_calibrated" in saved:
        # These units belong to the initial training reference, not a later
        # reconstruction from test features or metadata alone.
        units = {
            "density.amplitude_reference": reference.get("log_rms_mean", []),
            "density.amplitude_scale": reference.get("amplitude_scale", []),
            "local.router_mean": reference.get("router_mean", []),
            "local.router_scale": reference.get("router_scale", []),
        }
        scales = reference.get("content_score_scale", [])
        for level, scale in enumerate(scales):
            units[f"fusions.{level}.content_scale"] = scale
        flags = ["reference_calibrated", "local.router_reference_set"] + [
            f"fusions.{level}.content_reference_set" for level in range(2)
        ]
        if (
            reference.get("split") != "train"
            or reference.get("optimizer_steps") != 0
            or len(scales) != 2
            or not all(
                torch.is_tensor(saved.get(key)) and saved[key].numel() == 1 and bool(saved[key])
                for key in flags
            )
        ):
            raise ValueError("checkpoint training references do not match saved weights")
        for key, values in units.items():
            actual = saved.get(key)
            recorded = torch.as_tensor(
                values, dtype=actual.dtype if torch.is_tensor(actual) else None
            )
            if (
                not torch.is_tensor(actual)
                or recorded.shape != actual.shape
                or not torch.isfinite(recorded).all()
                or not torch.equal(recorded.to(actual), actual)
            ):
                raise ValueError(
                    "checkpoint training references do not match saved weights: " + key
                )
    if cfg.get("background_protocol") or cfg.get("background_calibration") is not None:
        calibration = cfg.get("background_calibration")
        if not isinstance(calibration, dict):
            raise ValueError("checkpoint is missing its background calibration")
        # This field belongs to each saved snapshot, not root config.json.
        # Verify its identity and recorded count correction against the weight.
        saved = state["model"]
        bias = saved.get("background.bias")
        calibrated = saved.get("background.calibrated")
        roi = saved.get("background.reference_roi")
        recorded_bias = torch.as_tensor(
            calibration.get("block_bias_persons", []),
            dtype=bias.dtype if torch.is_tensor(bias) else None,
        )
        image_size = calibration.get("geometry", {}).get("image_size")
        if (
            not isinstance(state.get("epoch"), int)
            or state["epoch"] < 1
            or calibration.get("epoch") != state["epoch"]
            or calibration.get("split") != "train"
            or not torch.is_tensor(calibrated)
            or calibrated.numel() != 1
            or not bool(calibrated)
            or not torch.is_tensor(bias)
            or tuple(bias.shape) != (1, 1, 4, 4)
            or recorded_bias.shape != (4, 4)
            or not torch.isfinite(recorded_bias).all()
            or not torch.equal(recorded_bias.to(bias), bias[0, 0])
            or not torch.is_tensor(roi)
            or roi.ndim != 4
            or roi.shape[:2] != (1, 1)
            or image_size != [roi.shape[-2] * 8, roi.shape[-1] * 8]
        ):
            raise ValueError("checkpoint background calibration does not match saved weights")
    dataset = cfg.get("dataset", "bus")  # Checkpoints before Mall support were trained on Bus.
    if requested_dataset is not None and requested_dataset != dataset:
        raise ValueError(
            f"checkpoint dataset is {dataset!r}, but --dataset specifies {requested_dataset!r}"
        )
    return {**cfg, "dataset": dataset}


def block_choices(history, size):
    """Disjoint, validation-only selections. Ties retain the earlier epoch."""
    if not history:
        return []
    if [row["epoch"] for row in history] != list(range(1, history[-1]["epoch"] + 1)):
        raise ValueError("block selection requires consecutive epoch history starting at 1")
    if any(row.get("eval_split") != "val" for row in history):
        raise ValueError("block selection requires validation metrics, not test metrics")
    selected = []
    for start in range(1, history[-1]["epoch"] + 1, size):
        end = start + size - 1
        best = min(
            history[start - 1 : end], key=lambda row: 2 * row["val"]["rmse"] + row["val"]["mae"]
        )
        selected.append(
            {
                "start_epoch": start,
                "end_epoch": end,
                "selected_epoch": best["epoch"],
                "val_mae": best["val"]["mae"],
                "val_rmse": best["val"]["rmse"],
                "validation_score": 2 * best["val"]["rmse"] + best["val"]["mae"],
                "checkpoint": f"block_best/epochs_{start:03d}_{end:03d}.pt",
            }
        )
    return selected


def save_block_checkpoints(out, history, latest):
    size = latest["config"].get("checkpoint_block")
    if not size or not history:
        return
    (out / "block_best").mkdir(exist_ok=True)
    choices = block_choices(history, size)
    for choice in choices:
        path = out / choice["checkpoint"]
        if choice["selected_epoch"] == latest["epoch"]:
            payload = {key: latest[key] for key in ("model", "architecture", "config", "epoch")}
            write_checkpoint(path, {**payload, "selection_block": choice})
        elif not path.is_file():
            raise FileNotFoundError(
                f"missing block-best weights from epoch {choice['selected_epoch']}: {path}; "
                "last.pt cannot reconstruct an earlier epoch's model"
            )
    write_json(
        out / "block_best/index.json",
        {
            "block_size": size,
            "selection_metric": "2*rmse+mae",
            "completed_epochs": history[-1]["epoch"],
            "blocks": [choice for choice in choices if choice["end_epoch"] <= history[-1]["epoch"]],
        },
    )
