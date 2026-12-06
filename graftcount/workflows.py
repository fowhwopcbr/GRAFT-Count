"""Training, evaluation, prediction and smoke-test workflows."""

import csv
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from .calibration import BIAS_LIMIT_MULTIPLIER, calibrate_background, calibrate_references
from .checkpoints import (
    block_choices,
    checkpoint_settings,
    load_checkpoint,
    save_block_checkpoints,
    write_checkpoint,
)
from .config import architecture_from_config, seed_all, settings
from .data import DATASETS, build_loader
from .engine import make_optimizer, optimizer_settings, run_epoch
from .io import write_json
from .losses import CountingObjective
from .models.counter import GRAFTCount


def train_model(args, device):
    # Every invocation is a new experiment; never load an optimizer or continue
    # an existing run. Do not overwrite config, history or saved checkpoints.
    args.out.mkdir(parents=True, exist_ok=True)
    last_path = args.out / "last.pt"
    config_path = args.out / "config.json"
    history_path = args.out / "history.json"
    best_path = args.out / "best.pt"
    if any(p.exists() for p in (last_path, best_path, history_path, config_path)):
        raise FileExistsError(
            "existing run: choose a fresh --out; training continuation is disabled"
        )
    cfg = settings(args)
    cfg["data"] = str(args.data.resolve())
    if cfg.get("checkpoint_block") and cfg["dataset"] != "bus":
        raise ValueError("--checkpoint-block is supported for Bus validation selection only")
    seed_all(cfg["seed"])
    architecture = architecture_from_config(cfg)
    model = GRAFTCount(**architecture, backbone_weights=cfg["backbone_weights"]).to(device)
    optimizer = make_optimizer(model, cfg)
    history = []
    actual_optimizer = optimizer_settings(optimizer, cfg)
    print("optimizer=" + json.dumps(actual_optimizer, allow_nan=False), flush=True)
    # Mall keeps 1-800 for training by default, so there is no validation split to
    # select on and the epoch is chosen on the test split (recorded as eval_split).
    # --mall-holdout-validation trades 10.25% of the training data for an honest split.
    eval_split = (
        "test" if cfg["dataset"] == "mall" and not cfg["mall_holdout_validation"] else "val"
    )
    cfg["eval_split"] = eval_split
    train_data = build_loader(args.data, "train", cfg, cfg["workers"], cfg["limit"])
    eval_data = build_loader(args.data, eval_split, cfg, cfg["workers"], cfg["limit"])
    calibration = calibrate_references(model, train_data, device, cfg["use_prior"])
    if calibration is not None:
        cfg["reference_calibration"] = calibration
    if hasattr(model, "background"):
        cfg["background_protocol"] = {
            "selection": "uniform_train_indices",
            "max_centers": 16,
            "estimator": "cross_fitted_shrunk_gated_bounded_least_squares",
            "candidate_estimator": "gated_bounded_least_squares",
            "bias_limit_multiplier": BIAS_LIMIT_MULTIPLIER,
            "cross_fit_method": "leave_one_center_out",
            "shrinkage_objective": "oof_full_frame_count_SSE",
            "shrinkage_constraints": "oof_and_refit_count_known_foreground_MSE_nonincrease",
            "nonincrease_tolerance": {"mse_atol": 1e-9, "mse_rtol": 1e-6},
            "geometry": "full_frame_no_augmentation",
            "timing": "after_each_epoch_before_evaluation",
            "alpha_supervision": "mean_BCE_over_represented_background_foreground_classes",
            "alpha_supervision_weight": 1.0,
            "alpha_inputs_detached": True,
            "background_label_tolerance": model.background.label_tolerance,
            "unknown_block_bias_persons": 0.0,
            "content_training_uses_correction": False,
        }

    print(
        f"device={device}  dataset={cfg['dataset']}  train={len(train_data.dataset)}  "
        f"evaluation={len(eval_data.dataset)} ({eval_split})  "
        f"clip={cfg['clip_length']}  crop={cfg['crop'] if cfg['crop'] is not None else 'full'}  "
        f"frequency_prior={cfg['use_prior']}  "
        f"chf_gate={cfg['chf_gate']}  gabor_mixing={cfg['gabor_mixing']}  "
        f"workers={cfg['workers']}  finished_epochs={len(history)}  requested_epochs={args.epochs}",
        flush=True,
    )
    print(
        f"training_centers_per_epoch={len(train_data.dataset)} optimizer_steps_per_epoch={len(train_data)} "
        "model_forwards_per_step=1; primary_batch_size=" + str(cfg["batch_size"]),
        flush=True,
    )
    write_json(
        config_path,
        {
            **cfg,
            "architecture": model.architecture,
            "device": str(device),
            "torch": str(torch.__version__),
            "train_centers": len(train_data.dataset),
            "eval_centers": len(eval_data.dataset),
        },
    )
    objective = CountingObjective(cfg["objective"]).to(device)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        seed_all(cfg["seed"] + epoch)
        start = time.monotonic()
        training = run_epoch(
            model,
            train_data,
            device,
            cfg["use_prior"],
            optimizer,
            objective=objective,
            instrument=True,
        )
        background_calibration = calibrate_background(model, train_data, device, cfg["use_prior"])
        validation = run_epoch(model, eval_data, device, cfg["use_prior"])
        row = {
            "epoch": epoch,
            "train": training,
            "val": validation,
            "eval_split": eval_split,
            "seconds": round(time.monotonic() - start, 2),
            "lr": cfg["lr"],
            "optimizer": optimizer_settings(optimizer, cfg),
        }
        if background_calibration is not None:
            background_calibration["epoch"] = epoch
            row["background_calibration"] = background_calibration
        history.append(row)
        checkpoint_cfg = (
            {**cfg, "background_calibration": background_calibration}
            if background_calibration is not None
            else cfg
        )
        payload = {
            "model": model.state_dict(),
            "architecture": model.architecture,
            "config": checkpoint_cfg,
            "epoch": epoch,
        }
        write_checkpoint(last_path, payload)
        save_block_checkpoints(args.out, history, payload)
        # CCINet RegTrainer.val_epoch selects by 2*RMSE + MAE.
        score = 2 * validation["rmse"] + validation["mae"]
        if score < best:
            write_checkpoint(best_path, payload)
            best = score
        write_json(history_path, history)
        # The complete per-epoch record still goes to history.json (and to the
        # analysis pack); the console keeps only the five numbers a run is
        # watched by, so one epoch is one readable line.
        if epoch == 1:
            print("epoch      mae     rmse     loss     time   [%s]" % eval_split, flush=True)
        # A console line must never be able to abort a long run, so a missing
        # component degrades to nan instead of raising; history.json still has
        # the complete record either way.
        print(
            "%6d  %8.4f  %8.4f  %8.4f  %6.1fs"
            % (
                epoch,
                validation["mae"],
                validation["rmse"],
                row["train"].get("total_loss", float("nan")),
                row["seconds"],
            ),
            flush=True,
        )


def write_frame_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("frame", "gt_roi", "prediction_roi", "game1", "game2"))
        writer.writerows(rows)


def evaluate(args, device):
    if args.csv and args.csv.suffix.lower() != ".csv":
        raise ValueError("--csv must name a .csv output file")
    state = load_checkpoint(args.checkpoint)
    cfg = checkpoint_settings(state, args.dataset)
    checkpoint_epoch = state.get("epoch")
    model = GRAFTCount(**state["architecture"]).to(device)
    model.load_state_dict(state["model"])
    del state
    rows = [] if args.csv else None
    batches = build_loader(args.data, args.split, cfg, args.workers, args.limit)
    result = run_epoch(model, batches, device, cfg["use_prior"], per_frame=rows)
    if args.csv:
        write_frame_csv(args.csv, rows)
    print(
        json.dumps(
            {
                "dataset": cfg["dataset"],
                "split": args.split,
                "checkpoint_epoch": checkpoint_epoch,
                "selection_split": cfg.get("eval_split"),
                **result,
            },
            allow_nan=False,
        )
    )


def evaluate_blocks(args, device):
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    index = json.loads((args.run / "block_best/index.json").read_text(encoding="utf-8"))
    history = json.loads((args.run / "history.json").read_text(encoding="utf-8"))
    size = config.get("checkpoint_block")
    if config.get("dataset") != "bus" or not size or size != index["block_size"]:
        raise ValueError("eval-blocks requires a Bus run with matching checkpoint-block metadata")
    if index["selection_metric"] != "2*rmse+mae" or index["completed_epochs"] != len(history):
        raise ValueError("block index and committed history disagree")
    expected = [row for row in block_choices(history, size) if row["end_epoch"] <= len(history)]
    if index["blocks"] != expected or len(expected) != args.expected_blocks or len(history) % size:
        raise ValueError(
            f"expected {args.expected_blocks} complete blocks matching validation history"
        )
    if args.dataset is not None and args.dataset != "bus":
        raise ValueError("eval-blocks checkpoint dataset is 'bus'")
    for choice in expected:
        path = (args.run / choice["checkpoint"]).resolve()
        path.relative_to(args.run.resolve())
        if not path.is_file():
            raise FileNotFoundError(path)
    out = args.out or args.run / "block_tests"
    out.mkdir(parents=True, exist_ok=True)
    batches = build_loader(args.data, "test", config, args.workers)  # Full test split, no limit.
    results = []
    for choice in expected:
        path = args.run / choice["checkpoint"]
        state = load_checkpoint(path)
        cfg = checkpoint_settings(state, "bus")
        # JSON stores tuples as lists, while torch.save preserves tuples.
        # Compare the same serialized representation for static experiment fields.
        static_cfg = {key: value for key, value in cfg.items() if key != "background_calibration"}
        serialized_cfg = json.loads(json.dumps(static_cfg, allow_nan=False))
        if (
            state["epoch"] != choice["selected_epoch"]
            or state.get("selection_block") != choice
            or any(config.get(key) != value for key, value in serialized_cfg.items())
        ):
            raise ValueError(f"block weights do not match selection/config metadata: {path}")
        model = GRAFTCount(**state["architecture"]).to(device)
        model.load_state_dict(state["model"])
        rows = []
        metrics = run_epoch(model, batches, device, cfg["use_prior"], per_frame=rows)
        stem = f"epochs_{choice['start_epoch']:03d}_{choice['end_epoch']:03d}_epoch_{state['epoch']:03d}"
        write_frame_csv(out / (stem + ".csv"), rows)
        result = {
            **choice,
            "centers": metrics["centers"],
            "test_mae": metrics["mae"],
            "test_rmse": metrics["rmse"],
            "test_game1": metrics["game1"],
            "test_game2": metrics["game2"],
            "test_loss_density": metrics["loss_density"],
            "per_frame_csv": stem + ".csv",
        }
        write_json(out / (stem + ".json"), result)
        results.append(result)
        write_json(
            out / "summary.json",
            {
                "selection_metric": "validation 2*rmse+mae",
                "expected_blocks": args.expected_blocks,
                "completed_tests": len(results),
                "results": results,
            },
        )
        with (out / "summary.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(result))
            writer.writeheader()
            writer.writerows(results)
        print(json.dumps(result, allow_nan=False), flush=True)
        del model, state


def predict(args, device):
    if args.out.suffix.lower() != ".npy":
        raise ValueError("--out must name a density .npy file")
    state = load_checkpoint(args.checkpoint)
    cfg = checkpoint_settings(state, None)
    expected_frames = cfg["clip_length"]
    if len(args.frames) != expected_frames:
        raise ValueError(
            f"checkpoint clip_length is {expected_frames}, but --frames contains "
            f"{len(args.frames)} images; supply exactly {expected_frames} ordered frames"
        )
    roi_path = args.roi
    if roi_path is None and not args.full_frame and cfg["dataset"] == "bus":
        images_dir = Path(os.path.abspath(args.frames[len(args.frames) // 2])).parent
        if images_dir.name != "images" or images_dir.parent.name not in ("train", "test"):
            raise ValueError(
                "Bus prediction requires --roi MASK or --full-frame outside train/images or test/images"
            )
        roi_path = images_dir.parent.parent / "bus_roi.npy"
        if not roi_path.is_file():
            raise FileNotFoundError(
                f"Bus ROI not found at {roi_path}; supply --roi MASK or request --full-frame"
            )
    if roi_path is not None and roi_path.resolve() == args.out.resolve():
        raise ValueError("--out must be distinct from the input ROI")
    model = GRAFTCount(**state["architecture"]).to(device).eval()
    model.load_state_dict(state["model"])
    use_prior = cfg["use_prior"]
    del state
    images = []
    for path in args.frames:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    frames = (
        torch.from_numpy(np.stack(images))
        .permute(0, 3, 1, 2)
        .contiguous()
        .float()
        .div_(255)
        .unsqueeze(0)
        .to(device)
    )
    support = None
    if roi_path is not None:
        roi = np.load(roi_path, allow_pickle=False)
        if roi.shape != tuple(frames.shape[-2:]) or not np.isin(roi, (0, 1)).all():
            raise ValueError(
                "--roi must be a binary mask with the same height and width as the images"
            )
        resized = cv2.resize(
            roi.astype(np.float32),
            (frames.shape[-1] // 8, frames.shape[-2] // 8),
            interpolation=cv2.INTER_LINEAR,
        )
        support = torch.from_numpy(resized)[None, None].to(device)
    with torch.no_grad():
        raw = model(frames, use_prior=use_prior, roi=support)
        density = (raw if support is None else raw * support)[0, 0].cpu().numpy()
    if not np.isfinite(density).all():
        raise FloatingPointError("non-finite density prediction")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as file:
        np.save(file, density, allow_pickle=False)
    print(
        json.dumps(
            {
                "center": str(args.frames[len(images) // 2]),
                "shape": list(density.shape),
                "count_scope": "roi" if roi_path is not None else "full_frame",
                "roi": str(roi_path.resolve()) if roi_path is not None else None,
                "predicted_count": float(density.sum(dtype=np.float64)),
                "output": str(args.out),
            }
        )
    )


def smoke(args, device):
    cfg = settings(args)
    seed_all(cfg["seed"])

    def one_clip(split):
        ds = DATASETS[cfg["dataset"]](
            args.data,
            split,
            clip_length=cfg["clip_length"],
            crop_size=cfg["crop"] if split == "train" else None,
            augment=False,
            photometric_gain=cfg["photometric_gain"],
            photometric_bias=cfg["photometric_bias"],
            holdout_validation=cfg["mall_holdout_validation"],
        )
        if split == "train":
            return DataLoader(Subset(ds, range(min(2, len(ds)))), num_workers=args.workers)
        return DataLoader(
            Subset(ds, [min(len(ds) - 1, cfg["clip_length"] // 2)]), num_workers=args.workers
        )

    eval_split = (
        "test" if cfg["dataset"] == "mall" and not cfg["mall_holdout_validation"] else "val"
    )
    train_data = one_clip("train")
    eval_data = one_clip(eval_split)
    model = GRAFTCount(
        **architecture_from_config(cfg), backbone_weights=cfg["backbone_weights"]
    ).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = make_optimizer(model, cfg)
    actual_optimizer = optimizer_settings(optimizer, cfg)
    objective = CountingObjective(cfg["objective"]).to(device)
    sample = next(iter(train_data))
    points = float(sample["count"][0])
    if not sample["density"].isfinite().all() or not sample["count"].isfinite().all():
        raise FloatingPointError("non-finite density target or annotated count")
    calibration = calibrate_references(model, train_data, device, cfg["use_prior"])
    head_before = model.density.density_head[-1].weight.detach().clone()
    training = run_epoch(model, [sample], device, cfg["use_prior"], optimizer, objective=objective)
    if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
        raise FloatingPointError("non-finite gradient")
    head_update = (head_before - model.density.density_head[-1].weight.detach()).abs().max().item()
    if head_update == 0:
        raise AssertionError("optimizer did not update the density head")
    gamma_grad = [f.raw_gamma.grad.item() for f in model.fusions] if cfg["use_prior"] else None
    background_calibration = calibrate_background(model, train_data, device, cfg["use_prior"])
    validation = run_epoch(model, eval_data, device, cfg["use_prior"])
    # Background references use full-frame scene coordinates, so checkpoint
    # roundtrip must also use the existing full-frame evaluation geometry.
    reload_sample = next(iter(eval_data))
    with torch.no_grad():
        pred = model(
            reload_sample["frames"].to(device),
            use_prior=cfg["use_prior"],
            roi=reload_sample["roi"].to(device),
        ).cpu()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.pt"
        write_checkpoint(path, {"model": model.state_dict(), "architecture": model.architecture})
        del model, optimizer
        record = load_checkpoint(path)
        restored = GRAFTCount(**record["architecture"]).to(device).eval()
        restored.load_state_dict(record["model"])
        with torch.no_grad():
            after = restored(
                reload_sample["frames"].to(device),
                use_prior=cfg["use_prior"],
                roi=reload_sample["roi"].to(device),
            ).cpu()
        torch.testing.assert_close(after, pred)
    print(
        json.dumps(
            {
                "dataset": cfg["dataset"],
                "device": str(device),
                "torch": str(torch.__version__),
                "center": sample["frame_id"][0],
                "train_shape": list(sample["frames"].shape),
                "pred_shape": list(pred.shape),
                "reload_center": reload_sample["frame_id"][0],
                "reload_shape": list(reload_sample["frames"].shape),
                "target_count": points,
                "target_mass": sample["density"].sum().item(),
                "head_update_max": head_update,
                "gamma_grad": gamma_grad,
                "optimizer": actual_optimizer,
                "reference_calibration": calibration,
                "background_calibration": background_calibration,
                "peak_allocated_MiB": (
                    round(torch.cuda.max_memory_allocated(device) / 2**20)
                    if device.type == "cuda"
                    else None
                ),
                "train": training,
                "eval_split": eval_split,
                "one_full_frame_eval": validation,
                "reload_max_error": (after - pred).abs().max().item(),
            },
            allow_nan=False,
        ),
        flush=True,
    )
