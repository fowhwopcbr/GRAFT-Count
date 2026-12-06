#!/usr/bin/env python3
"""Read-only Mall/Bus diagnostics for GRAFT-Count.

Run as python -m graftcount.diagnostics.export. No training or optimizer updates.
NPZ tensors are numeric FP32 (RGB inputs are uint8); load with allow_pickle=False.
The original forward runs unchanged. Hooks observe outputs; reconstructed logits
are used ONLY for reporting. Interventions are separately labelled forward passes.
"""
import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from ..io import sha256, write_csv, write_json
from .observer import Observer


def frame_key(value):
    value = str(value)
    return f"{int(value):04d}" if value.isdecimal() else value


def frame_number(path):
    stem = path.stem
    return int(stem[len("bus_") :] if stem.startswith("bus_") else stem)


def array(tensor):
    return tensor.detach().float().cpu().numpy()


def save_npz(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        str(path),
        **{k: array(v) if torch.is_tensor(v) else np.asarray(v) for k, v in values.items()},
    )


class FullFrameDataset(Dataset):
    """Unaugmented full frames; train count uses the TEST count definition."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        ds = self.dataset
        sample = ds[index]
        if ds.split == "train":
            h, w = ds.roi.shape
            points = np.clip(ds._points_for(ds.frames[index]), (0, 0), (w - 1, h - 1))
            density = ds._density_for(ds.frames[index], points)
            sample["count"] = torch.tensor(float(np.sum(density * ds.roi)), dtype=torch.float32)
        first, last = ds.bounds[index]
        radius = ds.clip_length // 2
        sample["clip_ids"] = torch.tensor(
            [
                frame_number(ds.frames[min(last, max(first, index + offset))])
                for offset in range(-radius, radius + 1)
            ]
        )
        return sample


def region_sums(tensor, divisions=4):
    return [
        tile.double().sum().item()
        for row in torch.tensor_split(tensor, divisions, dim=-2)
        for tile in torch.tensor_split(row, divisions, dim=-1)
    ]


def prediction_metrics(pred, batch, game_error):
    target, points = batch["density"].to(pred.device), batch["point_map"].to(pred.device)
    truth = float(batch["count"].item())
    count = pred.sum(dtype=torch.float64).item()
    error = count - truth
    result = dict(
        gt_roi=truth,
        point_count=points.sum(dtype=torch.float64).item(),
        target_mass=target.sum(dtype=torch.float64).item(),
        prediction_roi=count,
        signed_error=error,
        absolute_error=abs(error),
        squared_error=error * error,
        loss_density=F.mse_loss(pred, target, reduction="sum").item(),
        game1=game_error(pred, points, 2).item(),
        game2=game_error(pred, points, 4).item(),
        negative_density_fraction=(pred < 0).float().mean().item(),
    )
    for label, tensor in [("prediction", pred), ("point", points), ("target", target)]:
        for index, value in enumerate(region_sums(tensor)):
            result["region4_%s_%02d" % (label, index)] = value
    return result


def interventions(model, frames, use_prior, support, baseline, batch, game_error):
    results, maps = [], {}
    for mode in ["no_frequency_prior", "uniform_attention", "repeat_center"]:
        handles = []
        try:
            if mode == "uniform_attention":

                def uniform(module, inputs, output):
                    return torch.full_like(output, 1.0 / output.shape[-1])

                handles = [f.dropout.register_forward_hook(uniform) for f in model.fusions]
            x = frames
            if mode == "repeat_center":
                center = frames.shape[1] // 2
                x = frames[:, center : center + 1].expand_as(frames).contiguous()
            pred = (
                model(
                    x, use_prior=False if mode == "no_frequency_prior" else use_prior, roi=support
                )
                * support
            )
            if not torch.isfinite(pred).all():
                raise RuntimeError("Non-finite prediction in intervention: %s" % mode)
            row = prediction_metrics(pred, batch, game_error)
            row.update(
                mode=mode,
                density_relative_l1=(
                    (pred - baseline).abs().sum() / baseline.abs().sum().clamp_min(1e-12)
                ).item(),
                count_change=(pred - baseline).sum(dtype=torch.float64).item(),
            )
            results.append(row)
            maps[mode] = array(pred[0, 0])
        finally:
            for handle in handles:
                handle.remove()
    return results, maps


def export_templates(model, size, out, token_coordinates):
    powers = torch.stack([f.frequency_template(size) for f in model.local.filters])[:, None]
    values = {}
    stats = {}
    for grid in sorted(set(model.grids) | {(8, 8), (16, 16), (32, 32)}):
        if min(size) < max(grid):
            continue
        token = F.adaptive_avg_pool2d(powers, grid).flatten(1)
        normalized = F.normalize(token, dim=1)
        cosine = normalized @ normalized.T
        key = "%dx%d" % grid
        values[key + ".templates"] = token
        values[key + ".cosine"] = cosine
        values[key + ".coordinates"] = token_coordinates(grid, powers.device)
        off_diagonal = cosine[~torch.eye(len(token), dtype=torch.bool, device=token.device)]
        stats[key] = dict(
            max_off_diagonal_cosine=off_diagonal.max().item(),
            row_norm=token.norm(dim=1).cpu().tolist(),
            singular_values=torch.linalg.svdvals(token.float()).cpu().tolist(),
        )
    save_npz(out / "templates.npz", values)
    write_json(
        out / "templates.json",
        dict(
            image_size=list(size),
            architecture=model.architecture,
            note="Filter response templates, not image energy. Similarity is a diagnostic, not proof of failure.",
            grids=stats,
        ),
    )


def read_reference(directory, tag):
    path = directory / ("test_%s.csv" % tag)
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    result = {frame_key(row["frame"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate reference frame IDs: %s" % path)
    return result


def checkpoint_conditions(state):
    # Background references belong to an individual epoch. All other saved
    # settings, including the split and calibration protocols, must agree.
    config = {
        key: value for key, value in state["config"].items() if key != "background_calibration"
    }
    return json.dumps(dict(architecture=state["architecture"], config=config), sort_keys=True)


def diagnostic_dataset(data, split, config, DatasetClass):
    holdout = bool(config.get("mall_holdout_validation", False))
    if config["dataset"] == "mall":
        ranges = {"train": range(1, 719 if holdout else 801), "test": range(801, 2001)}
        if holdout:
            ranges["val"] = range(721, 801)
        if split not in ranges:
            raise ValueError(
                "Mall validation diagnostics require a checkpoint trained with holdout validation"
            )
        expected_ids = {f"{frame:04d}" for frame in ranges[split]}
        expected = len(expected_ids)
    else:
        expected, expected_ids = {"train": 1195, "val": 212, "test": 1413}[split], None
    ds = DatasetClass(
        data,
        split,
        clip_length=config["clip_length"],
        crop_size=None,
        augment=False,
        holdout_validation=holdout,
    )
    return ds, expected, expected_ids


def run_checkpoint(
    args, tag, checkpoint, state, root, DatasetClass, game_error, GRAFTCount, token_coordinates
):
    model = GRAFTCount(**state["architecture"]).to(args.device).eval()
    model.load_state_dict(state["model"], strict=True)
    config, epoch = state["config"], int(state["epoch"])
    use_prior = bool(config["use_prior"])
    observer = Observer(model)
    reference = read_reference(args.reference_dir, tag)
    summaries = {}
    try:
        for split in args.splits:
            ds, expected, expected_ids = diagnostic_dataset(args.data, split, config, DatasetClass)
            ids = {frame_key(p.stem) for p in ds.frames}
            if args.limit is None and (len(ds) != expected or len(ids) != expected):
                raise ValueError(
                    "Incomplete %s %s split: expected %d unique frames"
                    % (config["dataset"], split, expected)
                )
            if expected_ids is not None and args.limit is None and ids != expected_ids:
                raise ValueError("Mall frame IDs differ from the checkpoint's specified split")
            if args.detail_frames is None:
                detail_ids = {frame_key(ds.frames[i].stem) for i in (0, len(ds) // 2, len(ds) - 1)}
            else:
                detail_ids = {frame_key(f) for f in args.detail_frames}
                if config["dataset"] == "bus":
                    detail_ids = {f"bus_{int(f)}" if f.isdecimal() else f for f in detail_ids}
            wrapped = FullFrameDataset(ds)
            selected = (
                wrapped
                if args.limit is None
                else Subset(wrapped, range(min(args.limit, len(wrapped))))
            )
            loader = DataLoader(selected, batch_size=1, shuffle=False, num_workers=args.workers)
            folder = root / tag / split
            folder.mkdir(parents=True)
            rows, changed_rows = [], []
            max_hook_diff, max_reference_diff = 0.0, 0.0
            reference_matches = 0
            started = time.monotonic()
            csv_handle = (folder / "frames.csv").open("w", encoding="utf-8", newline="")
            writer = None
            try:
                with torch.inference_mode():
                    for index, batch in enumerate(loader):
                        frame = frame_key(batch["frame_id"][0])
                        name = frame
                        detail = frame in detail_ids
                        frames = batch["frames"].to(args.device)
                        support = batch["roi"].to(args.device)
                        plain = None
                        if index == 0 or detail:
                            observer.active = False
                            plain = model(frames, use_prior=use_prior, roi=support) * support
                        observer.begin(frames, detail, use_prior)
                        pred = model(frames, use_prior=use_prior, roi=support) * support
                        statistics, tensors = observer.finish()
                        if not torch.isfinite(pred).all():
                            raise RuntimeError("Non-finite prediction at frame %s" % name)
                        if plain is not None:
                            difference = (plain - pred).abs().max().item()
                            max_hook_diff = max(max_hook_diff, difference)
                            if not torch.allclose(plain, pred, atol=1e-6, rtol=1e-5):
                                raise RuntimeError(
                                    "Observation changed output: frame=%s maxdiff=%g"
                                    % (name, difference)
                                )
                        measured = prediction_metrics(pred, batch, game_error)
                        row = dict(frame=name, checkpoint_epoch=epoch, **measured, **statistics)
                        if split == "test" and reference:
                            if frame not in reference:
                                raise ValueError("Missing reference frame %s" % name)
                            old = reference[frame]
                            if abs(measured["gt_roi"] - float(old["gt_roi"])) > 1e-6:
                                raise RuntimeError(
                                    "Ground truth differs from reference at %s" % name
                                )
                            difference = max(
                                abs(measured[k] - float(old[k]))
                                for k in ["prediction_roi", "game1", "game2"]
                            )
                            max_reference_diff = max(max_reference_diff, difference)
                            reference_matches += 1
                            if difference > args.reference_atol:
                                raise RuntimeError(
                                    "Reference mismatch at %s: max difference=%g"
                                    % (name, difference)
                                )
                        if writer is None:
                            writer = csv.DictWriter(csv_handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(measured)
                        save_npz(folder / "density" / (name + ".npz"), {"prediction": pred[0, 0]})
                        target_path = root / "targets" / split / (name + ".npz")
                        if not target_path.exists():
                            save_npz(
                                target_path,
                                dict(
                                    target_density=batch["density"][0, 0],
                                    point_map=batch["point_map"][0, 0],
                                    roi=batch["roi"][0, 0],
                                    density_count=np.float32(measured["gt_roi"]),
                                    clip_ids=batch["clip_ids"][0].numpy(),
                                ),
                            )
                        if index == 0 and tag == "best" and split == args.splits[0]:
                            export_templates(
                                model, tuple(frames.shape[-2:]), root / "static", token_coordinates
                            )
                        if detail:
                            tensors["prediction"] = pred
                            save_npz(folder / "details" / (name + ".npz"), tensors)
                            input_path = root / "inputs" / split / (name + ".npz")
                            if not input_path.exists():
                                rgb = (
                                    batch["frames"][0]
                                    .mul(255)
                                    .round()
                                    .byte()
                                    .permute(0, 2, 3, 1)
                                    .numpy()
                                )
                                save_npz(
                                    input_path,
                                    dict(
                                        frames_rgb_uint8=rgb, clip_ids=batch["clip_ids"][0].numpy()
                                    ),
                                )
                            if not args.skip_interventions:
                                changes, maps = interventions(
                                    model, frames, use_prior, support, pred, batch, game_error
                                )
                                for change in changes:
                                    change.update(frame=name, checkpoint_epoch=epoch)
                                changed_rows.extend(changes)
                                save_npz(folder / "interventions" / (name + ".npz"), maps)
                        del tensors, plain, pred, frames
                        if (index + 1) % 50 == 0 or index + 1 == len(selected):
                            csv_handle.flush()
                            print(
                                "%s epoch=%d %s %d/%d elapsed=%.1fs"
                                % (
                                    tag,
                                    epoch,
                                    split,
                                    index + 1,
                                    len(selected),
                                    time.monotonic() - started,
                                ),
                                flush=True,
                            )
            finally:
                observer.active = False
                csv_handle.close()
            if not rows:
                raise RuntimeError("Empty export")
            average = lambda key: sum(r[key] for r in rows) / len(rows)
            bias = average("signed_error")
            variance = sum((r["signed_error"] - bias) ** 2 for r in rows) / len(rows)
            summary = dict(
                checkpoint_epoch=epoch,
                split=split,
                centers=len(rows),
                limited=args.limit is not None,
                mae=average("absolute_error"),
                rmse=math.sqrt(average("squared_error")),
                bias=bias,
                residual_sd=math.sqrt(variance),
                game1=average("game1"),
                game2=average("game2"),
                loss_density=average("loss_density"),
                mse_density=sum(r["loss_density"] for r in rows)
                / (len(rows) * np.prod(ds.roi.shape) / 64),
                max_observer_output_difference=max_hook_diff,
                reference_frames_checked=reference_matches,
                max_reference_difference=max_reference_diff,
                detailed_frames=(
                    [p.stem for p in sorted((folder / "details").glob("*.npz"))]
                    if (folder / "details").exists()
                    else []
                ),
            )
            write_json(folder / "summary.json", summary)
            write_csv(folder / "interventions.csv", changed_rows)
            summaries[split] = summary
            print(json.dumps(dict(tag=tag, **summary), ensure_ascii=False), flush=True)
    finally:
        observer.close()
        del observer, model
        if str(args.device).startswith("cuda"):
            torch.cuda.empty_cache()
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument(
        "--dataset", choices=("mall", "bus"), help="optional check against checkpoint dataset"
    )
    parser.add_argument("--best", type=Path, required=True)
    parser.add_argument("--last", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="new, nonexistent output directory")
    parser.add_argument(
        "--reference-dir", type=Path, help="directory containing existing test_best/last.csv"
    )
    parser.add_argument("--reference-atol", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["test"])
    parser.add_argument(
        "--detail-frames",
        nargs="+",
        help="frame IDs; default: first, middle and last index of each split",
    )
    parser.add_argument("--limit", type=int, help="verification only; omit for full diagnostic")
    parser.add_argument("--skip-interventions", action="store_true")
    args = parser.parse_args()
    explicit_reference = args.reference_dir is not None
    if args.workers < 0 or (args.limit is not None and args.limit < 1) or args.reference_atol < 0:
        parser.error("workers/reference-atol must be nonnegative and limit positive")
    if len(set(args.splits)) != len(args.splits):
        parser.error("duplicate splits")
    args.data = args.data.resolve()
    args.best, args.last, args.out = args.best.resolve(), args.last.resolve(), args.out.resolve()
    args.reference_dir = (args.reference_dir or args.best.parent).resolve()
    if explicit_reference and "test" in args.splits:
        for tag in ["best", "last"]:
            if not (args.reference_dir / ("test_%s.csv" % tag)).is_file():
                parser.error(
                    "missing reference CSV: %s" % (args.reference_dir / ("test_%s.csv" % tag))
                )
    for checkpoint in [args.best, args.last]:
        if not checkpoint.is_file():
            parser.error("checkpoint not found: %s" % checkpoint)
    if args.out.exists():
        parser.error("--out already exists; choose a new directory")
    from ..checkpoints import checkpoint_settings
    from ..data import BusDataset, MallDataset
    from ..metrics import game_error
    from ..models.attention import _token_coordinates
    from ..models.counter import GRAFTCount

    DATASETS = {"bus": BusDataset, "mall": MallDataset}

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True)
    started = time.monotonic()
    write_json(args.out / "status.json", dict(status="running", command=sys.argv))
    try:
        provenance = args.out / "provenance"
        provenance.mkdir()
        hashes = {}
        package = Path(__file__).resolve().parents[1]
        project = package.parent
        source_paths = sorted(package.rglob("*.py"))
        source_paths += [project / name for name in ["README.md", "pyproject.toml"]]
        for path in source_paths:
            if path.is_file():
                relative = path.relative_to(project)
                target = provenance / "source" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(path), str(target))
                hashes[str(relative)] = sha256(path)
        for name in [
            "config.json",
            "history.json",
            "test_best.csv",
            "test_last.csv",
            "test_best.json",
            "test_last.json",
        ]:
            path = args.reference_dir / name
            if path.is_file():
                target = provenance / "reference" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(path), str(target))
        freeze = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True
        )
        (provenance / "pip_freeze.txt").write_text(freeze.stdout + freeze.stderr, encoding="utf-8")
        runtime = dict(
            python=sys.version,
            platform=platform.platform(),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            device=args.device,
            gpu=(
                torch.cuda.get_device_name(args.device)
                if str(args.device).startswith("cuda")
                else None
            ),
            cudnn_benchmark=torch.backends.cudnn.benchmark,
            cudnn_deterministic=torch.backends.cudnn.deterministic,
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        )
        write_json(provenance / "runtime.json", runtime)
        metadata = dict(
            command=sys.argv,
            data=str(args.data),
            source_sha256=hashes,
            script_sha256=sha256(Path(__file__).resolve()),
            checkpoints={},
            detail_frames=args.detail_frames,
            splits=args.splits,
            limited=args.limit is not None,
            detail_sampling="explicit IDs, otherwise first/middle/last index per split",
            notes=[
                "No optimizer or training updates. FP32, eval(), inference_mode().",
                "Train full-frame diagnostic count uses test's original density-mass definition.",
                "GAME uses point_map; gt_roi uses density mass. They are recorded separately.",
                "Temporal increment includes center self-projection, not only neighbor information.",
                "Logits are reconstructed for reporting only; original forward is untouched.",
                "Interventions are fixed-weight sensitivity probes, not training ablations.",
                "Selected cases are diagnostic examples, not an unbiased sample.",
                "No checkpoint files or full input dataset are copied into this output.",
            ],
        )
        all_summaries = {}
        previous_conditions = None
        for tag, checkpoint in [("best", args.best), ("last", args.last)]:
            state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
            cfg = checkpoint_settings(state, args.dataset)
            conditions = checkpoint_conditions(state)
            if previous_conditions is not None and previous_conditions != conditions:
                raise ValueError("best/last architecture or fixed experiment settings differ")
            previous_conditions = conditions
            metadata["checkpoints"][tag] = dict(
                path=str(checkpoint),
                epoch=state["epoch"],
                size_bytes=checkpoint.stat().st_size,
                sha256=sha256(checkpoint),
                architecture=state["architecture"],
                config=cfg,
            )
            write_json(args.out / "metadata.json", metadata)
            print("Loading %s epoch=%s" % (tag, state["epoch"]), flush=True)
            all_summaries[tag] = run_checkpoint(
                args,
                tag,
                checkpoint,
                state,
                args.out,
                DATASETS[cfg["dataset"]],
                game_error,
                GRAFTCount,
                _token_coordinates,
            )
            del state
        write_json(args.out / "summary.json", all_summaries)
        write_json(
            args.out / "status.json",
            dict(
                status="complete",
                limited=args.limit is not None,
                seconds=round(time.monotonic() - started, 2),
                output=str(args.out),
            ),
        )
        print("COMPLETE: %s" % args.out, flush=True)
    except Exception:
        write_json(args.out / "status.json", dict(status="failed", error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
