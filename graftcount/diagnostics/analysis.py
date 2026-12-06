"""Analyze one finished run on the server and write ONLY small final artifacts.

Design rule: per-frame tensors stay in memory and are aggregated immediately.
Nothing large (input frames, density maps, attention matrices, feature maps) is
written. The output directory is normally a few MB so it can be downloaded.

Usage
-----
python -m graftcount.diagnostics.analysis \
    --run /path/to/runs/mall \
    --data /path/to/datasets/MALL --dataset mall \
    --out analysis/mall --device cuda --workers 4 --zip

Optional: --limit N (debug only), --last (also analyze last.pt),
          --split test|val|train, --no-figures.

Outputs
-------
tables/epochs.csv            per-epoch training record (flattened history)
tables/frames_best.csv       per-frame test result + module scalars
tables/modules.json          aggregated module statistics over the split
tables/summary.json          headline numbers, settings, caveats
figures/*.png                training curves, per-frame errors, segments,
                             region usage, gates/weights, representative densities
report.html                  self-contained summary with links to the figures
README.txt                   definitions and caveats
manifest.json, sha256.txt    sizes and checksums
"""

import argparse
import json
import math
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from ..io import read_json, sha256, write_csv, write_json
from ..metrics import game_error

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REGION_ROWS = REGION_COLS = 4


# ----------------------------------------------------------------------------- helpers


def flatten(prefix, value, out):
    if isinstance(value, dict):
        for key, item in value.items():
            flatten(f"{prefix}.{key}" if prefix else key, item, out)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            flatten(f"{prefix}.{index}", item, out)
    else:
        out[prefix] = value


def count_relationships(rows):
    """Undefined regression/correlation on a limited or constant split is null."""
    truth = np.asarray([row["truth"] for row in rows], dtype=np.float64)
    prediction = np.asarray([row["pred"] for row in rows], dtype=np.float64)
    x, y = truth - truth.mean(), prediction - prediction.mean()
    xx, yy = float(x @ x), float(y @ y)
    slope = float(x @ y) / xx if len(rows) > 1 and xx > 0 else None
    correlation = float(x @ y) / math.sqrt(xx * yy) if xx > 0 and yy > 0 else None
    return {
        "slope_error_vs_truth": round(slope - 1, 4) if slope is not None else None,
        "slope_pred_vs_truth": round(slope, 4) if slope is not None else None,
        "corr_pred_truth": round(correlation, 4) if correlation is not None else None,
    }


# ----------------------------------------------------------------------------- analysis
def per_frame_pass(model, dataset, cfg, device, split, workers, limit, observer, use_prior):
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers)
    rows = []
    with torch.no_grad():
        for index, batch in enumerate(loader):
            if limit is not None and index >= limit:
                break
            frames = batch["frames"].to(device)
            target = batch["density"].to(device)
            roi = batch["roi"].to(device)
            points = batch["point_map"].to(device)
            observer.begin(frames, detail=False, use_prior=use_prior)
            raw, auxiliary = model(frames, roi=roi, return_aux=True, use_prior=use_prior)
            prediction = raw * roi
            if not torch.isfinite(prediction).all():
                raise FloatingPointError("non-finite analysis prediction")
            count = float(prediction.sum((1, 2, 3), dtype=torch.float64)[0])
            truth = float(batch["count"][0])
            target_mass = float(target.sum(dtype=torch.float64))
            g1 = game_error(prediction, points, 2)[0]
            g2 = game_error(prediction, points, 4)[0]
            row = {
                "frame": str(batch["frame_id"][0]),
                "truth": truth,
                "pred": count,
                "target_mass": target_mass,
                "target_count_delta": target_mass - truth,
                "error": count - truth,
                "abs_error": abs(count - truth),
                "game1_sum": float(g1),
                "game1_mean": float(g1) / 4.0,
                "game2_sum": float(g2),
                "game2_mean": float(g2) / 16.0,
            }
            # per-region attention share (rows: region, sum over queries and cells)
            for level in range(len(model.fusions)):
                attention = observer.cache.get(f"l{level}.attention_probabilities")
                if attention is None:
                    continue
                regions = model.frequency.num_regions
                batch_size, queries, keys = attention.shape
                cells = keys // regions
                if cells * regions != keys:
                    continue
                share = attention.reshape(batch_size, queries, regions, cells).sum((1, 3))[0]
                total = share.sum().clamp_min(1e-12)
                for region, value in enumerate((share / total).cpu().tolist()):
                    row[f"region.{level}.{region}"] = value
            statistics, _ = observer.finish()
            row.update({"m." + key: value for key, value in statistics.items()})
            rows.append(row)
    return rows


def aggregate(rows):
    keys = sorted(
        {key for row in rows for key in row if key.startswith("m.") or key.startswith("region.")}
    )
    result = {}
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if not values:
            continue
        array = np.asarray(values, dtype=np.float64)
        result[key] = {
            "mean": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    for key in ("abs_error", "error", "game1_mean", "game1_sum", "game2_mean", "game2_sum"):
        array = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[key] = {
            "mean": float(array.mean()),
            "std": float(array.std()),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    return result


def segment_table(rows, size=200):
    ordered = sorted(rows, key=lambda row: row["frame"])
    segments = []
    for start in range(0, len(ordered), size):
        chunk = ordered[start : start + size]
        errors = np.asarray([row["error"] for row in chunk])
        segments.append(
            {
                "segment": f"{start}-{start+len(chunk)-1}",
                "frames": len(chunk),
                "mae": float(np.abs(errors).mean()),
                "bias": float(errors.mean()),
                "rmse": float(math.sqrt((errors**2).mean())),
                "game1_mean": float(np.mean([row["game1_mean"] for row in chunk])),
                "game2_mean": float(np.mean([row["game2_mean"] for row in chunk])),
            }
        )
    return segments


# ----------------------------------------------------------------------------- figures
def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def figure_training(history, out_dir):
    epochs = [row["epoch"] for row in history]
    train = [row.get("train", {}) for row in history]
    val = [row.get("val", {}) for row in history]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].plot(epochs, [row.get("loss_density") for row in train], label="density")
    axes[0, 0].plot(epochs, [row.get("aux_chf_loss") for row in train], label="aux ChF")
    axes[0, 0].plot(epochs, [row.get("final_chf_weighted") for row in train], label="final ChF")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("train losses")
    axes[0, 0].legend()
    axes[0, 1].plot(epochs, [row.get("mae") for row in train], label="train MAE")
    axes[0, 1].plot(epochs, [row.get("mae") for row in val], label="eval MAE")
    axes[0, 1].plot(epochs, [row.get("rmse") for row in val], label="eval RMSE", alpha=0.6)
    axes[0, 1].set_title("count error")
    axes[0, 1].legend()
    axes[1, 0].plot(epochs, [row.get("game1") for row in val], label="GAME1 (sum)")
    axes[1, 0].plot(epochs, [row.get("game2") for row in val], label="GAME2 (sum)")
    axes[1, 0].set_title("spatial error (summed over tiles)")
    axes[1, 0].legend()
    axes[1, 1].plot(epochs, [row.get("aux_chf_weight") for row in train], label="aux weight")
    axes[1, 1].plot(epochs, [row.get("final_chf_weight") for row in train], label="final weight")
    axes[1, 1].set_title("effective ChF weights (bounded uncertainty)")
    axes[1, 1].legend()
    save(fig, Path(out_dir) / "training.png")


def figure_frames(rows, out_dir):
    truth = np.asarray([row["truth"] for row in rows])
    error = np.asarray([row["error"] for row in rows])
    abs_error = np.abs(error)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    axes[0, 0].scatter(truth, error, s=8)
    axes[0, 0].axhline(0, color="k", lw=0.8)
    axes[0, 0].set_xlabel("ground-truth count")
    axes[0, 0].set_ylabel("prediction error")
    axes[0, 0].set_title("error vs crowd size")
    axes[0, 1].plot(np.sort(abs_error))
    axes[0, 1].set_xlabel("frame (sorted)")
    axes[0, 1].set_ylabel("absolute count error")
    axes[0, 1].set_title("sorted absolute error")
    axes[1, 0].plot([row["game1_mean"] for row in rows], label="GAME1 mean", lw=0.8)
    axes[1, 0].plot([row["game2_mean"] for row in rows], label="GAME2 mean", lw=0.8)
    axes[1, 0].set_xlabel("frame order")
    axes[1, 0].set_title("spatial error (mean over tiles)")
    axes[1, 0].legend()
    axes[1, 1].hist(abs_error, bins=30)
    axes[1, 1].set_xlabel("absolute count error")
    axes[1, 1].set_title("error histogram")
    save(fig, Path(out_dir) / "frames.png")


def figure_segments(segments, out_dir):
    labels = [row["segment"] for row in segments]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].bar(range(len(segments)), [row["mae"] for row in segments])
    axes[0].set_xticks(range(len(segments)))
    axes[0].set_xticklabels(labels, rotation=30, fontsize=8)
    axes[0].set_title("MAE per time segment")
    axes[1].bar(range(len(segments)), [row["bias"] for row in segments])
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(range(len(segments)))
    axes[1].set_xticklabels(labels, rotation=30, fontsize=8)
    axes[1].set_title("signed bias per segment")
    save(fig, Path(out_dir) / "segments.png")


def figure_modules(modules, rows, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for level, axis in zip((0, 1), (axes[0, 0], axes[0, 1])):
        count = model_regions(rows, level)
        shares = [
            modules.get(f"region.{level}.{index}", {}).get("mean", float("nan"))
            for index in range(count)
        ]
        if count <= 1:
            axis.axis("off")
            continue
        grid = np.asarray(shares[1 : 1 + REGION_ROWS * REGION_COLS], dtype=float)
        grid = grid.reshape(REGION_ROWS, REGION_COLS)
        image = axis.imshow(grid, cmap="viridis")
        axis.set_title(
            f"level {level}: region attention share (4x4)\nglobal region = {shares[0]:.3f}"
        )
        finite = grid[np.isfinite(grid)]
        threshold = (finite.min() + finite.max()) / 2 if finite.size else 0.5
        for (row, column), value in np.ndenumerate(grid):
            if not np.isfinite(value):
                continue
            axis.text(
                column,
                row,
                f"{value:.3f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if value < threshold else "black",
            )
        axis.set_xticks([])
        axis.set_yticks([])
        fig.colorbar(image, ax=axis, fraction=0.046)

    levels = (0, 1)
    global_share = [
        modules.get(f"region.{level}.0", {}).get("mean", float("nan")) for level in levels
    ]
    patch_share = [
        np.nanmean(
            [
                modules.get(f"region.{level}.{index}", {}).get("mean", np.nan)
                for index in range(1, 1 + REGION_ROWS * REGION_COLS)
            ]
        )
        for level in levels
    ]
    positions = np.arange(len(levels))
    width = 0.38
    axes[1, 0].bar(positions - width / 2, global_share, width, label="global region")
    axes[1, 0].bar(positions + width / 2, patch_share, width, label="mean of 16 patches")
    axes[1, 0].set_xticks(positions)
    axes[1, 0].set_xticklabels([f"level {level}" for level in levels])
    axes[1, 0].set_ylabel("share of attention mass")
    axes[1, 0].set_title("global vs local regions")
    axes[1, 0].legend()

    gate_keys = [key for key in modules if key.endswith(".fft_gate_mean")]
    if gate_keys:
        axes[1, 1].bar(
            range(len(gate_keys)), [modules[key]["mean"] for key in gate_keys], color="tab:green"
        )
        axes[1, 1].axhline(0.5, color="k", lw=0.8, ls="--")
        axes[1, 1].set_xticks(range(len(gate_keys)))
        axes[1, 1].set_xticklabels([key.split(".")[1] for key in gate_keys])
        axes[1, 1].set_ylim(0, 1)
        axes[1, 1].set_ylabel("mean FFT gate probability")
        axes[1, 1].set_title("FFT residual gate per level")
    else:
        axes[1, 1].axis("off")
    save(fig, Path(out_dir) / "modules.png")


def model_regions(rows, level):
    return (
        max([int(key.split(".")[2]) for key in rows[0] if key.startswith(f"region.{level}.")] + [0])
        + 1
    )


def figure_weights(history, out_dir):
    epochs = [row["epoch"] for row in history]
    train = [row.get("train", {}) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    axes[0].plot(epochs, [row.get("uncertainty_penalty") for row in train])
    axes[0].set_title("uncertainty penalty (bounded s sum)")
    axes[0].set_xlabel("epoch")
    gradient_keys = []
    for row in train:
        gradient = row.get("loss_gradients_first_batch") or {}
        for name, values in gradient.items():
            key = name + ".final_to_primary_ratio"
            if key not in gradient_keys:
                gradient_keys.append(key)
    for key in gradient_keys[:4]:
        name, field = key.rsplit(".", 1)
        axes[1].plot(
            epochs,
            [row.get("loss_gradients_first_batch", {}).get(name, {}).get(field) for row in train],
            label=name,
        )
    axes[1].set_title("final ChF / primary gradient ratio (first batch)")
    axes[1].legend(fontsize=7)
    save(fig, Path(out_dir) / "weights.png")


def figure_calibration(history, out_dir):
    """Per-epoch count calibration: the direct evidence for the count random walk."""
    epochs = [row["epoch"] for row in history]

    def series(section, key):
        values = [row.get(section, {}).get(key) for row in history]
        return [float(v) if v is not None else float("nan") for v in values]

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for section in ("train", "val"):
        axes[0].plot(epochs, series(section, "mean_bias"), label=section + " mean bias")
        axes[0].plot(
            epochs,
            series(section, "mean_prediction"),
            label=section + " mean prediction",
            alpha=0.6,
        )
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_title("count calibration per epoch")
    axes[0].set_xlabel("epoch")
    axes[0].legend(fontsize=7)
    axes[1].plot(epochs, series("train", "density_head_bias"), label="head bias")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title("density head bias")
    axes[1].set_xlabel("epoch")
    axes[1].legend(fontsize=7)
    for key, label in (
        ("module.l0.fft_gate_mean", "fft gate l0"),
        ("module.l1.fft_gate_mean", "fft gate l1"),
        ("module.l0.chf_condition_max", "chf gain max l0"),
        ("module.l0.global_region_attention_mean", "global region l0"),
    ):
        axes[2].plot(epochs, series("train", key), label=label, lw=0.9)
    axes[2].set_title("module scalars per epoch")
    axes[2].set_xlabel("epoch")
    axes[2].legend(fontsize=7)
    save(fig, Path(out_dir) / "calibration.png")


def figure_representatives(model, dataset, cfg, device, out_dir, split, use_prior, count=3):
    indices = sorted({0, len(dataset) // 2, len(dataset) - 1})[:count]
    fig, axes = plt.subplots(len(indices), 2, figsize=(9, 3.2 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        batch = dataset[index]
        frames = batch["frames"].unsqueeze(0).to(device)
        with torch.no_grad():
            support = batch["roi"].unsqueeze(0).to(device)
            density = (
                (model(frames, roi=support, use_prior=use_prior) * support)[0, 0].float().cpu()
            )
        target = batch["density"][0].float().cpu()
        for column, (title, image) in enumerate(
            (("prediction", density), ("ground truth", target))
        ):
            axis = axes[row][column]
            plotted = axis.imshow(image.numpy(), cmap="magma")
            axis.set_title(f"{batch['frame_id']} {title}")
            axis.set_xticks([])
            axis.set_yticks([])
            fig.colorbar(plotted, ax=axis, fraction=0.046)
    save(fig, Path(out_dir) / "representatives.png")


# ----------------------------------------------------------------------------- report
def html_table(rows, columns):
    head = "".join(f"<th>{column}</th>" for column in columns)
    body = "".join(
        "<tr>" + "".join(f"<td>{row.get(column, '')}</td>" for column in columns) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def write_report(out_dir, summary, segments, epochs):
    figures = [
        "training",
        "frames",
        "segments",
        "modules",
        "weights",
        "calibration",
        "representatives",
    ]
    images = "".join(
        f'<figure><img src="figures/{name}.png" alt="{name}"><figcaption>{name}</figcaption></figure>'
        for name in figures
        if (out_dir / "figures" / (name + ".png")).is_file()
    )
    segment_rows = [
        {
            "segment": row["segment"],
            "frames": row["frames"],
            "mae": round(row["mae"], 4),
            "bias": round(row["bias"], 4),
            "game1_mean": round(row["game1_mean"], 4),
        }
        for row in segments
    ]
    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>{summary['run']} 分析报告</title>
<style>
body {{ font-family: system-ui, "Noto Sans CJK SC", sans-serif; margin: 2.5em auto; max-width: 1100px; line-height: 1.55; }}
table {{ border-collapse: collapse; margin: 1em 0; font-size: 92%; }}
th, td {{ border: 1px solid #ccc; padding: 4px 8px; text-align: right; }}
th {{ background: #f2f2f2; }}
figure {{ margin: 1.2em 0; }} img {{ max-width: 100%; }}
code {{ background: #f5f5f5; padding: 1px 4px; }}
.caveat {{ border-left: 4px solid #d99; background: #fff7f7; padding: .6em 1em; }}
</style></head><body>
<h1>{summary['run']} 训练完整分析</h1>
<p>数据集 <b>{summary['dataset']}</b>，评估 split <b>{summary['split']}</b>，
共 <b>{summary['frames']}</b> 帧。最佳轮次 <b>{summary['best_epoch']}</b>，
最后轮次 <b>{summary['last_epoch']}</b>；本表为 <b>{summary['checkpoint']}.pt / epoch {summary['checkpoint_epoch']}</b>。</p>
<h2>1. 关键数字</h2>
{html_table([summary['headline']], list(summary['headline']))}
<h2>2. 设置</h2>
{html_table([summary['settings']], list(summary['settings']))}
<h2>3. 分时间段误差（每 200 帧）</h2>
{html_table(segment_rows, list(segment_rows[0]) if segment_rows else [])}
<h2>4. 图</h2>
{images}
<h2>5. 口径与注意</h2>
<div class="caveat"><ul>
<li><b>GAME 口径</b>：标准 GAME（Guerrero et al., IbPRIA 2015；CSRNet 式(7)）是
<b>每张图对区域绝对误差求和、再跨图平均</b>，即本表的 <code>game1_sum/game2_sum</code>（与文献可比）。
<code>game1_mean/game2_mean</code> 只是"每区域平均绝对误差"，不要拿去与文献 GAME 比较。</li>
<li><b>选模口径</b>：best 按 <b>{summary['selection_split']}</b> 的 <code>2*rmse+mae</code> 选出。
若该选择集为test，best指标包含测试集选模偏差；不能将其当作无偏泛化误差。</li>
<li><b>单次运行</b>：这是单 seed 结果；轮间差异请结合 <code>epochs.csv</code> 的 50 轮中位数与逐轮 sd 判断，
不要只看 best。</li>
<li><b>无续训</b>：本项目当前不支持续训，best/last 来自同一次连续训练。</li>
<li><b>模块统计</b>：region attention / gate / FiLM 等是 <b>该 split 上的均值</b>，
不是逐轮轨迹；逐轮统计请查看history/epochs.csv的train.module字段。</li>
</ul></div>
<p>原始表：<code>tables/epochs.csv</code>、<code>tables/frames_{summary['checkpoint']}.csv</code>、<code>tables/modules.json</code>、
<code>tables/summary.json</code>。</p>
</body></html>"""
    (Path(out_dir) / "report.html").write_text(html, encoding="utf-8")


def write_readme(out_dir, summary):
    text = f"""# {summary['run']} analysis

Only final artifacts are stored here: per-epoch table, per-frame scalars,
aggregated module statistics, six figures, this report. No input frames,
density maps or attention matrices are written.

  tables/epochs.csv       per-epoch training record (flattened history.json)
  tables/frames_{summary['checkpoint']}.csv  per-frame result at {summary['checkpoint']}.pt + module scalars
  tables/modules.json     mean/std/min/max of module scalars over the split
  tables/summary.json     headline numbers, settings, caveats
  figures/*.png           training, frames, segments, modules, weights, calibration, representatives
  report.html             summary report (open in a browser)
  manifest.json           file sizes and sha256
  sha256.txt              checksums only

GAME convention: the standard GAME (Guerrero et al., IbPRIA 2015; CSRNet eq.7)
sums the absolute per-tile count error within each image and averages over the
images, i.e. game{{1,2}}_sum. game{{1,2}}_mean divides by 4/16 and is only a
per-tile average, NOT the literature GAME.
Best selection split: {summary['selection_split']}; analyzed split: {summary['split']}.
Analyzed checkpoint: {summary['checkpoint']}.pt, epoch {summary['checkpoint_epoch']}.
If best was selected on test, its test metrics include selection bias.
"""
    (Path(out_dir) / "README.txt").write_text(text, encoding="utf-8")


def manifest(out_dir):
    entries = []
    for path in sorted(Path(out_dir).rglob("*")):
        if not path.is_file():
            continue
        digest = sha256(path)
        entries.append(
            {"path": str(path.relative_to(out_dir)), "bytes": path.stat().st_size, "sha256": digest}
        )
    write_json(Path(out_dir) / "manifest.json", entries)
    (Path(out_dir) / "sha256.txt").write_text(
        "".join(f"{entry['sha256']}  {entry['path']}\n" for entry in entries), encoding="utf-8"
    )
    return sum(entry["bytes"] for entry in entries)


# ----------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mall", "bus"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--checkpoint", choices=("best", "last"), default="best")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="debug only: analyze the first N frames")
    parser.add_argument("--last", action="store_true", help="also summarize last.pt")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()
    if args.workers < 0 or (args.limit is not None and args.limit < 1):
        parser.error("workers must be nonnegative and limit positive")

    from ..data import BusDataset, MallDataset

    DATASETS = {"bus": BusDataset, "mall": MallDataset}
    from ..checkpoints import checkpoint_settings
    from ..models.counter import GRAFTCount
    from .observer import Observer

    if args.out.exists():
        parser.error("--out already exists; choose a new directory")
    args.out.mkdir(parents=True)
    (args.out / "tables").mkdir()
    (args.out / "figures").mkdir()

    config = read_json(args.run / "config.json")
    history = read_json(args.run / "history.json")
    if not history:
        raise ValueError("cannot analyze an empty training history")
    if args.dataset is not None and args.dataset != config["dataset"]:
        raise ValueError("requested dataset differs from run config")
    dataset_name = args.dataset or config["dataset"]
    cfg = {**config, "dataset": dataset_name}
    device = torch.device(args.device)

    epochs_rows = []
    for row in history:
        flat = {"epoch": row["epoch"], "seconds": row.get("seconds")}
        flatten("train", row.get("train", {}), flat)
        flatten("val", row.get("val", {}), flat)
        flatten("background_calibration", row.get("background_calibration", {}), flat)
        epochs_rows.append(flat)
    write_csv(args.out / "tables" / "epochs.csv", epochs_rows)

    dataset = DATASETS[dataset_name](
        args.data,
        args.split,
        clip_length=cfg["clip_length"],
        crop_size=None,
        augment=False,
        holdout_validation=cfg.get("mall_holdout_validation", False),
    )
    if args.limit:
        from torch.utils.data import Subset

        dataset = Subset(dataset, range(min(args.limit, len(dataset))))
    print(f"frames: {len(dataset)}  split={args.split}  device={device}", flush=True)

    checkpoint_metadata = {}

    def evaluate(name):
        state = torch.load(args.run / (name + ".pt"), map_location="cpu", weights_only=True)
        checkpoint_cfg = checkpoint_settings(state, dataset_name)
        if any(
            json.dumps(config.get(key), sort_keys=True) != json.dumps(value, sort_keys=True)
            for key, value in checkpoint_cfg.items()
            if key != "background_calibration"
        ):
            raise ValueError("checkpoint fixed settings differ from run config")
        epoch = state["epoch"]
        checkpoint_metadata[name] = {
            "epoch": epoch,
            "recipe": checkpoint_cfg.get("recipe"),
            "architecture": state["architecture"],
            "reference_calibration": checkpoint_cfg.get("reference_calibration"),
            "background_protocol": checkpoint_cfg.get("background_protocol"),
            "background_calibration": checkpoint_cfg.get("background_calibration"),
        }
        loaded = GRAFTCount(**state["architecture"]).to(device).eval()
        loaded.load_state_dict(state["model"])
        del state
        observer = Observer(loaded)
        try:
            rows = per_frame_pass(
                loaded,
                dataset,
                checkpoint_cfg,
                device,
                args.split,
                args.workers,
                None,
                observer,
                checkpoint_cfg["use_prior"],
            )
        finally:
            observer.close()
        return loaded, rows, epoch

    model, rows, checkpoint_epoch = evaluate(args.checkpoint)
    write_csv(args.out / "tables" / ("frames_%s.csv" % args.checkpoint), rows)
    if args.last and args.checkpoint != "last":
        last_model, rows_last, _ = evaluate("last")
        write_csv(args.out / "tables" / "frames_last.csv", rows_last)
        del last_model
    modules = aggregate(rows)
    write_json(args.out / "tables" / "modules.json", modules)
    segments = segment_table(rows)

    errors = np.asarray([row["error"] for row in rows])
    best_row = min(history, key=lambda row: 2 * row["val"]["rmse"] + row["val"]["mae"])
    summary = {
        "run": args.run.name,
        "dataset": dataset_name,
        "split": args.split,
        "frames": len(rows),
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint_epoch,
        **{
            key: checkpoint_metadata[args.checkpoint][key]
            for key in (
                "recipe",
                "architecture",
                "reference_calibration",
                "background_protocol",
                "background_calibration",
            )
        },
        "checkpoints": checkpoint_metadata,
        "selection_split": cfg.get("eval_split", "test" if dataset_name == "mall" else "val"),
        "best_epoch": best_row["epoch"],
        "last_epoch": history[-1]["epoch"],
        "headline": {
            "mae": round(float(np.abs(errors).mean()), 4),
            "rmse": round(float(math.sqrt((errors**2).mean())), 4),
            "bias": round(float(errors.mean()), 4),
            "target_count_delta_mean": float(np.mean([row["target_count_delta"] for row in rows])),
            "target_count_delta_abs_max": max(abs(row["target_count_delta"]) for row in rows),
            "median_abs_error": round(float(np.median(np.abs(errors))), 4),
            "game1_mean": round(float(np.mean([row["game1_mean"] for row in rows])), 4),
            "game2_mean": round(float(np.mean([row["game2_mean"] for row in rows])), 4),
            "game1_sum": round(float(np.mean([row["game1_sum"] for row in rows])), 4),
            "game2_sum": round(float(np.mean([row["game2_sum"] for row in rows])), 4),
            **count_relationships(rows),
            "epoch_sd_mae": round(float(np.std([row["val"]["mae"] for row in history])), 4),
        },
        "epochs": len(history),
        "settings": {
            key: cfg.get(key)
            for key in (
                "batch_size",
                "epochs",
                "lr",
                "crop",
                "clip_length",
                "patch_mode",
                "patch_grid",
                "depths",
                "backbone_levels",
                "widen_shallow",
                "chf_conditioning",
                "gabor_mixing",
                "use_prior",
                "checkpoint_block",
            )
        },
    }
    write_json(args.out / "tables" / "summary.json", summary)

    if not args.no_figures:
        figure_training(history, args.out / "figures")
        figure_frames(rows, args.out / "figures")
        figure_segments(segments, args.out / "figures")
        figure_modules(modules, rows, args.out / "figures")
        figure_weights(history, args.out / "figures")
        figure_calibration(history, args.out / "figures")
        try:
            figure_representatives(
                model, dataset, cfg, device, args.out / "figures", args.split, cfg["use_prior"]
            )
        except Exception as error:  # qualitative figure is optional
            print("representatives skipped:", error, flush=True)

    write_report(args.out, summary, segments, epochs_rows)
    write_readme(args.out, summary)
    total = manifest(args.out)
    print(f"analysis written: {args.out}  total {total / 2**20:.1f} MiB", flush=True)
    if args.zip:
        archive = args.out.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
            for path in sorted(args.out.rglob("*")):
                if path.is_file():
                    handle.write(path, path.relative_to(args.out.parent))
        print(f"packed: {archive}  {archive.stat().st_size / 2**20:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
