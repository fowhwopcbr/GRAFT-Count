"""Server profile: environment and synthetic training-step cost for the current model.

Usage (on the server, from anywhere):
    python -m graftcount.diagnostics.profiling
    python -m graftcount.diagnostics.profiling --sizes 480x640 480x480 --batch 1
    python -m graftcount.diagnostics.profiling --sizes 576x704 --batch 1

It builds the current default model, including independent alpha supervision,
and measures forward and forward+backward+Adam steps on random tensors. The real
training optimizer groups and weight decay are used. Timings exclude data loading,
training diagnostics/metrics, initial amplitude-reference collection and
per-checkpoint background calibration.
Random tensors measure memory and speed, not data correctness or model accuracy.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch


def environment():
    info = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_built": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import psutil

        info["ram_gib"] = round(psutil.virtual_memory().total / 2**30, 1)
        info["ram_free_gib"] = round(psutil.virtual_memory().available / 2**30, 1)
    except Exception:
        try:
            info["ram_gib"] = round(
                os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1
            )
        except Exception:
            pass
    try:
        info["disk_free_gib"] = round(shutil.disk_usage(".").free / 2**30, 1)
    except Exception:
        pass
    try:
        out = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=driver_version,name,memory.total,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0:
            info["nvidia_smi"] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
    except Exception:
        info["nvidia_smi"] = None
    if torch.cuda.is_available():
        info["gpus"] = []
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["gpus"].append(
                {
                    "index": index,
                    "name": props.name,
                    "total_gib": round(props.total_memory / 2**30, 2),
                    "capability": f"{props.major}.{props.minor}",
                    "sms": props.multi_processor_count,
                }
            )
    return info


def parse_size(text):
    height, width = text.lower().split("x")
    return int(height), int(width)


def measure(size, batch, steps, device, weights):
    from ..engine import make_optimizer, optimizer_settings
    from ..losses import CountingObjective
    from ..models.counter import GRAFTCount

    torch.manual_seed(0)
    model = GRAFTCount(backbone_weights=weights).to(device).train()
    params = sum(p.numel() for p in model.parameters())
    optimizer_config = {"lr": 1e-5, "weight_decay": 1e-4, "frequency_weight_decay": 0.0}
    optimizer = make_optimizer(model, optimizer_config)
    objective = CountingObjective().to(device)

    frames = torch.rand(batch, 3, 3, *size, device=device)
    target = torch.zeros(batch, 1, size[0] // 8, size[1] // 8, device=device)
    roi = torch.ones_like(target)
    points = torch.zeros_like(target)

    def one_step():
        optimizer.zero_grad(set_to_none=True)
        (raw, auxiliary), alpha_logits = model(
            frames, return_aux=True, roi=roi, return_background=True
        )
        masked = tuple(
            value * torch.nn.functional.interpolate(roi, size=value.shape[-2:], mode="area")
            for value in auxiliary
        )
        loss, _ = objective(
            raw * roi, target, masked, uncertainty=getattr(model, "loss_uncertainty", None)
        )
        alpha_loss, _ = model.background.supervision(alpha_logits, target, points, roi)
        loss = loss + alpha_loss
        loss.backward()
        optimizer.step()
        objective.project_uncertainty_(model.loss_uncertainty)

    def forward_only():
        with torch.no_grad():
            model(frames, roi=roi)

    for _ in range(1):
        forward_only()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(3):
        forward_only()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_time = (time.perf_counter() - start) / 3

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(steps):
        one_step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_time = (time.perf_counter() - start) / steps

    result = {
        "size": f"{size[0]}x{size[1]}",
        "batch": batch,
        "params": params,
        "forward_s": round(forward_time, 3),
        "train_step_s": round(step_time, 3),
        "implementation": model.architecture["implementation"],
        "profile_scope": "synthetic_optimizer_step",
        "includes_alpha_supervision": True,
        "excludes": [
            "data_loading",
            "training_diagnostics_and_metrics",
            "initial_amplitude_reference_collection",
            "per_checkpoint_background_calibration",
        ],
        "optimizer": optimizer_settings(optimizer, optimizer_config),
    }
    if device.type == "cuda":
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / 2**20, 1)
        result["total_gib"] = round(
            torch.cuda.get_device_properties(device).total_memory / 2**30, 2
        )
        result["free_now_mib"] = round(torch.cuda.mem_get_info(device)[0] / 2**20, 1)
    # Clear the closure cells before releasing unused CUDA cache blocks.
    frames = target = roi = points = model = optimizer = objective = None
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sizes",
        nargs="+",
        default=["480x640", "480x480"],
        help="HxW list; default: Mall full frame and crop",
    )
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument(
        "--weights",
        type=Path,
        help="22K backbone checkpoint; default: repository weights if available",
    )
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    from ..config import DEFAULT_BACKBONE

    if args.batch < 1 or args.steps < 1:
        parser.error("batch and steps must be positive")
    weights = args.weights
    if weights is None:
        candidate = Path(DEFAULT_BACKBONE)
        weights = candidate if candidate.is_file() else None

    device = torch.device(args.device)
    report = {
        "environment": environment(),
        "weights": str(weights) if weights else None,
        "runs": [],
    }
    for text in args.sizes:
        size = parse_size(text)
        print(f"measuring {size[0]}x{size[1]} batch {args.batch} on {device} ...", flush=True)
        report["runs"].append(measure(size, args.batch, args.steps, device, weights))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
