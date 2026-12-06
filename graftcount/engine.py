"""Epoch execution, optimizer groups and read-only loss-gradient diagnostics."""

import math

import torch
from torch.nn import functional as F

from .diagnostics.observer import Observer
from .metrics import game_error


def loss_gradient_diagnostics(model, terms):
    """Compare losses on density, spectral projection and both Value tensors."""
    references = (
        model.density.density_head[-1].weight,
        model.frequency.projection.weight,
        model.fusions[0].value.weight,
        model.fusions[1].value.weight,
    )
    gradients = {
        name: torch.autograd.grad(term, references, retain_graph=True, allow_unused=True)
        for name, term in terms.items()
    }
    result = {}
    for index, name in enumerate(
        ("density_head", "fft_projection", "frequency_value_fine", "frequency_value_coarse")
    ):
        values = {
            key: (
                grad[index].detach()
                if grad[index] is not None
                else torch.zeros_like(references[index])
            )
            for key, grad in gradients.items()
        }
        primary = values["density"] + values["count"]
        final = values["final_chf"]
        auxiliary = values["auxiliary"]
        result[name] = {
            "weighted_gradient_norms": {key: float(value.norm()) for key, value in values.items()},
            "aux_to_primary_ratio": float(auxiliary.norm() / primary.norm().clamp_min(1e-12)),
            "aux_primary_cosine": (
                float(F.cosine_similarity(auxiliary.flatten(), primary.flatten(), dim=0))
                if auxiliary.norm() > 0 and primary.norm() > 0
                else None
            ),
            "final_to_primary_ratio": float(final.norm() / primary.norm().clamp_min(1e-12)),
            "final_primary_cosine": (
                float(F.cosine_similarity(final.flatten(), primary.flatten(), dim=0))
                if final.norm() > 0 and primary.norm() > 0
                else None
            ),
        }
    return result


def run_epoch(
    model,
    batches,
    device,
    use_prior,
    optimizer=None,
    per_frame=None,
    objective=None,
    instrument=False,
):
    train = optimizer is not None
    model.train(train)
    # CCINet utils/regression_fuse.py, RegTrainer.setup/train_eopch/val_epoch:
    # mask the model output, use summed MSE, then count by summing that output.
    criterion = torch.nn.MSELoss(reduction="sum")
    totals = dict(sq_density=0.0, cells=0, absolute=0.0, squared=0.0, game1=0.0, game2=0.0, n=0)
    components = {}
    forward_calls = 0
    first_gradients = {}
    first_loss_gradients, first_gate_bias = {}, {}
    # Instrumentation: read-only forward hooks aggregate per-epoch module scalars.
    # Nothing is written per frame; only epoch means reach history.json.
    observer, module_totals = None, {}
    if instrument:
        try:
            observer = Observer(model)
        except Exception as error:  # instrumentation must never break training
            print("instrumentation unavailable:", error, flush=True)
    try:
        with torch.set_grad_enabled(train):
            for step, batch in enumerate(batches, 1):
                frames = batch["frames"].to(device)
                target = batch["density"].to(device)
                support = batch["roi"].to(device)
                joint = train and objective is not None
                if observer is not None:
                    observer.begin(frames, detail=False, use_prior=use_prior)
                if joint:
                    handles = []
                    if step == 1:

                        def record_bias(level):
                            def hook(module, inputs, output):
                                value = output.detach()
                                first_gate_bias[str(level)] = {
                                    "mode": model.chf_conditioning,
                                    "mean": float(value.mean()),
                                    "mean_abs": float(value.abs().mean()),
                                    "max_abs": float(value.abs().max()),
                                }

                            return hook

                        handles = [
                            module.register_forward_hook(record_bias(level))
                            for level, module in enumerate(model.chf_conditioners)
                        ]
                    background_logits = None
                    try:
                        if hasattr(model, "background"):
                            (raw, auxiliary), background_logits = model(
                                frames,
                                use_prior=use_prior,
                                return_aux=True,
                                roi=support,
                                return_background=True,
                            )
                        else:
                            raw, auxiliary = model(
                                frames, use_prior=use_prior, return_aux=True, roi=support
                            )
                    finally:
                        for handle in handles:
                            handle.remove()
                    forward_calls += 1
                    if observer is not None:
                        for key, value in observer.metrics.items():
                            try:
                                module_totals[key] = (
                                    module_totals.get(key, 0.0) + float(value) * frames.shape[0]
                                )
                            except Exception:
                                pass
                        observer.active = False
                    masked = tuple(
                        value * F.interpolate(support, size=value.shape[-2:], mode="area")
                        for value in auxiliary
                    )
                    if step == 1:
                        loss, logs, terms = objective(
                            raw * support,
                            target,
                            masked,
                            return_terms=True,
                            uncertainty=getattr(model, "loss_uncertainty", None),
                        )
                        first_loss_gradients = loss_gradient_diagnostics(model, terms)
                    else:
                        loss, logs = objective(
                            raw * support,
                            target,
                            masked,
                            uncertainty=getattr(model, "loss_uncertainty", None),
                        )
                    if background_logits is not None:
                        alpha_loss, alpha_logs = model.background.supervision(
                            background_logits, target, batch["point_map"].to(device), support
                        )
                        # The alpha head reads detached features; this independent
                        # supervision cannot alter the content model's gradients.
                        loss = loss + alpha_loss
                        logs["total_loss"] = float(loss.detach())
                        for key, value in {
                            "alpha_loss": float(alpha_loss.detach()),
                            **alpha_logs,
                        }.items():
                            # Block counts are already totals for this batch; losses
                            # are batch means. Report both per center after division by n.
                            weight = 1 if key.endswith("_blocks") else frames.shape[0]
                            components[key] = components.get(key, 0.0) + float(value) * weight
                    for key in (
                        "count_loss",
                        "aux_chf_loss",
                        "aux_chf_fine",
                        "aux_chf_coarse",
                        "final_chf_raw",
                        "final_chf_loss",
                        "final_chf_weighted",
                        "total_loss",
                        "aux_chf_weight",
                        "final_chf_weight",
                        "uncertainty_penalty",
                        "aux_count_mae_fine",
                        "aux_count_mae_coarse",
                    ):
                        components[key] = components.get(key, 0.0) + logs[key] * frames.shape[0]
                    density_loss = logs["loss_density"] * frames.shape[0]
                else:
                    raw = model(frames, use_prior=use_prior, roi=support)
                    density_loss = criterion(raw * support, target)
                    loss = density_loss
                if raw.shape != target.shape or target.shape != support.shape:
                    raise ValueError(
                        f"density/target/ROI shapes differ: {raw.shape}, {target.shape}, {support.shape}"
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite density loss")
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    if joint and step == 1:
                        for name, parameter in model.named_parameters():
                            if (
                                name
                                in (
                                    "frequency.projection.weight",
                                    "loss_uncertainty",
                                    "density.amplitude_weight",
                                    "local.router.weight",
                                    "local.local_mix.weight",
                                )
                                or name.startswith(
                                    ("auxiliary_heads.", "chf_conditioners.", "background.")
                                )
                                or name.startswith("fusions.")
                                and any(
                                    part in name
                                    for part in (
                                        ".query_local.weight",
                                        ".key.weight",
                                        ".value.weight",
                                        ".raw_gamma",
                                        ".raw_position_strength",
                                        ".gate.scores.weight",
                                        ".gate.residual_gain",
                                    )
                                )
                            ):
                                first_gradients[name] = {
                                    "parameter_rms": float(
                                        parameter.detach().square().mean().sqrt()
                                    ),
                                    "gradient_rms": (
                                        float(parameter.grad.detach().square().mean().sqrt())
                                        if parameter.grad is not None
                                        else None
                                    ),
                                }
                    optimizer.step()
                    if joint:
                        objective.project_uncertainty_(getattr(model, "loss_uncertainty", None))
                with torch.no_grad():
                    pred = raw * support
                    points = batch["point_map"].to(device)
                    truth = batch["count"].to(device)
                    truth = truth.reshape(-1)
                    predicted = pred.sum((1, 2, 3), dtype=torch.float64)
                    diff = predicted - truth
                    target_mass = target.sum((1, 2, 3), dtype=torch.float64)
                    target_delta = target_mass - truth
                    totals["target_mass_sum"] = totals.get("target_mass_sum", 0.0) + float(
                        target_mass.sum()
                    )
                    totals["target_count_delta_sum"] = totals.get(
                        "target_count_delta_sum", 0.0
                    ) + float(target_delta.sum())
                    totals["target_count_delta_abs_max"] = max(
                        totals.get("target_count_delta_abs_max", 0.0),
                        float(target_delta.abs().max()),
                    )
                    game1 = game_error(pred, points, 2)
                    game2 = game_error(pred, points, 4)
                    totals["n"] += frames.shape[0]
                    totals["pred_sum"] = totals.get("pred_sum", 0.0) + float(predicted.sum())
                    totals["truth_sum"] = totals.get("truth_sum", 0.0) + float(truth.sum())
                    totals["sq_density"] += (
                        float(density_loss.detach())
                        if torch.is_tensor(density_loss)
                        else density_loss
                    )
                    totals["cells"] += target.numel()
                    totals["absolute"] += diff.abs().sum().item()
                    totals["squared"] += diff.square().sum().item()
                    totals["game1"] += game1.sum().item()
                    totals["game2"] += game2.sum().item()
                    if per_frame is not None:
                        identifiers = batch["frame_id"]
                        for i, frame_id in enumerate(identifiers):
                            per_frame.append(
                                (
                                    frame_id,
                                    truth[i].item(),
                                    predicted[i].item(),
                                    game1[i].item(),
                                    game2[i].item(),
                                )
                            )
                if train and step % 100 == 0:
                    print(
                        f"train {step}/{len(batches)}  density MSE {totals['sq_density']/max(1, totals['cells']):.6g}",
                        flush=True,
                    )
    finally:
        # Release hooks and their cached tensors even when data, forward, loss
        # or gradient diagnostics raise before the epoch completes.
        if observer is not None:
            close = getattr(observer, "close", None)
            if close is not None:
                close()
    n = totals["n"]
    result = {
        "centers": n,
        "loss_density": totals["sq_density"] / n,
        "mse_density": totals["sq_density"] / max(1, totals["cells"]),
        "mae": totals["absolute"] / n,
        "rmse": math.sqrt(totals["squared"] / n),
        "game1": totals["game1"] / n,
        "game2": totals["game2"] / n,
    }
    if components:
        result.update({key: value / n for key, value in components.items()})
        result.update(optimizer_steps=len(batches), model_forward_calls=forward_calls)
        result["frequency_gradients_first_batch"] = first_gradients
        result["loss_gradients_first_batch"] = first_loss_gradients
        result["chf_gate_first_batch"] = first_gate_bias
        result["final_chf_to_density_ratio"] = result["final_chf_weighted"] / max(
            result["loss_density"], 1e-12
        )
    # Calibration and module scalars are recorded for training and evaluation alike.
    head = getattr(getattr(model, "density", None), "density_head", None)
    if head is not None:
        # Keep the existing field: zero records an absent output-layer bias,
        # not proof that the predictions are unbiased. mean_bias below measures
        # the observable count error independently of this parameter.
        bias = getattr(head[-1], "bias", None)
        result["density_head_bias"] = 0.0 if bias is None else float(bias.detach())

    if "pred_sum" in totals:
        result["mean_prediction"] = totals["pred_sum"] / n
        result["mean_truth"] = totals["truth_sum"] / n
        result["mean_bias"] = result["mean_prediction"] - result["mean_truth"]
        # Read-only comparison of the existing stride-8 training target and
        # the original evaluation truth; do not silently change either recipe.
        result["target_mass_mean"] = totals["target_mass_sum"] / n
        result["target_count_delta_mean"] = totals["target_count_delta_sum"] / n
        result["target_count_delta_abs_max"] = totals["target_count_delta_abs_max"]
    for key, value in module_totals.items():
        result["module." + key] = value / n
    return result


def make_optimizer(model, cfg):
    content_prefixes = (
        "frequency.projection.",
        "local.router.",
        "local.local_mix.",
        "auxiliary_heads.",
        "chf_conditioners.",
    )
    content_parts = {
        "query_rgb",
        "query_local",
        "key",
        "value",
        "raw_gamma",
        "raw_position_strength",
        "logit_scale",
    }
    remaining, content = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        parts = name.split(".")
        is_content = name.startswith(content_prefixes) or (
            len(parts) >= 3 and parts[0] == "fusions" and parts[2] in content_parts
        )
        (content if is_content else remaining).append(parameter)
    groups = []
    if remaining:
        groups.append(
            {"params": remaining, "group_name": "remaining", "weight_decay": cfg["weight_decay"]}
        )
    if content:
        groups.append(
            {
                "params": content,
                "group_name": "frequency_content",
                "weight_decay": cfg["frequency_weight_decay"],
            }
        )
    return torch.optim.Adam(groups, lr=cfg["lr"], weight_decay=cfg["weight_decay"])


def optimizer_settings(optimizer, cfg):
    actual = [
        {
            "group": group["group_name"],
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "parameters": sum(p.numel() for p in group["params"]),
        }
        for group in optimizer.param_groups
    ]
    for group in actual:
        expected_decay = (
            cfg["frequency_weight_decay"]
            if group["group"] == "frequency_content"
            else cfg["weight_decay"]
        )
        if group["lr"] != cfg["lr"] or group["weight_decay"] != expected_decay:
            raise ValueError(f"optimizer/config mismatch: {group}")
    return actual
