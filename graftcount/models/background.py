"""Training-supervised reliability and checkpoint-local background count correction."""

import torch
from torch import nn
from torch.nn import functional as F


def fit_background_bias(
    errors,
    alphas,
    background,
    foreground,
    supported,
    *,
    bias_limit_multiplier,
    storage_dtype=torch.float32,
):
    """Fit a bounded BG candidate, then test one shrinkage on held-out centers.

    All inputs are cached training-center block values [N,1,4,4]. No model
    execution or parameter update occurs here. Leave-one-center-out predictions
    select shrinkage; refitted and serialized coefficients must also pass the
    same count/known-block/foreground nonincrease checks. These are training
    checks, not an independent validation estimate or a test-set guarantee.
    """
    if (
        errors.ndim != 4
        or errors.shape[1:] != (1, 4, 4)
        or not len(errors)
        or any(value.shape != errors.shape for value in (alphas, background, foreground, supported))
    ):
        raise ValueError("background fit requires matching nonempty [N,1,4,4] arrays")
    errors, alphas = errors.double(), alphas.double()
    if (
        not torch.isfinite(errors).all()
        or not torch.isfinite(alphas).all()
        or not ((alphas >= 0) & (alphas <= 1)).all()
    ):
        raise ValueError("background fit requires finite errors and [0,1] alphas")
    known = background | foreground
    if (background & foreground).any() or (known & ~supported).any():
        raise ValueError("background/foreground labels must be disjoint supported blocks")

    def candidate_fit(values, gates, selected):
        weights = selected.double()
        counts = weights.sum(0)
        bound = bias_limit_multiplier * (values.abs() * weights).sum(0) / counts.clamp_min(1)
        denominator = (gates.square() * weights).sum(0)
        numerator = (gates * values * weights).sum(0)
        valid = (counts > 0) & (denominator > 0)
        limit = bound * denominator
        # Truncate before division: a tiny alpha never produces an infinite
        # intermediate unconstrained coefficient.
        numerator = torch.maximum(torch.minimum(numerator, limit), -limit)
        return torch.where(
            valid,
            -numerator / torch.where(valid, denominator, torch.ones_like(denominator)),
            torch.zeros_like(numerator),
        )

    candidate = candidate_fit(errors, alphas, background)
    loo = torch.zeros_like(errors)
    for index in range(len(errors)):
        other = torch.arange(len(errors), device=errors.device) != index
        loo[index] = candidate_fit(errors[other], alphas[other], background[other])
    oof_correction = alphas * loo
    refit_correction = alphas * candidate

    def vectors(correction):
        # Gaussian-tail/otherwise unclassified blocks still belong to the full
        # image count. Only the block checks use the reliable BG/FG labels.
        return {
            "count": (
                (errors * supported).flatten(1).sum(1),
                (correction * supported).flatten(1).sum(1),
            ),
            "known_block": (errors[known], correction[known]),
            "foreground_block": (errors[foreground], correction[foreground]),
        }

    def metrics(correction):
        pairs = vectors(correction)
        result = {}
        for name, (value, delta) in pairs.items():
            result[name + "_error_mse"] = (
                float((value + delta).square().mean()) if value.numel() else None
            )
        count = pairs["count"][0] + pairs["count"][1]
        result["count_error_sse"] = float(count.square().sum())
        result["count_error_mean"] = float(count.mean())
        return result

    reasons, limits = [], {}
    oof_vectors, refit_vectors = vectors(oof_correction), vectors(refit_correction)
    count_error, count_delta = oof_vectors["count"]
    count_cross = float((count_error * count_delta).sum())
    count_power = float(count_delta.square().sum())
    # Avoid an unbounded quotient when the proposed count correction is tiny.
    shrinkage = (
        min(-count_cross, count_power) / count_power if count_power > 0 and count_cross < 0 else 0.0
    )
    if len(errors) < 2:
        reasons.append("insufficient_centers")
        shrinkage = 0.0
    elif not background.any():
        reasons.append("no_observed_background")
        shrinkage = 0.0
    elif not candidate.any():
        reasons.append("zero_candidate")
        shrinkage = 0.0
    elif shrinkage == 0:
        reasons.append("no_oof_count_improvement")
    elif shrinkage < 1:
        reasons.append("oof_count_optimum")
    for prefix, pairs in (("oof", oof_vectors), ("refit", refit_vectors)):
        for name, (value, delta) in pairs.items():
            cross = float((value * delta).sum())
            power = float(delta.square().sum())
            if power == 0:
                limit = 1.0
            elif cross >= 0:
                limit = 0.0
            else:
                limit = min(1.0, -2 * cross / power)
            key = prefix + "_" + name + "_mse"
            limits[key] = limit
            if limit < shrinkage:
                reasons.append(key)
                shrinkage = limit

    # Check the coefficients in the actual checkpoint dtype, including the
    # hypothetical held-out fits. Small explicit tolerances cover rounding only.
    tolerance = {"mse_atol": 1e-9, "mse_rtol": 1e-6}
    zero = torch.zeros_like(errors)
    baseline = metrics(zero)
    stored = (candidate * shrinkage).to(dtype=storage_dtype)
    stored_loo = (loo * shrinkage).to(dtype=storage_dtype)
    if not torch.isfinite(stored).all() or not torch.isfinite(stored_loo).all():
        reasons.append("nonfinite_storage")
        shrinkage = 0.0
    else:
        for prefix, correction in (
            ("oof", alphas * stored_loo.double()),
            ("refit", alphas * stored.double()),
        ):
            measured = metrics(correction)
            for name in ("count", "known_block", "foreground_block"):
                key = name + "_error_mse"
                before, after = baseline[key], measured[key]
                if (
                    before is not None
                    and after > before + tolerance["mse_atol"] + tolerance["mse_rtol"] * before
                ):
                    reasons.append("stored_" + prefix + "_" + name + "_mse")
                    shrinkage = 0.0
    if shrinkage == 0:
        stored = torch.zeros_like(candidate, dtype=storage_dtype)
        stored_loo = torch.zeros_like(loo, dtype=storage_dtype)
    status = "rejected" if shrinkage == 0 else ("accepted" if shrinkage == 1 else "shrunk")
    if not reasons:
        reasons.append("all_checks_passed")
    return stored, {
        "candidate_estimator": "gated_bounded_least_squares",
        "block_candidate_bias_persons": candidate[0].cpu().tolist(),
        "shrinkage": shrinkage,
        "shrinkage_status": status,
        "shrinkage_reasons": reasons,
        "shrinkage_limits": limits,
        "cross_fit_method": "leave_one_center_out",
        "cross_fit_centers": len(errors),
        "nonincrease_tolerance": tolerance,
        "oof_metrics": {
            "before": baseline,
            "candidate": metrics(oof_correction),
            "after": metrics(alphas * stored_loo.double()),
        },
        "refit_metrics": {
            "before": baseline,
            "candidate": metrics(refit_correction),
            "after": metrics(alphas * stored.double()),
        },
    }


class ReliabilityGatedBackgroundCorrection(nn.Module):
    grid = (4, 4)
    label_tolerance = 1e-6

    def __init__(self, channels):
        super().__init__()
        hidden = min(32, channels)
        self.head = nn.Sequential(
            nn.Conv2d(2 * channels, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("bias", torch.zeros(1, 1, *self.grid))
        self.register_buffer("reference_roi", torch.empty(1, 1, 0, 0))
        self.register_buffer("calibrated", torch.tensor(False))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # The reference uses the actual full-frame training ROI, saved in the weight.
        key = prefix + "reference_roi"
        if key in state_dict:
            value = state_dict[key]
            if value.ndim == 4 and value.shape[:2] == (1, 1):
                self.reference_roi = self.reference_roi.new_empty(value.shape)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    @classmethod
    def block_sums(cls, value):
        rows = []
        for row in torch.tensor_split(value, cls.grid[0], dim=-2):
            rows.append(
                torch.stack(
                    [tile.sum((-2, -1)) for tile in torch.tensor_split(row, cls.grid[1], dim=-1)],
                    dim=-1,
                )
            )
        return torch.stack(rows, dim=-2)

    @classmethod
    def expand_blocks(cls, blocks, shape):
        # Repeat over the same nonoverlapping integer partition used by block_sums.
        height, width = shape
        if min(height, width) < 4:
            raise ValueError("background correction needs at least a 4x4 density grid")
        y = torch.cat(
            [
                torch.full((len(row),), i, device=blocks.device, dtype=torch.long)
                for i, row in enumerate(torch.tensor_split(torch.arange(height), 4))
            ]
        )
        x = torch.cat(
            [
                torch.full((len(col),), i, device=blocks.device, dtype=torch.long)
                for i, col in enumerate(torch.tensor_split(torch.arange(width), 4))
            ]
        )
        return blocks[..., y[:, None], x[None, :]]

    @classmethod
    def reference_masks(cls, target, point_map, roi):
        area = cls.block_sums(roi.float())
        points = cls.block_sums(point_map.float())
        absolute_mass = cls.block_sums(target.float().abs())
        background = (area > 0) & (points == 0) & (absolute_mass <= cls.label_tolerance)
        foreground = (area > 0) & (points > 0)
        return background, foreground

    @classmethod
    def supervision(cls, logits, target, point_map, roi):
        background, foreground = cls.reference_masks(target, point_map, roi)
        losses = F.binary_cross_entropy_with_logits(
            logits.float(), background.float(), reduction="none"
        )
        groups = [losses[mask].mean() for mask in (background, foreground) if mask.any()]
        loss = torch.stack(groups).mean() if groups else logits.sum() * 0.0
        return loss, {
            "background_alpha_loss": float(loss.detach()),
            "background_valid_blocks": int((background | foreground).sum()),
            "background_empty_blocks": int(background.sum()),
            "background_foreground_blocks": int(foreground.sum()),
        }

    @torch.no_grad()
    def set_reference(self, bias, roi):
        bias = torch.as_tensor(bias, device=self.bias.device, dtype=self.bias.dtype)
        roi = torch.as_tensor(roi, device=self.bias.device, dtype=self.bias.dtype)
        if bias.shape != self.grid or not torch.isfinite(bias).all():
            raise ValueError("background bias must contain 4x4 finite count corrections")
        if (
            roi.ndim != 4
            or roi.shape[:2] != (1, 1)
            or min(roi.shape[-2:]) < 4
            or not torch.isfinite(roi).all()
            or not ((roi >= 0) & (roi <= 1)).all()
            or not roi.any()
        ):
            raise ValueError("background reference requires a nonempty finite [0,1] ROI")
        self.bias.copy_(bias[None, None])
        self.reference_roi = roi.detach().clone()
        self.calibrated.fill_(True)

    def forward(self, density, semantic, change, roi=None, *, apply_correction=True):
        # Only the small alpha head learns from its own labels. Its supervision
        # cannot change the content encoder to manufacture an easier gate signal.
        semantic, change = semantic.detach().float(), change.detach().float()
        if roi is None:
            power = semantic.square().mean((1, 2, 3), keepdim=True)
        else:
            semantic_roi = F.interpolate(roi.to(semantic), size=semantic.shape[-2:], mode="area")
            power = (semantic.square() * semantic_roi).sum((1, 2, 3), keepdim=True) / (
                semantic.shape[1] * semantic_roi.sum((1, 2, 3), keepdim=True)
            ).clamp_min(1e-12)
        scale = power.clamp_min(1e-12).sqrt()
        pixel_logits = self.head(torch.cat((semantic / scale, change / scale), dim=1))
        support = torch.ones_like(density) if roi is None else roi.to(density)
        pixel_logits = F.interpolate(
            pixel_logits, size=density.shape[-2:], mode="bilinear", align_corners=False
        )
        area = self.block_sums(support)
        logits = self.block_sums(pixel_logits * support) / area.clamp_min(1e-12)
        if self.training or not bool(self.calibrated) or not apply_correction:
            return density, logits
        if self.reference_roi.shape[-2:] != density.shape[-2:]:
            raise ValueError(
                "background calibration requires the original full-frame density geometry"
            )
        reference = self.reference_roi.to(density)
        reference_area = self.block_sums(reference)
        block_values = logits.sigmoid() * self.bias / reference_area.clamp_min(1e-12)
        block_values = torch.where(reference_area > 0, block_values, torch.zeros_like(block_values))
        # The caller applies ROI once. Restrict correction to shared reference
        # support; a smaller/new ROI must not receive the whole reference count.
        overlap = torch.minimum(reference, support)
        raw_support = torch.where(
            support > 0, overlap / support.clamp_min(1e-12), torch.zeros_like(support)
        )
        correction = self.expand_blocks(block_values, density.shape[-2:]) * raw_support
        return density + correction.to(density.dtype), logits
