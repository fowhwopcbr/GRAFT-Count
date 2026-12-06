"""Fixed training references and checkpoint-local background calibration."""

import math
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

from .models.background import fit_background_bias

# Neutral alpha=.5 can compensate the mean residual; low confidence stays bounded.
BIAS_LIMIT_MULTIPLIER = 2.0


def _calibration_centers(train_data, max_centers, batch_size, split_error):
    """Share deterministic center selection, leaving each geometry unchanged."""
    dataset = train_data.dataset
    indices = np.linspace(0, len(dataset) - 1, min(max_centers, len(dataset)), dtype=int).tolist()
    base, base_indices = dataset, indices[:]
    while isinstance(base, Subset):
        base_indices = [int(base.indices[index]) for index in base_indices]
        base = base.dataset
    if base.split != "train":
        raise ValueError(split_error)
    batches = DataLoader(
        Subset(dataset, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=train_data.collate_fn,
        generator=torch.Generator().manual_seed(0),
    )
    return indices, base, base_indices, batches


def calibrate_references(model, train_data, device, use_prior, max_centers=16):
    """Fix training-only descriptor, score and amplitude units before Adam steps.

    Pass one measures router descriptors and raw Q/K spread. An equivalent
    in-place router reparameterization preserves its initial function. Pass two
    therefore sees the final routing/scoring and measures the amplitude units.
    No optimization or validation/test sample is used in either pass.
    """
    if not hasattr(model, "set_reference_stats"):
        return None
    if bool(model.reference_calibrated):
        raise ValueError("training references are already fixed")
    if not isinstance(max_centers, int) or isinstance(max_centers, bool) or max_centers < 1:
        raise ValueError("max_centers must be a positive integer")
    dataset = train_data.dataset
    if not len(dataset):
        raise ValueError("cannot calibrate references from an empty training dataset")
    indices, base, base_indices, calibration_data = _calibration_centers(
        train_data,
        max_centers,
        train_data.batch_size or 1,
        "amplitude references must use the training split only",
    )
    crop_size, image_size = list(base.crop_size), list(base.roi.shape)
    was_training, was_augment = model.training, base.augment
    values, frame_ids, used_indices = [], [], []
    descriptor_means, descriptor_seconds = [], []
    score_variances = [[] for _ in model.fusions]
    active_roi, active_shapes, handles = None, {}, []
    router_before = {
        name: value.detach().clone() for name, value in model.local.router.named_parameters()
    }
    buffers_before = {
        name: value.detach().clone()
        for name, value in model.named_buffers()
        if any(
            part in name
            for part in (
                "reference",
                "router_mean",
                "router_scale",
                "content_scale",
                "amplitude_scale",
                "value_scale",
            )
        )
    }
    complete = False
    forward_counts = [0, 0]

    def selected_batches():
        offset = 0
        for batch in calibration_data:
            size = batch["frames"].shape[0]
            batch_indices = indices[offset : offset + size]
            offset += size
            valid = batch["roi"].flatten(1).sum(1) > 0
            if valid.any():
                yield (
                    batch["frames"][valid].to(device),
                    batch["roi"][valid].to(device),
                    [str(frame) for frame, keep in zip(batch["frame_id"], valid.tolist()) if keep],
                    [index for index, keep in zip(batch_indices, valid.tolist()) if keep],
                )

    def collect_descriptors(module, inputs):
        descriptors = inputs[0].detach().double()
        if descriptors.ndim == 2:  # Existing global router: one descriptor per center.
            mean, second = descriptors, descriptors.square()
        else:
            support = F.interpolate(active_roi.double(), size=descriptors.shape[-2:], mode="area")
            area = support.sum((-2, -1)).clamp_min(1e-12)
            mean = (descriptors * support).sum((-2, -1)) / area
            second = (descriptors.square() * support).sum((-2, -1)) / area
        # Every center and level has equal weight; fine-grid token count does
        # not silently give it four times the weight of the coarse grid.
        descriptor_means.append(mean.cpu())
        descriptor_seconds.append(second.cpu())

    def remember_shape(level):
        def hook(module, inputs, output):
            active_shapes[level] = output.shape[-2:]

        return hook

    def collect_scores(level):
        def hook(module, inputs, output):
            raw = output.detach().float()
            support = F.interpolate(
                active_roi.float(), size=active_shapes[level], mode="area"
            ).flatten(2)
            if raw.shape[1] != support.shape[-1]:
                raise RuntimeError("reference query geometry does not match the ROI")
            variance = raw.var(-1, unbiased=False).double()
            weight = support[:, 0].double()
            per_center = (variance * weight).sum(-1) / weight.sum(-1).clamp_min(1e-12)
            score_variances[level].append(per_center.cpu())

        return hook

    def collect_scalars(module, inputs, kwargs):
        scalars = kwargs.get("scalars")
        if scalars is None or scalars.ndim != 2 or scalars.shape[1] != 4:
            raise RuntimeError("reference calibration requires decoder scalars [B,4]")
        values.append(scalars.detach().to(device="cpu", dtype=torch.float64))

    def clear_hooks():
        for handle in handles:
            handle.remove()
        handles.clear()

    try:
        base.augment = False  # Existing dataset path: center crop, no flip or photometric change.
        model.eval()
        handles.append(model.local.router.register_forward_pre_hook(collect_descriptors))
        for level, fusion in enumerate(model.fusions):
            handles.append(model.rgb_temporal[level].register_forward_hook(remember_shape(level)))
            handles.append(fusion.content_scores.register_forward_hook(collect_scores(level)))
        with torch.no_grad():
            for frames, support, ids, selected_indices in selected_batches():
                active_roi = support
                frame_ids.extend(ids)
                used_indices.extend(selected_indices)
                model(frames, use_prior=use_prior, roi=support)
                forward_counts[0] += 1
        clear_hooks()
        if not descriptor_means or any(not entries for entries in score_variances):
            raise ValueError("no training center with ROI support for amplitude calibration")
        router_mean = torch.cat(descriptor_means).mean(0)
        router_second = torch.cat(descriptor_seconds).mean(0)
        router_std = (router_second - router_mean.square()).clamp_min(0).sqrt()
        score_rms = [
            torch.cat(entries).mean().clamp_min(0).sqrt().item() for entries in score_variances
        ]
        if (
            not torch.isfinite(router_mean).all()
            or not torch.isfinite(router_std).all()
            or not all(math.isfinite(value) for value in score_rms)
        ):
            raise FloatingPointError("non-finite training descriptor/score reference")
        # A constant Q/K row has no measured unit. Keep its neutral cosine
        # reference rather than magnifying numerical noise around zero.
        used_score_scales = [
            value if value > 1e-6 else float(fusion.content_scale)
            for value, fusion in zip(score_rms, model.fusions)
        ]
        model.local.set_router_reference(router_mean, router_std)
        for fusion, scale in zip(model.fusions, used_score_scales):
            fusion.set_content_reference(scale)

        handles.append(model.density.register_forward_pre_hook(collect_scalars, with_kwargs=True))
        amplitude_ids = []
        with torch.no_grad():
            for frames, support, ids, _ in selected_batches():
                amplitude_ids.extend(ids)
                model(frames, use_prior=use_prior, roi=support)
                forward_counts[1] += 1
        clear_hooks()
        if amplitude_ids != frame_ids:
            raise RuntimeError("reference passes used different training centers")
        samples = torch.cat(values)
        if samples.shape[0] != len(frame_ids) or not torch.isfinite(samples).all():
            raise RuntimeError("invalid training log-RMS samples for amplitude calibration")
        mean, std = samples.mean(0), samples.std(0, unbiased=False)
        model.set_reference_stats(mean, std)
        metadata = {
            "split": "train",
            "selection": "uniform_dataset_indices",
            "max_centers": max_centers,
            "indices": indices,
            "base_indices": base_indices,
            "used_indices": used_indices,
            "selected_centers": len(indices),
            "valid_centers": len(frame_ids),
            "skipped_empty_roi_centers": len(indices) - len(frame_ids),
            "frame_ids": frame_ids,
            "geometry": {
                "image_size": image_size,
                "crop_size": crop_size,
                "sampling": "full_frame" if crop_size == image_size else "center_crop",
                "flip": False,
                "photometric_gain": 1.0,
                "photometric_bias": 0.0,
            },
            "scalar_order": ["fft_fine", "rgb_fine", "fft_coarse", "rgb_coarse"],
            "log_rms_mean": mean.tolist(),
            "log_rms_std": std.tolist(),
            "amplitude_scale": model.density.amplitude_scale.cpu().tolist(),
            "amplitude_scale_floor": model.density.AMPLITUDE_SCALE_FLOOR,
            "router_mean": router_mean.tolist(),
            "router_std": router_std.tolist(),
            "router_scale": model.local.router_scale.cpu().tolist(),
            "router_scale_floor": model.local.ROUTER_SCALE_FLOOR,
            "router_reparameterization": "equivalent_input_units_before_first_optimizer_step",
            "router_statistics": "ROI_weighted_moments_equal_center_and_level_weight",
            "content_score_rms": score_rms,
            "content_score_scale": used_score_scales,
            "content_score_zero_variance_fallback": [value <= 1e-6 for value in score_rms],
            "attention_softcap": model.fusions[0].SCORE_SOFTCAP,
            "passes": ["descriptor_and_raw_score", "final_routing_scoring_amplitude"],
            "model_forward_calls": sum(forward_counts),
            "forward_calls_per_pass": forward_counts,
            "optimizer_steps": 0,
        }
        complete = True
        return metadata
    finally:
        clear_hooks()
        if not complete:
            with torch.no_grad():
                for name, value in model.local.router.named_parameters():
                    value.copy_(router_before[name])
                current_buffers = dict(model.named_buffers())
                for name, value in buffers_before.items():
                    current_buffers[name].copy_(value)
        base.augment = was_augment
        model.train(was_training)


def calibrate_background(model, train_data, device, use_prior, max_centers=16):
    """Fit and cross-check a fixed snapshot's training-only background correction.

    This is performed AFTER an epoch's parameter updates. The correction never
    participates in the content training loss, and each saved snapshot owns its
    own frozen background buffers. The same uniformly selected centers are used
    each epoch; no evaluation labels, random augmentation or optimizer are used.
    """
    if not hasattr(model, "background"):
        return None
    started = time.monotonic()
    if not isinstance(max_centers, int) or isinstance(max_centers, bool) or max_centers < 1:
        raise ValueError("max_centers must be a positive integer")
    dataset = train_data.dataset
    if not len(dataset):
        raise ValueError("cannot calibrate background from an empty training dataset")
    indices, base, base_indices, calibration_data = _calibration_centers(
        train_data, max_centers, 1, "background calibration must use the training split only"
    )
    was_training, was_augment, crop_size = model.training, base.augment, base.crop_size
    reference_roi = None
    totals = squares = absolute_totals = counts = None
    alpha_totals = alpha_squares = alpha_errors = None
    cached_errors, cached_alphas, cached_background, cached_foreground, cached_support = (
        [],
        [],
        [],
        [],
        [],
    )
    frame_ids = []
    try:
        base.augment = False
        base.crop_size = tuple(base.roi.shape)
        model.eval()
        with torch.no_grad():
            for batch in calibration_data:
                support = batch["roi"].to(device)
                target = batch["density"].to(device)
                points = batch["point_map"].to(device)
                if reference_roi is None:
                    reference_roi = support.detach().clone()
                elif support.shape != reference_roi.shape or not torch.equal(
                    support, reference_roi
                ):
                    raise ValueError(
                        "background references require the same full-frame ROI for every center"
                    )
                prediction, logits = model(
                    batch["frames"].to(device),
                    use_prior=use_prior,
                    roi=support,
                    apply_background=False,
                    return_background=True,
                )
                if prediction.shape != target.shape or target.shape != support.shape:
                    raise ValueError("background calibration prediction/target/ROI shapes differ")
                background, foreground = model.background.reference_masks(target, points, support)
                if logits.shape != background.shape:
                    raise ValueError("background calibration logits must match the 4x4 blocks")
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("non-finite background calibration logits")
                errors = model.background.block_sums(prediction * support - target)
                if not torch.isfinite(errors).all():
                    raise FloatingPointError("non-finite background calibration errors")
                selected = background.to(dtype=torch.float64)
                values = errors.to(dtype=torch.float64)
                alphas = logits.sigmoid().to(dtype=torch.float64)
                cached_errors.append(values)
                cached_alphas.append(alphas)
                cached_background.append(background)
                cached_foreground.append(foreground)
                cached_support.append(model.background.block_sums(support) > 0)
                if totals is None:
                    (
                        totals,
                        squares,
                        absolute_totals,
                        counts,
                        alpha_totals,
                        alpha_squares,
                        alpha_errors,
                    ) = (torch.zeros_like(values[0]) for _ in range(7))
                totals += (values * selected).sum(0)
                squares += (values.square() * selected).sum(0)
                absolute_totals += (values.abs() * selected).sum(0)
                counts += selected.sum(0)
                alpha_totals += (alphas * selected).sum(0)
                alpha_squares += (alphas.square() * selected).sum(0)
                alpha_errors += (alphas * values * selected).sum(0)
                frame_ids.extend(str(frame) for frame in batch["frame_id"])
        if reference_roi is None or not reference_roi.any():
            raise ValueError("no training center with ROI support for background calibration")
        divisor = counts.clamp_min(1)
        means = totals / divisor
        second_moment = squares / divisor
        variance = (second_moment - means.square()).clamp_min(0)
        mean_alpha = alpha_totals / divisor
        second_alpha = alpha_squares / divisor
        mean_alpha_error = alpha_errors / divisor
        bound = BIAS_LIMIT_MULTIPLIER * absolute_totals / divisor
        valid = (counts > 0) & (alpha_squares > 0)
        numerator_limit = bound * alpha_squares
        clipped = valid & (alpha_errors.abs() > numerator_limit)
        # Reuse the same <=16 forwards for held-out fits and full-image/FG
        # checks. No evaluation labels or additional model execution are used.
        bias, fit_metadata = fit_background_bias(
            torch.cat(cached_errors),
            torch.cat(cached_alphas),
            torch.cat(cached_background),
            torch.cat(cached_foreground),
            torch.cat(cached_support),
            bias_limit_multiplier=BIAS_LIMIT_MULTIPLIER,
            storage_dtype=model.background.bias.dtype,
        )
        model.background.set_reference(bias[0], reference_roi)
        # Report the coefficient actually serialized by the model, including its
        # dtype rounding, rather than only the double-precision optimizer result.
        stored_bias = model.background.bias[0].to(dtype=torch.float64)
        if not torch.equal(stored_bias, bias.to(dtype=torch.float64)):
            raise RuntimeError(
                "background serialized coefficients differ from checked coefficients"
            )
        legacy_bias = (-means).to(dtype=model.background.bias.dtype).to(dtype=torch.float64)

        def gated_mse(coefficient):
            return (
                second_moment
                + 2 * coefficient * mean_alpha_error
                + coefficient.square() * second_alpha
            ).clamp_min(0)

        return {
            "split": "train",
            "selection": "uniform_dataset_indices",
            "max_centers": max_centers,
            "estimator": "cross_fitted_shrunk_gated_bounded_least_squares",
            **fit_metadata,
            "bias_limit_multiplier": BIAS_LIMIT_MULTIPLIER,
            "indices": indices,
            "base_indices": base_indices,
            "frame_ids": frame_ids,
            "selected_centers": len(indices),
            "geometry": {
                "image_size": list(base.roi.shape),
                "crop_size": list(base.roi.shape),
                "sampling": "full_frame",
                "flip": False,
                "photometric_gain": 1.0,
                "photometric_bias": 0.0,
            },
            "roi_source": "training_dataset_full_frame_roi",
            "background_rule": "roi_support>0, point_mass=0, abs_target_mass<=1e-6",
            "block_sample_counts": counts[0].to(dtype=torch.int64).cpu().tolist(),
            "block_error_mean": means[0].cpu().tolist(),
            "block_error_std": variance[0].sqrt().cpu().tolist(),
            "block_alpha_mean": mean_alpha[0].cpu().tolist(),
            "block_alpha_second_moment": second_alpha[0].cpu().tolist(),
            "block_alpha_error_mean": mean_alpha_error[0].cpu().tolist(),
            "block_bias_bound_persons": bound[0].cpu().tolist(),
            "block_bias_clipped": clipped[0].cpu().tolist(),
            "block_error_mse_before": second_moment[0].cpu().tolist(),
            "block_error_mse_after": gated_mse(stored_bias)[0].cpu().tolist(),
            "block_error_mse_legacy": gated_mse(legacy_bias)[0].cpu().tolist(),
            "block_gated_error_mean": (means + stored_bias * mean_alpha)[0].cpu().tolist(),
            "block_bias_persons": stored_bias[0].cpu().tolist(),
            "unknown_blocks": int((counts == 0).sum()),
            "zero_alpha_blocks": int(((counts > 0) & (alpha_squares == 0)).sum()),
            "elapsed_seconds": time.monotonic() - started,
            "parameters_updated": False,
            "applies_during_content_training": False,
        }
    finally:
        base.crop_size = crop_size
        base.augment = was_augment
        model.train(was_training)
