"""Current-center density/count, spectral auxiliaries and final-density ChF.

The original CharacteristicFunctionLoss is reused unchanged. No neighboring prediction, temporal
regularizer, motion-prior fit or historical cache participates in training.
"""

import math
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .chf import CharacteristicFunctionLoss

FREQUENCY_SETTINGS = {"step": 15, "tik": 0.01, "sample_step": 16, "bandwidth": 0}
OBJECTIVE_SETTINGS = {
    "density": "per_center_MSE(sum)",
    "count": "SmoothL1(beta=1)/cells*3",
    # Count weight 3.0 puts the count term at parity with the density term along
    # the direction the metric reads. Ordinary MSE sums over cells, so the
    # density term's gradient along that direction is 2*delta/cells; the count
    # term's is 3*H'(delta)/cells with H' <= 1, equal at delta=1.5.
    # Auxiliary supervision is opt-in; its heads still serve ChF conditioning.
    "count_weight": 3.0,
    "aux_chf_weight": 0.0,
    "frequency": FREQUENCY_SETTINGS,
    "final_chf_weight": 0.2,
    "final_chf_beta": 0.125,
    "final_frequency": {"step": 15, "tik": 0.01, "sample_step": 8, "bandwidth": 0},
    "coarse_frequency": {"step": 7, "tik": 0.01, "sample_step": 32, "bandwidth": 0},
    "supervised_center": "current_clip_center",
    "loss_uncertainty": True,
    "uncertainty_min_multiplier": 0.05,
}


def sum_pool_density(density):
    """Sum stride-8 count mass into stride-16 cells, preserving its integral."""
    if density.ndim < 4 or density.shape[-2] % 2 or density.shape[-1] % 2:
        raise ValueError("density must have even stride-8 grid dimensions")
    shape = density.shape
    pooled = F.avg_pool2d(density.reshape(-1, *shape[-3:]), 2, 2) * 4
    return pooled.reshape(*shape[:-2], shape[-2] // 2, shape[-1] // 2)


class CountingObjective(nn.Module):
    """A single current prediction and its two pre-gate spectral densities."""

    def __init__(self, settings=None):
        super().__init__()
        self.settings = deepcopy(OBJECTIVE_SETTINGS if settings is None else settings)
        if set(self.settings) != set(OBJECTIVE_SETTINGS):
            raise ValueError("objective settings must specify the current complete loss recipe")
        for key in ("density", "count", "supervised_center"):
            if self.settings[key] != OBJECTIVE_SETTINGS[key]:
                raise ValueError("unsupported objective convention: " + key)
        for key in ("count_weight", "aux_chf_weight", "final_chf_weight", "final_chf_beta"):
            value = self.settings[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("objective value must be finite and nonnegative: " + key)
        if self.settings["final_chf_beta"] == 0:
            raise ValueError("final_chf_beta must be positive")
        minimum = self.settings["uncertainty_min_multiplier"]
        if (
            not isinstance(minimum, (int, float))
            or not math.isfinite(minimum)
            or not 0 < minimum <= 1
        ):
            raise ValueError("uncertainty_min_multiplier must be in (0,1]")
        self.max_log_sigma = -0.5 * math.log(minimum)

        def make_chf(key, stride):
            cfg = self.settings[key]
            if (
                set(cfg) != {"step", "tik", "sample_step", "bandwidth"}
                or not isinstance(cfg["step"], int)
                or cfg["step"] < 1
                or not math.isfinite(cfg["tik"])
                or cfg["tik"] <= 0
                or not math.isfinite(cfg["bandwidth"])
                or cfg["bandwidth"] < 0
            ):
                raise ValueError("invalid ChF frequency settings: " + key)
            if cfg["sample_step"] != stride:
                raise ValueError(f"{key} sample_step must match the actual stride {stride}")
            return CharacteristicFunctionLoss(
                cfg["step"], cfg["tik"], cfg["sample_step"], cfg["bandwidth"]
            )

        self.chf = make_chf("frequency", 16)
        self.chf_coarse = make_chf("coarse_frequency", 32)
        self.chf_final = make_chf("final_frequency", 8)

    def _apply(self, fn):
        result = super()._apply(fn)
        for criterion in (self.chf, self.chf_coarse, self.chf_final):
            self._clear_chf_cache(criterion)
        return result

    @staticmethod
    def _clear_chf_cache(criterion):
        criterion.plane_shape = None
        criterion.real_template = None
        criterion.img_template = None

    def _prepare_chf_cache(self, criterion, prediction, target):
        # A first diagnostic call may build the author's cached constants inside
        # inference_mode. Autograd cannot save those tensors for a later backward.
        # Rebuild only that cache when the next call actually requires gradients.
        if (
            torch.is_grad_enabled()
            and not torch.is_inference_mode_enabled()
            and (prediction.requires_grad or target.requires_grad)
            and any(
                value is not None and value.is_inference()
                for value in (criterion.real_template, criterion.img_template)
            )
        ):
            self._clear_chf_cache(criterion)

    def final_chf_terms(self, prediction, target):
        # Smooth each center before averaging; smoothing a batch mean would
        # couple different samples' gradients. Reuse the author's norm unchanged.
        self._prepare_chf_cache(self.chf_final, prediction, target)
        raw = torch.stack(
            [
                self.chf_final(p.clone(), g.clone())
                for p, g in zip(prediction.split(1), target.split(1))
            ]
        )
        smoothed = F.smooth_l1_loss(
            raw, torch.zeros_like(raw), beta=self.settings["final_chf_beta"]
        )
        return raw.mean(), smoothed

    def forward(self, prediction, target, auxiliary, *, return_terms=False, uncertainty=None):
        if prediction.ndim != 4 or prediction.shape[1] != 1 or prediction.shape != target.shape:
            raise ValueError("joint loss expects matching [batch,1,H8,W8] prediction and target")
        if len(auxiliary) != 2:
            raise ValueError("both fine and coarse spectral readouts require auxiliary densities")
        for index, value in enumerate(auxiliary):
            factor = 2 ** (index + 1)
            expected = (
                prediction.shape[0],
                1,
                prediction.shape[-2] // factor,
                prediction.shape[-1] // factor,
            )
            if value.shape != expected:
                raise ValueError(f"auxiliary density {index} must have shape {expected}")
        prediction, target = prediction.float(), target.float()
        auxiliary = tuple(value.float() for value in auxiliary)
        cells = prediction.shape[-2] * prediction.shape[-1]
        density_loss = (prediction - target).square().flatten(1).sum(1).mean()
        count_delta = (prediction - target).flatten(1).sum(1)
        # Dividing the integral penalty by cell count keeps its influence along
        # the total-count direction independent of the output image size.
        count_loss = F.smooth_l1_loss(count_delta, torch.zeros_like(count_delta), beta=1.0) / cells
        # A graph-connected zero keeps first-batch gradient diagnostics valid.
        zero = prediction.sum() * 0.0
        fine = coarse = zero
        if self.settings["aux_chf_weight"] > 0:
            target16 = sum_pool_density(target)
            target32 = sum_pool_density(target16)
            self._prepare_chf_cache(self.chf, auxiliary[0], target16)
            self._prepare_chf_cache(self.chf_coarse, auxiliary[1], target32)
            # Isolate the original author's in-place 1e-20 additions.
            fine = self.chf(auxiliary[0].clone(), target16.clone())
            coarse = self.chf_coarse(auxiliary[1].clone(), target32.clone())
        aux_loss = (fine + coarse) * 0.5
        final_raw, final_chf = (
            self.final_chf_terms(prediction, target)
            if self.settings["final_chf_weight"] > 0
            else (zero, zero)
        )
        weights = {
            "density": 1.0,
            "count": self.settings["count_weight"],
            "auxiliary": self.settings["aux_chf_weight"],
            "final_chf": self.settings["final_chf_weight"],
        }
        extra = prediction.sum() * 0.0
        if self.settings["loss_uncertainty"] and uncertainty is not None:
            log_sigma = uncertainty.float()
            if log_sigma.shape != (2,):
                raise ValueError("loss uncertainty must be a two-element log-standard-deviation")
            # A constrained variant of exp(-2s)*L+s, with log standard deviation
            # s in [0, -log(minimum_multiplier)/2]. Use the SAME bounded s in the
            # multiplier and penalty; clamping just the multiplier was unbounded.
            # Project after every optimizer step, so an outward boundary gradient
            # cannot strand the parameter in a flat, clamped region.
            bounded = log_sigma.clamp(0.0, self.max_log_sigma)
            weights["auxiliary"] = weights["auxiliary"] * torch.exp(-2 * bounded[0])
            weights["final_chf"] = weights["final_chf"] * torch.exp(-2 * bounded[1])
            enabled = bounded.new_tensor(
                [self.settings["aux_chf_weight"] > 0, self.settings["final_chf_weight"] > 0]
            )
            extra = (bounded * enabled).sum()
        terms = {
            "density": density_loss,
            "count": weights["count"] * count_loss,
            "auxiliary": weights["auxiliary"] * aux_loss,
            "final_chf": weights["final_chf"] * final_chf,
        }
        total = sum(terms.values()) + extra
        if not torch.isfinite(total):
            raise FloatingPointError("non-finite joint objective")
        logs = {
            "loss_density": float(density_loss.detach()),
            "count_loss": float(count_loss.detach()),
            "aux_chf_loss": float(aux_loss.detach()),
            "aux_chf_fine": float(fine.detach()),
            "aux_chf_coarse": float(coarse.detach()),
            "final_chf_raw": float(final_raw.detach()),
            "final_chf_loss": float(final_chf.detach()),
            "final_chf_weighted": float(terms["final_chf"].detach()),
            "total_loss": float(total.detach()),
            "aux_chf_weight": float(torch.as_tensor(weights["auxiliary"]).detach()),
            "final_chf_weight": float(torch.as_tensor(weights["final_chf"]).detach()),
            "uncertainty_penalty": float(extra.detach()),
            "supervised_centers": prediction.shape[0],
        }
        for level, value in zip(("fine", "coarse"), auxiliary):
            logs["aux_count_mae_" + level] = float(
                (value.flatten(1).sum(1) - target.flatten(1).sum(1)).abs().mean().detach()
            )
        return (total, logs, terms) if return_terms else (total, logs)

    @torch.no_grad()
    def project_uncertainty_(self, uncertainty):
        """Projected optimization of the bounded log-sigma parameters."""
        if self.settings["loss_uncertainty"] and uncertainty is not None:
            uncertainty.clamp_(0.0, self.max_log_sigma)
