"""Fixed complex Gabor responses with a shared input-dependent evidence router."""

import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from .spectrum import _grid_pair


class GaborEvidence(NamedTuple):
    """Per-level local texture evidence: query feature, filter weights, template."""

    local: torch.Tensor
    weights: torch.Tensor
    template: torch.Tensor


class GaborFilter(nn.Module):
    """One DC-corrected unit-L2 complex Gabor, in separable real form."""

    def __init__(self, period, angle):
        super().__init__()
        sigma = 0.56 * period
        self.radius = math.ceil(3 * sigma)
        offsets = torch.arange(-self.radius, self.radius + 1, dtype=torch.float64)
        bell = torch.exp(-0.5 * (offsets / sigma).square())
        phase = (2 * math.pi / period) * offsets
        x_phase, y_phase = phase * math.cos(angle), phase * math.sin(angle)
        xc, xs = bell * x_phase.cos(), bell * x_phase.sin()
        yc, ys = bell * y_phase.cos(), bell * y_phase.sin()
        dc = xc.sum() * yc.sum() / bell.sum().square()
        horizontal = torch.stack((xc, xs, bell))
        real = torch.stack((yc, -ys, -dc * bell))
        imag = torch.stack((ys, yc, torch.zeros_like(bell)))
        vertical = torch.stack((real, imag))
        kernel = torch.einsum("oiy,ix->oyx", vertical, horizontal)
        vertical = vertical / kernel.norm()
        self.register_buffer("horizontal", horizontal.float()[:, None, None, :], persistent=False)
        self.register_buffer("vertical", vertical.float()[:, :, :, None], persistent=False)

        # For a zero-sum 1-D kernel, correlation equals correlation of the
        # forward pixel differences with the kernel's negative prefix sums.
        # Remove the horizontal sum at the centre tap; its contribution is
        # a single vertical kernel whose sum vanishes by the DC correction.
        horizontal_sum = horizontal.sum(dim=-1)
        vertical_remainder = torch.einsum("oiy,i->oy", vertical, horizontal_sum)
        horizontal_ac = horizontal.clone()
        horizontal_ac[:, self.radius] -= horizontal_sum
        dx_kernel = -horizontal_ac.cumsum(-1)[:, :-1]
        dy_kernel = -vertical_remainder.cumsum(-1)[:, :-1]
        # Pack the vertical remainder into a fourth channel of the same pass.
        vertical_mix = torch.cat((vertical, F.pad(dy_kernel, (0, 1))[:, None]), dim=1)
        self.register_buffer("dx_kernel", dx_kernel.float()[:, None, None, :], persistent=False)
        self.register_buffer("vertical_mix", vertical_mix.float()[:, :, :, None], persistent=False)

    def forward(self, dx, dy):
        r = self.radius
        # Replicating the original image gives zero normal differences beyond
        # its edge and replicated tangential differences along that edge.
        horizontal = F.conv2d(F.pad(dx, (r, r, 0, 0)), self.dx_kernel)
        columns = torch.cat(
            (F.pad(horizontal, (0, 0, r, r), mode="replicate"), F.pad(dy, (0, 0, r, r + 1))), dim=1
        )
        response = F.conv2d(columns, self.vertical_mix)
        return torch.linalg.vector_norm(response.float(), dim=1)

    def frequency_template(self, image_size):
        # Reconstruct the exact discrete kernel used by the separable correlations.
        # Correlation reverses the sign of frequency; symmetric power handles both
        # sides of the real-image FFT. Center translation has no effect on power.
        h, w = image_size
        components = torch.einsum(
            "oiy,ix->oyx", self.vertical.float()[..., 0], self.horizontal.float()[:, 0, 0, :]
        )
        kernel = torch.complex(components[0], components[1])
        # Periodize if a very small crop is shorter than the kernel support.
        for dim, size in enumerate((h, w)):
            if kernel.shape[dim] > size:
                shape = list(kernel.shape)
                shape[dim] = size
                indices = torch.arange(kernel.shape[dim], device=kernel.device) % size
                kernel = kernel.new_zeros(shape).index_add_(dim, indices, kernel)
        power = torch.fft.fft2(kernel, s=(h, w)).abs().square()
        reflected = power.flip((0, 1)).roll((1, 1), dims=(0, 1))
        power = 0.5 * (power + reflected)
        return torch.fft.fftshift(power / power.amax().clamp_min(1e-12))


class GaborRouter(nn.Module):
    """Local amplitudes provide both a dynamic query feature and calibrated weights."""

    ROUTER_SCALE_FLOOR = 0.01

    def __init__(self, periods, directions, local_width, mixing="position"):
        super().__init__()
        periods = tuple(periods)
        if not periods or any(not math.isfinite(p) or p <= 2 for p in periods):
            raise ValueError("Gabor periods must be finite and above 2 pixels")
        if not isinstance(directions, int) or directions < 1:
            raise ValueError("directions must be a positive integer")
        if mixing not in ("position", "global"):
            raise ValueError("mixing must be 'position' or 'global'")
        self.mixing = mixing
        self.filters = nn.ModuleList(
            GaborFilter(period, math.pi * i / directions)
            for period in periods
            for i in range(directions)
        )
        count = len(self.filters)
        # Position routing chooses filter periods/orientations at each location;
        # global routing broadcasts one vector per sample. Parameter counts match.
        self.router = (
            nn.Conv2d(count, count, 1) if mixing == "position" else nn.Linear(count, count)
        )
        self.local_mix = nn.Conv2d(count, local_width, 1, bias=False)
        self.register_buffer("router_mean", torch.zeros(count))
        self.register_buffer("router_scale", torch.ones(count))
        self.register_buffer("router_reference_set", torch.tensor(False))
        self._template_key = None
        self._template_values = None

    @torch.no_grad()
    def set_router_reference(self, mean, std):
        """Fix training descriptor units without changing the routing function.

        The 0.01 floor is one percent of a log1p-amplitude unit, preventing a
        nearly constant training channel from acquiring an excessive gain.
        Rescale the existing Parameter objects, so optimizer ownership stays
        intact. Both pyramid levels share this same reference and router.
        """
        if bool(self.router_reference_set):
            raise ValueError("router references are already fixed")
        mean = torch.as_tensor(mean, device=self.router_mean.device, dtype=self.router_mean.dtype)
        std = torch.as_tensor(std, device=self.router_scale.device, dtype=self.router_scale.dtype)
        if (
            mean.shape != self.router_mean.shape
            or std.shape != self.router_scale.shape
            or not torch.isfinite(mean).all()
            or not torch.isfinite(std).all()
            or (std < 0).any()
        ):
            raise ValueError(
                "router references must be finite channel vectors with nonnegative std"
            )
        scale = std.clamp_min(self.ROUTER_SCALE_FLOOR)
        weight = self.router.weight.reshape(len(self.filters), len(self.filters))
        # Compute the bias shift from the original weights before scaling them.
        self.router.bias.add_(weight @ mean)
        weight.mul_(scale[None, :])
        self.router_mean.copy_(mean)
        self.router_scale.copy_(scale)
        self.router_reference_set.fill_(True)

    def mixing_weights(self, amplitudes, source=None):
        """Channel mixing weights for a per-position Gabor amplitude map.

        "position" returns one softmax per location; "global" returns one
        per-sample vector broadcast over space.
        """
        if self.mixing == "position":
            descriptor = (
                torch.log1p(amplitudes) - self.router_mean[None, :, None, None]
            ) / self.router_scale[None, :, None, None]
            return self.router(descriptor).softmax(dim=1)
        features = amplitudes.mean(dim=(-2, -1)) if source is None else source
        descriptor = (torch.log1p(features) - self.router_mean[None, :]) / self.router_scale[
            None, :
        ]
        return self.router(descriptor).softmax(dim=1)[:, :, None, None]

    def _templates(self, image_size, grids, device):
        key = (tuple(image_size), grids, device)
        if key != self._template_key:
            # Non-trainable geometry, cached for the last input size. Keep tensors
            # usable during training even when the first call is in inference mode.
            with (
                torch.inference_mode(False),
                torch.no_grad(),
                torch.autocast(device.type, enabled=False),
            ):
                levels = [[] for _ in grids]
                for gabor in self.filters:
                    power = gabor.frequency_template(image_size)[None, None]
                    for grid, level in zip(grids, levels):
                        level.append(F.adaptive_avg_pool2d(power, grid).flatten())
                distributions = []
                for level in levels:
                    values = torch.stack(level)
                    mass = values.sum(dim=-1, keepdim=True)
                    distributions.append(
                        torch.where(
                            mass > 0,
                            values / mass.clamp_min(1e-12),
                            torch.full_like(values, 1.0 / values.shape[-1]),
                        )
                    )
                self._template_values = tuple(distributions)
            self._template_key = key
        return self._template_values

    def forward(self, center_image, spatial_shapes, grids):
        batch, colors, height, width = center_image.shape
        grids = tuple(_grid_pair(grid) for grid in grids)
        if len(spatial_shapes) != len(grids):
            raise ValueError("Each spatial scale requires a matching frequency grid")
        channels = center_image.reshape(batch * colors, 1, height, width)
        dx = channels[..., 1:] - channels[..., :-1]
        dy = channels[..., 1:, :] - channels[..., :-1, :]
        pooled = [[] for _ in spatial_shapes]
        means = []
        # Pool as soon as a single filter has been applied. The image-sized
        # J-channel amplitude tensor is never materialized.
        for filt in self.filters:
            amplitude = filt(dx, dy).reshape(batch, colors, height, width).mean(dim=1, keepdim=True)
            if self.mixing == "global":
                means.append(amplitude.mean(dim=(-2, -1)))
            for shape, level in zip(spatial_shapes, pooled):
                level.append(F.adaptive_avg_pool2d(amplitude, shape))
        global_source = torch.cat(means, dim=1) if self.mixing == "global" else None
        templates = self._templates((height, width), grids, center_image.device)
        result = []
        for level, template in zip(pooled, templates):
            amplitudes = torch.cat(level, dim=1)
            alpha = self.mixing_weights(amplitudes, global_source)
            # A uniform router is an identity rescaling, not attenuation by 1/J.
            weighted_amplitudes = amplitudes * (len(self.filters) * alpha)
            local = self.local_mix(weighted_amplitudes)
            # Use the same routed evidence for the query and frequency prior;
            # otherwise the router cannot learn which filter templates to favor.
            weights = weighted_amplitudes / (weighted_amplitudes.sum(dim=1, keepdim=True) + 1e-6)
            result.append(GaborEvidence(local, weights, template))
        return tuple(result)
