"""Prediction-only ChF conditioning: scalar gate bias or feature-level FiLM."""

import torch
from torch import nn


class DensityCharacteristicConditioner(nn.Module):
    """Condition the spectral readout on the ChF descriptor of its auxiliary density.

    The descriptor is the predicted-density ChF at 25 low frequencies, split into
    a count term (asinh of the DC) and a 48-d shape term normalised by the L1 mass.

    mode="gate": a bounded scalar added to the spectral residual-gate logit.
    mode="film": a per-channel multiplicative gain on the readout
                 (Perez et al., AAAI'18, https://arxiv.org/abs/1709.07871),
                 zero-initialised so the model starts unchanged.
    """

    def __init__(self, sample_step, channels=None, mode="gate", bottleneck=32):
        super().__init__()
        if mode not in ("gate", "film"):
            raise ValueError("mode must be 'gate' or 'film'")
        if mode == "film" and (not isinstance(channels, int) or channels < 1):
            raise ValueError("film mode requires a positive channel width")
        self.sample_step = sample_step
        self.mode = mode
        axis = torch.arange(-2, 3, dtype=torch.float32) * 0.01
        wy, wx = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer(
            "frequencies", torch.stack((wx.flatten(), wy.flatten()), dim=1), persistent=False
        )
        # The imaginary DC is identically zero; the real DC has its own branch.
        indices = [i for i in range(50) if i not in (12, 37)]
        self.register_buffer("shape_indices", torch.tensor(indices), persistent=False)
        if mode == "gate":
            self.count_projection = nn.Linear(1, 1, bias=False)
            self.shape_projection = nn.Linear(48, 1, bias=False)
            for projection in (self.count_projection, self.shape_projection):
                nn.init.zeros_(projection.weight)
        else:
            # Normalise the mixed descriptor (count ~4, shape ~0.3) before the MLP.
            self.norm = nn.LayerNorm(49)
            self.gain = nn.Sequential(
                nn.Linear(49, bottleneck, bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(bottleneck, channels, bias=False),
            )
            nn.init.zeros_(self.gain[-1].weight)

    def coefficients(self, density):
        if density.ndim != 4 or density.shape[1] != 1:
            raise ValueError("ChF gate expects [batch,1,height,width] count mass")
        height, width = density.shape[-2:]
        y = (
            torch.arange(height, device=density.device, dtype=torch.float32) + 0.5
        ) * self.sample_step
        x = (
            torch.arange(width, device=density.device, dtype=torch.float32) + 0.5
        ) * self.sample_step
        angle = (
            self.frequencies[:, 0, None, None] * x[None, None, :]
            + self.frequencies[:, 1, None, None] * y[None, :, None]
        )
        values = density[:, 0].float().flatten(1)
        real = values @ angle.cos().flatten(1).T
        imaginary = values @ angle.sin().flatten(1).T
        return torch.cat((real, imaginary), dim=1)

    def descriptor(self, density):
        coefficients = self.coefficients(density)
        count = coefficients[:, 12:13].asinh()
        # Signed linear densities can have a near-zero integral by cancellation.
        # L1 mass keeps spatial-shape normalization safe without discarding sign.
        mass = density.float().abs().flatten(1).sum(1, keepdim=True).clamp_min(1e-6)
        shape = coefficients.index_select(1, self.shape_indices) / mass
        return count, shape

    def forward(self, density):
        count, shape = self.descriptor(density)
        if self.mode == "gate":
            # Each branch can contribute at most half the bias; large predicted
            # counts cannot saturate the whole conditioner and erase the shape path.
            bias = 0.5 * (self.count_projection(count).tanh() + self.shape_projection(shape).tanh())
            return bias[:, :, None, None]
        descriptor = self.norm(torch.cat((count, shape), dim=1))
        gain = torch.tanh(self.gain(descriptor))
        # Keep the mean channel multiplier at one. FiLM redistributes channels;
        # the separate terminal density gain handles a sample-wide scalar scale.
        # The residual Value path retains raw amplitude, so this centering is an
        # explicit conditioning choice, not cancellation by downstream RMS.
        gain = gain - gain.mean(dim=1, keepdim=True)
        return (1.0 + gain)[:, :, None, None]
