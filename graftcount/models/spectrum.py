"""Shared full-image and regional complex Fourier content encoder."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _grid_pair(size):
    if isinstance(size, int):
        size = (size, size)
    if len(size) != 2 or any(not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in size):
        raise ValueError(f"Invalid grid size: {size}")
    return tuple(size)


class RegionalSpectrumEncoder(nn.Module):
    """Channel-concatenated regional spectra with separate spatial metadata.

    Each region has shared learned content and three explicit band-energy
    channels. Complex mode includes pooled real/imaginary coefficients as well
    as energy; signed coefficients are never the only route through pooling.
    Centers and half-sizes are separate buffers, never content channels.
    """

    def __init__(self, width, grids, patch_grid=(4, 4), patch_mode="complex"):
        super().__init__()
        if patch_mode not in ("magnitude", "complex"):
            raise ValueError("patch_mode must be 'magnitude' or 'complex'")
        self.width = width
        self.grids = tuple(_grid_pair(g) for g in grids)
        self.patch_grid = _grid_pair(patch_grid) if patch_grid is not None else None
        self.patch_mode = patch_mode
        blocks = 0 if self.patch_grid is None else math.prod(self.patch_grid)
        self.num_regions = 1 + blocks
        self.region_width = width + 3
        self.out_width = self.num_regions * self.region_width
        self.projection = nn.Conv2d(9, width, 1, bias=False)
        centers, halves = [[0.0, 0.0]], [[1.0, 1.0]]
        if self.patch_grid is not None:
            rows, columns = self.patch_grid
            for row in range(rows):
                for column in range(columns):
                    centers.append([2 * (column + 0.5) / columns - 1, 2 * (row + 0.5) / rows - 1])
                    halves.append([1 / columns, 1 / rows])
        self.register_buffer("region_centers", torch.tensor(centers), persistent=False)
        self.register_buffer("region_half_sizes", torch.tensor(halves), persistent=False)

    def _split(self, images):
        batch, channels, height, width = images.shape
        rows, columns = self.patch_grid
        if height % rows or width % columns:
            raise ValueError("input size must be divisible by the patch grid")
        dy, dx = height // rows, width // columns
        patches = images.reshape(batch, channels, rows, dy, columns, dx)
        return patches.permute(0, 2, 4, 1, 3, 5).reshape(batch, rows * columns, channels, dy, dx)

    @staticmethod
    def _fft(images):
        return torch.fft.fftshift(torch.fft.fft2(images.float(), norm="ortho"), dim=(-2, -1))

    def _pool(self, spectrum, grid, keep_phase=True):
        # Pool energy before taking a square root. Opposite signed complex
        # coefficients cannot cancel this route. The smooth epsilon gives finite
        # gradients and exactly zero energy at a black image.
        power = spectrum.real.square() + spectrum.imag.square()
        energy = (F.adaptive_avg_pool2d(power, grid) + 1e-12).sqrt() - 1e-6
        energy = torch.log1p(energy.clamp_min(0.0))
        if keep_phase:
            real = F.adaptive_avg_pool2d(spectrum.real, grid)
            imaginary = F.adaptive_avg_pool2d(spectrum.imag, grid)
        else:
            real = imaginary = torch.zeros_like(energy)
        content = torch.cat((real, imaginary, energy), dim=1)
        return torch.cat((F.gelu(self.projection(content)), energy), dim=1)

    def _encode(self, images):
        batch = images.shape[0]
        full = self._fft(images)
        patches = (
            self._fft(self._split(images).flatten(0, 1)) if self.patch_grid is not None else None
        )
        tokens = []
        for grid in self.grids:
            regions = self._pool(full, grid)[:, None]
            if patches is not None:
                patch_tokens = self._pool(patches, grid, keep_phase=self.patch_mode == "complex")
                patch_tokens = patch_tokens.reshape(
                    batch, self.num_regions - 1, self.region_width, *grid
                )
                regions = torch.cat((regions, patch_tokens), dim=1)
            tokens.append(regions.flatten(1, 2))
        return tuple(tokens)

    def split_regions(self, token):
        return token.reshape(token.shape[0], self.num_regions, self.region_width, *token.shape[-2:])

    def patch_complex(self, images):
        spectrum = self._fft(self._split(images))
        return torch.cat((spectrum.real, spectrum.imag), dim=2)

    def forward(self, images):
        height, width = images.shape[-2:]
        if any(gh > height or gw > width for gh, gw in self.grids):
            raise ValueError("Frequency grids must fit inside the input FFT grid")
        chunk = max(1, 4_194_304 // (9 * height * width))
        blocks = []
        for frames in images.split(chunk):
            if self.training and torch.is_grad_enabled() and len(images) > chunk:
                blocks.append(checkpoint(self._encode, frames, use_reentrant=False))
            else:
                blocks.append(self._encode(frames))
        return tuple(torch.cat(level, dim=0) for level in zip(*blocks))
