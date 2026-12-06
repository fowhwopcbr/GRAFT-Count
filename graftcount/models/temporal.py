"""Shared bidirectional diagonal state dynamics, independently at every grid cell."""

import torch
from torch import nn
from torch.nn import functional as F


class BidirectionalTemporalReadout(nn.Module):
    """One independent state per grid cell, with shared dynamics in both directions."""

    def __init__(self, channels, state_width):
        super().__init__()
        self.input_map = nn.Conv2d(channels, state_width, 1, bias=False)
        self.output_map = nn.Conv2d(state_width, channels, 1, bias=False)
        self.rate_parameter = nn.Parameter(torch.zeros(state_width))

    @staticmethod
    def absolute_change(sequence):
        center = sequence.shape[1] // 2
        if sequence.shape[1] == 1:
            return torch.zeros_like(sequence[:, center])
        return (
            (sequence[:, center] - sequence[:, center - 1]).abs()
            + (sequence[:, center + 1] - sequence[:, center]).abs()
        ) * 0.5

    def forward(self, sequence):
        batch, steps, _, h, w = sequence.shape
        center = steps // 2
        drives = self.input_map(sequence.flatten(0, 1)).reshape(batch, steps, -1, h, w)
        # For continuous A = -diag(rate) and one frame per step, these are
        # exp(A) and the exact zero-order-hold input factor integral_0^1 exp(A*s) ds.
        rate = F.softplus(self.rate_parameter.float()) + 1e-5
        retain = torch.exp(-rate).to(drives.dtype).view(1, -1, 1, 1)
        input_scale = (-torch.expm1(-rate) / rate).to(drives.dtype).view(1, -1, 1, 1)
        drives = drives * input_scale
        forward_state = torch.zeros_like(drives[:, 0])
        reverse_state = torch.zeros_like(forward_state)
        for t in range(center + 1):
            forward_state = retain * forward_state + drives[:, t]
            reverse_state = retain * reverse_state + drives[:, steps - 1 - t]
        return sequence[:, center] + self.output_map((forward_state + reverse_state) * 0.5)
