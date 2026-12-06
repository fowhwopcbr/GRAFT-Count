"""CCINet decoder modules with the two-scale innovation interface.

Source: local CCINet-main/model/model.py, lines 216–220 (upsample1_f),
228–232 (upsample2_f), and 240–260 (fusion, density_head and initialization).
LayerNorm is the identical class copied with CCINet's ConvNeXt.

The default widths and decoder_width=64 preserve the source channel dimensions.
Coarse/fine addition matches sample RMS, and the shallow branch is normalized
before concatenation. A bias-free final head and a calibrated density multiplier
preserve the current experimental protocol.
"""

import torch
from torch import nn
from torch.nn import functional as F

from .backbone import LayerNorm


class DensityDecoder(nn.Module):
    # One unit is at least 0.1 log-RMS (~10.5% multiplicative amplitude).
    # Do not amplify near-constant initialization references without a bound.
    AMPLITUDE_SCALE_FLOOR = 0.1

    def __init__(self, widths, decoder_width=64):
        super().__init__()
        if decoder_width < 1:
            raise ValueError("decoder_width must be positive")
        dims = widths
        self.upsample1_f = nn.Sequential(
            nn.ConvTranspose2d(dims[3], dims[2], kernel_size=2, stride=2),
            LayerNorm(dims[2], eps=1e-6, data_format="channels_first"),
            nn.GELU(),
        )
        self.upsample2_f = nn.Sequential(
            nn.ConvTranspose2d(dims[2], dims[1], kernel_size=2, stride=2),
            LayerNorm(dims[1], eps=1e-6, data_format="channels_first"),
            nn.GELU(),
        )
        self.fusion = nn.Sequential(
            LayerNorm(dims[1] * 2, eps=1e-6, data_format="channels_first"),
            nn.Conv2d(dims[1] * 2, decoder_width * 4, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_width * 4, decoder_width * 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(decoder_width * 2, decoder_width, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Four log-RMS inputs control a final density multiplier.
        # Zero weights give an exact gain of one.
        self.amplitude_weight = nn.Parameter(torch.zeros(4))
        self.register_buffer("amplitude_reference", torch.zeros(4))
        self.register_buffer("amplitude_scale", torch.ones(4))
        self.density_head = nn.Sequential(
            nn.Conv2d(decoder_width, max(1, decoder_width // 2), kernel_size=3, padding=1),
            nn.GELU(),
            # The output head has no additive count-density offset.
            nn.Conv2d(max(1, decoder_width // 2), 1, kernel_size=1, bias=False),
        )
        nn.init.kaiming_normal_(self.density_head[0].weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.density_head[0].bias, 0)
        nn.init.normal_(self.density_head[-1].weight, mean=0.01, std=0.005)

    @staticmethod
    def _normalise_branch(features):
        # The upsampled branches end in LayerNorm+GELU (unit scale); the stride-8
        # feature arrives raw from the backbone. Normalize it before the joint
        # fusion LayerNorm to retain information from both branches.
        return F.layer_norm(features.permute(0, 2, 3, 1), (features.shape[1],)).permute(0, 3, 1, 2)

    @staticmethod
    def _sum_with_matched_rms(first, second):
        """Keep additive fusion; match sample RMS without changing feature patterns.

        The larger source retains its original magnitude. Equal-scale sources
        are added unchanged; a zero source leaves the other source unchanged.
        No parameters, learned affine transform or extra activation are added.
        """
        first_rms = first.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
        second_rms = second.square().mean((1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
        common_rms = torch.maximum(first_rms, second_rms)
        return first * (common_rms / first_rms) + second * (common_rms / second_rms)

    def forward(self, shallow, fine, coarse, scalars=None):
        upsampled = self.upsample1_f(coarse)
        if upsampled.shape[-2:] != fine.shape[-2:]:
            upsampled = F.interpolate(
                upsampled, size=fine.shape[-2:], mode="bilinear", align_corners=False
            )
        merged = self.upsample2_f(self._sum_with_matched_rms(upsampled, fine))
        if merged.shape[-2:] != shallow.shape[-2:]:
            merged = F.interpolate(
                merged, size=shallow.shape[-2:], mode="bilinear", align_corners=False
            )
        shallow = self._normalise_branch(shallow)
        features = self.fusion(torch.cat((merged, shallow), dim=1))
        density = self.density_head(features)
        if scalars is not None:
            gain = self.amplitude_gain(scalars)
            density = density * gain.to(density.dtype)[:, :, None, None]
        return density

    def amplitude_gain(self, scalars):
        if scalars.ndim != 2 or scalars.shape[1] != 4:
            raise ValueError("decoder scalars must be [B,4]")
        centered = (scalars.float() - self.amplitude_reference) / self.amplitude_scale
        return 2 * torch.sigmoid(centered @ self.amplitude_weight[:, None])
