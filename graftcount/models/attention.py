"""Gabor-routed regional spectral attention and amplitude-preserving RGB fusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SpectralResidualGate(nn.Module):
    """Normalized gate estimation, raw spectral values on an RGB residual path."""

    def __init__(self, width):
        super().__init__()
        hidden = max(1, width // 16)

        def channel_gate():
            return nn.Sequential(
                nn.Linear(2 * width, hidden), nn.ReLU(), nn.Linear(hidden, width), nn.Sigmoid()
            )

        self.spatial_source_gate = channel_gate()
        self.frequency_source_gate = channel_gate()
        self.scores = nn.Conv2d(2 * width, 2, 1)
        # Pretrained RGB stage features and spectral values have very
        # different scales. Equal initial logits let both source paths learn.
        nn.init.zeros_(self.scores.weight)
        nn.init.zeros_(self.scores.bias)
        # Fixed units come from training references, not from each new input.
        self.register_buffer("value_scale", torch.tensor(1.0))
        self.residual_gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, spatial, readout, chf_bias=None):
        # Normalize only the features used to estimate the gate. The original
        # readout below retains amplitude; RGB always has an identity path.
        scale = spatial.pow(2).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
        spatial_n = spatial / scale
        readout_scale = readout.pow(2).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-12).sqrt()
        readout_n = readout / readout_scale
        s, r = spatial_n.mean(dim=(-2, -1)), readout_n.mean(dim=(-2, -1))
        w_s = self.spatial_source_gate(torch.cat((s, r), dim=1))[:, :, None, None]
        w_r = self.frequency_source_gate(torch.cat((r, s), dim=1))[:, :, None, None]
        calibrated = torch.cat((spatial_n + w_r * readout_n, readout_n + w_s * spatial_n), dim=1)
        logits = self.scores(calibrated)
        if chf_bias is not None:
            if chf_bias.shape != (spatial.shape[0], 1, 1, 1):
                raise ValueError("ChF bias must have shape [batch,1,1,1]")
            logits = logits + torch.cat((torch.zeros_like(chf_bias), chf_bias), dim=1)
        frequency_gate = (logits[:, 1:] - logits[:, :1]).sigmoid()
        return spatial + self.value_scale * self.residual_gain * frequency_gate * readout


def _token_coordinates(shape, device):
    axes = [2 * ((torch.arange(size, device=device) + 0.5) / size) - 1 for size in shape]
    y, x = torch.meshgrid(*axes, indexing="ij")
    return torch.stack((x, y), dim=0)[None]


class RegionalSpectralFusion(nn.Module):
    # Softly bound the combined content/band evidence before adding geometry.
    # This is an experimental score-tail limit, not an entropy constraint.
    SCORE_SOFTCAP = 2.0

    def __init__(
        self,
        rgb_width,
        freq_width,
        local_width,
        attention_dim,
        dropout=0.1,
        prior_uniform_mix=0.05,
        center_frequency_values=False,
        local_query=True,
        regions=None,
    ):
        super().__init__()
        if not 0 < prior_uniform_mix < 1:
            raise ValueError("prior_uniform_mix must be strictly between 0 and 1")
        if not isinstance(local_query, bool):
            raise ValueError("local_query must be a boolean")
        self.local_query = local_query
        # Learned regional preference is separate from the geometric prior.
        self.region_bias = None
        if regions is not None and int(regions) > 1:
            self.region_bias = nn.Parameter(torch.zeros(int(regions)))
        self.query_rgb = nn.Conv2d(rgb_width, attention_dim, 1, bias=False)
        self.query_local = nn.Conv2d(local_width, attention_dim, 1, bias=False)
        self.key = nn.Conv2d(freq_width, attention_dim, 1, bias=False)
        self.value = nn.Conv2d(freq_width, rgb_width, 1, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))
        # Pre-softcap prior/content scale ratio. The nonlinear tail limit means
        # gamma is not the final attention-logit variance share.
        self.raw_gamma = nn.Parameter(torch.tensor(math.log(0.25 / 0.75)))
        self.raw_position_strength = nn.Parameter(torch.tensor(0.0))
        self.prior_uniform_mix = prior_uniform_mix
        self.center_frequency_values = center_frequency_values
        self.gate = SpectralResidualGate(rgb_width)
        self.dropout = nn.Dropout(dropout)
        self.content_scores = nn.Identity()
        self.register_buffer("content_scale", torch.tensor(1.0 / math.sqrt(attention_dim)))
        self.register_buffer("content_reference_set", torch.tensor(False))

    @torch.no_grad()
    def set_content_reference(self, scale):
        """Fix one raw Q/K training scale; inference never estimates it anew."""
        if bool(self.content_reference_set):
            raise ValueError("content reference is already fixed")
        scale = torch.as_tensor(
            scale, device=self.content_scale.device, dtype=self.content_scale.dtype
        )
        if scale.ndim != 0 or not torch.isfinite(scale) or scale <= 0:
            raise ValueError("content reference must be a finite positive scalar")
        self.content_scale.copy_(scale)
        self.content_reference_set.fill_(True)

    @staticmethod
    def _standardise(scores):
        """Normalize actual key differences independently for each query.

        Remove a reference first so a constant float32 prior becomes exactly
        zero even when its reduction mean would round. Clamp before sqrt for
        finite gradients at constant scores, including a single-key row.
        """
        centered = scores - scores[..., :1]
        centered = centered - centered.mean(-1, keepdim=True)
        spread = centered.square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return centered / spread

    def temperature(self):
        """Bounded score scale; this does not guarantee an entropy interval."""
        return 2.2 + 1.2 * self.logit_scale.sigmoid()

    @staticmethod
    def _channel_norm(features):
        return F.layer_norm(features.permute(0, 2, 3, 1), (features.shape[1],)).permute(0, 3, 1, 2)

    def frequency_prior(self, weights, template):
        mixture = weights.flatten(2).transpose(1, 2).float() @ template.float()
        mass = mixture.sum(-1, keepdim=True)
        uniform = torch.full_like(mixture, 1.0 / mixture.shape[-1])
        mixture = torch.where(mass > 0, mixture / mass.clamp_min(1e-12), uniform)
        return (1 - self.prior_uniform_mix) * mixture + self.prior_uniform_mix * uniform

    def position_scores(self, spatial_shape, centers, half_sizes, device):
        """Separate spatial bias: a query inside a window is never penalized.

        The full-image window covers every query. Region coordinates never
        enter spectral projection, temporal content state or Value.
        """
        xy = _token_coordinates(spatial_shape, device).flatten(2).transpose(1, 2)
        if centers is None or half_sizes is None:
            raise ValueError("regional spectra require separate centers and half-sizes")
        centers, half_sizes = centers.to(device), half_sizes.to(device)
        if (
            centers.ndim != 2
            or centers.shape[-1] != 2
            or centers.shape != half_sizes.shape
            or not torch.isfinite(centers).all()
            or not torch.isfinite(half_sizes).all()
            or not (half_sizes > 0).all()
        ):
            raise ValueError(
                "region coordinates must be finite [regions,2] with positive half-sizes"
            )
        outside = (
            (xy[:, :, None, :] - centers[None, None]).abs() - half_sizes[None, None]
        ).clamp_min(0.0)
        distance = (outside / half_sizes[None, None]).square().sum(-1)
        # Distance stays in patch half-size units: far-away patches should not
        # receive almost the same spatial preference as the containing patch.
        return -(2 * self.raw_position_strength.sigmoid()) * distance

    def region_log_prior(self, spatial_shape, centers, half_sizes, device):
        """One global route and a normalized soft distribution over local routes.

        Equal content gives the two groups equal mass at zero region bias,
        regardless of the number of local patches. Content can still change
        group/region shares in the final joint softmax.
        """
        scores = self.position_scores(spatial_shape, centers, half_sizes, device)
        if self.region_bias is not None:
            scores = scores + self.region_bias.view(1, 1, -1)
        if scores.shape[-1] == 1:
            return torch.zeros_like(scores)
        return torch.cat((scores[..., :1], scores[..., 1:].log_softmax(-1)), dim=-1)

    def attention_logits(
        self,
        raw_scores,
        prior,
        spatial_shape,
        regions,
        frequency_cells,
        region_centers=None,
        region_half_sizes=None,
    ):
        """Shared score construction for the real readout and its observer."""
        centered = raw_scores - raw_scores[..., :1]
        centered = centered - centered.mean(-1, keepdim=True)
        variance = centered.square().mean(-1, keepdim=True)
        floor = self.content_scale.square().clamp_min(1e-12)
        content = centered / torch.maximum(variance, floor).sqrt()
        weighted_prior = torch.zeros_like(content)
        if prior is not None:
            share = self.raw_gamma.sigmoid().clamp(1e-4, 1 - 1e-4)
            weighted_prior = (share / (1 - share)).sqrt() * self._standardise(prior.log())
        region_logits = torch.zeros_like(content)
        if regions > 1:
            if region_centers is None or region_centers.shape[0] != regions:
                raise ValueError("region metadata must match the spectral region axis")
            region_logits = self.region_log_prior(
                spatial_shape, region_centers, region_half_sizes, raw_scores.device
            ).repeat_interleave(frequency_cells, dim=-1)
        combined = content + weighted_prior
        bounded = self.SCORE_SOFTCAP * torch.tanh(combined / self.SCORE_SOFTCAP)
        logits = self.temperature() * bounded + region_logits
        return logits, content, weighted_prior, region_logits

    @staticmethod
    def _merge_regions(value, batch, regions):
        channels = value.shape[1]
        return value.reshape(batch, regions, channels, -1).permute(0, 2, 1, 3).flatten(2)

    def read(
        self,
        spatial,
        frequency,
        evidence,
        use_prior=True,
        *,
        region_centers=None,
        region_half_sizes=None,
    ):
        local, weights, template = evidence
        if frequency.ndim == 4:
            frequency = frequency[:, None]
        if frequency.ndim != 5 or frequency.shape[0] != spatial.shape[0]:
            raise ValueError("frequency must be [B,regions,C,FH,FW]")
        batch, regions, _, fh, fw = frequency.shape
        q_rgb = F.normalize(self.query_rgb(self._channel_norm(spatial)), dim=1, eps=1e-6)
        if self.local_query:
            q_local = F.normalize(self.query_local(self._channel_norm(local)), dim=1, eps=1e-6)
            q = F.normalize(q_rgb + q_local, dim=1, eps=1e-6)
        else:  # ablation of the Gabor query route only; the prior route stays intact
            q_local = None
            q = q_rgb
        flat = frequency.flatten(0, 1)
        key = F.normalize(self.key(self._channel_norm(flat)), dim=1, eps=1e-6)
        value = self.value(flat)
        if self.center_frequency_values:
            value = value - value.mean((-2, -1), keepdim=True)
        key = self._merge_regions(key, batch, regions)
        value = self._merge_regions(value, batch, regions)
        raw_scores = self.content_scores(
            torch.bmm(q.flatten(2).transpose(1, 2).float(), key.float())
        )
        prior = self.frequency_prior(weights, template).repeat(1, 1, regions) if use_prior else None
        logits, _, _, _ = self.attention_logits(
            raw_scores,
            prior,
            spatial.shape[-2:],
            regions,
            fh * fw,
            region_centers,
            region_half_sizes,
        )
        attention = self.dropout(logits.softmax(-1).to(value.dtype))
        return torch.bmm(value, attention.transpose(1, 2)).reshape_as(spatial)

    def forward(
        self,
        spatial,
        frequency,
        evidence,
        *,
        use_prior=True,
        return_readout=False,
        region_centers=None,
        region_half_sizes=None,
    ):
        readout = self.read(
            spatial,
            frequency,
            evidence,
            use_prior,
            region_centers=region_centers,
            region_half_sizes=region_half_sizes,
        )
        merged = self.gate(spatial, readout)
        return (merged, readout) if return_readout else merged
