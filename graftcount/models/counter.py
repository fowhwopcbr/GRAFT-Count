"""GRAFT-Count: Gabor-routed frequency and temporal crowd counting."""

import torch
from torch import nn
from torch.nn import functional as F

from .attention import RegionalSpectralFusion
from .backbone import LayerNorm, RGBFeaturePyramid
from .background import ReliabilityGatedBackgroundCorrection
from .conditioning import DensityCharacteristicConditioner
from .decoder import DensityDecoder
from .gabor import GaborRouter
from .spectrum import RegionalSpectrumEncoder
from .temporal import BidirectionalTemporalReadout

MODEL_PROTOCOL = "gabor-chf-24"


class GRAFTCount(nn.Module):
    """Input B,T,3,H,W is RGB in [0,1]. Each output grid cell represents count mass."""

    def __init__(
        self,
        widths=(96, 192, 384, 768),
        depths=(3, 3, 3, 3),
        freq_width=32,
        local_width=24,
        attention_dim=32,
        state_width=32,
        decoder_width=64,
        grids=((16, 16), (8, 8)),
        periods=(4.0, 8.0, 16.0),
        directions=4,
        dropout=0.1,
        backbone_weights=None,
        implementation=MODEL_PROTOCOL,
        prior_uniform_mix=0.05,
        center_frequency_values=False,
        chf_gate=True,
        gabor_mixing="position",
        chf_conditioning="film",
        backbone_levels=3,
        coarse_width=None,
        widen_shallow=True,
        patch_grid=(4, 4),
        patch_mode="complex",
        local_query=True,
    ):
        super().__init__()
        if implementation != MODEL_PROTOCOL:
            raise ValueError(
                f"Unsupported model implementation: {implementation!r}; "
                f"expected {MODEL_PROTOCOL!r}"
            )
        if len(grids) != 2 or any(len(g) != 2 or min(g) < 1 for g in grids):
            raise ValueError("grids must specify the two positive frequency grid shapes")
        self.grids = tuple(tuple(g) for g in grids)
        if not isinstance(chf_gate, bool):
            raise ValueError("chf_gate must be a boolean")
        self.chf_gate = chf_gate
        if gabor_mixing not in ("position", "global"):
            raise ValueError("gabor_mixing must be 'position' or 'global'")
        self.gabor_mixing = gabor_mixing
        if chf_conditioning not in ("film", "gate"):
            raise ValueError("chf_conditioning must be 'film' or 'gate'")
        self.chf_conditioning = chf_conditioning
        if backbone_levels not in (3, 4):
            raise ValueError("backbone_levels must be 3 or 4")
        if not isinstance(widen_shallow, bool):
            raise ValueError("widen_shallow must be a boolean")
        fine_width = widths[2]
        # The stride-32 level is the pretrained stage 3 when it is kept, otherwise
        # a learned stride-2 stem from the stride-16 feature.
        default_coarse = widths[3] if backbone_levels == 4 else fine_width
        coarse_width = default_coarse if coarse_width is None else int(coarse_width)
        if coarse_width < 1 or coarse_width > 4 * fine_width:
            raise ValueError("coarse_width must be positive and at most four times width[2]")
        if backbone_levels == 4 and coarse_width != widths[3]:
            raise ValueError("coarse_width must match width[3] when backbone_levels=4")
        shallow_width = fine_width if widen_shallow else widths[1]
        self.backbone_levels = backbone_levels
        self.coarse_width = coarse_width
        self.widen_shallow = widen_shallow
        if patch_grid is not None:
            if len(tuple(patch_grid)) != 2 or any(
                not isinstance(v, int) or isinstance(v, bool) or v < 1 for v in patch_grid
            ):
                raise ValueError("patch_grid must be two positive integers or None")
            patch_grid = tuple(int(v) for v in patch_grid)
        if patch_mode not in ("magnitude", "complex"):
            raise ValueError("patch_mode must be 'magnitude' or 'complex'")
        self.patch_grid = patch_grid
        if not isinstance(local_query, bool):
            raise ValueError("local_query must be a boolean")
        self.local_query = local_query
        self.patch_mode = patch_mode
        # Fixed Gabor buffers are regenerated on load; save periods, orientations and
        # token geometry with the learned weights, including shape-compatible choices.
        self.architecture = dict(
            widths=tuple(widths),
            depths=tuple(depths),
            freq_width=freq_width,
            local_width=local_width,
            attention_dim=attention_dim,
            state_width=state_width,
            decoder_width=decoder_width,
            grids=self.grids,
            periods=tuple(periods),
            directions=directions,
            dropout=dropout,
            implementation=MODEL_PROTOCOL,
            prior_uniform_mix=prior_uniform_mix,
            center_frequency_values=center_frequency_values,
            chf_gate=chf_gate,
            gabor_mixing=gabor_mixing,
            chf_conditioning=chf_conditioning,
            backbone_levels=backbone_levels,
            coarse_width=coarse_width,
            widen_shallow=widen_shallow,
            patch_grid=patch_grid,
            patch_mode=patch_mode,
            local_query=local_query,
        )
        self.rgb = RGBFeaturePyramid(widths, depths, backbone_weights, levels=backbone_levels)
        # Stride-32 context from the stride-16 feature when the backbone stops at 16.
        # A 3x3 stride-2 conv plus LN/GELU keeps the three-level decoder geometry.
        self.coarse_stem = (
            nn.Sequential(
                nn.Conv2d(fine_width, coarse_width, 3, stride=2, padding=1, bias=False),
                LayerNorm(coarse_width, eps=1e-6, data_format="channels_first"),
                nn.GELU(),
            )
            if backbone_levels < 4
            else None
        )
        # Wider stride-8 neck: detail stays at high resolution instead of being
        # carried only by the upsampled stride-16 branch.
        self.shallow_neck = (
            nn.Sequential(
                nn.Conv2d(widths[1], shallow_width, 3, padding=1, bias=False),
                LayerNorm(shallow_width, eps=1e-6, data_format="channels_first"),
                nn.GELU(),
            )
            if widen_shallow
            else None
        )
        self.frequency = RegionalSpectrumEncoder(freq_width, self.grids, patch_grid, patch_mode)
        frequency_width = self.frequency.region_width
        self.local = GaborRouter(periods, directions, local_width, gabor_mixing)
        self.rgb_temporal = nn.ModuleList(
            BidirectionalTemporalReadout(ch, state_width) for ch in (fine_width, coarse_width)
        )
        self.freq_temporal = nn.ModuleList(
            BidirectionalTemporalReadout(frequency_width, state_width) for _ in self.grids
        )
        self.fusions = nn.ModuleList(
            RegionalSpectralFusion(
                ch,
                frequency_width,
                local_width,
                attention_dim,
                dropout=dropout,
                prior_uniform_mix=prior_uniform_mix,
                center_frequency_values=center_frequency_values,
                local_query=local_query,
                regions=self.frequency.num_regions,
            )
            for ch in (fine_width, coarse_width)
        )
        self.density = DensityDecoder(
            (widths[0], shallow_width, fine_width, coarse_width), decoder_width
        )
        # Spectral density heads: also used by the optional ChF gate at inference.
        # Constructed after all inference modules to keep their initialization order.
        self.auxiliary_heads = nn.ModuleList(
            nn.Conv2d(ch, 1, 1, bias=False) for ch in (fine_width, coarse_width)
        )
        for head in self.auxiliary_heads:
            nn.init.normal_(head.weight, std=0.01)
        # Keep module construction order fixed for seeded reproducibility.
        self.chf_conditioners = (
            nn.ModuleList(
                DensityCharacteristicConditioner(stride, channels=ch, mode=chf_conditioning)
                for stride, ch in zip((16, 32), (fine_width, coarse_width))
            )
            if chf_gate
            else nn.ModuleList()
        )
        # Bounded log-sigma parameters for auxiliary/final ChF weighting.
        # Used and projected by the training engine, not by forward().
        self.loss_uncertainty = nn.Parameter(torch.zeros(2))
        self.register_buffer("reference_calibrated", torch.tensor(False))
        # A local CPU RNG stream initializes the independently supervised alpha
        # head identically across ChF ablations, without advancing content RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(torch.initial_seed())
            self.background = ReliabilityGatedBackgroundCorrection(fine_width)

    @staticmethod
    def log_rms(source, roi=None):
        values = source.float().square()
        if roi is None:
            power = values.mean((1, 2, 3))
        else:
            support = F.interpolate(roi.float(), size=source.shape[-2:], mode="area")
            power = (values * support).sum((1, 2, 3)) / (
                source.shape[1] * support.sum((1, 2, 3))
            ).clamp_min(1e-12)
        return 0.5 * power.clamp_min(1e-12).log()

    @torch.no_grad()
    def set_reference_stats(self, reference, std=None):
        if bool(self.reference_calibrated):
            raise ValueError("training references are already fixed")
        reference = torch.as_tensor(
            reference, device=self.density.amplitude_reference.device, dtype=torch.float32
        )
        if reference.shape != (4,) or not torch.isfinite(reference).all():
            raise ValueError("reference must contain four finite training log-RMS means")
        std = (
            torch.ones_like(reference)
            if std is None
            else torch.as_tensor(std, device=reference.device, dtype=reference.dtype)
        )
        if std.shape != (4,) or not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError("reference std must contain four finite nonnegative values")
        ratios = []
        floor = 0.5 * reference.new_tensor(1e-12).log()
        for level in range(len(self.fusions)):
            spectral, rgb = reference[2 * level : 2 * level + 2]
            # A zero spectral reference cannot define a unit conversion.
            ratio = (rgb - spectral).exp() if spectral > floor + 1e-5 else spectral.new_tensor(1.0)
            if not torch.isfinite(ratio) or ratio <= 0:
                raise ValueError("training reference unit ratios must be finite and positive")
            ratios.append(ratio)
        self.density.amplitude_reference.copy_(reference)
        self.density.amplitude_scale.copy_(std.clamp_min(self.density.AMPLITUDE_SCALE_FLOOR))
        for fusion, ratio in zip(self.fusions, ratios):
            fusion.gate.value_scale.copy_(ratio)
        self.reference_calibrated.fill_(True)

    def _decode(
        self,
        center_images,
        shallow,
        spatial_sequences,
        frequency_sequences,
        use_prior,
        return_aux,
        roi,
        return_background=False,
        apply_background=True,
    ):
        if self.coarse_stem is not None:
            fine_sequence = spatial_sequences[0]
            batch, steps, _, height, width = fine_sequence.shape
            # Per-frame spatial stem; the temporal read below still sees T frames.
            coarse_sequence = self.coarse_stem(fine_sequence.flatten(0, 1)).reshape(
                batch, steps, self.coarse_width, height // 2, width // 2
            )
            levels = (fine_sequence, coarse_sequence)
        else:
            levels = spatial_sequences[-2], spatial_sequences[-1]
        if self.shallow_neck is not None:
            shallow = self.shallow_neck(shallow)
        local = self.local(center_images, [level.shape[-2:] for level in levels], self.grids)
        fused, auxiliary, evidence = [], [], []
        for level, fusion in enumerate(self.fusions):
            rgb_center = self.rgb_temporal[level](levels[level])
            sequence = frequency_sequences[level]
            b, steps, _, fh, fw = sequence.shape
            regions, channels = self.frequency.num_regions, self.frequency.region_width
            sequence = sequence.reshape(b, steps, regions, channels, fh, fw).permute(
                0, 2, 1, 3, 4, 5
            )
            fft_center = self.freq_temporal[level](
                sequence.reshape(b * regions, steps, channels, fh, fw)
            )
            fft_center = fft_center.reshape(b, regions, channels, fh, fw)
            readout = fusion.read(
                rgb_center,
                fft_center,
                local[level],
                use_prior=use_prior,
                region_centers=self.frequency.region_centers,
                region_half_sizes=self.frequency.region_half_sizes,
            )
            # ROI-weighted raw amplitudes reach a final density multiplier.
            # They are measured before FiLM and before residual gate injection.
            for source in (readout, rgb_center):
                evidence.append(self.log_rms(source, roi).reshape(-1, 1))
            # The auxiliary density is always read from the unmodulated readout, so
            # the conditioning cannot feed back into its own descriptor.
            aux = self.auxiliary_heads[level](readout) if return_aux or self.chf_gate else None
            if self.chf_gate:
                support = (
                    F.interpolate(roi, size=aux.shape[-2:], mode="area") if roi is not None else 1.0
                )
                condition = self.chf_conditioners[level](aux * support)
                if self.chf_conditioning == "film":
                    fused.append(fusion.gate(rgb_center, readout * condition))
                else:
                    fused.append(fusion.gate(rgb_center, readout, chf_bias=condition))
            else:
                fused.append(fusion.gate(rgb_center, readout))
            if return_aux:
                auxiliary.append(aux)
        density = self.density(shallow, *fused, scalars=torch.cat(evidence, dim=1))
        fine = levels[0]
        density, background_logits = self.background(
            density,
            fine[:, fine.shape[1] // 2],
            self.rgb_temporal[0].absolute_change(fine),
            roi,
            apply_correction=apply_background,
        )
        result = (density, tuple(auxiliary)) if return_aux else density
        return (result, background_logits) if return_background else result

    def forward(
        self,
        frames,
        *,
        use_prior=True,
        return_aux=False,
        roi=None,
        return_background=False,
        apply_background=True,
    ):
        if frames.ndim != 5 or frames.shape[2] != 3 or not frames.is_floating_point():
            raise ValueError("frames must be floating point RGB with shape [B,T,3,H,W]")
        batch, steps, _, height, width = frames.shape
        if steps < 1 or steps % 2 != 1:
            raise ValueError("the clip length T must be odd, with the middle frame as the target")
        if min(height, width) < 32 or height % 32 or width % 32:
            raise ValueError(
                "H and W must be multiples of 32 and at least 32 for aligned stride-8/16/32 densities"
            )
        if any(gh > height or gw > width for gh, gw in self.grids):
            raise ValueError("the configured frequency grids exceed the input image size")

        if roi is not None:
            expected = (batch, 1, height // 8, width // 8)
            if (
                tuple(roi.shape) != expected
                or not torch.isfinite(roi).all()
                or not ((roi >= 0) & (roi <= 1)).all()
            ):
                raise ValueError(f"roi must be a finite [0,1] support of shape {expected}")
            roi = roi.to(device=frames.device, dtype=frames.dtype)

        images = frames.flatten(0, 1)
        shallow, *spatial = self.rgb(images)
        spectra = self.frequency(images)
        center = steps // 2
        return self._decode(
            frames[:, center],
            shallow.reshape(batch, steps, *shallow.shape[1:])[:, center],
            [s.reshape(batch, steps, *s.shape[1:]) for s in spatial],
            [f.reshape(batch, steps, *f.shape[1:]) for f in spectra],
            use_prior,
            return_aux,
            roi,
            return_background,
            apply_background,
        )
