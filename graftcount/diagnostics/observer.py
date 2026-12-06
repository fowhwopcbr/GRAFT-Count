"""Read-only observations of the actual model forward and its gradients."""

import math

import torch
from torch.nn import functional as F


def rms(x):
    return x.float().square().mean().sqrt()


def key_std(x):
    return x.float().std(dim=-1, unbiased=False).mean()


class Observer:
    """Observe the current forward without replacing any tensor or module."""

    def __init__(self, model):
        self.model = model
        self.active = False
        self.handles = []
        self.cache, self.metrics, self.details = {}, {}, {}

        def attach(module, callback, **kwargs):
            self.handles.append(module.register_forward_hook(torch.no_grad()(callback), **kwargs))

        def before(module, callback, **kwargs):
            self.handles.append(
                module.register_forward_pre_hook(torch.no_grad()(callback), **kwargs)
            )

        def remember(name):
            def hook(module, inputs, output):
                if self.active:
                    self.cache[name] = output.detach()
                    self.put(name, output)
                    if name.endswith("spatial_position"):
                        self.put(name + ".coordinates", inputs[0])

            return hook

        def remember_input(name):
            def hook(module, inputs):
                if self.active:
                    self.cache[name] = inputs[0].detach()
                    self.put(name, inputs[0])

            return hook

        attach(model.rgb, self.rgb)
        attach(model.frequency, self.frequency)
        attach(model.local.router, self.router)
        attach(model.local, self.local)
        for index, filt in enumerate(model.local.filters):
            attach(filt, self.filter_hook(index))
        for source, modules in [("rgb", model.rgb_temporal), ("fft", model.freq_temporal)]:
            for level, module in enumerate(modules):
                attach(module, self.temporal_hook(source, level))
        for level, fusion in enumerate(model.fusions):
            prefix = "l%d" % level
            for name in ["query_rgb", "query_local", "key", "value"]:
                attach(getattr(fusion, name), remember(prefix + "." + name))
            attach(fusion.content_scores, remember(prefix + ".raw_content_scores"))
            attach(fusion.dropout, remember(prefix + ".attention"))
            before(fusion.dropout, remember_input(prefix + ".attention_probabilities"))
            attach(fusion.gate.scores, remember(prefix + ".gate_logits"))
            attach(fusion.gate.spatial_source_gate, remember(prefix + ".channel_gate_rgb"))
            attach(fusion.gate.frequency_source_gate, remember(prefix + ".channel_gate_fft"))
            before(fusion.gate, self.gate_input(level))
            # CrowdCounter calls read() and gate() directly, not fusion.forward().
            attach(fusion.gate, self.fusion_hook(level))
            attach(model.auxiliary_heads[level], remember(prefix + ".auxiliary_density"))
            before(model.auxiliary_heads[level], self.raw_readout(level))
            if model.chf_gate:
                attach(model.chf_conditioners[level], remember(prefix + ".chf_condition"))
                before(model.chf_conditioners[level], self.conditioning_input(level))
        for name in ["upsample1_f", "upsample2_f", "fusion"]:
            attach(getattr(model.density, name), remember("decoder." + name))
        if model.coarse_stem is not None:
            attach(model.coarse_stem, remember("coarse_stem"))
        if model.shallow_neck is not None:
            attach(model.shallow_neck, remember("shallow_neck"))
        attach(model.density, remember("before_background_density"))
        attach(model.density.density_head, remember("base_density"))
        before(model.density, self.decoder_input, with_kwargs=True)
        attach(model.density, self.decoder_output)
        attach(model.background, self.background_output, with_kwargs=True)

    def decoder_input(self, module, args, kwargs):
        if self.active:
            scalars = kwargs["scalars"]
            gain = module.amplitude_gain(scalars)
            self.cache["density_gain"] = gain.detach()
            self.put("amplitude_log_rms", scalars)
            centered = scalars.float() - module.amplitude_reference
            standardized = centered / module.amplitude_scale
            gain_logit = standardized @ module.amplitude_weight[:, None]
            self.put("amplitude_centered", centered)
            self.put("amplitude_standardized", standardized)
            self.put("gain_logit", gain_logit)
            self.put("density_gain", gain)
            for index, label in enumerate(("fft_fine", "rgb_fine", "fft_coarse", "rgb_coarse")):
                self.metrics["amplitude_standardized_" + label + "_mean"] = standardized[
                    :, index
                ].mean()
                self.metrics["amplitude_standardized_" + label + "_rms"] = rms(
                    standardized[:, index]
                )
            self.metrics["gain_logit_mean"] = gain_logit.mean()
            self.metrics["gain_logit_min"] = gain_logit.amin()
            self.metrics["gain_logit_max"] = gain_logit.amax()
            self.metrics["density_gain_mean"] = gain.mean()
            self.metrics["density_gain_min"] = gain.amin()
            self.metrics["density_gain_max"] = gain.amax()
            # Sigmoid within one percent of either endpoint (g ranges from 0 to 2).
            self.metrics["density_gain_saturation_fraction"] = (
                ((gain <= 0.02) | (gain >= 1.98)).float().mean()
            )

    def decoder_output(self, module, args, output):
        if self.active:
            expected = self.cache["base_density"] * self.cache["density_gain"][:, :, None, None]
            self.metrics["density_reconstruction_maxdiff"] = (output - expected).abs().amax()

    def background_output(self, module, args, kwargs, output):
        if not self.active:
            return
        before, semantic, change = args[:3]
        roi = args[3] if len(args) > 3 else kwargs.get("roi")
        support = torch.ones_like(before) if roi is None else roi.to(before)
        after, logits = output
        alpha = logits.sigmoid()
        correction = torch.zeros_like(before)
        enabled = (
            not module.training and bool(module.calibrated) and kwargs.get("apply_correction", True)
        )
        if enabled:
            reference = module.reference_roi.to(before)
            area = module.block_sums(reference)
            values = alpha * module.bias / area.clamp_min(1e-12)
            values = torch.where(area > 0, values, torch.zeros_like(values))
            overlap = torch.minimum(reference, support)
            raw_support = torch.where(
                support > 0, overlap / support.clamp_min(1e-12), torch.zeros_like(support)
            )
            correction = module.expand_blocks(values, before.shape[-2:]) * raw_support
        actual = after - before
        expected_count = (correction * support).sum((1, 2, 3))
        actual_count = (actual * support).sum((1, 2, 3))
        count_before = (before * support).sum((1, 2, 3))
        count_after = (after * support).sum((1, 2, 3))
        ungained_count = (self.cache["base_density"] * support).sum((1, 2, 3))
        gain_increment = count_before - ungained_count
        valid = module.block_sums(support) > 0
        valid_alpha = alpha[valid]
        self.cache["final_density_raw"] = after.detach()
        self.metrics.update(
            {
                "background_correction_enabled": before.new_tensor(float(enabled)),
                "background_calibrated": before.new_tensor(float(module.calibrated)),
                "background_alpha_mean": (
                    valid_alpha.mean() if valid_alpha.numel() else alpha.sum() * 0
                ),
                "background_alpha_min": (
                    valid_alpha.amin() if valid_alpha.numel() else alpha.sum() * 0
                ),
                "background_alpha_max": (
                    valid_alpha.amax() if valid_alpha.numel() else alpha.sum() * 0
                ),
                "background_bias_abs_max": module.bias.abs().amax(),
                "background_temporal_change_rms": rms(change),
                "background_count_before_mean": count_before.mean(),
                "background_count_after_mean": count_after.mean(),
                "density_gain_count_before_mean": ungained_count.mean(),
                "density_gain_count_after_mean": count_before.mean(),
                "density_gain_count_delta_mean": gain_increment.mean(),
                "density_gain_count_abs_delta_mean": gain_increment.abs().mean(),
                "background_count_correction_mean": actual_count.mean(),
                "background_count_correction_abs_mean": actual_count.abs().mean(),
                "background_negative_mass_before": ((-before).clamp_min(0) * support)
                .sum((1, 2, 3))
                .mean(),
                "background_negative_mass_after": ((-after).clamp_min(0) * support)
                .sum((1, 2, 3))
                .mean(),
                "background_reconstruction_maxdiff": (after - before - correction).abs().amax(),
                "background_count_reconstruction_maxdiff": (actual_count - expected_count)
                .abs()
                .amax(),
            }
        )
        for name, value in [
            ("before_background_density", before),
            ("final_density_raw", after),
            ("absolute_temporal_change", change),
            ("background.semantic_center", semantic),
            ("background.alpha_logits", logits),
            ("background.alpha", alpha),
            ("background.bias", module.bias),
            ("background.reference_roi", module.reference_roi),
            ("background.raw_correction", actual),
            ("background.roi_correction", actual * support),
            ("background.expected_roi_count_correction", expected_count),
            ("background.actual_roi_count_correction", actual_count),
            ("background.count_before", count_before),
            ("background.count_after", count_after),
        ]:
            self.put(name, value)

    def begin(self, frames, detail, use_prior):
        self.cache, self.metrics, self.details = {}, {}, {}
        self.keep_detail = detail
        self.use_prior = use_prior
        self.batch, self.steps = frames.shape[:2]
        self.height, self.width = frames.shape[-2:]
        self.shapes = [(self.height // 16, self.width // 16), (self.height // 32, self.width // 32)]
        self.router_level = 0
        self.active = True

    def put(self, name, tensor):
        if self.keep_detail:
            self.details[name] = tensor.detach()

    def rgb(self, module, inputs, output):
        if self.active:
            self.put(
                "rgb_shallow_center",
                output[0].reshape(self.batch, self.steps, *output[0].shape[1:])[:, self.steps // 2],
            )

    def frequency(self, module, inputs, output):
        if not self.active:
            return
        for level, token in enumerate(output):
            prefix = "l%d.fft_tokens" % level
            self.metrics[prefix + ".rms"] = rms(token)
            self.metrics[prefix + ".frequency_variance"] = (
                token.float().flatten(2).var(-1, unbiased=False).mean()
            )
            self.put(prefix, token)
            regions = module.split_regions(token)
            self.put(prefix + ".global", regions[:, 0])
            self.put(prefix + ".energy", regions[:, :, -3:])
            self.put("region_centers", module.region_centers)
            self.put("region_half_sizes", module.region_half_sizes)
            if module.patch_grid is not None:
                self.put(prefix + ".patch", regions[:, 1:])
                self.metrics[prefix + ".patch_rms"] = rms(regions[:, 1:])
        if self.keep_detail and module.patch_grid is not None:
            images = inputs[0]
            self.put("patch_raw_complex", module.patch_complex(images))

    def router(self, module, inputs, output):
        if not self.active:
            return
        alpha = output.softmax(dim=1)
        prefix = "l%d.gabor" % self.router_level
        self.router_level += 1
        shape = (1, -1, 1, 1) if inputs[0].ndim == 4 else (1, -1)
        descriptor = inputs[0] * self.model.local.router_scale.view(
            shape
        ) + self.model.local.router_mean.view(shape)
        amplitude = torch.expm1(descriptor)
        self.put(prefix + ".alpha", alpha)
        self.put(prefix + ".router_standardized", inputs[0])
        self.put(prefix + ".router_amplitude", amplitude)
        spatial = alpha.flatten(2) if alpha.ndim == 4 else alpha.unsqueeze(-1)
        self.metrics[prefix + ".alpha_spatial_std"] = spatial.std(-1, unbiased=False).mean()
        for channel in range(alpha.shape[1]):
            self.metrics[prefix + ".alpha_%02d_mean" % channel] = alpha[:, channel].mean()
            self.metrics[prefix + ".amplitude_%02d_mean" % channel] = amplitude[:, channel].mean()

    def filter_hook(self, index):
        def hook(module, inputs, output):
            if not self.active or not self.keep_detail:
                return
            amplitude = output.reshape(self.batch, 3, self.height, self.width).mean(1, keepdim=True)
            for level, shape in enumerate(self.shapes):
                self.put(
                    "l%d.gabor_amplitude_%02d" % (level, index),
                    F.adaptive_avg_pool2d(amplitude, shape),
                )
            self.put(
                "gabor_stride8_amplitude_%02d" % index,
                F.adaptive_avg_pool2d(amplitude, (self.height // 8, self.width // 8)),
            )

        return hook

    def local(self, module, inputs, output):
        if not self.active:
            return
        for level, (local, weights, template) in enumerate(output):
            prefix = "l%d" % level
            self.cache[prefix + ".local_weights"] = weights.detach()
            self.cache[prefix + ".template"] = template.detach()
            self.put(prefix + ".local_query", local)
            self.put(prefix + ".local_weights", weights)
            self.metrics[prefix + ".local_query_rms"] = rms(local)

    def temporal_hook(self, source, level):
        def hook(module, inputs, output):
            if not self.active:
                return
            sequence = inputs[0]
            center = sequence[:, sequence.shape[1] // 2]
            prefix = "l%d.temporal_%s" % (level, source)
            self.metrics[prefix + ".center_rms"] = rms(center)
            self.metrics[prefix + ".output_rms"] = rms(output)
            self.metrics[prefix + ".relative_increment"] = rms(output - center) / rms(
                center
            ).clamp_min(1e-12)
            self.put(prefix + ".sequence", sequence)
            self.put(prefix + ".output", output)

        return hook

    def gate_input(self, level):
        def hook(module, inputs):
            if self.active:
                self.cache["l%d.spatial" % level] = inputs[0].detach()
                self.cache["l%d.readout" % level] = inputs[1].detach()

        return hook

    def raw_readout(self, level):
        def hook(module, inputs):
            if self.active:
                self.cache["l%d.raw_readout" % level] = inputs[0].detach()

        return hook

    def conditioning_input(self, level):
        def hook(module, inputs):
            if self.active:
                self.put("l%d.conditioning_density_roi" % level, inputs[0])

        return hook

    def fusion_hook(self, level):
        def hook(gate_module, inputs, output):
            if not self.active:
                return
            module = self.model.fusions[level]
            p, c = "l%d" % level, self.cache
            q_rgb = F.normalize(c[p + ".query_rgb"], dim=1, eps=1e-6)
            if module.local_query:
                q_local = F.normalize(c[p + ".query_local"], dim=1, eps=1e-6)
                q = F.normalize(q_rgb + q_local, dim=1, eps=1e-6)
            else:
                q = q_rgb
            batch, regions = q.shape[0], self.model.frequency.num_regions
            k = F.normalize(c[p + ".key"], dim=1, eps=1e-6)
            v = c[p + ".value"]
            frequency_cells = k.shape[-2] * k.shape[-1]
            if module.center_frequency_values:
                v = v - v.mean(dim=(-2, -1), keepdim=True)
            k = module._merge_regions(k, batch, regions)
            v = module._merge_regions(v, batch, regions)
            # Observe the actual Q/K product. A second bmm is both expensive and
            # can disagree with autocast used by the real readout.
            raw_content = c[p + ".raw_content_scores"]
            prior = module.frequency_prior(c[p + ".local_weights"], c[p + ".template"]).repeat(
                1, 1, regions
            )
            position_logits = module.position_scores(
                q.shape[-2:],
                self.model.frequency.region_centers,
                self.model.frequency.region_half_sizes,
                q.device,
            )
            position_logits = position_logits.repeat_interleave(frequency_cells, dim=-1)
            reconstructed_logits, content, weighted_prior, region_logits = module.attention_logits(
                raw_content,
                prior if self.use_prior else None,
                q.shape[-2:],
                regions,
                frequency_cells,
                self.model.frequency.region_centers,
                self.model.frequency.region_half_sizes,
            )
            attention = c[p + ".attention"]
            probabilities = c[p + ".attention_probabilities"]
            logits = c[p + ".gate_logits"]
            if self.model.chf_gate:
                condition = c[p + ".chf_condition"]
                self.metrics[p + ".chf_condition_mean"] = condition.mean()
                self.metrics[p + ".chf_condition_min"] = condition.amin()
                self.metrics[p + ".chf_condition_max"] = condition.amax()
                if self.model.chf_conditioning == "gate":
                    logits = logits + torch.cat((torch.zeros_like(condition), condition), dim=1)
            frequency_gate = (logits[:, 1:] - logits[:, :1]).sigmoid()
            spatial, readout = c[p + ".spatial"], c[p + ".readout"]
            raw_readout = c.get(p + ".raw_readout", readout)
            fft_coefficient = module.gate.value_scale * module.gate.residual_gain * frequency_gate
            weighted_rgb = spatial
            weighted_fft = fft_coefficient * readout
            gate_coefficients = torch.cat((torch.ones_like(frequency_gate), fft_coefficient), dim=1)
            self.metrics[p + ".value_scale"] = module.gate.value_scale
            self.metrics[p + ".residual_gain"] = module.gate.residual_gain.detach()
            entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(-1) / max(
                math.log(probabilities.shape[-1]), 1e-12
            )
            # The raw spread is what collapsed (0.641 -> 0.178) when the
            # optimiser flattened the attention; report it unstandardised so a
            # collapse stays visible even though the logits are now normalised.
            self.metrics[p + ".qk_key_std"] = key_std(raw_content)
            self.metrics[p + ".prior_key_std"] = key_std(weighted_prior)
            self.metrics[p + ".prior_to_qk_std"] = key_std(weighted_prior) / key_std(
                content
            ).clamp_min(1e-12)
            self.metrics[p + ".logit_std"] = key_std(reconstructed_logits)
            self.metrics[p + ".pre_softcap_content_prior_logit_std"] = (
                key_std(content + weighted_prior) * module.temperature()
            )
            self.metrics[p + ".region_logit_std"] = key_std(region_logits)
            self.metrics[p + ".content_scale"] = module.content_scale
            self.metrics[p + ".score_softcap"] = raw_content.new_tensor(module.SCORE_SOFTCAP)
            self.metrics[p + ".content_scale_floor_fraction"] = (
                (raw_content.float().std(-1, unbiased=False) < module.content_scale).float().mean()
            )
            for label, scores in [("raw_content", raw_content), ("content", content)]:
                scores = scores.float()
                top = scores.topk(min(2, scores.shape[-1]), dim=-1).values
                self.metrics[p + "." + label + "_max"] = scores.amax()
                self.metrics[p + "." + label + "_abs_max"] = scores.abs().amax()
                self.metrics[p + "." + label + "_top2_gap_mean"] = (
                    top[..., 0] - top[..., -1]
                ).mean()
                if self.keep_detail:
                    # Full score quantiles are export-only, never a per-step sort.
                    self.metrics[p + "." + label + "_p99"] = torch.quantile(scores.flatten(), 0.99)
                    self.metrics[p + "." + label + "_abs_p99"] = torch.quantile(
                        scores.abs().flatten(), 0.99
                    )
            tail = content.abs() > 3
            energy = content.square()
            self.metrics[p + ".content_tail_gt3_fraction"] = tail.float().mean()
            self.metrics[p + ".content_tail_gt3_energy_fraction"] = (
                energy * tail
            ).sum() / energy.sum().clamp_min(1e-12)
            self.metrics[p + ".content_near_zero_fraction"] = (content.abs() < 0.1).float().mean()
            self.metrics[p + ".gamma"] = module.raw_gamma.sigmoid()
            self.metrics[p + ".attention_temperature"] = module.temperature()
            self.metrics[p + ".attention_reconstruction_maxdiff"] = (
                (probabilities - reconstructed_logits.softmax(-1).to(probabilities.dtype))
                .abs()
                .amax()
            )
            self.metrics[p + ".gate_reconstruction_maxdiff"] = (
                (output - weighted_rgb - weighted_fft).abs().amax()
            )
            self.metrics[p + ".attention_entropy_mean"] = entropy.mean()
            self.metrics[p + ".attention_top1_mean"] = probabilities.amax(-1).mean()
            region_attention = probabilities.reshape(
                batch, probabilities.shape[1], regions, frequency_cells
            ).sum(-1)
            self.put(p + ".region_attention", region_attention)
            self.put(p + ".position_logits", position_logits)
            self.put(p + ".region_log_prior", region_logits)
            self.metrics[p + ".global_region_attention_mean"] = region_attention[:, :, 0].mean()
            self.metrics[p + ".position_strength"] = 2 * module.raw_position_strength.sigmoid()
            self.metrics[p + ".value_frequency_variance"] = (
                v.float().flatten(2).var(-1, unbiased=False).mean()
            )
            self.metrics[p + ".readout_spatial_variance"] = (
                readout.float().flatten(2).var(-1, unbiased=False).mean()
            )
            for label, tensor in [
                ("spatial", spatial),
                ("raw_readout", raw_readout),
                ("readout", readout),
                ("weighted_rgb", weighted_rgb),
                ("weighted_fft", weighted_fft),
                ("fused", output),
            ]:
                self.metrics[p + "." + label + "_rms"] = rms(tensor)
                self.put(p + "." + label, tensor)
            for quantile in [0.1, 0.5, 0.9]:
                suffix = ".p%d" % round(quantile * 100)
                self.metrics[p + ".attention_entropy" + suffix] = torch.quantile(
                    entropy.float(), quantile
                )
                self.metrics[p + ".fft_gate" + suffix] = torch.quantile(
                    frequency_gate.float(), quantile
                )
            self.metrics[p + ".fft_gate_mean"] = frequency_gate.mean()
            self.metrics[p + ".weighted_fft_to_rgb_rms"] = rms(weighted_fft) / rms(
                weighted_rgb
            ).clamp_min(1e-12)
            effective_gate = rms(frequency_gate * readout) / rms(readout).clamp_min(1e-12)
            self.metrics[p + ".fft_gate_energy_effective"] = effective_gate
            self.metrics[p + ".fft_gate_energy_selection_ratio"] = (
                effective_gate / frequency_gate.mean().clamp_min(1e-12)
            )
            if self.model.chf_gate and self.model.chf_conditioning == "film":
                self.metrics[p + ".chf_film_relative_l2"] = rms(readout - raw_readout) / rms(
                    raw_readout
                ).clamp_min(1e-12)
            for name, tensor in [
                ("Q", q),
                ("K", k),
                ("V", v),
                ("qk_logits", content),
                ("gabor_prior", prior),
                ("weighted_log_prior", weighted_prior),
                ("reconstructed_logits", reconstructed_logits),
                ("attention", attention),
                ("frequency_gate", frequency_gate),
                ("gate_coefficients", gate_coefficients),
            ]:
                self.put(p + "." + name, tensor)

        return hook

    def finish(self):
        self.active = False
        names = list(self.metrics)
        numbers = torch.stack([self.metrics[k].float().reshape(()) for k in names]).cpu().tolist()
        if not all(math.isfinite(x) for x in numbers):
            raise RuntimeError("Non-finite internal diagnostic statistic")
        metrics, details = dict(zip(names, numbers)), self.details
        self.cache, self.metrics, self.details = {}, {}, {}
        return metrics, details

    def close(self):
        self.active = False
        for handle in self.handles:
            handle.remove()
