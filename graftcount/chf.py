"""Characteristic-function density distance from the project's SR reference.

Active CharacteristicFunctionLoss implementation retained with its FP32 arithmetic and cached
frequency templates. Source: local SR-main implementation.
"""

import torch
from torch import nn


class CharacteristicFunctionLoss(nn.Module):
    def __init__(self, chf_step: int, chf_tik: float, sample_step: float, bandwidth=0):
        """

        Args:
            chf_step (single integer): how many steps the c.f. span in the plane (originate in the origin and expand to
            4 directions, up, down, left, right)

            chf_tik (single value): the span of each step, the final presented domain of the c.f. is decided by step×tik

            sample_step (single value): the sampling interval of the image plane. DNN outputs corresponds to the discrete
                                        sample in the image plane.
            bandwidth (single value): the bandwidth of the Gaussian used for approximating the density map. this is the
                                      loss bandwidth.

        """
        super().__init__()
        self.chf_step = chf_step
        self.chf_tik = chf_tik
        self.sample_step = sample_step
        self.bandwidth = bandwidth

        self.plane_shape = None
        self.real_template = None
        self.img_template = None

    def make_template(self, dnn_output: torch.Tensor):
        x_axis = torch.linspace(
            self.sample_step / 2,
            dnn_output.shape[-1] * self.sample_step - self.sample_step / 2,
            dnn_output.shape[-1],
        )
        y_axis = torch.linspace(
            self.sample_step / 2,
            dnn_output.shape[-2] * self.sample_step - self.sample_step / 2,
            dnn_output.shape[-2],
        )
        sample_coordinates = torch.stack(
            [torch.repeat_interleave(x_axis, len(y_axis)), y_axis.repeat(len(x_axis))], dim=0
        ).to(dtype=dnn_output.dtype, device=dnn_output.device)

        plane = torch.cat(
            [
                torch.arange(-self.chf_step, self.chf_step)
                .unsqueeze(0)
                .expand(2 * self.chf_step, 2 * self.chf_step)
                .unsqueeze(2)
                * self.chf_tik,
                torch.arange(-self.chf_step, self.chf_step)
                .unsqueeze(1)
                .expand(2 * self.chf_step, 2 * self.chf_step)
                .unsqueeze(2)
                * self.chf_tik,
            ],
            dim=2,
        ).to(dtype=dnn_output.dtype, device=dnn_output.device)
        angle = torch.matmul(plane, sample_coordinates)
        angle_real = torch.cos(angle)
        angle_img = torch.sin(angle)

        if self.bandwidth != 0:
            scale = torch.exp(-1 / 2 * (plane * plane).sum(dim=2, keepdim=True) * self.bandwidth**2)
        else:
            scale = 1

        self.real_template = angle_real * scale
        self.img_template = angle_img * scale

    def forward(self, dnn_output: torch.Tensor, gt: torch.Tensor, epoch=0):
        if dnn_output.shape != self.plane_shape:
            self.make_template(dnn_output)
            self.plane_shape = dnn_output.shape

        if len(gt.shape) == 2:
            gt = gt[None, None, :, :]
        if len(dnn_output.shape) == 2:
            dnn_output = dnn_output[None, None, :, :]

        gt += 1e-20
        dnn_output += 1e-20

        flatten_gt = (
            gt.transpose(-1, -2)
            .contiguous()
            .view(dnn_output.shape[0], -1)
            .to(device=self.real_template.device, dtype=self.real_template.dtype)
        )
        gt_real = (self.real_template * flatten_gt[:, None, None, :]).sum(dim=3, keepdim=True)
        gt_img = (self.img_template * flatten_gt[:, None, None, :]).sum(dim=3, keepdim=True)
        chf = torch.cat([gt_real, gt_img], dim=3)

        flatten_output = dnn_output.transpose(-1, -2).contiguous().view(dnn_output.shape[0], -1)
        chf_real = (self.real_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        chf_img = (self.img_template * flatten_output[:, None, None, :]).sum(dim=3, keepdim=True)
        derived_chf = torch.cat([chf_real, chf_img], dim=3).to(dtype=chf.dtype, device=chf.device)

        loss = torch.sum(
            torch.norm((derived_chf - chf).view(chf.shape[0], -1), dim=1) * self.chf_tik
        )

        return loss / chf.shape[0]
