"""Integrate one shared visual dynamics law for each applied control in an action block."""

import torch
from torch import nn
from torch.nn import functional as F
from color_support import register_support
from region_dynamics import SurfaceWorld, local_vec, global_vec


class Substep(nn.Module):
    def __init__(
        self,
        fields,
        anchor,
        context,
        width,
        action_mean,
        action_std,
        response,
        extent,
        resolution,
    ):
        super().__init__()
        self.fields, self.anchor, self.context = fields, anchor, context
        self.scale, self.resolution = extent * 3, resolution
        self.response = nn.Parameter(torch.tensor(response))
        self.register_buffer("mean", torch.tensor(action_mean))
        self.register_buffer("std", torch.tensor(action_std))
        self.register_buffer("fractions", torch.linspace(0, 1, 3))
        self.input = nn.Linear(7 * fields + 2, width)
        self.context_projection = nn.Linear(context, width, bias=False)
        self.sample = nn.Linear(6 * fields, width, bias=False) if resolution else None
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(2)
        )
        self.output = nn.Linear(width, 3 * fields)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, history, action, return_motion=False):
        raw_steps = action.shape[-1] // 2
        fields = self.fields
        poses = history[..., : 4 * fields].unflatten(-1, (fields, 4))
        recent = poses[..., -1, :, :]
        before = poses[..., -2, :, :]
        pos, axes = recent[..., :2], recent[..., 2:]
        velocity = (pos - before[..., :2]) / raw_steps
        relative = local_vec(axes, before[..., 2:])
        # An image-symmetric region has no observable direction of rotation.
        # Mask the input before atan2 so its undefined derivative never enters learning.
        observed = relative.square().sum(-1) > 1e-12
        sine = torch.where(
            observed, relative[..., 1], torch.zeros_like(relative[..., 1])
        )
        cosine = torch.where(
            observed, relative[..., 0], torch.ones_like(relative[..., 0])
        )
        angular = torch.atan2(sine, cosine) / raw_steps
        scene = history[..., -1, 4 * fields :]
        context = self.context_projection(scene[..., : self.context])
        contour = (
            scene[..., self.context :].reshape(-1, 2, self.resolution, self.resolution)
            if self.resolution
            else None
        )
        commands = (
            action.unflatten(-1, (raw_steps, 2)) * self.std + self.mean
        ) / self.std.mean()
        if return_motion:
            total_spin = torch.zeros_like(angular)
        for u in commands.unbind(-2):
            axis = axes[..., self.anchor, :]
            fallback = torch.zeros_like(axis)
            fallback[..., 0] = 1
            ref = torch.where(
                axis.norm(dim=-1, keepdim=True) > 0.01,
                F.normalize(axis, dim=-1),
                fallback,
            )
            origin = pos[..., self.anchor : self.anchor + 1, :]
            directions = ref[..., None, :]
            features = torch.cat(
                (
                    local_vec(pos - origin, directions),
                    local_vec(axes, directions),
                    local_vec(velocity, directions),
                    angular[..., None],
                ),
                -1,
            )
            h = (
                self.input(torch.cat((features.flatten(-2), local_vec(u, ref)), -1))
                + context
            )
            free = torch.einsum("...i,kji->...kj", u, self.response).float()
            if contour is not None:
                rel_path = (pos - origin).unsqueeze(-2) + (
                    free - free[..., self.anchor : self.anchor + 1, :]
                ).unsqueeze(-2) * self.fractions[:, None]
                points = local_vec(rel_path, ref[..., None, None, :]) / self.scale
                values = F.grid_sample(
                    contour.float(),
                    points.reshape(-1, fields, 3, 2),
                    padding_mode="zeros",
                    align_corners=True,
                )
                h = h + self.sample(values.reshape(*h.shape[:-1], 6 * fields))
            for layer in self.blocks:
                h = h + layer(h)
            delta = self.output(h).float().unflatten(-1, (fields, 3))
            velocity = free + global_vec(delta[..., :2], directions)
            angular = delta[..., 2]
            if return_motion:
                total_spin = total_spin + angular
            pos = pos + velocity
            axes = global_vec(axes, torch.stack((angular.cos(), angular.sin()), -1))
        if return_motion:
            return pos, total_spin, scene
        return torch.cat((torch.cat((pos, axes), -1).flatten(-2), scene), -1)


class SubstepWorld(SurfaceWorld):
    def __init__(
        self,
        colors,
        radii,
        templates,
        extents,
        anchor,
        response,
        width=128,
        context=32,
        canonical=True,
        resolution=17,
        action_mean=(0.0, 0.0),
        action_std=(1.0, 1.0),
    ):
        super().__init__(
            colors,
            radii,
            templates,
            extents,
            anchor,
            response,
            width,
            context,
            canonical,
            resolution,
            action_mean,
            action_std,
        )
        self.head = Substep(
            self.fields,
            anchor,
            context,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            resolution,
        )


class SupportedSubstepWorld(SubstepWorld):
    def __init__(self, color_direction, color_precision, color_cutoff, **config):
        super().__init__(**config)
        register_support(self.encoder, color_direction, color_precision, color_cutoff)
