"""Nested angular moments of an observed region, transported by a shared action law."""

import torch
from torch import nn
from torch.nn import functional as F
from color_support import align_palette, in_support, register_support
from region_dynamics import SurfaceEncoder, appearance, global_vec, local_vec
from substep_world import Substep
from spatial_world import GeneralWorld


def angular_moments(weights, xy, orders):
    mass = weights.sum(-1).clamp_min(1)
    prob = weights / mass[..., None]
    center = prob @ xy
    d = xy[None, None] - center[..., None, :]
    u, v = d.unbind(-1)
    r2 = u.square() + v.square()
    r = r2.clamp_min(1e-12).sqrt()
    extent = (prob * r2).sum(-1).clamp_min(1e-10).sqrt()
    # Centering removes the ordinary linear moment. Its radius-weighted version is informative.
    first = prob * r2
    denominator = (first * r).sum(-1).clamp_min(1e-10)
    coeff = [(first[..., None] * d).sum(-2) / denominator[..., None]]
    real, imag = u, v
    radial = r
    for _ in range(2, orders + 1):
        real, imag = real * u - imag * v, real * v + imag * u
        radial = radial * r
        denominator = (prob * radial).sum(-1).clamp_min(1e-10)
        coeff.append(
            torch.stack(((prob * real).sum(-1), (prob * imag).sum(-1)), -1)
            / denominator[..., None]
        )
    coeff = torch.stack(coeff, -2)
    power = coeff.square().sum(-1, keepdim=True)
    adjusted = coeff * power / (power + mass[..., None, None].reciprocal())
    return center, extent, adjusted


class AngularEncoder(SurfaceEncoder):
    def __init__(self, colors, radii, extents, canonical, anchor, orders, **support):
        super().__init__(
            colors,
            radii,
            torch.zeros(len(colors), 2, 2).tolist(),
            extents,
            canonical,
            32,
        )
        self.set_reference(anchor, 17)
        self.orders = orders
        orders_tensor = torch.arange(1, orders + 1).float()
        self.register_buffer(
            "scales", orders_tensor * orders_tensor.reciprocal().square().sum().sqrt()
        )
        if support:
            register_support(self, **support)

    def forward(self, rgb):
        x = appearance(rgb, self.canonical)
        supported = hasattr(self, "color_direction")
        if supported:
            x = align_palette(x, self.colors, self.radii)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            features = self.visual(2 * x - 1)
            adjust = (
                F.interpolate(
                    self.weights(features),
                    (64, 64),
                    mode="bilinear",
                    align_corners=False,
                )
                .float()
                .tanh()
            )
            scene = self.readout(features).float()
        with torch.autocast(x.device.type, enabled=False):
            dist = (x[:, None] - self.colors[None, :, :, None, None]).square().sum(2)
            weight = (
                1 - dist * adjust.exp() / self.radii.square()[None, :, None, None]
            ).clamp_min(0)
            if supported:
                weight = weight * in_support(
                    x, self.color_direction, self.color_precision, self.color_cutoff
                )
            weight = weight.flatten(2)
            center, extent, modes = angular_moments(weight, self.xy, self.orders)
            shape = modes * extent[..., None, None] / self.scales[:, None]
            first = modes[..., 0, :]
            fallback = torch.zeros_like(first)
            fallback[..., 0] = 1
            axis = torch.where(
                first.norm(dim=-1, keepdim=True) > 1e-4,
                F.normalize(first, dim=-1, eps=1e-8),
                fallback,
            )
            z = torch.cat((center, shape.flatten(-2)), -1).flatten(-2)
            return self.finish(z, scene, weight, center, axis)


class AngularStep(Substep):
    def __init__(self, fields, anchor, width, mean, std, response, extent, orders):
        super().__init__(fields, anchor, 32, width, mean, std, response, extent, 17)
        self.orders = orders
        self.register_buffer("frequency", torch.arange(1, orders + 1).float())
        self.shape_context = nn.Linear(2 * orders * fields, 32, bias=False)
        nn.init.zeros_(self.shape_context.weight)

    def forward(self, history, action):
        n = self.fields * (2 + 2 * self.orders)
        z = history[..., :n].unflatten(-1, (self.fields, 2 + 2 * self.orders))
        center = z[..., :2]
        modes = z[..., 2:].unflatten(-1, (self.orders, 2))
        first = modes[..., 0, :]
        a = first[..., self.anchor, :]
        good = a.square().sum(-1) > 1e-12
        theta = torch.atan2(
            torch.where(good, a[..., 1], 0.0), torch.where(good, a[..., 0], 1.0)
        )
        phis = theta[..., None] * self.frequency
        basis = torch.stack((phis.cos(), phis.sin()), -1)
        local_shape = local_vec(modes, basis.unsqueeze(-3)).flatten(-3)
        scene = history[..., n:]
        conditioned = torch.cat(
            (scene[..., :32] + self.shape_context(local_shape), scene[..., 32:]), -1
        )
        proxy = torch.cat((torch.cat((center, first), -1).flatten(-2), conditioned), -1)
        pos, spin, _ = super().forward(proxy, action, return_motion=True)
        angles = spin[..., None] * self.frequency
        rotor = torch.stack((angles.cos(), angles.sin()), -1)
        shape = global_vec(modes[..., -1, :, :, :], rotor)
        return torch.cat(
            (torch.cat((pos, shape.flatten(-2)), -1).flatten(-2), scene[..., -1, :]), -1
        )


class AngularWorld(GeneralWorld):
    def __init__(
        self,
        colors,
        radii,
        extents,
        anchor,
        response,
        width,
        canonical,
        action_mean,
        action_std,
        orders,
        **support,
    ):
        super().__init__()
        self.fields = len(colors)
        self.dim = self.fields * (2 + 2 * orders)
        self.encoder = AngularEncoder(
            colors, radii, extents, canonical, anchor, orders, **support
        )
        self.head = AngularStep(
            self.fields,
            anchor,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            orders,
        )
        self.observer = nn.Identity()

    def tokens(self, image):
        return self.encoder(image)

    reference = tokens

    def consequence_loss(self, frames, actions):
        batch, t = frames.shape[:2]
        z = self.tokens(frames.flatten(0, 1)).unflatten(0, (batch, t))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = self.simulate(z[:, :3], actions)
        error = pred[..., : self.dim] - z[:, 3:, : self.dim].detach()
        return error.square().mean(-1).add(1e-10).sqrt().mean()
