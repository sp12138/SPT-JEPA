"""Transport observed angular moments directly, without an orientation template or angle target."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from region_dynamics import SurfaceEncoder, SurfaceStep
from region_dynamics import appearance, global_vec
from spatial_world import GeneralWorld
from region_dynamics import discover
from color_support import align_palette, in_support


def observations(weights, xy):
    prob = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
    center = prob @ xy
    offset = xy[None, None] - center[..., None, :]
    x, y = offset.unbind(-1)
    r2 = x * x + y * y
    radius2 = (prob * r2).sum(-1, keepdim=True)
    radius3 = (prob * r2 * r2.clamp_min(1e-12).sqrt()).sum(-1, keepdim=True)
    real = x * x - y * y
    imag = 2 * x * y
    rows = []
    for u, v, scale in (
        (x * r2, y * r2, radius3),
        (real, imag, radius2),
        (real * x - imag * y, real * y + imag * x, radius3),
    ):
        rows.append(
            torch.stack(((prob * u).sum(-1), (prob * v).sum(-1)), -1)
            / scale.clamp_min(1e-8)
        )
    moments = torch.stack(rows, -2)
    uncertainty = weights.sum(-1).clamp_min(1).reciprocal()
    reliable = (
        moments
        / (moments.square().sum(-1, keepdim=True) + uncertainty[..., None, None]).sqrt()
    )
    return center, reliable, radius2.clamp_min(1e-10).sqrt()


def axis_from(harmonics):
    a = harmonics[..., 0, :]
    fallback = torch.zeros_like(a)
    fallback[..., 0] = 1
    return torch.where(
        a.norm(dim=-1, keepdim=True) > 0.15, F.normalize(a, dim=-1), fallback
    )


@torch.no_grad()
def initialize_harmonics(clip, actions, mean, std, width, canonical):
    rgb = appearance(clip, canonical)
    train = rgb.mul(255).permute(0, 2, 3, 1).cpu().numpy()
    colors, radii = discover(train[0], train)
    coords = torch.linspace(-1, 1, 64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    xy = torch.stack((xx, yy), -1).flatten(0, 1)
    w = (
        (
            1
            - (rgb[:, None] - torch.tensor(colors)[None, :, :, None, None] / 255)
            .square()
            .sum(2)
            / (torch.tensor(radii)[None, :, None, None] / 255).square()
        )
        .clamp_min(0)
        .flatten(2)
    )
    center, harm, radius = observations(w, xy)
    strength = (harm[..., 0, :].square().sum(-1) * w.sum(-1)).median(0).values
    n = len(rgb) - 1
    act = torch.as_tensor(actions[: 5 * n]).reshape(n, 5, 2).sum(1) / float(std.mean())
    gram = act.T @ act
    response = torch.linalg.solve(
        gram + torch.eye(2) * gram.trace().clamp_min(1e-8) * 1e-4,
        act.T @ (center[1:] - center[:-1]).flatten(1),
    ).T
    return dict(
        colors=colors,
        radii=radii,
        extents=radius.squeeze(-1).median(0).values.tolist(),
        anchor=int(strength.argmax()),
        response=response.reshape(-1, 2, 2).tolist(),
        width=width,
        canonical=canonical,
        action_mean=mean.tolist(),
        action_std=std.tolist(),
    )


class HarmonicEncoder(SurfaceEncoder):
    def forward(self, rgb):
        x = appearance(rgb, self.canonical)
        supported = hasattr(self, "color_direction")
        if supported:
            x = align_palette(x, self.colors, self.radii)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            hidden = self.visual(2 * x - 1)
            adjustment = F.interpolate(
                self.weights(hidden), (64, 64), mode="bilinear", align_corners=False
            ).float()
            delta = adjustment.tanh()
            context = self.readout(hidden).float()
        with torch.autocast(x.device.type, enabled=False):
            if hasattr(self, "field_logits"):
                # Spatial and appearance features have unrestricted coefficients during joint training.
                colors = x if not self.sorted_input else x.sort(dim=1).values
                features = torch.cat((colors, colors.square().sum(1, keepdim=True)), 1)
                logits = self.field_logits(features) + adjustment
                w = F.softplus(4 * logits).div(4).flatten(2)
            else:
                dist = (
                    (x[:, None] - self.colors[None, :, :, None, None]).square().sum(2)
                )
                w = (
                    (1 - dist * delta.exp() / self.radii.square()[None, :, None, None])
                    .clamp_min(0)
                    .flatten(2)
                )
                if supported:
                    w = w * in_support(
                        x, self.color_direction, self.color_precision, self.color_cutoff
                    ).flatten(2)
            center, harmonics, radius = observations(w, self.xy)
            axis = axis_from(harmonics)
            freq = (
                x.new_tensor([1, 2, 3]).reshape(1, 1, 3, 1)
                if not x.is_cuda
                else self.frequencies
            )
            units = getattr(self, "observed_units", False)
            extent = radius.clamp_min(1 / 63) if units else self.extent[None, :, None]
            shape = harmonics * extent[..., None] / (math.sqrt(3) * freq)
            z = torch.cat((center, shape.flatten(-2)), -1).flatten(-2)
            if units:
                ratio = extent[:, self.anchor, :] / self.extent[self.anchor]
                return torch.cat(
                    (self.finish(z, context, w, center, axis, ratio), ratio), -1
                )
            return self.finish(z, context, w, center, axis)


class HarmonicStep(SurfaceStep):
    def components(self, h, u):
        f = self.fields
        z = h[..., : 8 * f].unflatten(-1, (f, 8))
        center = z[..., :2]
        shape = z[..., 2:].unflatten(-1, (3, 2))
        angles = axis_from(shape * self.normalization)
        proxy = torch.cat((center, angles * self.extents[..., None]), -1).flatten(-2)
        proxy = torch.cat((proxy, h[..., 8 * f : -1]), -1)
        free, moved, scene, hidden = self.hypotheses(proxy, u)
        fxy = free.unflatten(-1, (f, 4))[..., :2]
        mxy = moved.unflatten(-1, (f, 4))[..., :2]
        phi = (
            self.output(hidden).float().unflatten(-1, (f, 3))[..., 2, None] * self.freq
        )
        rot = torch.stack((phi.cos(), phi.sin()), -1)
        observed = shape[..., -1, :, :, :]
        a = torch.cat((fxy, observed.flatten(-2)), -1).flatten(-2)
        b = torch.cat((mxy, global_vec(observed, rot).flatten(-2)), -1).flatten(-2)
        return a, b, self.event(hidden).float().sigmoid(), scene

    def expectation(self, h, a, b, p, scene):
        spread = (
            (
                h[..., -1, -1:].square()
                + p * (1 - p) * (b - a).square().sum(-1, keepdim=True)
            )
            .clamp_min(1e-12)
            .sqrt()
        )
        return torch.cat((a + p * (b - a), scene, spread), -1)

    def forward(self, h, u):
        return self.expectation(h, *self.components(h, u))


class HarmonicWorld(GeneralWorld):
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
    ):
        super().__init__()
        self.fields = len(colors)
        ctx = 32
        # The base encoder supplies patch features and a contour sampler. Its angle templates are unused.
        self.encoder = HarmonicEncoder(
            colors,
            radii,
            torch.zeros(self.fields, 2, 2).tolist(),
            extents,
            canonical,
            ctx,
        )
        self.encoder.set_reference(anchor, 17)
        self.encoder.register_buffer(
            "frequencies", torch.arange(1, 4).float().reshape(1, 1, 3, 1)
        )
        self.head = HarmonicStep(
            self.fields,
            anchor,
            ctx,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            17,
        )
        self.head.event = nn.Linear(width, 1)
        nn.init.zeros_(self.head.event.weight)
        nn.init.zeros_(self.head.event.bias)
        self.head.register_buffer("extents", torch.tensor(extents))
        self.head.register_buffer("freq", torch.arange(1, 4).float())
        self.head.register_buffer(
            "normalization",
            math.sqrt(3) * self.head.freq[:, None] / self.head.extents[:, None, None],
        )
        self.observer = nn.Identity()

    def tokens(self, rgb):
        z = self.encoder(rgb)
        return torch.cat((z, torch.zeros_like(z[..., :1])), -1)

    reference = tokens

    def energy_loss(self, x, actions, indices=None):
        batch, t = x.shape[:2]
        z = self.tokens(x.flatten(0, 1)).unflatten(0, (batch, t))
        h = z[:, :3]
        losses = []
        for j, action in enumerate(actions.unbind(1)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b, p, scene = self.head.components(h, action)
            y = z[:, 3 + j, : 8 * self.fields].detach()
            losses.append(
                (
                    (1 - p) * (a - y).norm(dim=-1, keepdim=True)
                    + p * (b - y).norm(dim=-1, keepdim=True)
                    - p * (1 - p) * (b - a).norm(dim=-1, keepdim=True)
                )
                / math.sqrt(8 * self.fields)
            )
            next_z = self.head.expectation(h, a, b, p, scene)
            h = torch.cat((h[:, 1:], next_z[:, None]), 1)
        return torch.stack(losses).mean()
