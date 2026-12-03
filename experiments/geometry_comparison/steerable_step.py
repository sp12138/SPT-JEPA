"""Transport measured image moments under one shared transition for each applied action."""

import math
import torch
from torch import nn
from region_dynamics import global_vec
from substep_world import Substep
from harmonic_world import HarmonicWorld
from color_support import register_support


class SteerableStep(Substep):
    def __init__(
        self, fields, anchor, context, width, mean, std, response, extent, resolution
    ):
        super().__init__(
            fields, anchor, context, width, mean, std, response, extent, resolution
        )
        self.register_buffer("orders", torch.arange(1, 4).float())

    def forward(self, history, action):
        fields = self.fields
        measured = history[..., : 8 * fields].unflatten(-1, (fields, 8))
        moments = measured[..., 2:].unflatten(-1, (3, 2))
        # A symmetric region contributes a near-zero first moment, without a fictitious heading.
        first = moments[..., 0, :] * math.sqrt(3)
        pose = torch.cat((measured[..., :2], first), -1).flatten(-2)
        proxy = torch.cat((pose, history[..., 8 * fields :]), -1)
        position, angle, context = super().forward(proxy, action, return_motion=True)
        phases = angle[..., None] * self.orders
        shape = global_vec(
            moments[..., -1, :, :, :], torch.stack((phases.cos(), phases.sin()), -1)
        )
        measured = torch.cat((position, shape.flatten(-2)), -1).flatten(-2)
        return torch.cat((measured, context), -1)


class SteerableWorld(HarmonicWorld):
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
        color_direction=None,
        color_precision=None,
        color_cutoff=None,
    ):
        super().__init__(
            colors,
            radii,
            extents,
            anchor,
            response,
            width,
            canonical,
            action_mean,
            action_std,
        )
        self.head = SteerableStep(
            self.fields,
            anchor,
            32,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            17,
        )
        if color_direction is not None:
            register_support(
                self.encoder, color_direction, color_precision, color_cutoff
            )

    def tokens(self, rgb):
        return self.encoder(rgb)

    reference = tokens

    def consequence_loss(self, frames, actions):
        b, t = frames.shape[:2]
        observed = self.tokens(frames.flatten(0, 1)).unflatten(0, (b, t))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            prediction = self.simulate(observed[:, :3], actions)
        error = (
            prediction[..., : 8 * self.fields]
            - observed[:, 3:, : 8 * self.fields].detach()
        )
        return error.square().mean(-1).add(1e-10).sqrt().mean()


class LearnedFieldWorld(SteerableWorld):
    def __init__(self, sorted_input=False, **cfg):
        super().__init__(**cfg)
        e = self.encoder
        colors = e.colors.sort(dim=-1).values if sorted_input else e.colors
        scale = e.radii.square().reciprocal()
        layer = nn.Conv2d(4, len(colors), 1)
        with torch.no_grad():
            layer.weight.copy_(
                torch.cat((2 * colors, -torch.ones_like(scale[:, None])), 1)[
                    :, :, None, None
                ]
                * scale[:, None, None, None]
            )
            layer.bias.copy_(1 - colors.square().sum(-1) * scale)
        e.field_logits = layer
        e.sorted_input = sorted_input
        del e.colors, e.radii, e.templates, e.basis, e.axis


class InObservedUnits(SteerableStep):
    """Apply the same movement law in the observed reference region's own length units."""

    def forward(self, history, action):
        f = self.fields
        units = history[..., -1, -1:]
        body = history[..., : 8 * f].unflatten(-1, (f, 8))
        origin = body[..., -1, self.anchor, :2]
        position = (body[..., :2] - origin[..., None, None, :]) / units[
            ..., None, None, :
        ]
        moment = body[..., 2:] / units[..., None, None, :]
        observed = torch.cat((position, moment), -1).flatten(-2)
        h = torch.cat((observed, history[..., 8 * f : -1]), -1)
        command = action.unflatten(-1, (5, 2))
        scaled = (
            (command * self.std + self.mean) / units[..., None, :] - self.mean
        ) / self.std
        pred = super().forward(h, scaled.flatten(-2))
        body = pred[..., : 8 * f].unflatten(-1, (f, 8)) * units[..., None, :]
        z = torch.cat((body[..., :2] + origin[..., None, :], body[..., 2:]), -1)
        return torch.cat((z.flatten(-2), pred[..., 8 * f :], units), -1)


class UnitWorld(SteerableWorld):
    def __init__(self, **cfg):
        super().__init__(**cfg)
        self.encoder.observed_units = True
        self.head = InObservedUnits(
            self.fields,
            cfg["anchor"],
            32,
            cfg["width"],
            cfg["action_mean"],
            cfg["action_std"],
            cfg["response"],
            cfg["extents"][cfg["anchor"]],
            17,
        )
