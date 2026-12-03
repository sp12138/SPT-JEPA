"""Candidate forward operators and appearance-mass readout from the scaling comparison."""

import torch
from torch import nn
import torch.nn.functional as F

from intrinsic_world import IntrinsicWorld
from projected_world import ProjectedWorld
from harmonic_world import HarmonicWorld
from steerable_step import SteerableWorld, LearnedFieldWorld, UnitWorld
from angular_fields import AngularWorld
from coordinates import CalibratedWorld
from region_dynamics import SurfaceWorld, EnergyWorld, SupportedEnergyWorld
from substep_world import SubstepWorld, SupportedSubstepWorld
from spatial_world import ContextWave
from slow_svreg import WorldModel


class OrderedHead(nn.Module):
    def __init__(self, dimension, width):
        super().__init__()
        self.history = nn.Linear(3 * dimension, width)
        self.integrator = nn.GRUCell(2, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(3)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dimension))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, history, action):
        a, b, c = history.unbind(-2)
        context = self.history(torch.cat((c, c - b, b - a), -1))
        hidden = context.reshape(-1, context.shape[-1])
        for command in action.reshape(-1, 5, 2).unbind(1):
            hidden = self.integrator(command, hidden)
        hidden = context + hidden.reshape(context.shape)
        for layer in self.blocks:
            hidden = hidden + layer(hidden)
        return c + self.out(hidden).float()


class OrderedWorld(ContextWave):
    def __init__(self, kernel=3, embedding=16, width=256, fields=27, temperature=0.25):
        super().__init__(kernel, embedding, width, fields, temperature)
        self.head = OrderedHead(fields * len(self.basis), width)


class MassWorld(ContextWave):
    def descriptor(self, observation):
        raw = super().descriptor(observation)
        per_field = raw.unflatten(-1, (-1, self.fields))
        mass_sqrt = per_field[..., :1, :]
        return torch.cat(
            (mass_sqrt, mass_sqrt * per_field[..., 1:, :]), dim=-2
        ).flatten(-2)


class Interaction(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
        )

    def forward(self, x):
        b, n, w = x.shape
        q, k, v = (
            self.qkv(self.pre(x))
            .reshape(b, n, 3, 4, w // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        msg = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(msg.transpose(1, 2).reshape(b, n, w))
        return x + self.mlp(x)


class FieldTransition(nn.Module):
    def __init__(self, fields, coordinates, width):
        super().__init__()
        self.fields = fields
        self.input = nn.Linear(3 * coordinates + 10, width)
        self.layers = nn.Sequential(Interaction(width), Interaction(width))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, coordinates))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, history, action):
        a, b, c = history.unbind(-2)

        def tokens(x):
            return x.reshape(-1, x.shape[-1] // self.fields, self.fields).transpose(
                1, 2
            )

        u = action.reshape(-1, 10)[:, None].expand(-1, self.fields, -1)
        x = self.input(torch.cat((tokens(c), tokens(c - b), tokens(b - a), u), -1))
        delta = self.out(self.layers(x)).transpose(1, 2).reshape(c.shape)
        return c + delta.float()


class FieldWorld(ContextWave):
    def __init__(self, kernel=3, embedding=32, width=96, fields=27, temperature=0.25):
        # Fix the visual initializer across widths. Only the shared interaction operator scales.
        super().__init__(kernel, embedding, 448, fields, temperature)
        self.head = FieldTransition(fields, len(self.basis), width)


class MovingFrameHead(nn.Module):
    def __init__(self, core, fields):
        super().__init__()
        self.core = core
        self.fields = fields

    def basis(self, last):
        measures = last.unflatten(-1, (-1, self.fields))
        real, imag = measures[..., 1:3, :], measures[..., 5:7, :]
        # Weight directional evidence by its own spatial concentration. A common
        # translation rotates each of these two sums by the corresponding phase.
        energy = real.square() + imag.square()
        real = (real * energy).sum(-1)
        imag = (imag * energy).sum(-1)
        norm = (real.square() + imag.square()).clamp_min(1e-16).sqrt()
        c = torch.where(norm > 1e-8, real / norm, 1.0)
        s = torch.where(norm > 1e-8, imag / norm, 0.0)
        x, y = c.unbind(-1)
        u, v = s.unbind(-1)
        cosine = torch.stack((x, y, x * y - u * v, x * y + u * v), -1)
        sine = torch.stack((u, v, u * y + x * v, u * y - x * v), -1)
        return cosine.unsqueeze(-1), sine.unsqueeze(-1)

    def rotate(self, z, c, s):
        v = z.unflatten(-1, (-1, self.fields))
        real, imag = v[..., 1:5, :], v[..., 5:9, :]
        return torch.cat(
            (v[..., :1, :], real * c - imag * s, real * s + imag * c, v[..., 9:, :]),
            dim=-2,
        ).flatten(-2)

    def forward(self, history, action):
        last = history[..., -1, :]
        c, s = self.basis(last)
        relative = self.rotate(history, c.unsqueeze(-3), -s.unsqueeze(-3))
        displacement = self.core(relative, action) - relative[..., -1, :]
        return last + self.rotate(displacement, c, s)


class MovingFrameWorld(MassWorld):
    def __init__(self, kernel=3, embedding=32, width=448, fields=27, temperature=0.25):
        # Identical visual initializer across the three dynamics widths.
        super().__init__(kernel, embedding, 448, fields, temperature)
        core = type(self.head)(len(self.basis) * fields, width, 10)
        self.head = MovingFrameHead(core, fields)


class JointWorld(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def tokens(self, images):
        return torch.cat([m.tokens(images) for m in self.members], dim=-1)

    def simulate(self, history, actions):
        chunks = history.chunk(len(self.members), dim=-1)
        return torch.cat(
            [m.simulate(h, actions) for m, h in zip(self.members, chunks)], dim=-1
        )




MODEL_TYPES = {
    "coordinates.CalibratedWorld": CalibratedWorld,
    "harmonic.HarmonicWorld": HarmonicWorld,
    "angular.World": AngularWorld,
    "units.World": UnitWorld,
    "learned.World": LearnedFieldWorld,
    "steer.World": SteerableWorld,
    "support.Energy": SupportedEnergyWorld,
    "support.Sub": SupportedSubstepWorld,
    "substep.SubstepWorld": SubstepWorld,
    "probe.SurfaceWorld": SurfaceWorld,
    "energy.EnergyWorld": EnergyWorld,
    "projected.World": ProjectedWorld,
    "intrinsic.World": IntrinsicWorld,
    "moving_frame.MovingFrameWorld": MovingFrameWorld,
    "context_wave.ContextWave": ContextWave,
    "world_model.WorldModel": WorldModel,
    "ordered_model.OrderedWorld": OrderedWorld,
    "mass_world.MassWorld": MassWorld,
    "field_dynamics.FieldWorld": FieldWorld,
}
FAMILY_TARGETS = {
    "moving": "moving_frame.MovingFrameWorld",
    "": "context_wave.ContextWave",
    "prefix": "context_wave.ContextWave",
    "ordered": "ordered_model.OrderedWorld",
    "mass": "mass_world.MassWorld",
    "field": "field_dynamics.FieldWorld",
}
SIZES = {"s": (16, 256), "m": (32, 448), "l": (64, 768)}
FIELD_WIDTHS = {"s": 48, "m": 96, "l": 192}
