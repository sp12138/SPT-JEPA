"""Local inverse readout of one observed transition in a frozen visual representation."""
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from geometry import LocalGeometry, block

ROOT = Path(os.environ["SPT_WORKSPACE"]) / "runs/visual_dynamics_20261209"
STUDY = ROOT / "visual-bridge-study"


def frozen_features(parent, step):
    ck = STUDY / "models" / parent / f"step-{step}" / "weights.pt"
    data = torch.load(ck, map_location="cpu", weights_only=True)
    geometry = LocalGeometry(data["config"]["width"])
    geometry.load_state_dict(data["model"])
    return geometry.vision.trunk.cuda().eval().requires_grad_(False)


class PairReadout(nn.Module):
    def __init__(self, channels, width, rule, rank=None):
        super().__init__()
        self.rule = rule
        self.width = width if rank is None else rank
        self.projection = nn.Sequential(
            block(channels, width), nn.Conv2d(width, 24, 1), nn.Flatten(),
            nn.Linear(24 * 8 * 8, width * 4), nn.LayerNorm(width * 4), nn.SiLU(),
        )
        if rule == "integrable":
            self.potential = nn.Linear(width * 4, 4, bias=False)
        else:
            self.potential = nn.Linear(width * 4, self.width)
            self.frame = nn.Linear(width * 4, 4 * self.width)

    def encode(self, frozen):
        h = self.projection(frozen.detach())
        point = self.potential(h).float()
        if self.rule == "integrable":
            return point, None
        return point, self.frame(h).float().view(-1, 4, self.width)

    def between(self, before, after):
        u, a = before
        v, b = after
        if self.rule == "integrable":
            return v - u
        d = v - u
        if self.rule == "ordinal":
            # Compress all large displacements to a direction. No absolute-value term.
            d = torch.tanh(d) / self.width ** .5
        if self.rule in ("angular", "directed"):
            d = F.normalize(d, dim=-1, eps=1.e-4)
        if self.rule == "directed":
            # A local map is evaluated where the command is applied.
            return (a * d[:, None]).sum(-1)
        # A trapezoidal approximation to the integral of a learned differential form.
        return ((a + b) * .5 * d[:, None]).sum(-1)

    def forward(self, features):
        z, g = self.encode(features)
        u, v = z.chunk(2)
        a, b = (None, None) if g is None else g.chunk(2)
        return self.between((u, a), (v, b))
