"""Measure whether an appearance translates as a persistent material in its own unlabelled video."""

import torch
from torch import nn
from torch.nn import functional as F


class Coherence(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, 2),
        )

    def forward(self, z, pose, q):
        shape = torch.stack((z[:, :, 2:4].norm(dim=-1), z[:, :, 4:6].norm(dim=-1)), -1)
        x = torch.cat(
            (
                q,
                shape,
                z[:, :, 6:8],
                pose[:, None].expand(-1, z.shape[1], -1),
                (z[:, :, :2] - pose[:, None, :2]).norm(dim=-1, keepdim=True),
            ),
            -1,
        )
        return self.net(x)


def stability(x, y):
    r = (x[..., 6] + y[..., 6]) * 0.5
    # Compare scalar invariants and the residual between two independent estimates of a common rotation.
    a = x[..., 2:4]
    b = y[..., 2:4]
    c = x[..., 4:6]
    d = y[..., 4:6]
    absdiff = (a.norm(dim=-1) - b.norm(dim=-1)).abs() + (
        c.norm(dim=-1) - d.norm(dim=-1)
    ).abs()
    remain = ((x[..., 6] - y[..., 6]).abs() + absdiff) / (0.04 + r)
    occupancy = (x[..., 7] - y[..., 7]).abs() / (0.025 + x[..., 7] + y[..., 7])
    observable = torch.minimum(x[..., 7], y[..., 7]) / 0.06
    return (-2.4 * remain - 4 * occupancy).exp() * observable.clamp(0, 1)


def target(z, y, pose, q):
    x = z[:, -1, None]
    s = stability(x, y)
    d = (x[..., :2] - y[..., :2]).norm(dim=-1)
    rot = (x[..., 2:6] - y[..., 2:6]).norm(dim=-1)
    moved = ((d + 0.40 * rot) / (0.035 + 0.5 * x[..., 6])).clamp(max=2) * s
    # An action propagating a coherent appearance is evidence that it can move.
    # Unmeasured or occluded displacements do not provide such evidence.
    m = moved.amax(1).clamp(0, 1)
    return torch.stack((m, s.mean(1)), 2)


def loss(net, history, pose, q, future):
    x = history[:, -1]
    pred = net(x, pose[:, -1], q)
    y = target(history, future, pose, q)
    valid = q[:, :, 4] * (x[:, :, 7] > 0.015)
    err = F.binary_cross_entropy_with_logits(pred, y, reduction="none").mean(2)
    return (err * valid).sum(1) / valid.sum(1).clamp_min(1)
