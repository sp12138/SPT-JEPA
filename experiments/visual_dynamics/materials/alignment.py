"""A material keeps its identity when its spatial support can be registered after a motion."""

import math
import torch
from torch.nn import functional as F


def occupancy(reg, images, q):
    p = reg.samples(images)
    colors = q[:, :, :3]
    bw = q[:, :, 3].clamp_min(0.001)
    dist = (
        p.square().sum(-1)[:, None]
        + colors.square().sum(-1)[:, :, None]
        - 2 * colors @ p.transpose(1, 2)
    ).clamp_min(0)
    return ((1 - dist / bw[:, :, None]).clamp_min(0) * q[:, :, 4, None]).reshape(
        -1, q.shape[1], 64, 64
    )


def register(mask, goal, z, g):
    v, k = z.shape[:2]
    dev = z.device
    angles = torch.arange(32, device=dev) * 2 * math.pi / 32
    lin = torch.linspace(-2, 2, 22, device=dev)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    xx = xx[None]
    yy = yy[None]
    cs = angles.cos()[:, None, None]
    sn = angles.sin()[:, None, None]
    grid = torch.stack((cs * xx - sn * yy, sn * xx + cs * yy), -1)

    def sample(img, center, r, field):
        pos = center.reshape(v * k, 1, 1, 2) + r.reshape(v * k, 1, 1, 1) * field
        return F.grid_sample(img.reshape(-1, 1, 64, 64), pos, align_corners=True)[:, 0]

    r = (z[:, :, 6] + g[:, :, 6]).clamp(0.025, 2) / 2
    a = sample(mask, z[:, :, :2], r, grid[:1]).flatten(1)
    b = sample(goal, g[:, :, :2], r, grid.reshape(1, 32 * 22, 22, 2)).reshape(
        v * k, 32, -1
    )
    cosine = (a[:, None] * b).sum(-1) / (
        a.square().sum(-1)[:, None] * b.square().sum(-1)
    ).clamp_min(0.005).sqrt()
    return cosine.amax(1).reshape(v, k), angles[cosine.argmax(1)].reshape(v, k)
