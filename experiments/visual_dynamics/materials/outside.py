"""Estimate which part of a goal change remains visible after accounting for the moving actuator."""

import torch
from torch.nn import functional as F


def outside(src, dst, eye, d):
    v = len(src)
    a = F.interpolate(src.float(), (64, 64), mode="area") / 255
    b = F.interpolate(dst.float(), (64, 64), mode="area") / 255
    allim = torch.cat((src, dst))
    body = eye.body(allim).sigmoid()
    p, own, _ = eye.sensor.read(allim, d)
    body = F.interpolate(body[:, None], (64, 64), mode="bilinear", align_corners=False)[
        :, 0
    ]
    own = F.interpolate(own[:, None], (64, 64), mode="bilinear", align_corners=False)[
        :, 0
    ]
    # Physical perturbations and body occupancy are independent observations of self motion.
    mask = torch.maximum(body, own)
    mask = F.max_pool2d(mask[:, None], 5, 1, 2)[:, 0]
    free = (1 - mask[:v]) * (1 - mask[v:])
    col = (a - b).square().sum(1).sqrt()
    signal = (col - 0.045).clamp_min(0).square()
    ratio = (signal * free.square()).sum((1, 2)) / signal.sum((1, 2)).clamp_min(0.02)
    # Effective independent changed pixels. A dispersed antialiasing tail has little weight.
    mass = (signal * free.square()).sum((1, 2))
    total = signal.sum((1, 2))
    return ratio, mass, total
