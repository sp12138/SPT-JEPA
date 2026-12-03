"""Reject color directions outside the measured support of a region's calibration evidence."""

import torch
from torch.nn import functional as F
from itertools import permutations


def direction(rgb):
    return F.normalize(-rgb.clamp_min(1 / 255).log(), dim=-1, eps=1e-7)


@torch.no_grad()
def calibrate_support(config, canonical_clip):
    x = canonical_clip.permute(0, 2, 3, 1).reshape(-1, 3)
    colors = torch.tensor(config["colors"]) / 255
    radii = torch.tensor(config["radii"]) / 255
    w = (1 - (x[:, None] - colors).square().sum(-1) / radii.square()).clamp_min(0)
    evidence = w.square()
    evidence = evidence / evidence.sum(0, keepdim=True).clamp_min(1)
    u = direction(x)
    center = evidence.T @ u
    v = u[:, None] - center
    cov = torch.einsum("nk,nki,nkj->kij", evidence, v, v) + torch.eye(3)[None] / (
        12 * 255**2
    )
    prec = torch.linalg.inv(cov)
    d = (torch.einsum("nki,kij->nkj", v, prec) * v).sum(-1)
    out = []
    for k in range(w.shape[1]):
        order = d[:, k].argsort()
        cumulative = w[order, k].cumsum(0)
        index = torch.searchsorted(cumulative.contiguous(), 0.99 * cumulative[-1])
        out.append(d[order[index], k])
    return dict(
        color_direction=center.tolist(),
        color_precision=prec.tolist(),
        color_cutoff=torch.stack(out).tolist(),
    )


def in_support(x, center, prec, cutoff):
    b, _, h, w = x.shape
    u = direction(x.permute(0, 2, 3, 1).reshape(b, h * w, 3))
    v = u[:, None] - center[None, :, None]
    d = (torch.einsum("bkni,kij->bknj", v, prec) * v).sum(-1)
    return (d <= cutoff[None, :, None]).reshape(b, len(center), h, w)


CHANNEL_ORDERS = tuple(permutations(range(3)))


def align_palette(x, colors, radii):
    """Choose a coordinate system for this image by matching its colors to the observed training palette."""
    # Scoring is serial over the six elements to keep the peak tensor to B x regions x pixels.
    with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
        pixels = x.permute(0, 2, 3, 1).flatten(1, 2).contiguous()
        cost = []
        norm = pixels.square().sum(-1, keepdim=True)
        target_norm = colors.square().sum(-1)
        for order in CHANNEL_ORDERS:
            target = colors[:, order]
            distances = (
                norm + target_norm - 2 * torch.matmul(pixels, target.T)
            ).clamp_min(0)
            cost.append((distances.amin(dim=1) / radii.square()).mean(dim=-1))
        best = torch.stack(cost, -1).argmin(dim=-1)
        index = torch.tensor(CHANNEL_ORDERS, device=x.device)[best].argsort(-1)
    return x.gather(1, index[:, :, None, None].expand_as(x))


def register_support(encoder, color_direction, color_precision, color_cutoff):
    """Store the finite calibration evidence used in this model's observation update."""
    for name, value in (
        ("color_direction", color_direction),
        ("color_precision", color_precision),
        ("color_cutoff", color_cutoff),
    ):
        encoder.register_buffer(name, torch.as_tensor(value).clone().float())
