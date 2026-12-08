"""Local, action-conditioned motion transmitted through visually related parts of one scene."""

import torch
from torch import nn
from torch.nn import functional as F


def descriptor(x):
    rgb = x.unflatten(-1, (9, 3))
    return torch.cat(
        (
            rgb[..., 8, :],
            rgb[..., :4, :].mean(-2),
            rgb[..., 4:8, :].mean(-2),
            rgb[..., :4, :].std(-2),
            rgb[..., 4:8, :].std(-2),
        ),
        -1,
    )


class Interaction(nn.Module):
    """All inputs and attention edges belong to the current physical recording."""

    def __init__(self, width=64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(27, width // 2),
            nn.LayerNorm(width // 2),
            nn.SiLU(),
            nn.Linear(width // 2, 16),
        )
        self.context = nn.Sequential(
            nn.Linear(16 + 2 + 2 + 2 + 2 + 2 + 2 + 4 + 4 + 1, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 21),
        )
        self.log_scale = nn.Parameter(torch.tensor(-2.35))
        nn.init.normal_(self.context[-1].weight, std=0.012)
        nn.init.zeros_(self.context[-1].bias)

    def scene(self, xy, desc, valid):
        h = self.features(desc)
        app = descriptor(desc)
        affinity = (
            -torch.cdist(app, app).square() / 1.4
            - torch.cdist(F.normalize(h, dim=-1), F.normalize(h, dim=-1)).square()
        )
        affinity = affinity.masked_fill(valid[:, None, :] < 0.5, -40.0)
        similar = affinity.softmax(-1)
        center = similar @ xy
        return xy, h, affinity, center, valid

    def forward(self, scene, site, velocity, prior, command):
        # Both training and planning obtain the site's velocity from the same frozen
        # forward model applied to the candidate motor. Future RGB is used only in labels.
        xy, h, aff, center, valid = scene
        n, c, _ = site.shape
        k = xy.shape[1]
        rel = xy[:, None] - site[:, :, None]
        sq = rel.square().sum(-1)
        scale = self.log_scale.exp().clamp(0.025, 0.6)
        log_near = -sq / (2 * scale.square())
        near = aff[:, None] + log_near[:, :, None, :]
        weights = near.softmax(-1)
        where = weights @ xy[:, None] - site[:, :, None]
        transmission = (aff[:, None].softmax(-1) * log_near.exp()[:, :, None, :]).sum(
            -1, keepdim=True
        )

        def per(x):
            return x[:, :, None].expand(-1, -1, k, -1)

        inp = torch.cat(
            (
                h[:, None].expand(-1, c, -1, -1),
                xy[:, None].expand(-1, c, -1, -1),
                rel,
                where,
                (xy - center)[:, None].expand(-1, c, -1, -1),
                per(velocity),
                per(site),
                per(prior),
                per(command),
                transmission,
            ),
            -1,
        )
        pred = self.context(inp)
        coupling = pred[..., 0].sigmoid()
        # A motor can deform a contact without translating its visual center. Keep
        # all motor directions, including the null space of the visual Jacobian.
        # The prior command permits residual motion after releasing an actuator.
        drive = torch.cat((velocity, command, prior), -1)
        response = pred[..., 1:].unflatten(-1, (2, 10))
        flow = (response @ drive[:, :, None, :, None]).squeeze(-1) * coupling[..., None]
        return flow, pred[..., 0]


def factual_loss(model, xy, desc, valid, p, u, prev, motion, vis, foot):
    position, velocity = p.unbind(1)
    scene = model.scene(xy, desc, valid * (1 - foot))
    estimate, logit = model(
        scene, position[:, None], velocity[:, None], prev[:, None], u[:, None]
    )
    estimate = estimate[:, 0]
    logit = logit[:, 0]
    strength = (motion.square().sum(-1) + 1e-12).sqrt()
    moved = (strength / 0.045).clamp(0, 1)
    # Competing kinetic explanations: a moving part versus a static point. Only
    # physically observed correspondences contribute to this sample's loss.
    observed = vis * (1 - foot).clamp(0.02, 1).square()
    mass_pos = (observed * moved).sum(-1)
    mass_neg = (observed * (1 - moved)).sum(-1)
    loss_pos = (F.softplus(-logit) * observed * moved).sum(-1) / mass_pos.clamp_min(1)
    loss_neg = (F.softplus(logit) * observed * (1 - moved)).sum(
        -1
    ) / mass_neg.clamp_min(1)
    weight = observed * (1 + 9 * moved)
    reg = (
        F.smooth_l1_loss(estimate, motion, reduction="none", beta=0.012).mean(-1)
        * weight
    ).sum(-1) / weight.sum(-1).clamp_min(1)
    return reg + 0.018 * (loss_pos + loss_neg), estimate
