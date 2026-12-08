"""A shared, image-rotation-equivariant response model for each observed material distribution."""

import math
import torch
from torch import nn
from torch.nn import functional as F


def multiply(a, b):
    return torch.stack(
        (
            a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
            a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0],
        ),
        -1,
    )


def rotate(a, frame):
    return multiply(a, frame)


def local(a, frame):
    return multiply(a, torch.stack((frame[..., 0], -frame[..., 1]), -1))


def phase(t):
    return torch.stack((t.cos(), t.sin()), -1)


class MLP(nn.Module):
    def __init__(self, inputs, width, out):
        super().__init__()
        self.input = nn.Linear(inputs, width)
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(2)
        )
        self.read = nn.Linear(width, out)
        nn.init.normal_(self.read.weight, std=0.0005)
        nn.init.zeros_(self.read.bias)

    def forward(self, x):
        x = self.input(x)
        for layer in self.layers:
            x = x + layer(x)
        return self.read(x)


class RegionWorld(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.width = width
        self.agent = MLP(6 * 3 + 20 + 24 + 8, width, 6)
        self.contact_width = nn.Parameter(torch.tensor(0.0))
        self.inertia = nn.Parameter(torch.tensor(0.0))
        self.material = MLP(6 + 12 + 6 + 5 + 6 + 10 + 20 + 2 + 4, width, 9)

    def advance(self, hist, arm, J, queries, tape):
        # hist: current and two historical observations, [B,3,K,8].
        # The same network handles every visible appearance and every physical input width.
        z = hist[:, -1]
        a = arm[:, -1]
        bs, k = z.shape[:2]
        relative = z[:, :, :2] - a[:, None, :2]
        alive = queries[:, :, 4] * (z[:, :, 7] > 0.008)
        near = (
            (-relative.square().sum(-1) / (0.02 + z[:, :, 6].square()))
            .masked_fill(alive < 0.5, -50.0)
            .softmax(1)
        )
        scene = (near[:, :, None] * torch.cat((relative, z[:, :, 2:]), -1)).sum(1)
        issued = tape.sum(1)
        nominal = (J @ issued[:, :, None]).squeeze(-1)
        armfeat = torch.cat(
            (
                a,
                (arm[:, 1:] - arm[:, :-1]).flatten(1),
                tape.flatten(1),
                J.flatten(1),
                scene,
            ),
            1,
        )
        nextarm = a + nominal + self.agent(armfeat)
        vel = torch.einsum("bij,btj->bti", J[:, :2], tape)
        swing = vel.sum(1)
        prev = arm[:, -1, :2] - arm[:, -2, :2]
        axis = torch.where((swing.norm(dim=-1) > 0.0002)[:, None], swing, prev)
        unit = torch.zeros_like(axis)
        unit[:, 0] = 1.0
        axis = torch.where(
            (axis.norm(dim=-1) < 0.0002)[:, None], unit, F.normalize(axis, dim=-1)
        )
        # A region carries its own local frame if both its elongation and handedness are visible.
        # h3*conj(h2) transforms with angular order one. Degenerate shapes use the motor frame.
        u = z[:, :, 2:4]
        v = z[:, :, 4:6]
        intrinsic = local(v, u)
        reliable = u.norm(dim=-1) * v.norm(dim=-1) > 0.025 * z[
            :, :, 6
        ].square().clamp_min(0.001)
        f = torch.where(
            reliable[:, :, None], F.normalize(intrinsic, dim=-1), axis[:, None]
        )
        f2 = multiply(f, f)
        f3 = multiply(f2, f)
        shifts = (
            local(hist[:, :, :, :2] - arm[:, :, None, :2], f[:, None])
            .transpose(1, 2)
            .flatten(2)
        )
        shapes = (
            torch.cat(
                (
                    local(hist[:, :, :, 2:4], f2[:, None]),
                    local(hist[:, :, :, 4:6], f3[:, None]),
                ),
                3,
            )
            .transpose(1, 2)
            .flatten(2)
        )
        measures = hist[:, :, :, 6:].transpose(1, 2).flatten(2)
        response = local((nextarm - a)[:, :2], axis)

        def repeat(x):
            return x[:, None].expand(-1, k, -1)

        inp = torch.cat(
            (
                shifts,
                shapes,
                measures,
                queries,
                repeat(a),
                local(vel[:, None], f[:, :, None]).flatten(2),
                repeat(tape.flatten(1)),
                repeat(response),
                repeat(nominal[:, 2:]),
            ),
            2,
        )
        v = self.material(inp)
        spin = v[:, :, 2]
        xy = z[:, :, :2] + rotate(v[:, :, :2], f)
        second = multiply(z[:, :, 2:4], phase(2 * spin)) + rotate(v[:, :, 3:5], f2)
        third = multiply(z[:, :, 4:6], phase(3 * spin)) + rotate(v[:, :, 5:7], f3)
        out = torch.cat(
            (xy, second, third, (z[:, :, 6:] + v[:, :, 7:]).clamp(0, 2)), -1
        )
        # Physical influence is local to the swept region of the actuator. Soft width and inertia
        # are learned from the same factual transition loss for every appearance and mechanism.
        track = torch.cat(
            (a[:, None, :2], a[:, None, :2] + vel.cumsum(1), nextarm[:, None, :2]), 1
        )
        offset = track[:, None] - z[:, :, None, :2]
        r = z[:, :, 6].clamp_min(0.012)
        h2 = z[:, :, 2:4]
        var = r.square()
        blur = 0.006 + arm[:, -1, 2:4].square().sum(1)[:, None] + (0.26 * r).square()
        cxx = (0.5 * (var + r * h2[:, :, 0])).clamp_min(0) + blur
        cyy = (0.5 * (var - r * h2[:, :, 0])).clamp_min(0) + blur
        cxy = 0.5 * r * h2[:, :, 1]
        det = (cxx * cyy - cxy.square()).clamp_min(0.00003)
        dx, dy = offset.unbind(-1)
        dist = (
            cyy[:, :, None] * dx.square()
            + cxx[:, :, None] * dy.square()
            - 2 * cxy[:, :, None] * dx * dy
        ) / det[:, :, None]
        gain = (
            -0.5
            * dist.clamp_min(0).amin(-1)
            / (1.2 + F.softplus(self.contact_width)).square()
        ).exp()[:, :, None]
        coast = (z - hist[:, -2]) * self.inertia.sigmoid()
        return z + gain * (out - z) + (1 - gain) * coast, nextarm

    def rollout(self, hist, arm, J, queries, tapes):
        states = []
        poses = []
        for tape in tapes.unbind(1):
            z, p = self.advance(hist, arm, J, queries, tape)
            states.append(z)
            poses.append(p)
            hist = torch.cat((hist[:, 1:], z[:, None]), 1)
            arm = torch.cat((arm[:, 1:], p[:, None]), 1)
        return torch.stack(states, 1), torch.stack(poses, 1)


def factual(model, hist, arm, J, q, tapes, truth, pose):
    z, p = model.rollout(hist, arm, J, q, tapes)
    visible = (
        q[:, None, :, 4]
        * torch.minimum(hist[:, -1:, :, 7], truth[:, :, :, 7]).clamp(0, 0.15)
        / 0.15
    )
    moved = (truth[..., :6] - hist[:, -1:, :, :6]).square().sum(-1).sqrt()
    weight = visible * (1 + 12 * (moved / 0.12).clamp(0, 2))
    err = F.smooth_l1_loss(z, truth, reduction="none", beta=0.015)
    metric = err[:, :, :, :6].mean(-1) + 0.15 * err[:, :, :, 6:].mean(-1)
    mat = (metric * weight).sum(-1) / weight.sum(-1).clamp_min(0.5)
    body = F.smooth_l1_loss(p, pose, reduction="none", beta=0.015)
    return (
        mat.mean(1)
        + 0.5 * (body[:, :, :2].mean((1, 2)) + 0.3 * body[:, :, 2:].mean((1, 2))),
        z,
        p,
    )
