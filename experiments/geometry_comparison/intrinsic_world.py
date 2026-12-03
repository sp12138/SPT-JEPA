"""Learn a local affine image motion for each visible moving region.

The same affine map transports its empirical second and third moments and its
observed support. Commands are arbitrary vectors, projected to image motion by
a response fitted on one ordinary training clip.
"""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from coordinates import transition_whitening
from region_dynamics import appearance, discover


def configuration(frames, actions, width, *, registered=False, transport=False):
    rgb = appearance(frames, True).mul(255).permute(0, 2, 3, 1).cpu().numpy()
    try:
        colors, radii = discover(
            rgb[0], rgb, registered=registered, transport=transport
        )
    except ValueError:
        # On a stationary clip, use the most frequent visible appearance modes.
        bins = np.rint(rgb[0].reshape(-1, 3) / 16).astype(int)
        colors, counts = np.unique(bins, axis=0, return_counts=True)
        selected = []
        for x in colors[np.argsort(-counts)] * 16:
            if all(np.linalg.norm(x - y) > 55 for y in selected):
                selected.append(x)
            if len(selected) == 4:
                break
        colors = np.asarray(selected).clip(0, 255)
        d = np.linalg.norm(colors[:, None] - colors[None], axis=-1)
        np.fill_diagonal(d, np.inf)
        radii = np.minimum(128, d.min(1) / 2).tolist()
        colors = colors.tolist()
    return dict(colors=colors, radii=radii, action_dim=actions.shape[-1], width=width)


class IntrinsicWorld(nn.Module):
    """Transport visible regions with shared pairwise dynamics in local image coordinates."""

    def __init__(self, colors, radii, action_dim, width):
        super().__init__()
        self.f = len(colors)
        self.ad = action_dim // 5
        self.size = 11
        self.ctx = 16
        self.dim = self.f * 9
        self.register_buffer("keys", torch.tensor(colors).float() / 255)
        self.register_buffer("radii", torch.tensor(radii).float() / 255)
        axis = torch.linspace(-1, 1, 64)
        y, x = (i.flatten() for i in torch.meshgrid(axis, axis, indexing="ij"))
        self.register_buffer("xy", torch.stack((x, y), -1))
        self.register_buffer(
            "basis",
            torch.stack(
                (x, y, x * x, x * y, y * y, x**3, x * x * y, x * y * y, y**3), -1
            ),
        )
        self.register_buffer("radius", torch.ones(self.f))
        self.register_buffer("angular_noise", torch.ones(self.f))
        self.register_buffer("metric_unit", torch.eye(self.f * 9))
        self.register_buffer("response", torch.zeros(self.f, self.ad + 1, 2))
        self.register_buffer("project", torch.eye(self.dim))
        self.register_buffer("unproject", torch.eye(self.dim))
        self.register_buffer("eye", torch.eye(2))
        self.register_buffer("null_control", torch.eye(self.ad))
        self.register_buffer("same", torch.eye(self.f))
        grid = torch.linspace(-1, 1, self.size)
        gy, gx = torch.meshgrid(grid, grid, indexing="ij")
        self.register_buffer("grid", torch.stack((gx, gy), -1))
        self.visual = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1),
            nn.GroupNorm(3, 24),
            nn.GELU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.mask = nn.Conv2d(32, self.f, 1)
        nn.init.zeros_(self.mask.weight)
        nn.init.zeros_(self.mask.bias)
        self.context = nn.Sequential(
            nn.AdaptiveAvgPool2d(2), nn.Flatten(), nn.Linear(128, self.ctx)
        )
        # A message describes two regions, their relative motion and the observed surface along it.
        self.pair = nn.Sequential(
            nn.Linear(
                9 * 2 + 2 * 2 + 2 + 2 * 2 + 5 * 2 + 1 + self.ctx + action_dim + 20,
                width,
            ),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.process = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.motion = nn.Linear(width, 6)
        self.probability = nn.Linear(width, 1)
        nn.init.zeros_(self.motion.weight)
        nn.init.zeros_(self.motion.bias)
        nn.init.zeros_(self.probability.weight)
        nn.init.zeros_(self.probability.bias)

    def geometry(self, frames):
        x = appearance(frames, True)
        h = self.visual(2 * x - 1)
        local = (
            F.interpolate(self.mask(h), (64, 64), mode="bilinear", align_corners=False)
            .float()
            .tanh()
        )
        with torch.autocast(x.device.type, enabled=False):
            d = (x[:, None] - self.keys[None, :, :, None, None]).square().sum(2)
            weights = (
                1
                - d
                * local.exp()
                / self.radii[None, :, None, None].square().clamp_min(1e-8)
            ).clamp_min(0)
            w = weights.flatten(2)
            raw = (w / w.sum(-1, keepdim=True).clamp_min(1e-6)) @ self.basis
            x, y, xx, xy, yy, xxx, xxy, xyy, yyy = raw.unbind(-1)
            center = raw[..., :2]
            cov = torch.stack((xx - x * x, xy - x * y, yy - y * y), -1)
            third = torch.stack(
                (
                    xxx - 3 * x * xx + 2 * x**3,
                    xxy - y * xx - 2 * x * xy + 2 * x * x * y,
                    xyy - x * yy - 2 * y * xy + 2 * x * y * y,
                    yyy - 3 * y * yy + 2 * y**3,
                ),
                -1,
            )
        return center, cov, third, weights, self.context(h).float()

    def compressed(self, center, cov, third):
        r = self.radius[:, None]
        return torch.cat((center, cov / r, third / r.square()), -1)

    def measurement(self, state):
        # Rotation by theta advances the phase of harmonic m by m*theta.
        # Scaling by radius/m gives the same small-angle displacement at each order.
        raw = (state[..., : self.dim].float() @ self.unproject).unflatten(
            -1, (self.f, 9)
        )
        x, y, xx, xy, yy, xxx, xxy, xyy, yyy = raw.unbind(-1)
        extent = self.radius
        r = ((xx + yy) * extent).clamp_min(1e-6).sqrt()
        # Foreground moments are represented in units of the calibrated radius.
        q2 = extent / r.square()
        q3 = extent.square() / r.pow(3)
        terms = (
            (xxx + xyy, xxy + yyy, q3),
            (xx - yy, 2 * xy, q2),
            (xxx - 3 * xyy, 3 * xxy - yyy, q3),
        )
        values = [x, y, r]
        for m, (a, b, norm) in enumerate(terms, 1):
            re, im = a * norm, b * norm
            unit = (
                r
                / (m * math.sqrt(3))
                * (re.square() + im.square() + self.angular_noise).rsqrt()
            )
            values.extend((re * unit, im * unit))
        return torch.stack(values, -1).flatten(-2) @ self.metric_unit

    def tokens(self, frames):
        center, cov, third, w, ctx = self.geometry(frames)
        b = len(frames)
        f = self.f
        scale = self.radius[None, :, None, None, None] * 3
        grid = center[:, :, None, None, :] + scale * self.grid
        surface = F.grid_sample(
            w.reshape(b * f, 1, 64, 64),
            grid.reshape(b * f, self.size, self.size, 2),
            align_corners=True,
            padding_mode="zeros",
        )
        surface = torch.cat((surface, F.avg_pool2d(surface, 3, 1, 1)), 1).reshape(b, -1)
        with torch.autocast(frames.device.type, enabled=False):
            z = self.compressed(center, cov, third).flatten(1) @ self.project
        basis = self.eye.expand(b, f, 2, 2).reshape(b, -1)
        return torch.cat((z, surface, ctx, basis, z.new_zeros(b, 1)), -1)

    @torch.no_grad()
    def fit_units(self, frames, commands):
        center, cov, third, masks, _ = self.geometry(frames)
        extent = (
            (cov[..., 0] + cov[..., 2]).clamp_min((1 / 63) ** 2).sqrt().median(0).values
        )
        self.radius.copy_(extent)
        z = self.compressed(center, cov, third).flatten(1)
        self.project.copy_(transition_whitening(z.diff(dim=0)))
        self.unproject.copy_(torch.linalg.inv(self.project.double()).float())
        self.angular_noise.copy_(
            masks.sum((-1, -2)).median(0).values.clamp_min(1).reciprocal()
        )
        measured = self.measurement(z @ self.project)
        self.metric_unit.copy_(transition_whitening(measured.diff(dim=0)))
        raw = commands[:-1].double().reshape(-1, 5, self.ad).sum(1)
        u = torch.cat((raw, raw.new_full((len(raw), 1), 5)), -1)
        cov = u.T @ u
        reg = (
            torch.eye(u.shape[1], device=u.device) * cov.trace().clamp_min(1e-8) * 1e-4
        )
        delta = center.diff(dim=0).double().flatten(1)
        beta = torch.linalg.solve(cov + reg, u.T @ delta)
        self.response.copy_(beta.T.reshape(self.f, 2, -1).transpose(-1, -2))
        response = beta[:-1]
        gram = response @ response.T
        ridge = (
            torch.eye(self.ad, device=gram.device, dtype=gram.dtype)
            * gram.trace().clamp_min(1e-8)
            * 0.01
        )
        self.null_control.copy_(torch.linalg.solve(gram + ridge, ridge))

    def encode_clip(self, images):
        return self.tokens(images.flatten(0, 1)).unflatten(0, images.shape[:2])

    def reset_scene(self):
        pass

    @staticmethod
    def move_shape(z, m, shift):
        # Change of variables for centered image moments under a local affine map.
        x, y, xx, xy, yy, xxx, xxy, xyy, yyy = z.unbind(-1)
        a, b = m[..., 0, :].unbind(-1)
        c, d = m[..., 1, :].unbind(-1)
        u, v = shift.unbind(-1)
        return torch.stack(
            (
                x + u,
                y + v,
                a * a * xx + 2 * a * b * xy + b * b * yy,
                a * c * xx + (a * d + b * c) * xy + b * d * yy,
                c * c * xx + 2 * c * d * xy + d * d * yy,
                a**3 * xxx + 3 * a * a * b * xxy + 3 * a * b * b * xyy + b**3 * yyy,
                a * a * c * xxx
                + (a * a * d + 2 * a * b * c) * xxy
                + (2 * a * b * d + b * b * c) * xyy
                + b * b * d * yyy,
                a * c * c * xxx
                + (2 * a * c * d + b * c * c) * xxy
                + (a * d * d + 2 * b * c * d) * xyy
                + b * d * d * yyy,
                c**3 * xxx + 3 * c * c * d * xxy + 3 * c * d * d * xyy + d**3 * yyy,
            ),
            -1,
        )

    def hypotheses(self, history, actions):
        b, f = history.shape[0], self.f
        last = history[:, -1]
        with torch.autocast(history.device.type, enabled=False):
            poses = (history[..., : self.dim].float() @ self.unproject).reshape(
                b, 3, f, 9
            )
            now = poses[:, -1]
            center = now[..., :2]
            raw = actions.reshape(b, 5, self.ad)
            u = torch.cat((raw, torch.ones_like(raw[..., :1])), -1)
            response = torch.einsum("bta,far->bftr", u, self.response).cumsum(2)
            shift = response[:, :, -1]
            pos = center[:, :, None, :] + response
            # Relative source path in the current local coordinates of the receiving region.
            rel = pos[:, None] - pos[:, :, None]
            offset = center[:, None] - center[:, :, None]
            basis = last[:, -4 * f - 1 : -1].reshape(b, f, 2, 2)
            a, bx = basis[..., 0, :].unbind(-1)
            c, d = basis[..., 1, :].unbind(-1)
            det = (a * d - bx * c).clamp_min(0.01)
            inverse = (
                torch.stack((d, -bx, -c, a), -1).reshape_as(basis)
                / det[..., None, None]
            )
            lookup = torch.einsum("bfij,bfktj->bfkti", inverse, rel) / (
                3 * self.radius[None, :, None, None, None]
            )
            surf_end = self.dim + f * 2 * self.size**2
            surf = last[:, self.dim : surf_end].reshape(b * f, 2, self.size, self.size)
            sampled = F.grid_sample(
                surf, lookup.reshape(b * f, f, 5, 2), align_corners=True
            )
            sampled = (
                sampled.reshape(b, f, 2, f, 5)
                .permute(0, 1, 3, 4, 2)
                .reshape(b, f, f, 10)
            )

        def recv(x):
            return x[:, :, None].expand(-1, -1, f, -1)

        def send(x):
            return x[:, None].expand(-1, f, -1, -1)

        vel = (now - poses[:, -2])[..., :2]
        # Global translation is represented only through relative positions and static visual context.
        descriptors = torch.cat((torch.zeros_like(center), now[..., 2:]), -1)
        # Express each pair in its own frame. Rotation of the camera transforms
        # both the measured moment tensors and the returned displacement field.
        direction = torch.where(self.same[None, :, :, None].bool(), recv(shift), offset)
        norm = direction.norm(dim=-1, keepdim=True)
        ref = torch.where(norm > 1e-5, direction / norm.clamp_min(1e-5), self.eye[0])
        ax, ay = ref.unbind(-1)
        rot = torch.stack((ax, -ay, ay, ax), -1).reshape(b, f, f, 2, 2)
        inv = rot.transpose(-2, -1)

        def local(v):
            return (inv @ v[..., None]).squeeze(-1)

        def local_shape(v):
            return self.move_shape(v, inv, torch.zeros_like(v[..., :2]))

        control = (raw @ self.null_control).reshape(b, -1)
        common = torch.cat((last[:, surf_end : surf_end + self.ctx], control), -1)[
            :, None, None
        ].expand(-1, f, f, -1)
        path_recv = torch.einsum("bfkdc,bftc->bfktd", inv, response).flatten(-2)
        path_send = torch.einsum("bfkdc,bktc->bfktd", inv, response).flatten(-2)
        features = torch.cat(
            (
                local_shape(recv(descriptors)),
                local_shape(send(descriptors)),
                local(recv(vel)),
                local(send(vel)),
                local(offset),
                local(recv(shift)),
                local(send(shift)),
                sampled,
                self.same[None, :, :, None].expand(b, -1, -1, -1),
                common,
                path_recv,
                path_send,
            ),
            -1,
        )
        h = self.pair(features)
        h = h + self.process(h)
        params = self.motion(h).float()
        p = self.probability(h.mean((1, 2))).float().sigmoid()
        with torch.autocast(history.device.type, enabled=False):
            m_local = 0.4 * params[..., 2:].reshape(b, f, f, 2, 2).tanh()
            m = self.eye + (rot @ m_local @ inv).mean(2)
            extra = (rot @ params[..., :2, None]).squeeze(-1).mean(2) * self.radius[
                :, None
            ]
            free = (
                torch.cat((center + shift, now[..., 2:]), -1).flatten(1) @ self.project
            )
            moved = self.move_shape(now, m, shift + extra).flatten(1) @ self.project
            mean = free + p * (moved - free)
            newbasis = (self.eye + p[:, :, None, None] * (m - self.eye)) @ basis
            var = last[:, -1:].square() + p * (1 - p) * (
                self.measurement(moved) - self.measurement(free)
            ).square().sum(-1, keepdim=True)
            out = torch.cat(
                (
                    mean,
                    last[:, self.dim : -4 * f - 1],
                    newbasis.flatten(1),
                    var.clamp_min(1e-10).sqrt(),
                ),
                -1,
            )
        return out, free, moved, p

    def simulate(self, history, actions):
        out = []
        for a in actions.unbind(-2):
            z = self.hypotheses(history, a)[0]
            history = torch.cat((history[:, 1:], z[:, None]), 1)
            out.append(z)
        return torch.stack(out, -2)

    def goal_distance(self, z, g):
        with torch.autocast(z.device.type, enabled=False):
            return (self.measurement(z) - self.measurement(g)).square().sum(-1) + z[
                ..., -1
            ].square()

    def loss(self, images, actions, prefix):
        z = self.encode_clip(images)
        h = torch.cat((z[:, :1].expand(-1, 3 - prefix, -1), z[:, :prefix]), 1)
        loss = []
        for i, a in enumerate(actions[:, prefix - 1 :].unbind(1)):
            out, free, moved, p = self.hypotheses(h, a)
            target = z[:, prefix + i, : self.dim].detach()

            def length(x):
                return torch.linalg.vector_norm(x, dim=-1, keepdim=True) / math.sqrt(
                    self.dim
                )

            with torch.autocast(h.device.type, enabled=False):
                free, moved, target = (
                    self.measurement(v) for v in (free, moved, target)
                )
                loss.append(
                    (1 - p) * length(free - target)
                    + p * length(moved - target)
                    - p * (1 - p) * length(free - moved)
                )
            h = torch.cat((h[:, 1:], out[:, None]), 1)
        return torch.stack(loss).mean()
