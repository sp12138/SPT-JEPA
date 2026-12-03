"""Single-stage consequence learning with a data-fitted action-to-image map."""

import torch
from torch import nn
from region_dynamics import EnergyWorld, EnergyStep, calibration, local_vec
from coordinates import transition_whitening


def configuration(frames, actions, width):
    cfg = calibration(frames.cpu(), True)
    n = actions.shape[-1] // 5
    f = len(cfg["colors"])
    cfg.update(
        width=width,
        canonical=True,
        context=32,
        resolution=17,
        action_mean=[0.0] * n,
        action_std=[1.0] * n,
        response=torch.zeros(f, 2, n + 1).tolist(),
    )
    return cfg


class ProjectedStep(EnergyStep):
    def motion_inputs(self, action, reference):
        applied = action.reshape(*action.shape[:-1], 5, -1)
        controls = torch.cat((applied, torch.ones_like(applied[..., :1])), -1)
        effect = torch.einsum("...ti,kji->...ktj", controls, self.response).float()
        free = effect.cumsum(-2)
        visual = local_vec(effect, reference[..., None, None, :]) / self.visual_unit
        residual = applied @ self.null_control
        command = torch.cat((visual.transpose(-3, -2).flatten(-2), residual), -1)
        return free, command


class ProjectedWorld(EnergyWorld):
    """Forecast two joint outcomes using visible action effects and remaining control channels."""

    head_type = ProjectedStep

    def __init__(self, **cfg):
        super().__init__(**cfg)
        f = self.fields
        n = len(cfg["action_mean"])
        h = self.head
        h.input = nn.Linear(12 * f + 5 * (2 * f + n), cfg["width"])
        h.register_buffer("visual_unit", torch.ones(()))
        h.register_buffer("null_control", torch.eye(n))
        self.register_buffer("project", torch.eye(4 * f))
        self.register_buffer("unproject", torch.eye(4 * f))

    @torch.no_grad()
    def fit_units(self, frames, commands):
        z = self.encoder(frames)[:, : 4 * self.fields]
        w = transition_whitening(z.diff(dim=0))
        self.project.copy_(w)
        self.unproject.copy_(torch.linalg.inv(w.double()).float())
        xy = z.reshape(len(z), self.fields, 4)[..., :2]
        n = self.head.null_control.shape[0]
        raw = commands[:-1].double().reshape(-1, 5, n)
        u = torch.cat((raw, torch.ones_like(raw[..., :1])), -1)
        pooled = u.sum(1)
        gram = pooled.T @ pooled
        eye = torch.eye(len(gram), device=gram.device, dtype=gram.dtype)
        beta = torch.linalg.solve(
            gram + eye * gram.trace().clamp_min(1e-8) * 1e-4,
            pooled.T @ xy.diff(dim=0).flatten(1).double(),
        )
        self.head.response.copy_(beta.T.reshape(self.fields, 2, n + 1))
        effects = u @ beta
        self.head.visual_unit.copy_(effects.square().mean().clamp_min(1e-8).sqrt())
        vis = beta[:-1] @ beta[:-1].T
        ridge = (
            torch.eye(n, device=u.device, dtype=u.dtype)
            * vis.trace().clamp_min(1e-8)
            * 0.01
        )
        self.head.null_control.copy_(torch.linalg.solve(vis + ridge, ridge))

    def raw_tokens(self, frames):
        z = self.encoder(frames)
        return torch.cat((z, torch.zeros_like(z[..., :1])), -1)

    def coordinates(self, z, matrix):
        d = 4 * self.fields
        with torch.autocast(z.device.type, enabled=False):
            return torch.cat((z[..., :d].float() @ matrix, z[..., d:]), -1)

    def tokens(self, frames):
        return self.coordinates(self.raw_tokens(frames), self.project)

    def advance(self, h, u):
        a, b, p, scene = self.head.distribution(h, u)
        with torch.autocast(h.device.type, enabled=False):
            spread2 = h[:, -1, -1:].square() + p * (1 - p) * (
                (a - b) @ self.project
            ).square().sum(-1, keepdim=True)
            state = torch.cat(
                (a + p * (b - a), scene, spread2.clamp_min(1e-12).sqrt()), -1
            )
        return state, a, b, p

    def simulate(self, history, actions):
        h = self.coordinates(history, self.unproject)
        path = []
        for u in actions.unbind(1):
            z = self.advance(h, u)[0]
            path.append(self.coordinates(z, self.project))
            h = torch.cat((h[:, 1:], z[:, None]), 1)
        return torch.stack(path, 1)

    def loss(self, images, actions, prefix):
        z = self.raw_tokens(images.flatten(0, 1)).unflatten(0, images.shape[:2])
        h = torch.cat((z[:, :1].expand(-1, 3 - prefix, -1), z[:, :prefix]), 1)
        loss = []
        for i, u in enumerate(actions[:, prefix - 1 :].unbind(1)):
            state, a, b, p = self.advance(h, u)
            target = z[:, prefix + i, : 4 * self.fields].detach()
            with torch.autocast(h.device.type, enabled=False):

                def length(e):
                    return (
                        torch.linalg.vector_norm(
                            e.float() @ self.project, dim=-1, keepdim=True
                        )
                        / len(self.project) ** 0.5
                    )

                loss.append(
                    (1 - p) * length(a - target)
                    + p * length(b - target)
                    - p * (1 - p) * length(a - b)
                )
            h = torch.cat((h[:, 1:], state[:, None]), 1)
        return torch.stack(loss).mean()

    def goal_distance(self, z, g):
        d = 4 * self.fields
        return (z[..., :d] - g[..., :d]).square().sum(-1) + z[..., -1].square()
