"""Learn spatial measurements and predict their evolution from physical actions."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ForwardHead(nn.Module):
    def __init__(self, dim, width=256, action_dim=10):
        super().__init__()
        self.lin = nn.Linear(dim * 3 + action_dim, width)
        self.body = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(3)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dim))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, h, a):
        h0, h1, h2 = h.unbind(-2)
        x = self.lin(torch.cat((h2, h2 - h1, h1 - h0, a), -1))
        for block in self.body:
            x = x + block(x)
        return h2 + self.out(x).float()


class GeneralWorld(nn.Module):
    def simulate(self, history, actions):
        if history.shape[-2] < 3:
            history = torch.cat(
                (
                    history[..., :1, :].expand(
                        *history.shape[:-2], 3 - history.shape[-2], history.shape[-1]
                    ),
                    history,
                ),
                -2,
            )
        history = history[..., -3:, :]
        out = []
        for a in actions.unbind(-2):
            state = self.head(history, a)
            out.append(state)
            history = torch.cat((history[..., 1:, :], state.unsqueeze(-2)), -2)
        return torch.stack(out, -2)


class WaveWorld(GeneralWorld):
    def __init__(
        self, colors=6, fields=27, modes=5, width=256, embedding=32, temperature=0.25
    ):
        nn.Module.__init__(self)
        self.colors = colors
        self.fields = fields
        self.temperature = temperature
        if modes != 5:
            raise ValueError(
                "The published model uses four directions at four bandwidths"
            )
        count = round(fields ** (1 / 3))
        if count**3 != fields:
            raise ValueError("Fields must form a cubical RGB lattice")
        colour_axis = torch.linspace(-1, 1, colors)
        anchor_axis = torch.linspace(-1, 1, count)
        self.register_buffer(
            "palette", torch.cartesian_prod(colour_axis, colour_axis, colour_axis)
        )
        self.register_buffer(
            "anchors", torch.cartesian_prod(anchor_axis, anchor_axis, anchor_axis)
        )
        directions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
        wave = torch.cat([directions * scale for scale in (1, 2, 4, 8)])
        self.register_buffer("wave", wave)
        axis = (torch.arange(64) + 0.5) / 64
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        angle = 2 * math.pi * torch.stack((x, y), dim=-1).reshape(-1, 2) @ wave.T
        basis = torch.cat((torch.ones(4096, 1), angle.cos(), angle.sin()), 1)
        self.register_buffer("basis", basis.T.contiguous() / 4096)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.encoder = nn.Sequential(
            nn.Linear(3, embedding), nn.Tanh(), nn.Linear(embedding, 3)
        )
        self.head = ForwardHead(fields * len(self.basis), width, 10)

    def descriptor(self, observation):
        mass = observation[..., 0:1, :]
        coefficients = observation[..., 1:, :] / (mass + 1 / 4096)
        real, imag = coefficients.chunk(2, dim=-2)
        # The first horizontal and vertical phases describe translation on the
        # image torus. Centring higher frequencies leaves internal shape changes.
        bearing = torch.atan2(imag[..., :2, :], real[..., :2, :] + 1e-6)
        shift = torch.einsum("wi,...if->...wf", self.wave[4:], bearing)
        cosine, sine = shift.cos(), shift.sin()
        shape_real = real[..., 4:, :] * cosine + imag[..., 4:, :] * sine
        shape_imag = imag[..., 4:, :] * cosine - real[..., 4:, :] * sine
        confidence = (
            (real[..., :2, :].square() + imag[..., :2, :].square() + 1e-8)
            .prod(-2, keepdim=True)
            .sqrt()
        )
        return torch.cat(
            (
                mass.clamp_min(1e-12).sqrt(),
                real[..., :4, :],
                imag[..., :4, :],
                shape_real * confidence,
                shape_imag * confidence,
            ),
            dim=-2,
        ).flatten(-2)


class ColourMetricLogits(nn.Module):
    """Initialize trainable logits to cover RGB space, then learn them freely."""

    def __init__(self, mlp, fields):
        super().__init__()
        self.mlp = mlp
        self.metric = nn.Linear(3, fields)
        axis = torch.linspace(-1, 1, round(fields ** (1 / 3)))
        centers = torch.cartesian_prod(axis, axis, axis) + 0.15 * torch.randn(fields, 3)
        # Up to a shared offset, these logits are negative squared RGB distances.
        with torch.no_grad():
            self.metric.weight.copy_(2 * centers)
            self.metric.bias.copy_(-centers.square().sum(-1))

    def forward(self, rgb):
        return self.metric(rgb) + self.mlp(rgb)


class PatchFields(nn.Module):
    def __init__(self, fields, hidden, kernel, temperature):
        super().__init__()
        if kernel not in (1, 3):
            raise ValueError("Use a pointwise or a 3-by-3 visual filter")
        self.temperature = temperature
        # Identical centre, projection, and colour initialization in both arms.
        # Neighbour parameters start at zero but receive gradients immediately.
        point = nn.Linear(3, hidden)
        projection = nn.Linear(hidden, fields)
        metric = ColourMetricLogits(nn.Identity(), fields).metric
        with torch.random.fork_rng(devices=[]):
            self.filter = nn.Conv2d(
                3, hidden, kernel, padding=kernel // 2, padding_mode="replicate"
            )
            self.project = nn.Conv2d(hidden, fields, 1)
            self.colour = nn.Conv2d(3, fields, 1)
        with torch.no_grad():
            self.filter.weight.zero_()
            self.filter.weight[:, :, kernel // 2, kernel // 2].copy_(point.weight)
            self.filter.bias.copy_(point.bias)
            self.project.weight.copy_(projection.weight[:, :, None, None])
            self.project.bias.copy_(projection.bias)
            self.colour.weight.copy_(metric.weight[:, :, None, None])
            self.colour.bias.copy_(metric.bias)

    def forward(self, x):
        logits = self.colour(x) + self.project(F.gelu(self.filter(x)))
        return (logits.float() / self.temperature).softmax(1)


class ReferenceWorld(WaveWorld):
    def __init__(self, kernel=3, embedding=16, width=256, fields=27, temperature=0.25):
        super().__init__(
            fields=fields, embedding=embedding, width=width, temperature=temperature
        )
        self.encoder = PatchFields(fields, embedding, kernel, temperature)

    def tokens(self, rgb):
        if rgb.dtype == torch.uint8:
            rgb = rgb.float() / 255
        if rgb.shape[-2:] != (64, 64):
            rgb = F.interpolate(rgb.float(), size=(64, 64), mode="area")
        x = (rgb.float() * 2 - 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            fields = self.encoder(x)
        with torch.autocast(x.device.type, enabled=False):
            # The common spatial component carries no location. Centre each map
            # inside its own frame before reading its positive spatial support.
            values = fields.flatten(2)
            active = (values - values.mean(-1, keepdim=True)).clamp_min(0)
            moments = torch.matmul(self.basis, active.transpose(-1, -2))
            return self.descriptor(moments)


class ContextWave(ReferenceWorld):
    """Predict measurements shared by two views of the same physical transition."""

    def __init__(self, kernel=3, embedding=16, width=256, fields=27, temperature=0.25):
        super().__init__(kernel, embedding, width, fields, temperature)
        # Keep the baseline's initialization and all reference-branch parameters.
        with torch.random.fork_rng(devices=[]):
            self.observer = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv2d(3, embedding, 5, stride=2, padding=2),
                        nn.GroupNorm(1, embedding),
                        nn.GELU(),
                    ),
                    *[
                        nn.Sequential(
                            nn.Conv2d(embedding, embedding, 3, padding=d, dilation=d),
                            nn.GroupNorm(1, embedding),
                            nn.GELU(),
                        )
                        for d in (1, 2, 4)
                    ],
                    nn.Conv2d(embedding, fields, 1),
                ]
            )
        nn.init.zeros_(self.observer[-1].weight)
        nn.init.zeros_(self.observer[-1].bias)

    def reference(self, rgb):
        return super().tokens(rgb)

    def tokens(self, rgb):
        if rgb.dtype == torch.uint8:
            rgb = rgb.float() / 255
        if rgb.shape[-2:] != (64, 64):
            rgb = F.interpolate(rgb.float(), (64, 64), mode="area")
        x = (2 * rgb.float() - 1).contiguous(memory_format=torch.channels_last)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            with torch.no_grad():
                original = self.encoder.colour(x) + self.encoder.project(
                    F.gelu(self.encoder.filter(x))
                )
            h = self.observer[0](x)
            for block in self.observer[1:-1]:
                h = h + block(h)
            correction = F.interpolate(
                self.observer[-1](h), (64, 64), mode="bilinear", align_corners=False
            )
            fields = (
                (original.float() + correction.float()) / self.encoder.temperature
            ).softmax(1)
        with torch.autocast(x.device.type, enabled=False):
            values = fields.flatten(2)
            support = (values - values.mean(-1, keepdim=True)).clamp_min(0)
            return self.descriptor(torch.matmul(self.basis, support.transpose(-1, -2)))

    def observed_forecast(self, history, actions):
        # Gradients propagate through physical forecasting to the visual observer.
        # A different view of this same sample supplies the outcome in common units.
        params = {name: p.detach() for name, p in self.head.named_parameters()}
        estimates = [history[:, -1]]
        for a in actions.unbind(1):
            z = torch.func.functional_call(self.head, params, (history, a))
            estimates.append(z)
            history = torch.cat((history[:, 1:], z[:, None]), dim=1)
        return torch.stack(estimates, dim=1)
