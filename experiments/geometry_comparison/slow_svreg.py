"""Project implementation of Ren et al. Slow SVReg for 224px PushT and TwoRoom."""

import torch
from torch import nn
from torch.nn import functional as F


class TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4),
            nn.GELU(approximate="tanh"),
            nn.Linear(width * 4, width),
        )

    def forward(self, x, causal=False):
        batch, length, width = x.shape
        qkv = self.qkv(self.attn_norm(x)).reshape(
            batch, length, 3, self.heads, width // self.heads
        )
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        x = x + self.output(attended.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.mlp_norm(x))


class ResidualBlock(nn.Module):
    def __init__(self, incoming, outgoing, stride):
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, incoming),
            nn.ReLU(),
            nn.Conv2d(incoming, outgoing, 3, stride, 1, bias=False),
            nn.GroupNorm(8, outgoing),
            nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, 1, 1, bias=False),
        )
        self.skip = (
            nn.Identity()
            if incoming == outgoing and stride == 1
            else nn.Conv2d(incoming, outgoing, 1, stride, bias=False)
        )

    def forward(self, x):
        return self.skip(x) + self.body(x)


class ResidualEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (32, 32, 64, 96, 192, 256)
        self.stem = nn.Conv2d(3, 32, 7, 4, 3, bias=False)
        self.blocks = nn.Sequential(
            *(
                ResidualBlock(a, b, 1 if j == 0 else 2)
                for j, (a, b) in enumerate(zip(widths, widths[1:]))
            )
        )
        self.power = nn.Parameter(torch.ones(()))
        self.readout = nn.Linear(widths[-1], 128)

    def forward(self, pixels):
        x = self.blocks(self.stem(pixels)).float().clamp_min(1e-6)
        p = self.power.clamp(0.25, 6)
        return self.readout(x.pow(p).mean((2, 3)).pow(p.reciprocal()))


class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_frames = 3
        self.input = nn.Linear(138, 128)
        self.position = nn.Parameter(torch.empty(1, 3, 128))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(TransformerBlock(128, 4) for _ in range(6))
        self.output = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128))

    def forward(self, z, action):
        x = self.input(torch.cat((z, action), dim=-1))
        x = x + self.position[:, : x.shape[1]].to(x.dtype)
        for layer in self.blocks:
            x = layer(x, causal=True)
        return self.output(x)


class WorldModel(nn.Module):
    def __init__(self, size, objective):
        super().__init__()
        if size != "resnet":
            raise ValueError("The matched baseline uses the five-block ResNet")
        self.encoder = ResidualEncoder()
        self.action_encoder = nn.Linear(10, 10)
        self.predictor = Dynamics()
        self.objective = objective
        if objective == "slow":
            self.gate = nn.Parameter(torch.full((128,), 0.1))
        elif objective != "plain":
            raise ValueError(objective)
        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
            persistent=False,
        )

    def encode(self, info):
        pixels = info["pixels"]
        z = self.encoder(pixels.flatten(0, 1))
        info["emb"] = z.unflatten(0, pixels.shape[:2])
        if "action" in info:
            info["act_emb"] = self.action_encoder(info["action"])
        return info

    def predict(self, z, action_embedding):
        delta = self.predictor(z, action_embedding)
        return z + self.gate * delta if self.objective == "slow" else delta

    def loss(self, rgb, actions, generator):
        pixels = rgb.flatten(0, 1).permute(0, 3, 1, 2).float().div_(255)
        z = (
            self.encoder((pixels - self.mean) / self.std)
            .unflatten(0, rgb.shape[:2])
            .float()
        )
        prediction = self.predict(z[:, :-1], self.action_encoder(actions)).float()
        pred_loss = F.mse_loss(prediction, z[:, 1:])
        # Baseline regularizer pools batch and time; gradients also reach the targets.
        with torch.autocast("cuda", enabled=False):
            directions = torch.randn(128, 512, device=z.device, generator=generator)
            projected = z.flatten(0, 1) @ F.normalize(directions, dim=0)
            spread = (projected.var(0, unbiased=False) + 1e-6).sqrt()
            floor = F.relu(1 - spread).square().mean()
            slow = z[..., -16:]
            energy = slow.diff(dim=1).square().sum(-1).mean()
            variance = slow.flatten(0, 1).var(0, unbiased=False).sum()
            slowness = energy / (2 * variance.clamp_min(1e-6))
            total = pred_loss + 100 * floor
            if self.objective == "slow":
                total = total + 0.01 * slowness
        return total, torch.stack((pred_loss, floor, slowness, spread.mean())).detach()
