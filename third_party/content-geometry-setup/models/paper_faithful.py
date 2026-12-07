"""Modules for the reproduction of Ren et al. 2026, "The Content-Geometry Tradeoff in World Models"
(arXiv 2611.35007). The paper has no public code; everything marked [guess] is not specified in the paper
and follows the public code of the paper authors' earlier work.

SmallResNetGeM: five pre-activation residual blocks 3-32-64-128-256-512 with GroupNorm and GELU, each halving
the resolution [guess: widths, kernels], GeM pooling with a learnable exponent initialised at 1 (paper, PushT),
then Linear(512, D), GELU, Linear(D, D), LayerNorm(D) [guess: head and output LayerNorm].

ConcatARPredictor: causal transformer over frames on the latent with the action embedding concatenated
(width D + A), learned positional embedding, pre-norm blocks, final LayerNorm, no output head; the first D
outputs are the prediction [guess: width, heads, MLP ratio, final norm]. Optional per-dimension output gate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PreActBlock(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.norm1 = nn.GroupNorm(min(groups, cin) if cin >= groups else 1, cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=2, padding=1)
        self.norm2 = nn.GroupNorm(groups, cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1, stride=2)

    def forward(self, x):
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.conv2(F.gelu(self.norm2(h)))
        return h + self.skip(x)


class SmallResNetGeM(nn.Module):
    """forward(x: (N, 3, H, W)) -> (N, 1, emb_dim), the ViTEncoder contract with one token."""

    def __init__(self, emb_dim=128, widths=(32, 64, 128, 256, 512), gem_p=1.0, output_norm=True, name="resnet_gem"):
        super().__init__()
        self.name = name
        self.emb_dim = emb_dim
        self.latent_ndim = 1
        self.num_patches = 1
        self.patch_size = 32          # total stride; only read by code paths that are off here
        chans = (3, *widths)
        self.blocks = nn.Sequential(*[PreActBlock(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.gem_p = nn.Parameter(torch.tensor(float(gem_p)))
        self.head = nn.Sequential(nn.Linear(widths[-1], emb_dim), nn.GELU(), nn.Linear(emb_dim, emb_dim))
        self.out_norm = nn.LayerNorm(emb_dim) if output_norm else nn.Identity()

    def forward(self, x):
        h = self.blocks(x)
        p = self.gem_p.clamp(min=0.1)
        pooled = h.clamp(min=1e-6).pow(p).mean(dim=(2, 3)).pow(1.0 / p)
        return self.out_norm(self.head(pooled)).unsqueeze(1)


class ConcatARPredictor(nn.Module):
    """forward(x: (B, T, 1, D), c: (B, T, A)) -> (B, T, 1, D); output at frame t predicts frame t + 1."""

    def __init__(self, *, num_frames, input_dim, action_dim, depth=6, heads=6, mlp_ratio=4, dropout=0.0,
                 final_norm=True, output_gate_init=None, num_patches=1, hidden_dim=None, output_dim=None):
        super().__init__()
        assert num_patches == 1, "ConcatARPredictor expects one token per frame"
        width = input_dim + action_dim
        assert width % heads == 0, f"width {width} must be divisible by heads {heads}"
        self.input_dim = input_dim
        self.pos = nn.Parameter(torch.randn(1, num_frames, width) * 0.02)
        layer = nn.TransformerEncoderLayer(width, heads, mlp_ratio * width, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width) if final_norm else nn.Identity()
        self.output_gate_init = output_gate_init
        self.output_gate = (nn.Parameter(torch.full((input_dim,), float(output_gate_init)))
                            if output_gate_init is not None else None)

    def forward(self, x, c):
        b, t, p, d = x.shape
        h = torch.cat([x[:, :, 0], c], dim=-1) + self.pos[:, :t]
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)   # True = blocked
        h = self.norm(self.blocks(h, mask=mask))[..., : self.input_dim]
        if self.output_gate is not None:
            h = h * self.output_gate
        return h.unsqueeze(2)
