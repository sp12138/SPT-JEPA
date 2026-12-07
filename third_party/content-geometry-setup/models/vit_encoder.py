"""Self-contained ViT encoder trained from scratch (LeWM-style).

Conforms to the InfoJEPA encoder contract used by `train.py` / `VWorldModel`:
  - attributes: `.name`, `.emb_dim`, `.latent_ndim`, `.patch_size`
  - forward(x: (N, 3, H, W)) -> (N, num_patches, emb_dim)
    where num_patches == 1 when `feature == "cls"`.

Optional sparse-stabilization parts (all off by default; models/sparse_stabilization.py):
  - `num_registers` learnable register tokens inside the transformer, excluded from the outputs;
  - `readout_tokens` = K > 0: K learned queries read the patch tokens by cross-attention, so the
    encoder emits K unit tokens (num_patches == K); requires `feature == "patch"`;
  - `usage_gate`: a static hard-concrete gate per output number, owned (saved, optimized) here and
    applied by VWorldModel.encode_obs.

Built from the shared blocks in `models.infojepa_modules` (no timm / HF dependency,
since the cluster image ships transformers==4.21.1 and no timm). A projector MLP
(LayerNorm head) is folded into the encoder so its output is what gets
predicted and regularized.
"""

import math

import torch
import torch.nn as nn
from einops import rearrange

from models.infojepa_modules import MLP, Transformer


class ViTEncoder(nn.Module):
    def __init__(
        self,
        image_size=224,
        patch_size=14,
        dim=192,
        depth=12,
        heads=3,
        mlp_dim=768,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        feature="cls",  # "cls" or "patch"
        proj_hidden=2048,
        proj_dim=None,  # projector output dim; defaults to `dim`
        name="vit_scratch",
        num_registers=0,
        readout_tokens=0,
        readout_heads=6,
        readout_dim_head=64,
        readout_mlp_dim=None,
        usage_gate=False,
        usage_gate_init=0.99,
    ):
        super().__init__()
        assert feature in {"cls", "patch"}, f"feature {feature} not supported"
        assert image_size % patch_size == 0, "image_size must be divisible by patch_size"

        self.name = name
        self.patch_size = patch_size
        self.feature = feature
        self.dim = dim

        grid = image_size // patch_size
        self.grid_size = grid
        num_patches = grid * grid

        proj_dim = proj_dim or dim
        self.emb_dim = proj_dim
        self.latent_ndim = 1 if feature == "cls" else 2
        self.num_patches = 1 if feature == "cls" else num_patches

        # patchify
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)
        self.dropout = nn.Dropout(emb_dropout)

        self.transformer = Transformer(
            input_dim=dim,
            hidden_dim=dim,
            output_dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim_head,
            mlp_dim=mlp_dim,
            dropout=dropout,
            causal=False,
        )

        self.projector = MLP(
            input_dim=dim,
            hidden_dim=proj_hidden,
            output_dim=proj_dim,
            norm_fn=nn.LayerNorm,
        )

        nn.init.trunc_normal_(self.cls_token, std=0.02)

        # Sparse-stabilization parts, built last so that disabled parts leave the RNG stream unchanged.
        self.num_registers = num_registers
        if num_registers > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, num_registers, dim))
            nn.init.trunc_normal_(self.register_tokens, std=0.02)
        self.readout = None
        if readout_tokens > 0:
            from models.sparse_stabilization import TokenReadout
            assert feature == "patch", "a token readout reads patch tokens: use feature=patch"
            self.readout = TokenReadout(dim, readout_tokens, readout_heads, readout_dim_head, readout_mlp_dim)
            self.num_patches = readout_tokens
        self.usage_gate = None
        if usage_gate:
            from models.sparse_stabilization import UsageGate
            self.usage_gate = UsageGate(self.num_patches, proj_dim, init_active=usage_gate_init)

    def interpolate_pos_encoding(self, x, h, w):
        """Interpolate the [patch] part of the pos-embedding to an (h, w) grid."""
        npatch = x.shape[1] - 1
        n = self.pos_embedding.shape[1] - 1
        if npatch == n:
            return self.pos_embedding
        cls_pos = self.pos_embedding[:, :1]
        patch_pos = self.pos_embedding[:, 1:]
        dim = x.shape[-1]
        patch_pos = patch_pos.reshape(
            1, int(math.sqrt(n)), int(math.sqrt(n)), dim
        ).permute(0, 3, 1, 2)
        patch_pos = nn.functional.interpolate(
            patch_pos, size=(h, w), mode="bicubic", align_corners=False
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, h * w, dim)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def forward(self, x):
        """
        x: (N, 3, H, W)
        returns: (N, num_patches, emb_dim)  (num_patches == 1 for CLS)
        """
        b = x.shape[0]
        x = self.patch_embed(x)  # (N, dim, h, w)
        h, w = x.shape[-2], x.shape[-1]
        x = rearrange(x, "n d h w -> n (h w) d")

        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (N, 1 + h*w, dim)
        x = x + self.interpolate_pos_encoding(x, h, w)
        # getattr defaults keep encoders pickled before these options loadable
        registers = getattr(self, "num_registers", 0)
        if registers:
            # registers carry no position, as in Darcet et al.; they sit between CLS and the patches
            x = torch.cat([x[:, :1], self.register_tokens.expand(b, -1, -1), x[:, 1:]], dim=1)
        x = self.dropout(x)

        x = self.transformer(x)  # (N, 1 + registers + h*w, dim)

        readout = getattr(self, "readout", None)
        if self.feature == "cls":
            tokens = x[:, :1]  # (N, 1, dim)
        else:
            tokens = x[:, 1 + registers:]  # (N, h*w, dim)
            if readout is not None:
                tokens = readout(tokens)  # (N, K, dim)

        # projector applied per token
        p = tokens.shape[1]
        tokens = self.projector(rearrange(tokens, "n p d -> (n p) d"))
        tokens = rearrange(tokens, "(n p) d -> n p d", p=p)
        return tokens
