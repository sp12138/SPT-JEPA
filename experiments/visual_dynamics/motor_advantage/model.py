"""A sample-level, action-conditioned visual world model on the Fast-LeWM prefix architecture."""

import hashlib
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import ViTConfig, ViTModel

# The two public modules are distributed by their authors at commit 2fc3bcafa4396804b0a747878dfe0ebcf14b3fcd.
source = os.environ.get("FAST_LEWM_SOURCE")
if source is None:
    source = Path(os.environ["SPT_WORKSPACE"]) / "runs/general_rgb_20261201/dec8-push-goal/fast-eval-v1"
source = Path(source)
for file, expected in {
    "jepa.py": "c09732f93cf8e2d7152d1a6a2f36003b9bef0f2786da7bc62c875f4bfbcbdfe7",
    "module.py": "1023040c4bf9d43f7d0427e2a9c435e6fbe94de36bd48a0a234dfff1606b7669",
}.items():
    if hashlib.sha256((source / file).read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected Fast-LeWM revision in {source / file}")
sys.path.insert(0, str(source))
from jepa import JEPA
from module import ARPredictor, Embedder, MLP


class SpatialPrefix(nn.Module):
    def __init__(self, width=192, use_gain=True):
        super().__init__()
        self.width = width
        self.grid = 4
        self.cells = self.grid ** 2
        self.use_gain = use_gain
        if width not in (192, 256):
            raise ValueError("The evaluated widths are 192 and 256.")
        encoder = ViTModel(
            ViTConfig(image_size=224, patch_size=14, hidden_size=width, intermediate_size=4 * width,
                      num_attention_heads=width // 64, num_hidden_layers=12, layer_norm_eps=1.e-12),
            add_pooling_layer=False,
        )
        prefix = Embedder(
            input_dim=20, emb_dim=width, use_positional_encoding=True, temporal_mixer_type="transformer",
            transformer_depth=3, transformer_heads=width // 32, transformer_dim_head=32,
            transformer_mlp_dim=4 * width, use_latent_condition=True, latent_dim=width,
        )
        prefix.impl.action_base_dim = 4
        prefix.impl.action_frame_skip = 5
        predictor = ARPredictor(
            input_dim=width, hidden_dim=width, output_dim=width, depth=6, mlp_dim=width * 2048 // 192,
            value_heads=width // 12, value_dim_head=64, dropout=.1, emb_dropout=0.,
            action_fusion_hidden_dim=4 * width, action_fusion_zero_init=True, token_processing="batch",
        )

        def projection():
            return MLP(input_dim=width, output_dim=width, hidden_dim=width * 2048 // 192, norm_fn=nn.LayerNorm)

        # Initialize the shared prefix network in the same order as the global-readout ablation.
        self.net = JEPA(encoder, predictor, prefix, projection(), projection())
        self.register_buffer("motor_mean", torch.zeros(4))
        self.register_buffer("motor_std", torch.ones(4))
        self.net.projector = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width // self.cells))

    def tokens(self, raw):
        images = F.interpolate(raw.float() / 255, (224, 224), mode="bilinear", align_corners=False, antialias=True)
        mean = images.new_tensor([.485, .456, .406])[:, None, None]
        scale = images.new_tensor([.229, .224, .225])[:, None, None]
        images = (images - mean) / scale
        contextual = self.net.encoder(images, interpolate_pos_encoding=True).last_hidden_state[:, 1:]
        local = self.net.encoder.embeddings.patch_embeddings.projection(images)
        return contextual.transpose(1, 2).reshape_as(local) + local

    def images(self, raw):
        fields = self.tokens(raw.reshape(-1, *raw.shape[-3:]))
        regions = F.adaptive_avg_pool2d(fields, (self.grid, self.grid)).flatten(2).transpose(1, 2)
        codes = F.normalize(self.net.projector(regions).float(), dim=-1) / self.grid
        return codes.reshape(*raw.shape[:-3], self.width)

    def trajectory(self, start, tape):
        """One predicted frame embedding per prefix of five-tick continuous action blocks."""
        words = self.net.action_encoder(tape.flatten(-2), latent=start[:, None])
        flat = self.net.predict(start, words).float()
        regions = F.normalize(flat.reshape(*flat.shape[:-1], self.cells, -1), dim=-1)
        return (regions / self.grid).reshape_as(flat)

    def recognize_crops(self, raw, regions):
        batch, channels, height, width = raw.shape
        g = self.grid
        tiles = (raw.reshape(batch, channels, g, height // g, g, width // g)
                 .permute(0, 2, 4, 1, 3, 5).reshape(batch, self.cells, channels, height // g, width // g))
        index = torch.randint(self.cells, (batch, 4), device=raw.device)
        crops = tiles[torch.arange(batch, device=raw.device)[:, None], index]
        crop_features = self.tokens(crops.flatten(0, 1)).mean((-1, -2))
        query = F.normalize(self.net.projector(crop_features).float(), dim=-1).reshape(batch, 4, -1)
        table = regions.reshape(batch, self.cells, -1) * g
        scores = (query @ table.transpose(1, 2)) / .12
        # Blank areas can recur. Every byte-identical crop is a correct correspondence.
        positives = (crops.flatten(2)[:, :, None] == tiles.flatten(2)[:, None]).all(-1)
        return (scores.logsumexp(-1) - scores.masked_fill(~positives, -torch.inf).logsumexp(-1)).mean(-1)

    def observed_prefixes(self, pictures, tapes, origins):
        """Return a separate loss per recording. The four origins belong to that recording."""
        batch, num_origins = origins.shape
        codes = self.images(pictures)
        prediction = self.trajectory(codes[:, 0], tapes)
        error = (prediction - codes[:, 1:].detach()).square().sum(-1).mean(1)
        forward = error.reshape(batch, num_origins).mean(1)
        identity = self.recognize_crops(pictures[::num_origins, 0], codes[::num_origins, 0])
        return forward + identity, torch.stack((forward.detach(), identity.detach()), dim=1)

    def randomized(self, before, after, programs):
        """All programs have the same start and continuation. Only programs[:, 0] was issued."""
        start, observed = self.images(torch.stack((before, after), dim=1)).unbind(1)
        chosen = self.trajectory(start, programs[:, 0])[:, -1]
        batch, count = programs.shape[:2]
        with torch.no_grad():
            source = start[:, None].expand(-1, count - 1, -1).reshape(-1, self.width)
            alternatives = self.trajectory(source, programs[:, 1:].flatten(0, 1))[:, -1]
            blind = alternatives.reshape(batch, count - 1, -1).mean(1)
        forward = (chosen - observed.detach()).square().sum(-1)
        # The gradient sent to the observation is twice (blind - chosen), with neither forecast updated by this term.
        gain = ((observed - chosen.detach()).square() - (observed - blind).square()).sum(-1)
        loss = forward + gain if self.use_gain else forward
        return loss, torch.stack((forward.detach(), gain.detach()), dim=1)

    @torch.inference_mode()
    def see(self, pixels):
        z = self.images(pixels)
        return torch.stack((z, torch.zeros_like(z)), dim=-2)

    def prepare(self, observation):
        return observation[:, 0]

    @torch.inference_mode()
    def forecast(self, start, programs):
        """Squared distance to see(goal) implements goal MSE and the published 2+3 SC penalty."""
        batch, count = programs.shape[:2]
        state = start[:, None].expand(-1, count, -1).flatten(0, 1)
        tapes = programs.flatten(0, 1)
        direct = self.trajectory(state, tapes)[:, -1]
        if tapes.shape[1] == 1:
            chained = direct
        else:
            cut = min(2, tapes.shape[1] - 1)
            middle = self.trajectory(state, tapes[:, :cut])[:, -1]
            chained = self.trajectory(middle, tapes[:, cut:])[:, -1]
        return torch.stack((direct, direct - chained), dim=1).reshape(batch, count, 2, self.width)


class ObservationDropout(SpatialPrefix):
    def observed_prefixes(self, pictures, tape, origin):
        batch, origins = origin.shape
        codes = self.images(pictures)
        horizon = tape.shape[1]
        cut = int(torch.randint(1, horizon + 1, (), device=tape.device))
        first = self.trajectory(codes[:, 0], tape[:, :cut])
        if cut == horizon:
            result = first
        else:
            # One draw per recording. Both choices use only its own history and the same factual tape.
            visible = torch.rand(batch, 1, device=tape.device) < .5
            visible = visible.repeat_interleave(origins, dim=0)
            middle = torch.where(visible, codes[:, cut], first[:, -1])
            following = self.trajectory(middle, tape[:, cut:])
            result = torch.cat((first, following), dim=1)
        error = (result - codes[:, 1:].detach()).square().sum(-1).mean(1)
        forward = error.reshape(batch, origins).mean(1)
        identity = self.recognize_crops(pictures[::origins, 0], codes[::origins, 0])
        return forward + identity, torch.stack((forward.detach(), identity.detach()), dim=1)
