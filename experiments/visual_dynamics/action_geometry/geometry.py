"""Learn actuator motion and the unoriented local geometry of observed visual transitions."""
import torch
from torch import nn
from torch.nn import functional as F


def block(s, t, stride=1):
    return nn.Sequential(
        nn.Conv2d(s, t, 3, stride, 1, bias=False),
        nn.GroupNorm(8, t),
        nn.SiLU(),
    )


class VisualFeatures(nn.Module):
    """Keep position information in the features used by both visual readouts."""
    def __init__(self, width):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.PixelUnshuffle(2),
            block(12, width),
            block(width, width, 2),
            block(width, 2 * width),
            block(2 * width, 2 * width, 2),
            block(2 * width, 2 * width),
        )
        self.local = nn.Conv2d(2 * width, 16, 1)
        self.summary = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 8 * 8, 4 * width), nn.LayerNorm(4 * width), nn.SiLU()
        )

    def forward(self, pixels):
        spatial = self.trunk(pixels.float() / 127.5 - 1.)
        return self.summary(self.local(spatial))


def projector(direction):
    axis = F.normalize(direction, dim=-1, eps=1.e-5)
    return axis.unsqueeze(-1) * axis.unsqueeze(-2)


class PulseCoordinates(nn.Module):
    """A separately optimized instantaneous inverse for a single self-issued held input."""
    def __init__(self, width):
        super().__init__()
        self.vision = VisualFeatures(width)
        self.head = nn.Linear(4 * width, 4, bias=False)

    def forward(self, pixels):
        return self.head(self.vision(pixels)).float()

    def fit_pulse(self, start, end, control, ticks):
        # No ordinary recordings or their actions enter this head.
        x, y = self(torch.cat([start, end]).detach()).chunk(2)
        impulse = control * ticks[:, None] / 10
        residual = (y - x) - impulse
        return F.smooth_l1_loss(residual, torch.zeros_like(residual), reduction="none", beta=.10).mean(-1)


class LocalGeometry(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.vision = VisualFeatures(width)
        self.axis = nn.Linear(4 * width, 16)
        self.denoise = nn.Linear(4 * width, 4)

    def features(self, image):
        z = self.vision(image)
        m = self.axis(z).float().reshape(-1, 4, 4)
        return (m + m.transpose(-1, -2)) * .5, self.denoise(z).float()

    def learn(self, readout, pair, clean, perturbed):
        # A recording supplies both endpoints. Swapping them leaves the geometry target unchanged.
        x, y = pair
        with torch.no_grad():
            a, b, anchor, noisy = readout(torch.cat([x, y, clean, perturbed])).chunk(4)
            line = projector(b - a)
        matrix, correction = self.features(torch.cat([x, y, perturbed]))
        left, right, _ = matrix.chunk(3)
        axis_loss = .5 * ((left - line).square() + (right - line).square()).sum((-1, -2))
        restore = F.smooth_l1_loss(correction.chunk(3)[-1], anchor - noisy, reduction="none").sum(-1)
        # Two independent sets of recordings, each loss has its own sample index.
        return axis_loss, restore
