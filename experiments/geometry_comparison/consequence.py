"""Within-clip appearance perturbations and per-example consequence prediction."""

import torch
from torch.nn import functional as F


@torch.no_grad()
def repaint(rgb, generator):
    b, t, c, h, w = rgb.shape
    frame = rgb[:, 0].float().flatten(2) / 255
    pos = torch.randint(h * w, (b, 1, 1), device=rgb.device, generator=generator)
    source = frame.gather(-1, pos.expand(-1, c, -1))
    separation = (frame - source).square().sum(1)
    pick = torch.multinomial(separation + 1e-8, 1, generator=generator)
    dest = frame.gather(-1, pick[:, None].expand(-1, c, -1))
    source = source.reshape(b, 1, c, 1, 1)
    dest = dest.reshape(b, 1, c, 1, 1)
    levels = torch.randint(4, (b, 1, 1, 1), generator=generator, device=rgb.device)
    masks = torch.zeros((b, 1, h, w), device=rgb.device)
    for index, coarse in enumerate((2, 4, 8, 16)):
        noise = torch.rand(
            (b, 1, coarse, coarse), device=rgb.device, generator=generator
        )
        field = F.interpolate(noise, (h, w), mode="bilinear", align_corners=False)
        masks = torch.where(levels == index, field, masks)
    threshold = torch.rand((b, 1, 1, 1), device=rgb.device, generator=generator)
    spatial = (masks > threshold).float()[:, None]
    x = rgb.float() / 255
    # The two observed colours define memberships in this appearance change.
    ds = (x - source).square().sum(2, keepdim=True)
    dt = (x - dest).square().sum(2, keepdim=True)
    weight = dt / (ds + dt).clamp_min(1e-8)
    return (torch.lerp(x, dest, spatial * weight) * 255).round().to(torch.uint8)


@torch.no_grad()
def sensor_view(rgb, rng):
    batch, _, _, height, width = rgb.shape

    def draw(*dims):
        return torch.rand(dims, generator=rng, device=rgb.device)

    painted = repaint(rgb, rng).float() / 255
    original = rgb.float() / 255
    row = torch.arange(height, device=rgb.device)[None, :, None] / height
    col = torch.arange(width, device=rgb.device)[None, None, :] / width
    y, x, sy, sx, opacity, active, exposure = draw(7, batch, 1, 1).unbind(0)
    region = ((row - y).abs() <= 0.05 + 0.4 * sy) & ((col - x).abs() <= 0.05 + 0.4 * sx)
    mix = (region * opacity * (active > 0.2))[:, None, None]
    scene = torch.lerp(original, painted, mix)
    power = torch.where(active > 0.2, 2.0 ** (2 * exposure - 1), 1.0)[:, None, None]
    return (scene.pow(power) * 255).round().to(torch.uint8)


def ghost_view(rgb, generator):
    """Overlay one translated copy of the clip's first observation at a constant opacity."""
    if rgb.ndim != 5 or rgb.shape[2] != 3 or rgb.dtype != torch.uint8:
        raise ValueError("Expected uint8 RGB clips in B,T,3,H,W order")
    if generator is None:
        raise ValueError("A dedicated generator is required for a repeatable overlay")
    batch, _, channels, height, width = rgb.shape
    device = rgb.device
    dy = torch.randint(height, (batch, 1, 1), device=device, generator=generator)
    dx = torch.randint(width, (batch, 1, 1), device=device, generator=generator)
    rows = (torch.arange(height, device=device)[None, :, None] - dy) % height
    cols = (torch.arange(width, device=device)[None, None, :] - dx) % width
    source = (rows * width + cols).flatten(1)[:, None, :].expand(-1, channels, -1)
    layer = (
        rgb[:, 0]
        .flatten(2)
        .gather(2, source)
        .reshape(batch, 1, channels, height, width)
    )
    opacity = torch.rand((batch, 1, 1, 1, 1), device=device, generator=generator) * 0.5
    return torch.lerp(rgb.float(), layer.float(), opacity).round().to(torch.uint8)


def objective(model, rgb, actions, style, view_rng, ghost_rng=None):
    batch, time = rgb.shape[:2]
    mixed = ghost_view(rgb, ghost_rng)
    z = model.reference(mixed.flatten(0, 1)).unflatten(0, (batch, time))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model.simulate(z[:, :3], actions)
    err = (
        (pred - z[:, 3:].detach())
        .unflatten(-1, (-1, model.fields))
        .square()
        .mean((1, 2))
    )
    motion = (
        (z[:, 3:] - z[:, 2:3]).unflatten(-1, (-1, model.fields)).square().mean((1, 2))
    )
    gain = ((err + 1e-4).log() - (motion + 1e-4).log()).mean()

    # Use the same physical history/actions and self-measured natural observations.
    with torch.no_grad():
        target = model.reference(rgb[:, 2:].flatten(0, 1)).unflatten(
            0, (batch, time - 2)
        )
        measured = sensor_view(rgb[:, :3], view_rng)
    h = model.tokens(measured.flatten(0, 1)).unflatten(0, (batch, 3))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = model.observed_forecast(h, actions)
    return gain + (predicted - target).square().flatten(1).mean(-1).mean()
