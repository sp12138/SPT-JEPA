"""Learn how observed shapes move under applied actions.

An initial training clip supplies moving color regions and an orientation reference.
The action-conditioned predictor queries the observed contour along predicted free
motion. Its two-outcome version minimizes the energy score of the factual future.
"""

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from spatial_world import GeneralWorld
from color_support import align_palette, in_support, register_support


def appearance(image, canonical):
    x = image.float() / 255 if image.dtype == torch.uint8 else image.float()
    if not canonical:
        return x
    attenuation = -x.clamp_min(1 / 255).log()
    magnitude = attenuation.square().sum(1, keepdim=True).add(1e-12).sqrt()
    unit = magnitude.square().sum((-1, -2), keepdim=True) / magnitude.sum(
        (-1, -2), keepdim=True
    ).clamp_min(1e-8)
    return (-attenuation / unit.clamp_min(1e-6)).exp()


def local_vec(x, axis):
    a, b = axis.unbind(-1)
    u, v = x.unbind(-1)
    return torch.stack((a * u + b * v, a * v - b * u), -1)


def global_vec(x, axis):
    a, b = axis.unbind(-1)
    u, v = x.unbind(-1)
    return torch.stack((a * u - b * v, b * u + a * v), -1)


def registered_travel(weights, mass, clip_shape):
    """Measure how far a region moves when translation improves visible overlap."""
    maps = weights.reshape(clip_shape)
    height, width = maps.shape[-2:]
    padded = (2 * height, 2 * width)
    spectrum = np.fft.rfft2(maps, s=padded, axes=(-2, -1))
    reference = spectrum[int(mass.argmax())].conj()
    overlap = np.fft.irfft2(spectrum * reference, s=padded, axes=(-2, -1)).real
    peak_index = overlap.reshape(len(weights), -1).argmax(1)
    row, col = np.unravel_index(peak_index, padded)
    peak = overlap[np.arange(len(weights)), row, col]
    dy = np.where(row <= height, row, row - 2 * height)
    dx = np.where(col <= width, col, col - 2 * width)

    # Occlusion alone can move a centroid. Give a displacement credit only to
    # the extent that it aligns more of the support than zero displacement.
    improvement = (1 - overlap[:, 0, 0] / np.maximum(peak, 1e-8)).clip(0, 1)
    shifts = np.stack((dx, dy), -1) * improvement[:, None]
    return np.linalg.norm(shifts[:, None] - shifts[None, :], axis=-1).max()


def transport_fraction(weights, clip_shape):
    """Fraction of observed regional change explained by translating surviving support."""
    maps = weights.reshape(clip_shape)
    height, width = maps.shape[-2:]
    padded = (2 * height, 2 * width)
    spectra = np.fft.rfft2(maps, s=padded, axes=(-2, -1))
    correlation = np.fft.irfft2(
        spectra[1:] * spectra[:-1].conj(), s=padded, axes=(-2, -1)
    ).real
    peak = correlation.reshape(len(correlation), -1).max(1)
    stationary = correlation[:, 0, 0]
    energy = (maps * maps).sum((-1, -2))
    change = (energy[1:] + energy[:-1] - 2 * stationary).clip(0).sum()
    return float((2 * (peak - stationary).clip(0).sum()) / max(1e-8, change))


def transport_group(indices, fractions):
    """Separate transport-dominated and visibility-dominated modes within this one clip."""
    values = np.asarray(fractions)
    if len(values) == 0 or values.max() <= 1e-8:
        return []
    if values.min() == values.max():
        return list(indices)
    ordered = np.sort(values)
    cuts = np.flatnonzero(np.diff(ordered) > 0) + 1
    error = [
        np.square(ordered[:i] - ordered[:i].mean()).sum()
        + np.square(ordered[i:] - ordered[i:].mean()).sum()
        for i in cuts
    ]
    threshold = ordered[cuts[int(np.argmin(error))]]
    return [idx for idx, fraction in zip(indices, values) if fraction >= threshold]


def discover(frame, clip, *, registered=False, transport=False):
    """Identify observable color modes in one training trajectory. No physical labels."""
    if registered and transport:
        raise ValueError("Choose one motion criterion for the calibration clip")
    frame = np.asarray(frame, dtype=np.float32)
    q = np.rint(frame / 16).astype(int)
    ids = q[..., 0] * 289 + q[..., 1] * 17 + q[..., 2]
    counts = np.bincount(ids.ravel(), minlength=17**3)
    modes = []
    for label in np.argsort(-counts):
        if counts[label] < frame.shape[0] * frame.shape[1] / 2048:
            break
        color = np.array([label // 289, label // 17 % 17, label % 17]) * 16.0
        if any(np.linalg.norm(color - other) < 56 for other in modes):
            continue
        modes.append(color)
    colors = np.clip(np.array(modes), 0, 255)
    distances = np.linalg.norm(colors[:, None] - colors[None, :], axis=-1)
    np.fill_diagonal(distances, np.inf)
    radii = distances.min(1) / 2
    yy, xx = np.indices(clip.shape[1:3])
    xy = np.stack((xx, yy), -1).reshape(-1, 2)
    moving = []
    indices, fractions = [], []
    for i, (c, radius) in enumerate(zip(colors, radii)):
        d = np.square(clip.astype(np.float32) - c).sum(-1)
        weights = np.maximum(0, 1 - d / radius**2).reshape(len(clip), -1)
        mass = weights.sum(1)
        if np.min(mass) <= 0:
            continue
        if transport:
            indices.append(i)
            fractions.append(transport_fraction(weights, clip.shape[:3]))
            continue
        if registered:
            travel = registered_travel(weights, mass, clip.shape[:3])
        else:
            centers = weights @ xy / mass[:, None]
            travel = np.linalg.norm(centers[:, None] - centers[None, :], axis=-1).max()
        if travel > np.sqrt(mass.mean() / np.pi):
            moving.append(i)
    if transport:
        moving = transport_group(indices, fractions)
    if not moving:
        raise ValueError("No persistent moving region in the calibration clip")
    return colors[moving].tolist(), radii[moving].tolist()


class BodyObservation(nn.Module):
    def __init__(self, colors, radii):
        super().__init__()
        self.register_buffer("colors", torch.as_tensor(colors, dtype=torch.float))
        self.register_buffer("radii", torch.as_tensor(radii, dtype=torch.float))
        axis = torch.linspace(-1, 1, 64)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), -1).flatten(0, 1))

    def moments(self, image):
        x = image.float().reshape(len(image), -1, 3)
        w = (
            1
            - (x[:, None] - self.colors[None, :, None]).square().sum(-1)
            / self.radii[None, :, None].square()
        ).clamp_min(0)
        mass = w.sum(-1, keepdim=True)
        w = w / mass.clamp_min(1.0e-6)
        center = w @ self.xy
        u, v = (self.xy[None, None] - center.unsqueeze(-2)).unbind(-1)
        radius = (w * (u.square() + v.square())).sum(-1).clamp_min(1.0e-10).sqrt()
        u = u / radius[..., None]
        v = v / radius[..., None]
        # Real/imaginary parts of the second and third complex central moments.
        # Their phases transform by 2*angle and 3*angle respectively.
        u2 = u.square() - v.square()
        v2 = 2 * u * v
        terms = (u2, v2, u2 * u - v2 * v, u2 * v + v2 * u)
        harmonics = torch.stack([(w * m).sum(-1) for m in terms], -1).unflatten(
            -1, (2, 2)
        )
        return center, radius, harmonics, mass.squeeze(-1)


@torch.no_grad()
def calibration(clip, canonical):
    im = appearance(clip, canonical).mul(255).permute(0, 2, 3, 1)
    x = im.cpu().numpy()
    colors, radii = discover(x[0], x)
    base = BodyObservation(colors, radii).to(im.device)
    _, radius, harmonics, mass = base.moments(im)
    strength = harmonics.square().sum(-1).amin(-1) * mass
    ref = strength.argsort(0)[len(im) // 2]
    return dict(
        colors=colors,
        radii=radii,
        templates=harmonics[ref, torch.arange(len(colors))].tolist(),
        extents=radius.median(0).values.tolist(),
        anchor=int(strength.median(0).values.argmax()),
    )


class EpisodeOrientation:
    """Track an observable direction against the first image of each episode."""

    def __init__(self):
        self.reference = None
        self.previous = None
        self.confidence = None
        self.reading_goal = False

    def observe(self, moments, calibrated_logits, basis, directions, count):
        if self.reference is None:
            initial = calibrated_logits.argmax(-1)
            cosine, sine = basis[:, initial].permute(1, 2, 0, 3).unbind(-1)
            real, imag = moments.unbind(-1)
            self.reference = torch.stack(
                (real * cosine + imag * sine, imag * cosine - real * sine), -1
            )
            self.previous = directions[initial]
            contrast = calibrated_logits.amax(-1) - calibrated_logits.amin(-1)
            self.confidence = (1 - (-contrast).exp()).unsqueeze(-1)

        cosine = (moments * self.reference).sum(-1)
        sine = (moments[..., 1] * self.reference[..., 0]
                - moments[..., 0] * self.reference[..., 1])
        coefficients = torch.stack((cosine, sine), -1)
        scores = torch.einsum("bkmd,mtd->bkt", coefficients, basis) * count
        scores = scores + self.previous @ directions.T
        selected = directions[scores.argmax(-1)]
        original = calibrated_logits.softmax(-1) @ directions
        axis = self.confidence * selected + (1 - self.confidence) * original
        if not self.reading_goal:
            self.previous = axis
        return axis


class ImageEncoder(nn.Module):
    def __init__(self, colors, radii, templates, extents, canonical, context):
        super().__init__()
        self.canonical, self.context = canonical, context
        self.register_buffer("colors", torch.tensor(colors) / 255.0)
        self.register_buffer("radii", torch.tensor(radii) / 255.0)
        self.register_buffer("templates", torch.tensor(templates))
        self.register_buffer("extent", torch.tensor(extents))
        coords = torch.linspace(-1, 1, 64)
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), -1).flatten(0, 1))
        angle = torch.arange(120) * 2 * math.pi / 120
        n = torch.tensor([2, 3])[:, None] * angle[None]
        self.register_buffer("basis", torch.stack((n.cos(), n.sin()), -1))
        self.register_buffer("axis", torch.stack((angle.cos(), angle.sin()), -1))
        self.visual = nn.Sequential(
            nn.Conv2d(3, 24, 3, 2, 1),
            nn.GroupNorm(3, 24),
            nn.GELU(),
            nn.Conv2d(24, 32, 3, 2, 1),
            nn.GroupNorm(4, 32),
            nn.GELU(),
        )
        self.weights = nn.Conv2d(32, len(colors), 1)
        nn.init.zeros_(self.weights.weight)
        nn.init.zeros_(self.weights.bias)
        self.readout = (
            nn.Sequential(
                nn.AdaptiveAvgPool2d(4), nn.Flatten(), nn.Linear(32 * 16, context)
            )
            if context
            else None
        )

    def forward(self, rgb):
        x = appearance(rgb, self.canonical)
        supported = hasattr(self, "color_direction")
        if supported:
            x = align_palette(x, self.colors, self.radii)
        with torch.autocast(x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            h = self.visual(x * 2 - 1)
            change = (
                F.interpolate(
                    self.weights(h), (64, 64), mode="bilinear", align_corners=False
                )
                .float()
                .tanh()
            )
            ctx = self.readout(h).float() if self.context else None
        with torch.autocast(x.device.type, enabled=False):
            dist = (x[:, None] - self.colors[None, :, :, None, None]).square().sum(2)
            w = (
                (1 - dist * change.exp() / self.radii.square()[None, :, None, None])
                .clamp_min(0)
                .flatten(2)
            )
            if supported:
                accepted = in_support(
                    x, self.color_direction, self.color_precision, self.color_cutoff
                )
                w = w * accepted.flatten(2)
            pixels = w.sum(-1)
            prob = w / pixels[..., None].clamp_min(1e-6)
            center = prob @ self.xy
            d = self.xy[None, None] - center[..., None, :]
            spread = (prob * d.square().sum(-1)).sum(-1).clamp_min(1e-8).sqrt()
            u, v = (d / spread[..., None, None]).unbind(-1)
            re, im = u.square() - v.square(), 2 * u * v
            means = torch.stack(
                [
                    (prob * q).sum(-1)
                    for q in (re, im, re * u - im * v, re * v + im * u)
                ],
                -1,
            )
            mom = means.unflatten(-1, (2, 2))
            cosine = (mom * self.templates).sum(-1)
            sine = (
                mom[..., 1] * self.templates[..., 0]
                - mom[..., 0] * self.templates[..., 1]
            )
            scores = torch.einsum(
                "bkmd,mtd->bkt", torch.stack((cosine, sine), -1), self.basis
            )
            count = pixels[..., None].clamp(max=256)
            logits = scores * count
            tracker = getattr(self, "episode_orientation", None)
            if tracker is None:
                axis = logits.softmax(-1) @ self.axis
            else:
                axis = tracker.observe(mom, logits, self.basis, self.axis, count)
            pose = torch.cat((center, axis * self.extent[None, :, None]), -1).flatten(1)
            return self.finish(pose, ctx, w, center, axis)

    def finish(self, pose, ctx, w, center, axis):
        return torch.cat((pose, ctx), -1) if ctx is not None else pose


class RegionDynamics(nn.Module):
    def __init__(self, fields, anchor, context, width, action_mean, action_std):
        super().__init__()
        self.fields, self.anchor, self.context = fields, anchor, context
        self.register_buffer("mean", torch.tensor(action_mean))
        self.register_buffer("std", torch.tensor(action_std))
        self.input = nn.Linear(12 * fields + 10, width)
        self.scene = nn.Linear(context, width, bias=False) if context else None
        if self.scene is not None:
            nn.init.zeros_(self.scene.weight)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(width),
                nn.Linear(width, 2 * width),
                nn.GELU(),
                nn.Linear(2 * width, width),
            )
            for _ in range(2)
        )
        self.output = nn.Linear(width, 3 * fields)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)


@torch.no_grad()
def initial_response(clip, logged, config):
    encoder = ImageEncoder(
        config["colors"],
        config["radii"],
        config["templates"],
        config["extents"],
        config["canonical"],
        0,
    )
    centers = encoder(clip).unflatten(-1, (-1, 4))[..., :2]
    n = len(centers) - 1
    controls = torch.as_tensor(logged[: n * 5]).float().reshape(n, 5, 2).sum(1)
    controls = controls / torch.as_tensor(config["action_std"]).mean()
    velocity = centers[1:] - centers[:-1]
    gram = controls.T @ controls
    ridge = torch.eye(2) * gram.trace().clamp_min(1e-8) * 1e-4
    response = torch.linalg.solve(gram + ridge, controls.T @ velocity.flatten(1)).T
    return response.reshape(-1, 2, 2).tolist()


class SurfaceEncoder(ImageEncoder):
    def set_reference(self, anchor, resolution):
        self.anchor = anchor
        self.resolution = resolution
        coords = torch.linspace(-3, 3, resolution)
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        grid = torch.stack((x, y), -1) * self.extent[anchor]
        self.register_buffer("grid", grid)
        self.spatial = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.GELU(), nn.Conv2d(8, 2, 3, padding=1)
        )
        nn.init.zeros_(self.spatial[-1].weight)
        nn.init.zeros_(self.spatial[-1].bias)

    def finish(self, pose, ctx, w, center, axis, ratio=None):
        if self.resolution == 0:
            return super().finish(pose, ctx, w, center, axis)
        ref = axis[:, self.anchor]
        default = torch.zeros_like(ref)
        default[..., 0] = 1
        ref = torch.where(
            ref.norm(dim=-1, keepdim=True) > 0.01, F.normalize(ref, dim=-1), default
        )
        xy = center[:, self.anchor, None, None, :] + global_vec(
            self.grid if ratio is None else self.grid * ratio[:, None, None, :],
            ref[:, None, None, :],
        )
        image = w[:, self.anchor : self.anchor + 1].unflatten(-1, (64, 64))
        occupancy = F.grid_sample(
            image, xy, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        # The two scales span a sharp observed contour and a smooth approach to it.
        base = torch.cat((occupancy, F.avg_pool2d(occupancy, 5, 1, 2)), 1)
        field = base + self.spatial(occupancy)
        obs = super().finish(pose, ctx, w, center, axis)
        return torch.cat((obs, field.flatten(1)), -1)


class SurfaceStep(RegionDynamics):
    def __init__(
        self,
        fields,
        anchor,
        context,
        width,
        action_mean,
        action_std,
        response,
        extent,
        resolution,
    ):
        super().__init__(fields, anchor, context, width, action_mean, action_std)
        self.response = nn.Parameter(torch.tensor(response))
        self.scale = float(extent) * 3
        self.resolution = resolution
        self.query = (
            nn.Linear(fields * 5 * 2, width, bias=False) if resolution else None
        )

    def motion_inputs(self, action, ref):
        applied = (
            action.unflatten(-1, (5, 2)) * self.std + self.mean
        ) / self.std.mean()
        free = (
            torch.einsum("...ti,kji->...ktj", applied, self.response).float().cumsum(-2)
        )
        command = local_vec(applied, ref[..., None, :])
        return free, command

    def hypotheses(self, h, action):
        f = self.fields
        pose = h[..., : 4 * f].unflatten(-1, (f, 4))
        last = pose[..., -1, :, :]
        center = last[..., :2]
        origin = center[..., self.anchor, :]
        axis = last[..., self.anchor, 2:]
        fallback = torch.zeros_like(axis)
        fallback[..., 0] = 1
        ref = torch.where(
            axis.norm(dim=-1, keepdim=True) > 0.01, F.normalize(axis, dim=-1), fallback
        )
        rel = pose[..., :2] - origin[..., None, None, :]
        pos = local_vec(rel, ref[..., None, None, :])
        axes = local_vec(pose[..., 2:], ref[..., None, None, :])
        free, command = self.motion_inputs(action, ref)
        hidden = self.input(
            torch.cat((pos.flatten(-3), axes.flatten(-3), command.flatten(-2)), -1)
        )
        scene = h[..., -1, 4 * f :]
        if self.scene is not None:
            hidden = hidden + self.scene(scene[..., : self.context])
        if self.query is not None:
            field = scene[..., self.context :].reshape(
                -1, 2, self.resolution, self.resolution
            )
            # Both query and reference follow their own learnt free motion before the residual interaction.
            path = center.unsqueeze(-2) + free
            path = path - path[..., self.anchor : self.anchor + 1, :, :]
            points = local_vec(path, ref[..., None, None, :]) / self.scale
            values = F.grid_sample(
                field.float(),
                points.reshape(-1, f, 5, 2),
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(*hidden.shape[:-1], 2 * f * 5)
            hidden = hidden + self.query(values)
        for layer in self.blocks:
            hidden = hidden + layer(hidden)
        change = self.output(hidden).float().unflatten(-1, (f, 3))
        centers = (
            center + free[..., -1, :] + global_vec(change[..., :2], ref[..., None, :])
        )
        spin = change[..., 2]
        axes = global_vec(last[..., 2:], torch.stack((spin.cos(), spin.sin()), -1))
        moved = torch.cat((centers, axes), -1).flatten(-2)
        baseline = torch.cat((center + free[..., -1, :], last[..., 2:]), -1).flatten(-2)
        return baseline, moved, scene, hidden

    def forward(self, h, action):
        _, moved, scene, _ = self.hypotheses(h, action)
        return torch.cat((moved, scene), -1)


class SurfaceWorld(GeneralWorld):
    def __init__(
        self,
        colors,
        radii,
        templates,
        extents,
        anchor,
        response,
        width=128,
        context=32,
        canonical=False,
        resolution=17,
        action_mean=(0.0, 0.0),
        action_std=(1.0, 1.0),
    ):
        super().__init__()
        self.fields = len(colors)
        self.encoder = SurfaceEncoder(
            colors, radii, templates, extents, canonical, context
        )
        self.encoder.set_reference(anchor, resolution)
        self.head = SurfaceStep(
            self.fields,
            anchor,
            context,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            resolution,
        )
        self.observer = nn.Identity()

    def tokens(self, rgb):
        return self.encoder(rgb)

    reference = tokens


class EnergyStep(SurfaceStep):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.event = nn.Linear(self.output.in_features, 1)
        nn.init.zeros_(self.event.weight)
        nn.init.zeros_(self.event.bias)

    def distribution(self, history, action):
        free, interaction, scene, hidden = self.hypotheses(history[..., :-1], action)
        probability = self.event(hidden).float().sigmoid()
        return free, interaction, probability, scene

    def expectation(self, history, free, moved, p, scene):
        difference = moved - free
        mean = free + p * difference
        variance = history[..., -1, -1:].square() + p * (
            1 - p
        ) * difference.square().sum(-1, keepdim=True)
        return torch.cat((mean, scene, variance.clamp_min(1e-12).sqrt()), -1)

    def forward(self, history, action):
        return self.expectation(history, *self.distribution(history, action))


class EnergyWorld(SurfaceWorld):
    head_type = EnergyStep

    def __init__(
        self,
        colors,
        radii,
        templates,
        extents,
        anchor,
        response,
        width=128,
        context=32,
        canonical=False,
        resolution=17,
        action_mean=(0.0, 0.0),
        action_std=(1.0, 1.0),
    ):
        super().__init__(
            colors,
            radii,
            templates,
            extents,
            anchor,
            response,
            width,
            context,
            canonical,
            resolution,
            action_mean,
            action_std,
        )
        self.head = self.head_type(
            self.fields,
            anchor,
            context,
            width,
            action_mean,
            action_std,
            response,
            extents[anchor],
            resolution,
        )

    def tokens(self, rgb):
        z = self.encoder(rgb)
        return torch.cat((z, torch.zeros_like(z[..., :1])), -1)

    reference = tokens

    def energy_loss(self, images, actions, indices=None):
        b, t = images.shape[:2]
        z = self.tokens(images.flatten(0, 1)).unflatten(0, (b, t))
        history = z[:, :3]
        selected = list(range(actions.shape[1])) if indices is None else indices
        loss = []
        for step, u in enumerate(actions.unbind(1)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                free, moved, p, scene = self.head.distribution(history, u)
            next_state = self.head.expectation(history, free, moved, p, scene)
            if step in selected:
                target = z[:, 3 + selected.index(step), : 4 * self.fields].detach()
                e0, e1, between = free - target, moved - target, moved - free
                if hasattr(self, "training_chart"):
                    e0, e1, between = (
                        error @ self.training_chart for error in (e0, e1, between)
                    )
                d0 = torch.linalg.vector_norm(e0, dim=-1, keepdim=True)
                d1 = torch.linalg.vector_norm(e1, dim=-1, keepdim=True)
                diversity = torch.linalg.vector_norm(between, dim=-1, keepdim=True)
                loss.append(
                    ((1 - p) * d0 + p * d1 - p * (1 - p) * diversity)
                    / math.sqrt(4 * self.fields)
                )
            history = torch.cat((history[:, 1:], next_state[:, None]), 1)
        return torch.stack(loss).mean()


class SupportedEnergyWorld(EnergyWorld):
    def __init__(self, color_direction, color_precision, color_cutoff, **config):
        super().__init__(**config)
        register_support(self.encoder, color_direction, color_precision, color_cutoff)
