"""Task-isolated training on the exact same step-indexed four-frame windows for every method."""

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch

from paths import ROOT, STUDY
from variants import FAMILY_TARGETS, MODEL_TYPES, SIZES, FIELD_WIDTHS
from consequence import objective


from region_dynamics import calibration, initial_response, appearance
from color_support import calibrate_support

# width, exposure canonicalization, surface-grid resolution, probabilistic head
REGIONS = {
    "support-energy": (128, True, 17, True),
    "support-energy-wide": (320, True, 17, True),
    "support-substep": (64, True, 17, False),
    "support-substep-wide": (128, True, 17, False),
    "stable-16": (16, True, 17, False),
    "stable-32": (32, True, 17, False),
    "stable-640": (640, True, 17, False),
    "stable-small": (64, True, 17, False),
    "stable-medium": (128, True, 17, False),
    "stable-wide": (320, True, 17, False),
    "flow-color": (128, True, 0, False),
    "probe-color": (128, True, 17, False),
    "probe-wide-color": (320, True, 17, False),
    "probe-large-color": (640, True, 17, False),
    "energy-color": (128, True, 0, True),
    "energy-surface-small-color": (64, True, 17, True),
    "energy-surface-color": (128, True, 17, True),
    "energy-surface-wide-color": (320, True, 17, True),
    "energy-surface-large-color": (640, True, 17, True),
}

STEER = {
    "steer-32": 32,
    "steer-64": 64,
    "steer-128": 128,
    "steer-320": 320,
    "steer-raw64": 64,
}
LOCALMAP = {
    "localmap-32": 32,
    "localmap-64": 64,
    "localmap-128": 128,
    "localmap-view64": 64,
    "localmap-order64": 64,
}
UNIT = {"units-32": 32, "units-64": 64, "units-128": 128, "units-raw64": 64}
ANGLES = {
    "mode-1w32": (1, 32),
    "mode-3w64": (3, 64),
    "mode-6w128": (6, 128),
    "mode-8w320": (8, 320),
    "mode-1w64": (1, 64),
    "mode-6w64": (6, 64),
    "mode-raw3w64": (3, 64),
}
STEER.update({k: w for k, (order, w) in ANGLES.items()})
STEER.update(UNIT)
STEER.update(LOCALMAP)
REGIONS.update({k: (w, True, 17, False) for k, w in STEER.items()})

LOADER = {
    "loader-energy": "energy-surface-color",
    "loader-stable": "stable-small",
    "loader-support": "support-substep",
    "allprefix-support": "support-substep",
    "zerofixed-support": "support-substep",
}
RATES = {
    "mixrate-support64": "support-substep",
    "mixrate-support128": "support-substep-wide",
    "mixrate-support320": "support-substep-320",
    "mixrate-fields64": "localmap-64",
    "mixrate-fields128": "localmap-128",
    "rate5-fields64": "localmap-64",
}
REGIONS["support-substep-320"] = (320, True, 17, False)
LOADER.update(RATES)
REGIONS.update({name: REGIONS[recipe] for name, recipe in LOADER.items()})

HARMONICS = {"harmonic": 128, "harmonic-wide": 320, "harmonic-small": 64}
REGIONS.update({k: (w, True, 17, True) for k, w in HARMONICS.items()})

NORMALIZED = {
    "norm-fields32": "localmap-32",
    "norm-fields64": "localmap-64",
    "norm-fields128": "localmap-128",
    "norm-substep64": "support-substep",
    "norm-energy128": "energy-surface-color",
}
REGIONS.update({k: REGIONS[v] for k, v in NORMALIZED.items()})
FIELD_COUNTS = {"cells8": 8, "cells64": 64}
METHODS = [
    *REGIONS,
    *FIELD_COUNTS,
    "slow",
    *SIZES,
    *[f"{family}-{size}" for family in FAMILY_TARGETS if family for size in SIZES],
]


def atomic_save(value, path):
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    partial.replace(path)


MILESTONES = (1000, 5000, 12500, 25000, 50000, 75000, 100000)


def json_write(path, value):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(value, allow_nan=False))
    partial.replace(path)


def stats(task, actions):
    if task == "pusht":
        # Original DINO-WM preprocessing in datasets/pusht_dset.py (relative commands scaled by 100).
        return np.array([-0.0087, 0.0068], np.float32) * 100, np.array(
            [0.2019, 0.2002], np.float32
        ) * 100
    card = json.loads(
        (ROOT / "data/hardtasks-v1/tworoom-metadata/dataset_card.json").read_text()
    )
    return np.float32(card["action_mean"]), np.float32(card["action_std"])


def export_world(folder, model, target, config):
    config_out = dict(_target_=target, **config)
    weights = model.state_dict()
    if hasattr(model, "training_chart"):
        # Export the same geometry used in the loss. The ordinary Euclidean planner consumes it directly.
        w = model.training_chart.detach().cpu()
        config_out = dict(
            _target_="coordinates.CalibratedWorld",
            inner=config_out,
            transform=w.tolist(),
            spread=hasattr(model.head, "expectation"),
        )
        weights = {"world." + k: v for k, v in weights.items()}
        weights.update(
            project=w,
            unproject=torch.linalg.inv(w.double()).float(),
            spread_scale=w.square().sum().div(len(w)).sqrt(),
        )
    atomic_save(weights, folder / "weights.pt")
    json_write(folder / "config.json", config_out)


def train(task, kind, seed, end, phase="all", member=0, cooldown_parent=None):
    if member and (kind != "m" or phase != "all"):
        raise ValueError("Extra coordinates use the medium model on all sample phases")
    data = STUDY / (task + "-data") / "train"
    while not (data / "ready.json").exists():
        time.sleep(5)
    lengths = np.load(data / "lengths.npy")
    offsets = np.load(data / "offsets.npy")
    # Same rule as DINO-WM TrajSlicerDataset: reserve all five raw actions for the final frame.
    stride = 1 if phase == "all" else 5
    starts = np.concatenate(
        [
            s + np.arange(0, n - 19, stride, dtype=np.int64)
            for s, n in zip(offsets, lengths)
            if n >= 20
        ]
    )
    if task == "pusht":
        assert len(starts) == (1981721 if phase == "all" else 404202)
    raw = np.load(data / "action.npy")
    mean, std = stats(task, raw)
    a = np.nan_to_num((raw - mean) / std).astype(np.float32)
    del raw
    gpu = torch.device("cuda")
    torch.set_num_threads(2)
    model_seed = seed + 1009 * member
    torch.manual_seed(model_seed)
    torch.cuda.manual_seed_all(model_seed)
    torch.set_float32_matmul_precision("high")
    moments = torch.Generator(device=gpu).manual_seed(9000 + seed)
    views = torch.Generator(device=gpu).manual_seed(173341 + seed)
    ghosts = torch.Generator(device=gpu).manual_seed(496193 + seed)
    slow = kind == "slow"
    family, _, size = kind.rpartition("-")
    if kind in FIELD_COUNTS or kind in REGIONS:
        family, size = "mass", "m"
    if slow:
        target = "world_model.WorldModel"
        config = {"size": "resnet", "objective": "slow"}
    else:
        target = FAMILY_TARGETS[family]
        embedding, width = (
            (32, FIELD_WIDTHS[size]) if family == "field" else SIZES[size]
        )
        if family == "moving":
            embedding = 32
        config = dict(kernel=3, embedding=embedding, width=width)
        if kind in FIELD_COUNTS:
            config["fields"] = FIELD_COUNTS[kind]
    variable_prefix = family in {"prefix", "mass", "ordered", "moving"}
    if kind in REGIONS:
        recipe = NORMALIZED.get(kind, LOADER.get(kind, kind))
        if kind in LOADER:
            required = "zero" if kind == "zerofixed-support" else "all"
            if phase != required:
                raise ValueError(f"{kind} requires --phase {required}")
            variable_prefix = kind == "allprefix-support"
        elif phase != "zero":
            raise ValueError("The region-motion recipes use --phase zero")
        width, canonical, resolution, probabilistic = REGIONS[kind]
        episode = slice(int(offsets[0]), int(offsets[0] + lengths[0]))
        clip = np.load(data / "rgb64.npy", mmap_mode="r")[episode][::5].copy()
        clip = torch.from_numpy(clip).permute(0, 3, 1, 2)
        if recipe in STEER or recipe in HARMONICS:
            from harmonic_world import initialize_harmonics

            commands = np.load(data / "action.npy", mmap_mode="r")[episode].copy()
            config = initialize_harmonics(clip, commands, mean, std, width, canonical)
            if (
                recipe not in ("steer-raw64", "units-raw64", "mode-raw3w64")
                and recipe not in LOCALMAP
                and recipe not in HARMONICS
            ):
                config.update(calibrate_support(config, appearance(clip, canonical)))
            target = "units.World" if kind in UNIT else "steer.World"
            if recipe in HARMONICS:
                target = "harmonic.HarmonicWorld"
            if kind in ANGLES:
                target = "angular.World"
                config["orders"] = ANGLES[kind][0]
            if recipe in LOCALMAP:
                target = "learned.World"
                config["sorted_input"] = kind == "localmap-order64"
        else:
            config = calibration(clip, canonical)
            config.update(
                width=width,
                context=32,
                canonical=canonical,
                action_mean=mean.tolist(),
                action_std=std.tolist(),
            )
            raw_actions = np.load(data / "action.npy", mmap_mode="r")[episode].copy()
            config["response"] = initial_response(clip, raw_actions, config)
            config["resolution"] = resolution
            target = "energy.EnergyWorld" if probabilistic else "probe.SurfaceWorld"
            if recipe.startswith("stable-"):
                target = "substep.SubstepWorld"
            if recipe.startswith("support-"):
                config.update(calibrate_support(config, appearance(clip, canonical)))
                target = "support.Energy" if probabilistic else "support.Sub"
    model = MODEL_TYPES[target](**config).cuda()
    model.encoder.to(memory_format=torch.channels_last)
    if kind in NORMALIZED:
        from coordinates import transition_whitening

        dims = model.fields * (8 if recipe in STEER else 4)
        with torch.no_grad():
            initial = model.tokens(clip.cuda())[..., :dims]
            model.training_chart = transition_whitening(
                initial[1:] - initial[:-1]
            ).float()
    if end == 0:
        if kind not in REGIONS or cooldown_parent:
            raise ValueError(
                "The initialization control requires a fresh region-motion model"
            )
        folder = (
            STUDY / "initial-models-dec3" / task / f"{kind}-seed{seed}" / "step-000000"
        )
        assert all(not q.is_symlink() for q in (folder, *folder.parents))
        if not (folder / "ready.json").is_file():
            folder.mkdir(exist_ok=True, parents=True)
            export_world(folder, model, target, config)
            json_write(
                folder / "ready.json", dict(step=0, kind=kind, task=task, seed=seed)
            )
        return
    if kind in REGIONS:
        opts = [torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)]
        sched = None
    elif slow:
        opts = [
            torch.optim.Adam(model.encoder.parameters(), lr=0.0001, fused=True),
            torch.optim.AdamW(
                [
                    p
                    for n, p in model.named_parameters()
                    if not n.startswith("encoder.")
                ],
                lr=0.0005,
                fused=True,
            ),
        ]
        sched = None
    else:
        opts = [
            torch.optim.AdamW(
                [
                    dict(params=model.encoder.parameters(), lr=0.00015),
                    dict(params=model.head.parameters(), lr=0.0003),
                    dict(params=model.observer.parameters(), lr=0.0003),
                ],
                fused=True,
            )
        ]
        sched = torch.optim.lr_scheduler.LambdaLR(opts[0], lambda t: 1 / (1 + t / 4096))
    pixels = np.load(data / ("rgb224.npy" if slow else "rgb64.npy"), mmap_mode="r")
    if not slow:
        # Transfer sequential slices to avoid an extra full-dataset CPU allocation.
        kept = (
            np.concatenate(
                [
                    o + np.arange(0, n, 5, dtype=np.int64)
                    for o, n in zip(offsets, lengths)
                ]
            )
            if phase == "zero"
            else None
        )
        num = len(kept) if kept is not None else len(pixels)
        lookup = None
        if kept is not None:
            lookup = np.full(len(pixels), -1, dtype=np.int64)
            lookup[kept] = np.arange(num)
        storage = torch.empty((num, *pixels.shape[1:]), device=gpu, dtype=torch.uint8)
        for j in range(0, num, 4096):
            segment = slice(j, j + 4096) if kept is None else kept[j : j + 4096]
            storage[j : j + 4096].copy_(torch.from_numpy(np.asarray(pixels[segment])))
        pixels = storage
    directory = "training" if phase == "all" else "training-phase0"
    prefix = f"{kind}-view{member}" if member else kind
    if cooldown_parent:
        if kind not in REGIONS or phase != "zero" or end not in (50000, 100000, 150000):
            raise ValueError(
                "Cooldown expects a supported region recipe and an explicit final budget."
            )
        prefix = f"cool{end // 1000}-{prefix}"
    out = STUDY / directory / task / f"{prefix}-seed{seed}"
    assert all(not q.is_symlink() for q in (out, *out.parents))
    out.mkdir(exist_ok=True, parents=True)
    identity = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=32,
        raw_stride="uniform integer in [1,5]" if kind.startswith("mixrate-") else 5,
        history=3,
        predicted_future_frames=(
            "remaining factual suffix, 1 to 3" if variable_prefix else 1
        ),
        windows=len(starts),
        episodes=len(lengths),
        mean=mean.tolist(),
        std=std.tolist(),
        config=config,
        parameters=sum(p.numel() for p in model.parameters()),
        source=Path(__file__).resolve().parent.name,
    )
    if member:
        identity.update(member=member, model_seed=model_seed)
    if cooldown_parent:
        parent = Path(cooldown_parent).resolve(strict=True)
        if not parent.is_relative_to(STUDY.resolve()):
            raise ValueError(
                "The parent optimizer checkpoint must be in the study directory"
            )
        identity["cooldown"] = {
            "steps": end // 10,
            "end": end,
            "parent": str(parent.relative_to(STUDY.resolve())),
        }
    json_write(out / "config.json", identity)
    checkpoint = out / "resume.pt"
    first = 0
    if checkpoint.exists() or cooldown_parent:
        continuing = checkpoint.exists()
        st = torch.load(
            checkpoint if continuing else parent, map_location="cpu", weights_only=False
        )
        if continuing:
            assert st["identity"] == identity
        else:
            original = {k: v for k, v in st["identity"].items() if k != "source"}
            expected = {
                k: v for k, v in identity.items() if k not in ("source", "cooldown")
            }
            if original != expected or st["step"] > end - end // 10:
                raise ValueError(
                    f"Parent is incompatible with this recipe or cooldown boundary at {st['step']}"
                )
            json_write(
                out / "ancestry.json",
                dict(
                    source=st["identity"]["source"],
                    parent_step=st["step"],
                    parent=identity["cooldown"]["parent"],
                    total_updates=end,
                    replay_from=st["step"] + 1,
                ),
            )
        model.load_state_dict(st["model"])
        if kind in NORMALIZED:
            model.training_chart = st["training_chart"].to(gpu)
        for op, sv in zip(opts, st["optimizers"]):
            op.load_state_dict(sv)
        if sched:
            sched.load_state_dict(st["scheduler"])
        for rng, k in [(moments, "moments"), (views, "views"), (ghosts, "ghosts")]:
            rng.set_state(st[k])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state(st["gpu_rng"])
        first = st["step"]
        if first > end:
            raise ValueError("The checkpoint is already past the requested endpoint")
        del st
    frame_offsets = np.arange(4) * 5
    action_offsets = np.arange(15)
    start_clock = time.monotonic()
    for step in range(first + 1, end + 1):
        rng = np.random.default_rng([22873, seed, step])
        win = starts[rng.integers(len(starts), size=32)]
        if kind.startswith("mixrate-"):
            # Equal numbers of RGB observations and updates. Only the distance between them changes.
            frame_stride = int(
                np.random.default_rng([41971, seed, step]).integers(1, 6)
            )
            frame_offsets = np.arange(4) * frame_stride
            action_offsets = np.arange(3 * frame_stride)
        rows = win[:, None] + frame_offsets
        controls = (
            torch.from_numpy(a[win[:, None] + action_offsets]).cuda().reshape(32, 3, -1)
        )
        if slow:
            x = torch.from_numpy(pixels[rows]).cuda()
        else:
            if lookup is not None:
                rows = lookup[rows]
                assert rows.min() >= 0
            x = pixels[torch.from_numpy(rows).cuda()].permute(0, 1, 4, 2, 3)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if slow:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.loss(x, controls, moments)
        else:
            prefix = 3
            if variable_prefix:
                prefix = int(np.random.default_rng([731, seed, step]).integers(1, 4))
                if prefix < 3:
                    x = torch.cat(
                        (x[:, :1].expand(-1, 3 - prefix, -1, -1, -1), x), dim=1
                    )
            applied = controls[:, prefix - 1 :]
            if kind in REGIONS:
                if kind == "localmap-view64":
                    # A single camera per physical clip. No external images, labels or batch statistics.
                    gain = (
                        (
                            torch.rand(
                                (len(x), 1, 3, 1, 1), device=x.device, generator=views
                            )
                            - 0.5
                        )
                        .mul(0.8)
                        .exp()
                    )
                    x = (x.float() / 255).pow(gain)
                if kind in NORMALIZED and not probabilistic:
                    batch, frames = x.shape[:2]
                    z = model.tokens(x.flatten(0, 1)).unflatten(0, (batch, frames))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        pred = model.simulate(z[:, :3], applied)
                    error = (
                        pred[..., :dims] - z[:, 3:, :dims].detach()
                    ) @ model.training_chart
                    loss = error.square().mean(-1).add(1e-10).sqrt().mean()
                elif recipe in STEER:
                    loss = model.consequence_loss(x, applied)
                elif probabilistic:
                    loss = model.energy_loss(x, applied)
                else:
                    batch, frames = x.shape[:2]
                    z = model.tokens(x.flatten(0, 1)).unflatten(0, (batch, frames))
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        predicted = model.simulate(z[:, :3], applied)
                    pose_dim = 4 * model.fields
                    error = predicted[..., :pose_dim] - z[:, 3:, :pose_dim].detach()
                    loss = error.square().mean(-1).add(1e-10).sqrt().mean()
            else:
                loss = objective(model, x, applied, "ghost", views, ghosts)
        loss.backward()
        if not slow:
            torch.nn.utils.clip_grad_norm_(
                [*model.encoder.parameters(), *model.head.parameters()],
                1,
                error_if_nonfinite=True,
            )
            observer_parameters = list(model.observer.parameters())
            if observer_parameters:
                torch.nn.utils.clip_grad_norm_(
                    observer_parameters, 1, error_if_nonfinite=True
                )
        for opt in opts:
            if cooldown_parent:
                fraction = min(1.0, (end - step) / (end // 10))
                for group in opt.param_groups:
                    group["lr"] = 3e-4 * fraction
            opt.step()
        if sched:
            sched.step()
        if step == 1 or step % 250 == 0:
            v = float(loss.detach())
            assert math.isfinite(v)
            json_write(
                out / "progress.json",
                dict(
                    step=step,
                    loss=v,
                    sec_per_step=(time.monotonic() - start_clock) / (step - first),
                ),
            )
        if step in MILESTONES or step == end:
            folder = out / f"step-{step:06d}"
            folder.mkdir(exist_ok=True)
            export_world(folder, model, target, config)
            atomic_save(
                dict(
                    identity=identity,
                    step=step,
                    model=model.state_dict(),
                    **(
                        {"training_chart": model.training_chart.detach().cpu()}
                        if kind in NORMALIZED
                        else {}
                    ),
                    optimizers=[o.state_dict() for o in opts],
                    scheduler=sched.state_dict() if sched else None,
                    moments=moments.get_state(),
                    views=views.get_state(),
                    ghosts=ghosts.get_state(),
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    sampling="step-indexed",
                ),
                checkpoint,
            )
            json_write(
                folder / "ready.json", dict(step=step, kind=kind, task=task, seed=seed)
            )
    json_write(out / "done.json", dict(step=end))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pusht", "tworoom"])
    p.add_argument("kind", choices=METHODS)
    p.add_argument("seed", type=int)
    p.add_argument("--until", default=50000, type=int)
    p.add_argument("--phase", choices=["all", "zero"], default="all")
    p.add_argument("--member", choices=range(4), type=int, default=0)
    p.add_argument(
        "--cooldown-parent",
        type=Path,
        help="Full optimizer state for a separate final-10% linear cooldown branch",
    )
    o = p.parse_args()
    train(o.task, o.kind, o.seed, o.until, o.phase, o.member, o.cooldown_parent)
