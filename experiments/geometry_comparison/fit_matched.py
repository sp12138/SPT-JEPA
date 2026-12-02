"""Task-isolated training on the exact same step-indexed four-frame windows for every method."""

import argparse
import json
import math
import time
from pathlib import Path
import numpy as np
import torch

from paths import ROOT, STUDY
from spatial_world import ContextWave
from consequence import objective
from slow_svreg import WorldModel

SIZES = {"s": (16, 256), "m": (32, 448), "l": (64, 768)}
METHODS = ["slow", *SIZES, *("prefix-" + name for name in SIZES)]


def atomic_save(value, path):
    partial = path.with_suffix(".partial")
    torch.save(value, partial)
    partial.replace(path)


MILESTONES = (1000, 5000, 12500, 25000, 50000)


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


def train(task, kind, seed, end):
    data = STUDY / (task + "-data") / "train"
    while not (data / "ready.json").exists():
        time.sleep(5)
    lengths = np.load(data / "lengths.npy")
    offsets = np.load(data / "offsets.npy")
    # Same rule as DINO-WM TrajSlicerDataset: reserve all five raw actions for the final frame.
    starts = np.concatenate(
        [
            s + np.arange(n - 19, dtype=np.int64)
            for s, n in zip(offsets, lengths)
            if n >= 20
        ]
    )
    if task == "pusht":
        assert len(starts) == 1981721
    raw = np.load(data / "action.npy")
    mean, std = stats(task, raw)
    a = np.nan_to_num((raw - mean) / std).astype(np.float32)
    del raw
    gpu = torch.device("cuda")
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    moments = torch.Generator(device=gpu).manual_seed(9000 + seed)
    views = torch.Generator(device=gpu).manual_seed(173341 + seed)
    ghosts = torch.Generator(device=gpu).manual_seed(496193 + seed)
    slow = kind == "slow"
    config = (
        {"size": "resnet", "objective": "slow"}
        if slow
        else dict(
            kernel=3,
            embedding=SIZES[kind.removeprefix("prefix-")][0],
            width=SIZES[kind.removeprefix("prefix-")][1],
        )
    )
    model = (WorldModel(**config) if slow else ContextWave(**config)).cuda()
    model.encoder.to(memory_format=torch.channels_last)
    if slow:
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
        storage = torch.empty(pixels.shape, device=gpu, dtype=torch.uint8)
        for j in range(0, len(pixels), 4096):
            storage[j : j + 4096].copy_(
                torch.from_numpy(np.asarray(pixels[j : j + 4096]))
            )
        pixels = storage
    out = STUDY / "training" / task / f"{kind}-seed{seed}"
    assert all(not q.is_symlink() for q in (out, *out.parents))
    out.mkdir(exist_ok=True, parents=True)
    identity = dict(
        task=task,
        kind=kind,
        seed=seed,
        batch=32,
        raw_stride=5,
        history=3,
        predicted_future_frames=(
            "remaining factual suffix, 1 to 3" if kind.startswith("prefix-") else 1
        ),
        windows=len(starts),
        episodes=len(lengths),
        mean=mean.tolist(),
        std=std.tolist(),
        config=config,
        parameters=sum(p.numel() for p in model.parameters()),
        source=Path(__file__).resolve().parent.name,
    )
    json_write(out / "config.json", identity)
    checkpoint = out / "resume.pt"
    first = 0
    if checkpoint.exists():
        st = torch.load(checkpoint, map_location="cpu", weights_only=False)
        assert st["identity"] == identity
        model.load_state_dict(st["model"])
        for op, sv in zip(opts, st["optimizers"]):
            op.load_state_dict(sv)
        if sched:
            sched.load_state_dict(st["scheduler"])
        for rng, k in [(moments, "moments"), (views, "views"), (ghosts, "ghosts")]:
            rng.set_state(st[k])
        torch.set_rng_state(st["cpu_rng"])
        torch.cuda.set_rng_state(st["gpu_rng"])
        first = st["step"]
        del st
    frame_offsets = np.arange(4) * 5
    action_offsets = np.arange(15)
    start_clock = time.monotonic()
    for step in range(first + 1, end + 1):
        rng = np.random.default_rng([22873, seed, step])
        win = starts[rng.integers(len(starts), size=32)]
        rows = win[:, None] + frame_offsets
        controls = (
            torch.from_numpy(a[win[:, None] + action_offsets]).cuda().reshape(32, 3, 10)
        )
        if slow:
            x = torch.from_numpy(pixels[rows]).cuda()
        else:
            x = pixels[torch.from_numpy(rows).cuda()].permute(0, 1, 4, 2, 3)
        for opt in opts:
            opt.zero_grad(set_to_none=True)
        if slow:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model.loss(x, controls, moments)
        else:
            prefix = 3
            if kind.startswith("prefix-"):
                prefix = int(np.random.default_rng([731, seed, step]).integers(1, 4))
                if prefix < 3:
                    x = torch.cat(
                        (x[:, :1].expand(-1, 3 - prefix, -1, -1, -1), x), dim=1
                    )
            loss = objective(
                model, x, controls[:, prefix - 1 :], "ghost", views, ghosts
            )
        loss.backward()
        if not slow:
            torch.nn.utils.clip_grad_norm_(
                [*model.encoder.parameters(), *model.head.parameters()],
                1,
                error_if_nonfinite=True,
            )
            torch.nn.utils.clip_grad_norm_(
                model.observer.parameters(), 1, error_if_nonfinite=True
            )
        for opt in opts:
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
            atomic_save(model.state_dict(), folder / "weights.pt")
            json_write(
                folder / "config.json",
                dict(
                    _target_="world_model.WorldModel"
                    if slow
                    else "context_wave.ContextWave",
                    **config,
                ),
            )
            atomic_save(
                dict(
                    identity=identity,
                    step=step,
                    model=model.state_dict(),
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
    o = p.parse_args()
    train(o.task, o.kind, o.seed, o.until)
