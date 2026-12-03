"""Common four-frame factual training windows, five raw controls per visual step."""

import argparse
import json
import time
from functools import partial
import numpy as np
import torch
from torch.nn import functional as F
from fit_matched import stats, atomic_save, json_write
from projected_world import ProjectedWorld, configuration as projected_configuration
from intrinsic_world import IntrinsicWorld, configuration as intrinsic_configuration
from paths import ROOT, STUDY


def sources(task):
    """Yield RGB, executed commands and train-only episode boundaries."""
    if task != "metaworld":
        root = STUDY / (task + "-data") / "train"
        pixels = np.load(root / "rgb64.npy", mmap_mode="r")
        actions = np.load(root / "action.npy", mmap_mode="r")
        offsets, lengths = (
            np.load(root / (name + ".npy")) for name in ("offsets", "lengths")
        )
        yield pixels, actions, list(zip(offsets, lengths))
        return
    for idx in range(12):
        root = ROOT / "data/metaworld-native-rgb128-20261106-v1" / str(idx)
        manifest = json.loads((root / "manifest.json").read_text())
        assert manifest["passed"] and manifest["physical_stride"] == 1
        episodes = [
            (r["offset"], r["length"])
            for r in manifest["records"]
            if r["split"] == "train"
        ]
        yield (
            np.load(root / "pixels.npy", mmap_mode="r"),
            np.load(root / "known_input.npy", mmap_mode="r"),
            episodes,
        )


def dataset(task):
    parts, blocks, starts = [], [], []
    cursor = 0
    first_length = None
    mean, std = (0, 1) if task == "metaworld" else stats(task, None)
    for rgb, act, episodes in sources(task):
        indices = []
        for offset, n in episodes:
            if n < 20:
                continue
            frames = np.arange(offset, offset + n, 5, dtype=np.int64)
            indices.append(frames)
            cmds = np.minimum(frames[:, None] + np.arange(5), offset + n - 1)
            blocks.append(
                np.nan_to_num((act[cmds] - mean) / std)
                .astype(np.float32)
                .reshape(len(frames), -1)
            )
            starts.append(cursor + np.arange(0, n - 19, 5, dtype=np.int64) // 5)
            cursor += len(frames)
            if first_length is None:
                first_length = len(frames)
        indices = np.concatenate(indices)
        storage = torch.empty(
            (len(indices), 64, 64, 3), dtype=torch.uint8, device="cuda"
        )
        for j in range(0, len(indices), 1024):
            chunk = torch.from_numpy(rgb[indices[j : j + 1024]]).cuda()
            if chunk.shape[1:3] != (64, 64):
                chunk = (
                    F.avg_pool2d(chunk.float().permute(0, 3, 1, 2), 2)
                    .round()
                    .byte()
                    .permute(0, 2, 3, 1)
                )
            storage[j : j + len(chunk)].copy_(chunk)
        parts.append(storage)
    windows = np.concatenate(starts)
    if task == "pusht":
        assert len(windows) == 404202
    pixels = parts[0] if len(parts) == 1 else torch.cat(parts)
    controls = torch.from_numpy(np.concatenate(blocks)).cuda()
    return pixels, controls, windows, first_length


def calibration_span(task, episode):
    """Locate a training episode in the stride-five array without resampling any windows."""
    index = offset = 0
    for _, _, episodes in sources(task):
        for _, raw_length in episodes:
            if raw_length < 20:
                continue
            length = (int(raw_length) + 4) // 5
            if index == episode:
                return offset, length
            offset += length
            index += 1
    raise ValueError(
        f"Calibration episode {episode} is outside the {index} training episodes"
    )


def run(task, width, seed, end, model_type="projected", calibration_episode=0):
    classes = {
        "projected": (ProjectedWorld, projected_configuration),
        "intrinsic": (IntrinsicWorld, intrinsic_configuration),
        "intrinsic-transport": (
            IntrinsicWorld,
            partial(intrinsic_configuration, transport=True),
        ),
        "intrinsic-material": (
            IntrinsicWorld,
            partial(intrinsic_configuration, registered=True),
        ),
    }
    world_class, configuration = classes[model_type]
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    images, actions, windows, n = dataset(task)
    offset, length = (
        calibration_span(task, calibration_episode) if calibration_episode else (0, n)
    )
    selection = slice(offset, offset + length)
    clip = images[selection].permute(0, 3, 1, 2)
    config = configuration(clip, actions[selection], width)
    model = world_class(**config).cuda()
    with torch.no_grad():
        model.fit_units(clip, actions[selection])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    out = STUDY / f"training-{model_type}" / task / f"w{width}-seed{seed}"
    if calibration_episode:
        out = out / f"clip-{calibration_episode}"
    assert not any(p.is_symlink() for p in (out, *out.parents))
    out.mkdir(exist_ok=True, parents=True)
    meta = dict(
        task=task,
        config=config,
        seed=seed,
        windows=len(windows),
        batch=32,
        phase=0,
        stride=5,
        source=__file__,
        parameter_count=sum(p.numel() for p in model.parameters()),
    )
    if calibration_episode or model_type in (
        "intrinsic-material",
        "intrinsic-transport",
    ):
        meta["calibration_episode"] = calibration_episode
    target = "intrinsic.World" if world_class is IntrinsicWorld else "projected.World"
    card = out / "config.json"
    if card.exists() and json.loads(card.read_text()) != meta:
        raise ValueError(f"Existing run has different training provenance: {out}")
    ck = out / "resume.pt"
    step = 0
    if ck.is_file():
        state = torch.load(ck, map_location="cpu", weights_only=False)
        assert state["meta"] == meta
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        step = state["step"]
    if not card.exists():
        json_write(card, meta)
    start = time.monotonic()
    while step < end:
        step += 1
        rng = np.random.default_rng([22873, seed, step])
        win = windows[rng.integers(len(windows), size=32)]
        idx = torch.as_tensor(win[:, None] + np.arange(4), device="cuda")
        batch = images[idx].permute(0, 1, 4, 2, 3)
        ctrl = actions[idx[:, :3]]
        prefix = int(np.random.default_rng([731, seed, step]).integers(1, 4))
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(batch, ctrl, prefix)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 100 == 0:
            json_write(
                out / "progress.json",
                dict(
                    step=step,
                    loss=float(loss.detach()),
                    elapsed=time.monotonic() - start,
                ),
            )
        if step in (250, 1000, 2500, 5000, 12500, 25000, 50000) or step == end:
            dest = out / f"step-{step:06}"
            dest.mkdir(exist_ok=True)
            atomic_save(model.state_dict(), dest / "weights.pt")
            json_write(dest / "config.json", dict(_target_=target, **config))
            atomic_save(
                dict(
                    step=step,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    cpu_rng=torch.get_rng_state(),
                    gpu_rng=torch.cuda.get_rng_state(),
                    meta=meta,
                ),
                ck,
            )
            json_write(dest / "ready.json", dict(step=step))
            print(task, width, seed, step, float(loss.detach()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("pusht", "tworoom", "metaworld"))
    p.add_argument("width", type=int)
    p.add_argument("seed", type=int)
    p.add_argument("end", type=int)
    p.add_argument(
        "--model-type",
        choices=("projected", "intrinsic", "intrinsic-material", "intrinsic-transport"),
        default="projected",
    )
    p.add_argument("--calibration-episode", type=int, default=0)
    run(**vars(p.parse_args()))
