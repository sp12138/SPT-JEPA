"""Fit an invertible latent readout from one training episode, with no optimizer updates."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from coordinates import CalibratedWorld, transition_whitening
from paths import STUDY
from variants import MODEL_TYPES


@torch.inference_mode()
def export(parent, output, episode=0):
    parent, output = parent.absolute(), output.absolute()
    for p in (parent, output):
        if not p.is_relative_to(STUDY.absolute()) or any(
            q.is_symlink() for q in (p, *p.parents)
        ):
            raise ValueError(f"Expected a physical path inside the study: {p}")
    if output.exists():
        raise FileExistsError(output)
    recipe = json.loads((parent / "config.json").read_text())
    provenance = json.loads((parent / "ready.json").read_text())
    ctor = dict(recipe)
    model = MODEL_TYPES[ctor.pop("_target_")](**ctor).cuda().eval()
    state = torch.load(parent / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    if not hasattr(model, "fields") or not hasattr(model.head, "anchor"):
        raise ValueError("Expected region dynamics with explicit evolving coordinates")
    dims = getattr(
        model,
        "dim",
        model.fields
        * (8 if hasattr(model.head, "orders") or hasattr(model.head, "freq") else 4),
    )
    spread = hasattr(model.head, "expectation")
    train = STUDY / (provenance["task"] + "-data") / "train"
    start = int(np.load(train / "offsets.npy")[episode])
    count = int(np.load(train / "lengths.npy")[episode])
    frames = np.load(train / "rgb64.npy", mmap_mode="r")[
        start : start + count : 5
    ].copy()
    image = torch.from_numpy(frames).cuda().permute(0, 3, 1, 2).float() / 255
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model.tokens(image)[..., :dims]
    w = transition_whitening(z[1:] - z[:-1]).float().cpu()
    config = dict(
        _target_="coordinates.CalibratedWorld",
        inner=recipe,
        transform=w.tolist(),
        spread=spread,
    )
    child = CalibratedWorld(recipe, config["transform"], spread)
    child.world.load_state_dict(state)
    metadata = {
        **provenance,
        "parent": str(parent.relative_to(STUDY.absolute())),
        "parent_sha256": hashlib.sha256(
            (parent / "weights.pt").read_bytes()
        ).hexdigest(),
        "calibration_episode": episode,
        "calibration_frames": len(frames),
        "additional_optimizer_steps": 0,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dst = Path(tmp) / "checkpoint"
        dst.mkdir()
        torch.save(child.state_dict(), dst / "weights.pt")
        (dst / "config.json").write_text(json.dumps(config))
        (dst / "ready.json").write_text(json.dumps(metadata))
        dst.rename(output)
    return metadata


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--episode", type=int, default=0)
    a = p.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    print(json.dumps(export(a.parent, a.output, a.episode)))
