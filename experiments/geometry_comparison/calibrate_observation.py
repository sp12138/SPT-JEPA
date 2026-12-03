"""Attach training-clip color support to a learned dynamics checkpoint without a gradient update."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import numpy as np
import torch
from color_support import calibrate_support
from paths import STUDY
from region_dynamics import appearance
from variants import MODEL_TYPES


def calibrate_observation(parent, output):
    parent, output = parent.absolute(), output.absolute()
    for path in (parent, output):
        if not path.is_relative_to(STUDY.absolute()) or any(
            p.is_symlink() for p in (path, *path.parents)
        ):
            raise ValueError(
                f"Expected a physical path inside the study directory: {path}"
            )
    if output.exists():
        raise FileExistsError(output)
    original = json.loads((parent / "config.json").read_text())
    info = json.loads((parent / "ready.json").read_text())
    task = info["task"]
    if task not in ("pusht", "tworoom") or original["_target_"] != "energy.EnergyWorld":
        raise ValueError("Expected a trained two-outcome region dynamics checkpoint")
    train = STUDY / (task + "-data") / "train"
    first = int(np.load(train / "offsets.npy")[0])
    last = first + int(np.load(train / "lengths.npy")[0])
    frames = np.load(train / "rgb64.npy", mmap_mode="r")[first:last:5].copy()
    clip = torch.from_numpy(frames).permute(0, 3, 1, 2)
    support = calibrate_support(original, appearance(clip, original["canonical"]))
    config = {**original, **support, "_target_": "support.Energy"}
    source_weights = parent / "weights.pt"
    state = torch.load(source_weights, map_location="cpu", weights_only=True)
    for name, values in support.items():
        key = "encoder." + name
        if key in state:
            raise ValueError(f"Parent already contains {key}")
        state[key] = torch.tensor(values, dtype=torch.float32)
    model = MODEL_TYPES[config["_target_"]](
        **{k: v for k, v in config.items() if k != "_target_"}
    )
    model.load_state_dict(state, strict=True)
    metadata = {
        **info,
        "parent": str(parent.relative_to(STUDY.absolute())),
        "weights_sha256": hashlib.sha256(source_weights.read_bytes()).hexdigest(),
        "additional_optimizer_steps": 0,
        "calibration_frames": len(frames),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as working:
        staged = Path(working) / "checkpoint"
        staged.mkdir()
        torch.save(state, staged / "weights.pt")
        (staged / "config.json").write_text(json.dumps(config))
        (staged / "ready.json").write_text(json.dumps(metadata))
        staged.rename(output)
    return metadata


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("parent", type=Path)
    args.add_argument("output", type=Path)
    opts = args.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(calibrate_observation(opts.parent, opts.output)))
