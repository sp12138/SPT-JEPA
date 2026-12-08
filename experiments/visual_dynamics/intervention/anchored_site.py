"""Learn the point acted on in the source photograph of a motor intervention."""

from pathlib import Path
import os
import sys
import numpy as np

RUN = Path.cwd() / "runs/visual_dynamics_20261209"
SCENES = {"pusht": 96, "tworoom": 72, "metaworld": 200}


def downsample(array):
    return array.reshape(*array.shape[:-2], 48, 2, 48, 2).mean((-3, -1))


def departed(source, positive, negative):
    # If both excursions expose the same background, the old material belonged
    # to the supplied photograph. Its two new positions do not get source labels.
    a = np.abs(source - positive).mean(-1)
    b = np.abs(source - negative).mean(-1)
    disagreement = np.abs(positive - negative).mean(-1)
    overlap = np.minimum(a, b)
    return np.maximum(overlap - 0.013, 0) * overlap / (overlap + disagreement + 1e-5)


def labels(record, order):
    frames = record.astype(np.float32) / 255
    initial, positive, negative = frames[:-1:3], frames[1::3], frames[2::3]
    strength = downsample(np.abs(positive - negative).mean(-1))
    mass = strength**1.55
    p = mass / (mass.sum((-1, -2), keepdims=True) + 1e-8)
    concentration = np.sqrt((p * p).sum((-1, -2)))
    visible = np.minimum(strength.max((-1, -2)) / 0.05, 1)
    score = (concentration * visible).prod(1) ** (1 / record.shape[1])
    motor = int(score.argmax())
    affinity = np.zeros(4, np.float32)
    affinity[order[motor]] = 1.0
    ix = 3 * motor
    # Each target is registered to the same photograph given to the encoder.
    for source_idx, left, right in (
        (ix, ix + 1, ix + 2),
        (ix + 1, ix, ix + 2),
        (ix + 2, ix, ix + 1),
        (ix + 3, ix + 1, ix + 2),
    ):
        source = frames[source_idx]
        signal = downsample(departed(source, frames[left], frames[right])) ** 1.4
        peak = signal.max((-1, -2), keepdims=True)
        valid = peak > 0.025**1.4
        heat = np.rint(255 * signal / (peak + 1e-9) * valid).astype(np.uint8)
        # Repeated exposure of the same source material removes a one-off swept background.
        differences = np.abs(frames - source[None]).mean(-1)
        broad = downsample(np.partition(differences, -3, axis=0)[-3])
        mask = np.rint(255 * (1 - np.exp(-9 * broad))).astype(np.uint8)
        yield (
            record[source_idx],
            heat,
            mask,
            np.broadcast_to(affinity, (len(source), 4)),
        )


def pack(name, lane, lanes):
    src = RUN / "dither" / name
    out = RUN / "anchored" / "site-data" / name
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.npz"))
    assert [int(p.stem) for p in files] == list(range(SCENES[name]))
    for split in ("train", "test"):
        dest = out / f"{split}-{lane:02d}.npz"
        if dest.exists():
            continue
        rows = [[] for _ in range(4)]
        for f in files:
            index = int(f.stem)
            if index % lanes != lane or (index % 11 == 10) != (split == "test"):
                continue
            with np.load(f) as ar:
                for rec, order in zip(ar["rgb"], ar["order"]):
                    for entry in labels(rec, order):
                        for values, value in zip(rows, entry):
                            values.extend(value)
        tmp = dest.with_suffix(f".{os.getpid()}.tmp")
        with tmp.open("xb") as stream:
            np.savez(
                stream,
                **{
                    k: np.array(v)
                    for k, v in zip(("rgb", "focus", "mask", "affinity"), rows)
                },
            )
        os.replace(tmp, dest)
        print(name, split, lane, len(rows[0]), flush=True)


if __name__ == "__main__":
    pack(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
