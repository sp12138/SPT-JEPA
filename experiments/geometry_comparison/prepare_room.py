"""Pack the registered TwoRoom training split once; keep the physical test cases separate."""

import concurrent.futures as futures
import cv2
import h5py
import hdf5plugin  # noqa: F401 - registers compressed dataset filters
import numpy as np
from prepare_push import ROOT, write_json

from paths import ROOT as project

source = project / "data/hardtasks-v1/tworoom/tworoom.h5"
meta = project / "data/hardtasks-v1/tworoom-metadata"
out = ROOT / "tworoom-data/train"
assert all(not q.is_symlink() for q in (out, *out.parents))
out.mkdir(parents=True, exist_ok=True)
if (out / "ready.json").exists():
    raise SystemExit(0)
# Recreate the project split on the public LeWM release.
if not (meta / "dataset_card.json").exists():
    meta.mkdir(parents=True, exist_ok=True)
    with h5py.File(source, "r") as h:
        eps = h["ep_idx"][:]
        order = np.random.default_rng(20261030).permutation(np.unique(eps))
        n = len(order) // 20
        partitions = {
            "test": order[:n],
            "validation": order[n : 2 * n],
            "train": order[2 * n :],
        }
        for split, chosen in partitions.items():
            np.save(meta / f"{split}_episodes.npy", np.sort(chosen))
        factual = h["action"][:]
        usable = np.isin(eps, partitions["train"]) & np.isfinite(factual).all(axis=1)
        moments = factual[usable]
        write_json(
            meta / "dataset_card.json",
            {
                "h5_path": str(source.resolve()),
                "action_mean": moments.mean(0, dtype=np.float64).tolist(),
                "action_std": moments.std(0, dtype=np.float64).tolist(),
            },
        )
ids = np.sort(np.load(meta / "train_episodes.npy"))
assert (
    len(ids) == 9000
    and len(np.intersect1d(ids, np.load(meta / "test_episodes.npy"))) == 0
)
with h5py.File(source, "r") as f:
    full_len = f["ep_len"][:].astype(np.int64)
    full_off = f["ep_offset"][:].astype(np.int64)
    lengths = full_len[ids]
    offsets = lengths.cumsum() - lengths
    n = int(lengths.sum())
    rows = np.repeat(full_off[ids] - offsets, lengths) + np.arange(n)
    actions = f["action"][:][rows]
np.save(out / "action.npy", actions)
np.save(out / "lengths.npy", lengths)
np.save(out / "offsets.npy", offsets)
np.save(out / "original_episode_ids.npy", ids)
a = np.lib.format.open_memmap(out / "rgb64.npy", "w+", np.uint8, (n, 64, 64, 3))
b = np.lib.format.open_memmap(out / "rgb224.npy", "w+", np.uint8, (n, 224, 224, 3))
cv2.setNumThreads(1)
# Sequential reads avoid repeatedly decompressing chunks while walking episodes.
with h5py.File(source, "r") as f, futures.ThreadPoolExecutor(6) as pool:
    ds = f["pixels"]
    for start in range(0, len(ds), 1000):
        end = min(start + 1000, len(ds))
        lo, hi = np.searchsorted(rows, (start, end))
        if lo == hi:
            continue
        frames = ds[start:end][rows[lo:hi] - start]
        b[lo:hi] = frames
        a[lo:hi] = list(
            pool.map(
                lambda im: cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA),
                frames,
            )
        )
        if start % 100000 == 0:
            print("scanned", start, flush=True)
a.flush()
b.flush()
write_json(
    out / "ready.json",
    dict(
        episodes=len(ids),
        rows=int(n),
        source=str(source),
        split="project 9000 official LeWM TwoRoom episodes",
    ),
)
