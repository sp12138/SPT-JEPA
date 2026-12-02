"""Fetch the public release pinned to a content hash and pack its original RGB frames."""

import concurrent.futures as cf
import hashlib
import json
import shutil
import time
import urllib.request

import av
import cv2
import numpy as np
import pyarrow.parquet as pq

from paths import STUDY as ROOT

REMOTE = "https://huggingface.co/datasets/jepa-agent/pusht_dinowm_noise/resolve/99d32dd014517bbdfa97ec115174cf13bca31985/"
RAW = ROOT / "pusht-source"
PACK = ROOT / "pusht-data"


def write_json(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def download(relative, digest=None):
    path = RAW / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and (
        digest is None
        or hashlib.file_digest(path.open("rb"), "sha256").hexdigest() == digest
    ):
        return
    for attempt in range(5):
        tmp = path.with_suffix(".download")
        try:
            with (
                urllib.request.urlopen(
                    REMOTE + relative + "?download=true", timeout=90
                ) as src,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(src, f, 1024 * 1024)
            if digest is not None:
                with tmp.open("rb") as f:
                    assert hashlib.file_digest(f, "sha256").hexdigest() == digest, (
                        relative
                    )
            tmp.replace(path)
            return
        except Exception as err:
            print("retry", relative, repr(err), flush=True)
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def convert(split, render224):
    src = RAW / split
    out = PACK / split
    out.mkdir(parents=True, exist_ok=True)
    if (out / "ready.json").exists():
        return
    info = json.loads((src / "meta/info.json").read_text())
    tables = [pq.read_table(p) for p in sorted((src / "data").rglob("*.parquet"))]

    def col(k):
        return np.concatenate([np.asarray(t[k].to_pylist()) for t in tables])

    n = info["total_frames"]
    epi = col("episode_index").reshape(-1)
    idx = col("frame_index").reshape(-1)
    assert len(epi) == n and np.all(np.diff(epi) >= 0)
    lengths = np.bincount(epi).astype(np.int64)
    assert len(lengths) == info["total_episodes"]
    starts = np.cumsum(lengths) - lengths
    assert np.array_equal(np.arange(n) - starts[epi], idx)
    for name, arr in [
        ("lengths", lengths),
        ("offsets", starts),
        ("action", col("action").astype("float32")),
    ]:
        np.save(out / (name + ".npy"), arr)
    if split == "val":
        for k, name in [
            ("observation.state", "state"),
            ("observation.velocity", "velocity"),
        ]:
            np.save(out / (name + ".npy"), col(k).astype("float32"))
    clips = sorted((src / "videos").rglob("*.mp4"))

    def count(p):
        with av.open(str(p)) as clip:
            return clip.streams.video[0].frames

    counts = [count(p) for p in clips]
    assert sum(counts) == n
    offsets = np.cumsum(counts) - counts
    a = np.lib.format.open_memmap(out / "rgb64.npy", "w+", np.uint8, (n, 64, 64, 3))
    b = (
        np.lib.format.open_memmap(out / "rgb224.npy", "w+", np.uint8, (n, 224, 224, 3))
        if render224
        else None
    )

    def decode(j):
        cv2.setNumThreads(1)
        i = 0
        with av.open(str(clips[j])) as f:
            f.streams.video[0].thread_count = 2
            for frame in f.decode(video=0):
                x = frame.to_ndarray(format="rgb24")
                row = offsets[j] + i
                a[row] = cv2.resize(x, (64, 64), interpolation=cv2.INTER_AREA)
                if b is not None:
                    b[row] = x
                i += 1
        assert i == counts[j]
        print(split, "decoded", j, i, flush=True)

    with cf.ThreadPoolExecutor(min(6, len(clips))) as pool:
        list(pool.map(decode, range(len(clips))))
    a.flush()
    if b is not None:
        b.flush()
    write_json(
        out / "ready.json",
        dict(
            episodes=len(lengths),
            rows=n,
            source=REMOTE,
            rgb="decoded original DINO-WM mp4 RGB24",
            units="source relative actions",
        ),
    )
    print(split, "ready", n, flush=True)


def main():
    for folder in (RAW, PACK):
        assert not any(p.is_symlink() for p in (folder, *folder.parents))
        folder.mkdir(parents=True, exist_ok=True)
    download("checksums.sha256")
    entries = [
        x.split(maxsplit=1)
        for x in (RAW / "checksums.sha256").read_text().splitlines()
        if x.strip()
    ]
    for split in ("val", "train"):
        selected = [
            (k.strip().lstrip("*"), h)
            for h, k in entries
            if k.strip().lstrip("*").startswith(split + "/")
        ]
        assert selected
        with cf.ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda t: download(*t), selected))
        print("verified file digests", split, len(selected), flush=True)
        convert(split, True)


if __name__ == "__main__":
    main()
