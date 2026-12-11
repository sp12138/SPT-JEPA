"""Supply a deterministic stream of randomized, single-trajectory interventions behind an atomic shard file."""
import fcntl
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ["SPT_WORKSPACE"]) / "runs/visual_dynamics_20261209"
STUDY = ROOT / "visual-bridge-study"
sys.path[:0] = [str(ROOT / "factual-common-motor-tests-v1"), str(ROOT / "factual-motor-calibration-v1")]
from test_program_films import prepare
from motor_calibration_data import photograph


def resized(picture):
    return cv2.resize(picture, (64, 64), interpolation=cv2.INTER_AREA)


def record(dom, i):
    # Independent of the reset or of an ongoing ordinary trajectory used to prepare the initial observation.
    dim, env, _, close = prepare(dom, 3702001+i)
    rng = np.random.default_rng(840732501+i)
    controls = rng.uniform(-1, 1, (4, dim)).astype(np.float32)
    hold = rng.choice([5, 10, 15, 20, 25])
    query = rng.uniform(-1, 1, (2, dim)).astype(np.float32)
    query /= np.maximum(abs(query).max(1, keepdims=True), 1.e-6)
    try:
        pictures = [resized(photograph(env, dim)[0])]
        for action, ticks in [*[(a, hold) for a in controls], (query[0], 20), (query[0], 60), (query[1], 40)]:
            for _ in range(ticks):
                env.step(action)
            pictures.append(resized(photograph(env, dim)[0]))
    finally:
        close()
    return np.stack(pictures), np.pad(controls, ((0,0),(0,4-dim))), hold, np.pad(query, ((0,0),(0,4-dim)))


def make_shard(out, records):
    rows = list(records)
    rgb, motor, hold, test = map(np.stack, zip(*rows))
    temp = out.with_suffix(f".{os.getpid()}.tmp")
    with temp.open("xb") as stream:
        np.savez_compressed(stream, rgb=rgb, motor=motor, hold=hold.astype(np.int16), test=test)
    os.replace(temp, out)


def base_records(dom):
    n = dict(pusht=960, tworoom=720, metaworld=1800)[dom]
    for i in range(n):
        with np.load(STUDY / "single-tape-motor-tests" / dom / f"{i:05d}.npz") as z:
            yield (np.stack([resized(x[0]) for x in z["rgb"]]), z["motor"], z["hold"], z["test"])


def feed(dom, lane):
    cv2.setNumThreads(1)
    folder = STUDY / "motor-replacement-stream" / dom
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"collector-{lane}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if lane == 0 and not (folder / "base.npz").exists():
            make_shard(folder / "base.npz", base_records(dom))
        idx = lane
        while True:
            completed = []
            for f in (STUDY / "models").glob("motor-replacement-*/progress.json"):
                completed.append(json.loads(f.read_text())["step"])
            # Maintain two shards of buffer ahead of the most advanced training process.
            last = max(completed, default=0) // 32768 + 2
            if idx > last:
                time.sleep(30)
                continue
            out = folder / f"shard-{idx:06d}.npz"
            if not out.exists():
                make_shard(out, (record(dom, i) for i in range(64*idx, 64*(idx+1))))
            print(dom, idx, flush=True)
            idx += 2

if __name__ == "__main__":
    feed(sys.argv[1], int(sys.argv[2]))
