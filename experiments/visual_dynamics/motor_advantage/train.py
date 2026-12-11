"""Train on the project's factual RGB logs and autonomous randomized interventions."""
import argparse
import fcntl
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from experience import Interventions, Stream
from model import ObservationDropout, SpatialPrefix


DOMAINS = ("pusht", "tworoom", "metaworld")
HORIZONS = (1, 2, 3, 4, 5, 6, 8)
BATCH = 8


def replace(path, writer):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    writer(temporary)
    os.replace(temporary, path)


def train(study, width, seed, kind, parent=None):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)
    generator = torch.Generator(device="cuda").manual_seed(9734201 + seed)
    cursor = np.random.default_rng(203409 + seed)
    tag = f"motor-replacement-crops-{kind}-w{width}-s{seed}"
    out = study / "models" / tag
    out.mkdir(exist_ok=True, parents=True)
    run_lock = (out / "fit.lock").open("a")
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    streams = [
        Stream(study / folder / domain, stride, 4, HORIZONS, torch.device("cuda"))
        for domain in DOMAINS
        for folder, stride in (("full-ordinary", 1), ("ordered-local-outcomes-data", 5))
    ]
    trials = [
        Interventions(study / "motor-replacement-stream" / domain, 4 if domain == "metaworld" else 2)
        for domain in DOMAINS
    ]
    model_type = ObservationDropout if kind == "anchor-advantage" else SpatialPrefix
    model = model_type(width, use_gain=kind != "forward").cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=5.e-5, weight_decay=.001, fused=True)
    latest = out / "latest.pt"
    step = 0
    if parent is not None and not latest.is_file():
        # Keep the complete, immutable ancestor while the parent run advances its rolling checkpoint.
        ancestor = out / "parent-state.pt"
        if not ancestor.exists():
            os.link(parent, ancestor)
        os.link(ancestor, latest)
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        generator.set_state(state["draw_rng"])
        cursor.bit_generator.state = state["cursor"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        step = state["step"]
        ancestry = out / "ancestry.json"
        if parent is not None and not ancestry.exists():
            replace(ancestry, lambda f: f.write_text(json.dumps({"parent": str(parent), "step": step})))
        del state

    while True:
        if step % 2 == 0:
            trial = trials[int(cursor.integers(3))]
            before, after, programs = trial.select(step, cursor, generator, 4 * BATCH)
            pictures = None
        else:
            bank = streams[int(cursor.integers(6))]
            horizon = int(cursor.choice(HORIZONS))
            _, _, programs, origin = bank.sample(BATCH, horizon, False, generator)
            offset = torch.arange(horizon + 1, device="cuda") * 5 // bank.stride
            indices = (origin // bank.stride)[:, :, None] + offset
            pictures = bank.images[indices].permute(0, 1, 2, 5, 3, 4).flatten(0, 1)
            programs = programs.flatten(0, 1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if pictures is None:
                loss, parts = model.randomized(before, after, programs)
            else:
                loss, parts = model.observed_prefixes(pictures, programs, origin)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        step += 1
        if step in (1, 32) or step % 128 == 0:
            print(step, parts.float().mean(0).tolist(), flush=True)
        milestone = step >= 128 and (step & (step - 1)) == 0
        if step not in (1, 32) and step % 256 and not milestone:
            continue
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                     cursor=cursor.bit_generator.state, draw_rng=generator.get_state(),
                     cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all())
        replace(latest, lambda f: torch.save(state, f))
        status = dict(width=width, step=step, pid=os.getpid(), max_steps=0, last_update=time.time(),
                      batch=BATCH, parameters=sum(p.numel() for p in model.parameters()))
        replace(out / "progress.json", lambda f: f.write_text(json.dumps(status)))
        if milestone:
            checkpoint = out / f"step-{step}"
            checkpoint.mkdir(exist_ok=True)
            replace(checkpoint / "weights.pt", lambda f: torch.save(model.state_dict(), f))
            replace(checkpoint / "ready.json", lambda f: f.write_text(json.dumps(status)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("--width", type=int, choices=(192, 256), default=192)
    cli.add_argument("--seed", type=int, default=31)
    cli.add_argument("--objective", choices=("advantage", "forward", "anchor-advantage"), default="advantage")
    cli.add_argument("--from-checkpoint", type=Path, help="Fork the complete state of a previous run on the same filesystem")
    options = cli.parse_args()
    train(options.study, options.width, options.seed, options.objective, options.from_checkpoint)
