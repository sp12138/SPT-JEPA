"""Indefinite from-scratch training with atomic checkpoints and a step-indexed data stream."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from geometry import PulseCoordinates, LocalGeometry
from samples import Source, PulseStream, DOMAINS


def save_file(path, value):
    temporary = path.with_suffix(f".{os.getpid()}-{time.time_ns()}.tmp")
    if path.suffix == ".json":
        temporary.write_text(json.dumps(value))
    else:
        torch.save(value, temporary)
    os.replace(temporary, path)


def train(args):
    study = Path(os.environ["SPT_WORKSPACE"]) / "runs/visual_dynamics_20261209/visual-bridge-study"
    out = study / "models" / args.tag
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "fit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed + 1282)
    memory = {}
    for domain in DOMAINS:
        memory[domain] = Source(study, domain, 2048)
        print("loaded", domain, flush=True)
    stream = PulseStream(study)
    readout = PulseCoordinates(args.width).cuda().to(memory_format=torch.channels_last)
    model = LocalGeometry(args.width).cuda().to(memory_format=torch.channels_last)
    params = [*model.parameters(), *readout.parameters()]
    opt = torch.optim.AdamW(params, lr=.0003, weight_decay=.005, fused=True)
    latest = out / "latest.pt"
    step = 0
    if latest.is_file():
        old = torch.load(latest, weights_only=False, map_location="cpu")
        assert old["config"] == vars(args)
        model.load_state_dict(old["model"])
        readout.load_state_dict(old["readout"])
        opt.load_state_dict(old["optimizer"])
        rng.bit_generator.state = old["cursor"]
        torch.set_rng_state(old["cpu_rng"])
        torch.cuda.set_rng_state(old["gpu_rng"])
        step = old["step"]
        del old
    while True:
        stream.ensure(step)
        domain = DOMAINS[int(rng.integers(3))]
        samples = memory[domain]
        fresh = domain == "metaworld" and rng.random() < .75
        probes = stream if fresh else samples
        pulse = probes.pulse(args.batch)
        pairs = samples.pair(args.batch)
        clean, noisy = probes.noisy(args.batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            motor = readout.fit_pulse(*pulse)
            tangent, denoise = model.learn(readout, pairs, clean, noisy)
        loss = motor.mean() + tangent.mean() + denoise.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        torch.nn.utils.clip_grad_norm_(readout.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step in (1, 32) or step % 128 == 0:
            print(step, domain, [round(float(v.detach().mean()), 5) for v in (motor,tangent,denoise)], flush=True)
        if step not in (1, 32) and step % 256:
            continue
        status = dict(step=step, pid=os.getpid(), max_steps=0, last_update=time.time(),
                      parameters=sum(p.numel() for p in params), shards=stream.loaded, **vars(args))
        weights = dict(model=model.state_dict(), readout=readout.state_dict(), config=vars(args), step=step)
        save_file(latest, dict(**weights, optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                               gpu_rng=torch.cuda.get_rng_state(), cursor=rng.bit_generator.state))
        if step >= 256 and step & (step - 1) == 0:
            snap = out / f"step-{step}"
            snap.mkdir(exist_ok=True)
            save_file(snap / "weights.pt", weights)
            save_file(snap / "ready.json", status)
        save_file(out / "progress.json", status)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("tag")
    args.add_argument("--width", type=int, default=32)
    args.add_argument("--seed", type=int, default=31)
    args.add_argument("--batch", type=int, default=96)
    train(args.parse_args())
