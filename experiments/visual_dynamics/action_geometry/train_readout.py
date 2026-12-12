"""Fit only the current input on its recorded transition. No goal is paired with a label."""
import argparse
import fcntl
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from readout import PairReadout, STUDY, frozen_features
from learn import save_file
from samples import DOMAINS, observations, train_indices, to_device, PulseStream


class ElementaryTransitions:
    def __init__(self, domain, autonomous):
        folder = STUDY / ("ordered-local-outcomes-data" if autonomous else "full-ordinary") / domain
        source = observations(folder)
        commands = np.memmap(folder / "actions.f32", dtype=np.float32, mode="c").reshape(-1, 4)
        allowed = train_indices(folder)
        # GPU cache contains complete local windows, always keeping the temporal alignment of a single step.
        if len(allowed) > 4096:
            allowed = np.random.default_rng(7314).permutation(allowed)[:4096]
        allowed = allowed[np.argsort(allowed[:, 0])]
        ids = np.concatenate([np.arange(off, off + n) for off, n, _ in allowed])
        offsets = np.cumsum(allowed[:, 1]) - allowed[:, 1]
        self.slots = to_device(np.stack((offsets, allowed[:, 1]), axis=1))
        self.x = to_device(source[ids]).permute(0, 3, 1, 2)
        self.a = to_device(commands[ids])

    def draw(self, n):
        rows = torch.randint(len(self.slots), (n,), device="cuda")
        idx, length = self.slots[rows].unbind(1)
        t = idx + (torch.rand(n, device="cuda") * (length - 1)).long()
        return self.x[t], self.x[t + 1], self.a[t]


def train(options):
    out = STUDY / "models" / options.tag
    out.mkdir(exist_ok=True)
    guard = (out / "fit.lock").open("a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    encoder = frozen_features(options.parent, options.parent_step)
    torch.manual_seed(options.seed)
    rng = np.random.default_rng(66763 + options.seed)
    model = PairReadout(encoder[-1][0].out_channels, options.width, options.rule, options.rank).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.005, fused=True)
    pools = []
    for domain in DOMAINS:
        ordinary = ElementaryTransitions(domain, False)
        held = ElementaryTransitions(domain, True)
        pools.append((ordinary, held))
        print("loaded", domain, flush=True)
    extra = PulseStream(STUDY) if options.multiscale else None
    if extra is not None:
        extra.ensure(16384)
    latest = out / "latest.pt"
    step = 0
    if latest.is_file():
        state = torch.load(latest, map_location="cpu", weights_only=False)
        assert state["config"] == vars(options)
        step = state["step"]
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["cursor"]
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["gpu_rng"])
        del state

    while True:
        i = int(rng.integers(len(pools)))
        if hasattr(options, "only"):
            use_held = int(options.only == "autonomous")
        else:
            use_held = int(rng.integers(2))
        if use_held and extra is not None and DOMAINS[i] == "metaworld" and rng.random() < .5:
            # A single input is held constant until the second photo is taken.
            x, y, current, _ = extra.pulse(options.batch)
        else:
            x, y, current = pools[i][use_held].draw(options.batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                features = encoder(torch.cat([x, y]).float() / 127.5 - 1.)
            prediction = model(features)
            loss = F.smooth_l1_loss(prediction, current, reduction="none", beta=.15).mean(-1)
        loss.mean().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step != 1 and step % 256:
            continue
        metadata = dict(step=step, last_update=time.time(), pid=os.getpid(), max_steps=0,
                        parameters=sum(p.numel() for p in model.parameters()), **vars(options))
        weights = dict(model=model.state_dict(), config=vars(options), step=step)
        save_file(latest, dict(**weights, optimizer=opt.state_dict(), cursor=rng.bit_generator.state,
                               cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
        if step >= 256 and step & (step - 1) == 0:
            snap = out / f"step-{step}"
            snap.mkdir(exist_ok=True)
            save_file(snap / "weights.pt", weights)
            save_file(snap / "ready.json", metadata)
        save_file(out / "progress.json", metadata)
        print(step, DOMAINS[i], float(loss.detach().mean()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--parent", default="picture-tangent-pulse-w64-s31")
    cli.add_argument("--parent-step", type=int, default=16384)
    cli.add_argument("--rank", type=int, default=4)
    cli.add_argument("--rule", choices=("angular", "linear", "integrable", "directed", "ordinal"), default="angular")
    cli.add_argument("--width", type=int, default=96)
    cli.add_argument("--seed", type=int, default=31)
    cli.add_argument("--batch", type=int, default=128)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--multiscale", action="store_true")
    group.add_argument("--only", choices=("ordinary", "autonomous"), default=argparse.SUPPRESS)
    train(cli.parse_args())
