"""Learn a local direction toward configurations with history-dependent visual effects."""
import argparse
import copy
import os
import time
import fcntl

import numpy as np
import torch
from torch import nn

from readout import STUDY, frozen_features
from geometry import block
from samples import to_device, DOMAINS
from learn import save_file


class Force(nn.Module):
    def __init__(self, channels, width, outputs=4):
        super().__init__()
        self.network = nn.Sequential(
            block(channels, width),
            nn.Conv2d(width, 16, 1), nn.Flatten(),
            nn.Linear(16 * 8 * 8, width * 4), nn.LayerNorm(width * 4),
            nn.SiLU(), nn.Linear(width * 4, outputs)
        )

    def forward(self, features):
        return self.network(features.detach()).float()


class LocalResponse(nn.Module):
    """All three heads receive a frozen trunk. Only the last two see a motor label."""
    def __init__(self, channels, width):
        super().__init__()
        self.effect = Force(channels, width, 1)
        self.base = Force(channels, width)
        self.active = copy.deepcopy(self.base)

    def sensitivity(self, before):
        return nn.functional.softplus(self.effect(before))

    def loss(self, before, after, inputs, weight, target):
        power = self.sensitivity(before)
        surprise = (power - target).square().squeeze(-1)
        ordinary = (weight * (self.base(after) - inputs).square()).mean(-1)
        focus = (weight * power.detach() * (self.active(after) - inputs).square()).mean(-1)
        return surprise + ordinary + focus


def echo_weight(z):
    # Compare observations reached at exactly the same phase of two identical commands.
    positive = (z[:,3] - z[:,1]).square().mean((-1,-2,-3))
    negative = (z[:,4] - z[:,2]).square().mean((-1,-2,-3))
    return .5 * (positive + negative)


def motor_weight(a, ticks):
    # Factor from the derivative of the compact kernel prod_j (1 - u_j²).
    # A padded idle motor contributes a factor of one.
    other = 1. - a.square()
    eye = torch.eye(a.shape[1], device=a.device, dtype=torch.bool)
    cofactor = torch.where(eye[None], 1., other[:,None]).prod(-1)
    return cofactor * (10. / ticks[:,None])


class Stream:
    def __init__(self, domain, channels):
        robot = domain == "metaworld"
        self.folder = STUDY / ("echo-pulse-stream" if robot else "echo-pulse-" + domain)
        self.capacity = 512 if robot else 128
        self.loaded = 0
        self.features = torch.empty(28 * self.capacity, channels, 8, 8, dtype=torch.float16, device="cuda")
        self.before = torch.empty_like(self.features)
        self.control = torch.empty(len(self.features), 4, device="cuda")
        self.weight = torch.empty_like(self.control)
        self.history = torch.empty(len(self.features), 1, device="cuda")

    @torch.no_grad()
    def ensure(self, encoder, step):
        count = min(self.capacity, 32 * (1 + step // 1024))
        while self.loaded < count:
            i = self.loaded
            file = self.folder / f"{i:06d}.npz"
            while not file.is_file():
                time.sleep(3)
            with np.load(file, allow_pickle=False) as block:
                x = to_device(block["observations"]).flatten(0,1).permute(0,3,1,2)
                command = to_device(block["inputs"][:, 0])
                ticks = to_device(block["ticks"][:, 0])
            features = encoder(x.float()/127.5-1.).unflatten(0,(28,6))
            region = slice(28 * i, 28 * (i+1))
            self.history[region] = echo_weight(features)[:, None]
            self.control[region] = command
            self.before[region] = features[:,0].half()
            self.features[region] = features[:,1].half()
            self.weight[region] = motor_weight(command,ticks)
            self.loaded += 1

    def draw(self, size):
        ids = torch.randint(28 * self.loaded, (size,), device="cuda")
        return (self.before[ids].float(), self.features[ids].float(), self.control[ids],
                self.weight[ids], self.history[ids])


def fit(args):
    out = STUDY / "models" / args.tag
    out.mkdir(exist_ok=True, parents=True)
    lock = (out / "fit.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    encoder = frozen_features(args.parent, args.parent_step)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(19453 + args.seed)
    model = LocalResponse(encoder[-1][0].out_channels, args.width).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01, fused=True)
    pools = [Stream(domain, encoder[-1][0].out_channels) for domain in DOMAINS]
    latest = out / "latest.pt"
    step = 0
    if latest.is_file():
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        assert ck["config"] == vars(args)
        step = ck["step"]
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["cursor"]
        torch.set_rng_state(ck["cpu_rng"])
        torch.cuda.set_rng_state(ck["gpu_rng"])
        del ck
    while True:
        for pool in pools:
            pool.ensure(encoder, step)
        k = int(rng.integers(3))
        batch = pools[k].draw(args.batch)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.loss(*batch)
        loss.mean().backward()
        for branch in model.children():
            torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        step += 1
        if step > 1 and step % 256:
            continue
        meta = dict(step=step, last_update=time.time(), pid=os.getpid(), max_steps=0,
                    shards=[pool.loaded for pool in pools], parameters=sum(t.numel() for t in model.parameters()), **vars(args))
        weights = dict(model=model.state_dict(), config=vars(args), step=step)
        save_file(latest, dict(**weights, optimizer=opt.state_dict(), cursor=rng.bit_generator.state,
                              cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state()))
        if step >= 256 and step & (step - 1) == 0:
            dest = out / f"step-{step}"
            dest.mkdir(exist_ok=True)
            save_file(dest / "weights.pt", weights)
            save_file(dest / "ready.json", meta)
        save_file(out / "progress.json", meta)
        print(step, DOMAINS[k], float(loss.mean().detach()), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("--parent", default="picture-tangent-pulse-w64-s31")
    cli.add_argument("--parent-step", type=int, default=16384)
    cli.add_argument("--width", type=int, default=96)
    cli.add_argument("--seed", type=int, default=31)
    cli.add_argument("--batch", type=int, default=128)
    fit(cli.parse_args())
