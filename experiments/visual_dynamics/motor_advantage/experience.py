"""Recording-local sampling of ordinary logs and independently executed motor programs."""
import functools
import hashlib
import time
import json

import numpy as np
import torch


class Stream:
    def __init__(self, folder, stride, origins, horizons, device):
        ready = (folder / "ready.json").read_bytes()
        episodes = (folder / "episodes.json").read_bytes()
        self.signature = hashlib.sha256(ready + episodes).hexdigest()
        size = json.loads(ready)["frames"]
        self.stride = stride
        self.origins = origins
        def load(name, dtype, shape):
            values = np.memmap(folder / name, dtype=dtype, mode="c", shape=shape)
            return torch.from_numpy(values).to(device)
        self.images = load("frames.u8", np.uint8, (size, 64, 64, 3))
        self.actions = load("actions.f32", np.float32, (size, 4))
        rows = np.array(json.loads(episodes), dtype=np.int64)
        self.episodes = {}
        for h in horizons:
            for held in (False, True):
                candidates = (rows[:, 1] >= h * 5 // stride + origins) & ((rows[:, 2] % 13 == 7) == held)
                assert candidates.any(), (folder, h, held)
                self.episodes[h, held] = torch.as_tensor(rows[candidates, :2], device=device)
        self.device = device

    def sample(self, b, h, held, g):
        rows = self.episodes[h, held]
        off, length = rows[torch.randint(len(rows), (b,), device=self.device, generator=g)].unbind(1)
        steps = 5 * h // self.stride
        possible = length - steps
        # Four non-overlapping strata in starting *time*, all drawn from a single recording.
        r = torch.rand((b, self.origins), device=self.device, generator=g)
        edges = torch.arange(self.origins + 1, device=self.device)[None] * possible[:, None] // self.origins
        t = off[:, None] + edges[:, :-1] + (r * edges.diff()).long()
        a = self.actions[t[:, :, None] + torch.arange(steps, device=self.device)]
        if self.stride > 1:
            a = a.repeat_interleave(self.stride, dim=2)
        return (self.images[t].permute(0, 1, 4, 2, 3), self.images[t + steps].permute(0, 1, 4, 2, 3),
                a.reshape(b, self.origins, h, 5, 4), t * self.stride)


class Interventions:
    def __init__(self, folder, motor_dim, device="cuda"):
        self.folder = folder
        self.motor_dim = motor_dim
        self.device = torch.device(device)
        self.base = self.read("base")

    @functools.lru_cache(maxsize=24)
    def read(self, name):
        path = self.folder / (name + ".npz")
        while not path.is_file():
            time.sleep(5)
        with np.load(path, allow_pickle=False) as f:
            rgb, action, hold, query = [torch.as_tensor(f[k], device=self.device) for k in ("rgb", "motor", "hold", "test")]
        assert rgb.shape[1:] == (8,64,64,3) and action.shape[1:] == (4,4) and query.shape[1:] == (2,4)
        index = torch.arange(len(rgb), device=self.device)
        offset = 0 if name == "base" else 100000 + 64*int(name.split("-")[1])
        groups = {(h,valid):index[(hold==h)&(((index+offset)%13==7)==valid)] for h in (5,10,15,20,25) for valid in (False,True)}
        return rgb, action, hold, query, groups

    def select(self, step, rng, g, batch):
        # The corpus visible at a step depends on the step alone, independent of the order of job restarts.
        available = step // 32768
        source = self.base
        if available and rng.random() < .5:
            k = int(rng.integers(available))
            source = self.read(f"shard-{k:06d}")
        h = int(rng.choice((5,10,15,20,25)))
        ids = source[-1][h,False]
        if not len(ids):
            source = self.base
            ids = source[-1][h,False]
        idx = ids[torch.randint(len(ids),(batch,),device=self.device,generator=g)]
        start = int(rng.integers(4))
        end = int(rng.integers(start+1,8))
        change = int(rng.integers(start,min(end,4)))
        return self.example(source,idx,h,start,end,change,g)

    def example(self, source, idx, ticks, start, end, change, g):
        rgb, u, _, q, _ = source
        controls = torch.cat((u[idx],q[idx,:1],q[idx,:1],q[idx,1:]),dim=1)
        lengths = [ticks//5]*4+[4,12,8]
        variants = controls[:,None].expand(-1,3,-1,-1).clone()
        draw = torch.rand(len(idx),2,self.motor_dim,device=controls.device,generator=g)*2-1
        variants[:,1:,change,:self.motor_dim] = draw
        times = torch.arange(start,end,device=controls.device).repeat_interleave(
            torch.tensor(lengths[start:end],device=controls.device))
        programs = variants[:,:,times,None].expand(-1,-1,-1,5,-1)
        return rgb[idx,start].permute(0,3,1,2),rgb[idx,end].permute(0,3,1,2),programs
