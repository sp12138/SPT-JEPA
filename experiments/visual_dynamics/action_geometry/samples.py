"""Independent recordings for learning local geometry. Only self-probes supply motor labels here."""
import json
import time

import numpy as np
import torch


DOMAINS = ("pusht", "tworoom", "metaworld")


def train_indices(folder):
    table = np.asarray(json.loads((folder / "episodes.json").read_text()), np.int64)
    return table[table[:, 2] % 13 != 7]


def observations(folder):
    frames = json.loads((folder / "ready.json").read_text())["frames"]
    return np.memmap(folder / "frames.u8", dtype=np.uint8, mode="c", shape=(frames, 64, 64, 3))


def to_device(x):
    return torch.as_tensor(x, device="cuda")


class Source:
    def __init__(self, study, domain, n_ordinary):
        local = study / "ordered-local-outcomes-data" / domain
        corpus = study / "full-ordinary" / domain
        signal = observations(local)
        self.images = to_device(signal).permute(0, 3, 1, 2)
        self.control = to_device(np.memmap(local / "actions.f32", np.float32, mode="c", shape=(len(signal), 4)))
        self.runs = to_device(train_indices(local))
        table = train_indices(corpus)
        # A bounded contiguous set per physical recording keeps the working set compact.
        rng = np.random.default_rng(28041)
        select = rng.permutation(len(table))[:n_ordinary]
        starts, lens = table[select, :2].T
        times = starts + rng.integers(0, lens - 32)
        indexes = times[:, None] + np.arange(32)
        bank = observations(corpus)
        self.ordinary = to_device(bank[indexes]).permute(0, 1, 4, 2, 3)
        self.domain = domain

    def pair(self, n):
        ids = torch.randint(len(self.ordinary), (n,), device="cuda")
        t = torch.randint(0, 27, (n,), device="cuda")
        return self.ordinary[ids, t], self.ordinary[ids, t + 5]

    def pulse(self, n):
        ids = torch.randint(len(self.runs), (n,), device="cuda")
        base, steps, _ = self.runs[ids].unbind(1)
        t = (torch.rand(n, device="cuda") * (steps - 1)).long()
        idx = base + t
        return self.images[idx], self.images[idx + 1], self.control[idx], torch.full_like(t, 5)

    def noisy(self, n):
        # Even recordings start at a random ordinary-log state. The stored interventions are ours.
        rows = self.runs[self.runs[:, 2] % 2 == 0]
        base, steps, _ = rows[torch.randint(len(rows), (n,), device="cuda")].unbind(1)
        t = 1 + (torch.rand(n, device="cuda") * (steps - 1)).long()
        return self.images[base], self.images[base + t]


class PulseStream:
    def __init__(self, study):
        self.folder = study / "single-pulse-stream"
        self.loaded = 0
        self.photos = torch.empty((768 * 32, 6, 3, 64, 64), dtype=torch.uint8, device="cuda")
        self.commands = torch.empty((len(self.photos), 5, 4), device="cuda")
        self.ticks = torch.empty((len(self.photos), 5), device="cuda")

    def ensure(self, step):
        target = min(768, 48 * (1 + step // 1024))
        while self.loaded < target:
            index = self.loaded
            path = self.folder / f"{index:06d}.npz"
            while not path.is_file():
                time.sleep(2)
            block = slice(32 * index, 32 * index + 32)
            with np.load(path, allow_pickle=False) as data:
                self.photos[block] = to_device(data["observations"]).permute(0, 1, 4, 2, 3)
                self.commands[block] = to_device(data["inputs"])
                self.ticks[block] = to_device(data["ticks"])
            self.loaded += 1

    def ids(self, n):
        # Reserve one independent reset per group of eight.
        choice = torch.randint(self.loaded * 4 * 7, (n,), device="cuda")
        return choice // 7 * 8 + choice % 7

    def pulse(self, n):
        ids = self.ids(n)
        t = torch.randint(5, (n,), device="cuda")
        return self.photos[ids, t], self.photos[ids, t + 1], self.commands[ids, t], self.ticks[ids, t]

    def noisy(self, n):
        ids = self.ids(n)
        t = torch.randint(1, 6, (n,), device="cuda")
        return self.photos[ids, 0], self.photos[ids, t]
