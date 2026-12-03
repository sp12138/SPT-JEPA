"""Protected simulators and fixed pairs. The learner never imports this module."""

import argparse
import hashlib
from functools import cache
import importlib.util
import json
import sys
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
from paths import ROOT, STUDY

DINO = ROOT / "sources/dino-wm-0a9492f"
PUSH_DIR = STUDY / "pusht-data/val"
ROOM_DIR = ROOT / "data/hardtasks-v1/tworoom-metadata"


def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def push_type():
    if "dino_pusht_wrapper_isolated" not in sys.modules:
        sys.path.insert(0, str(DINO))
        load_file("env.pusht.pusht_env", DINO / "env/pusht/pusht_env.py")
        load_file("dino_pusht_wrapper_isolated", DINO / "env/pusht/pusht_wrapper.py")
    return sys.modules["dino_pusht_wrapper_isolated"].PushTWrapper


@cache
def recorded_push_validation():
    return tuple(
        np.load(PUSH_DIR / filename, mmap_mode="r")
        for filename in ("offsets.npy", "state.npy", "velocity.npy", "rgb224.npy")
    )


class PushCase:
    def __init__(self, pair, goal_source="replay"):
        self.env = push_type()(with_velocity=True, with_target=True)
        self.goal_state = np.asarray(pair["goal_state"])
        self.start_obs, self.state = self.env.prepare(
            pair["reset_seed"], np.asarray(pair["start_state"])
        )
        if goal_source == "recorded":
            offsets, states, velocities, images = recorded_push_validation()
            index = offsets[pair["episode"]] + pair["start_step"] + 25
            self.goal_state = np.concatenate((states[index], velocities[index]))
            self.goal_obs = images[index]
        else:
            self.goal_obs = np.load(STUDY / "panels" / pair["goal_rgb"])

    def start(self):
        return self.start_obs["visual"]

    def goal(self):
        return self.goal_obs

    def is_success(self, state):
        return bool(self.env.eval_state(self.goal_state, state)["success"])

    def step(self, action):
        obs, _, _, info = self.env.step(action)
        return obs["visual"], self.is_success(info["state"])

    def close(self):
        self.env.close()


@cache
def heldout_actions():
    return np.load(PUSH_DIR / "offsets.npy", mmap_mode="r"), np.load(
        PUSH_DIR / "action.npy", mmap_mode="r"
    )


class ShapeTransferCase(PushCase):
    """Build a feasible goal with the new collision geometry. Only its RGB goes to the planner."""

    def __init__(self, pair, shape):
        self.env = push_type()(with_velocity=True, with_target=True)
        self.env.update_env({"shape": shape})
        initial = np.asarray(pair["start_state"])
        self.env.prepare(pair["reset_seed"], initial)
        offsets, actions = heldout_actions()
        index = int(offsets[pair["episode"]]) + pair["start_step"]
        for control in actions[index : index + 25]:
            goal, _, _, info = self.env.step(control / 100.0)
        self.goal_obs = goal["visual"].copy()
        self.goal_state = info["state"].copy()
        self.start_obs, self.state = self.env.prepare(pair["reset_seed"], initial)


class RoomCase:
    def __init__(self, pair):
        from stable_worldmodel.envs.two_room.env import TwoRoomEnv
        from clear_lewm.protocols import get_protocol
        from clear_lewm.tworoom_runtime import install_topology_success

        self.env = TwoRoomEnv()
        spec = replace(
            get_protocol("moderate"),
            tworoom_route_required=True,
            tworoom_goal_side_required=True,
            eval_budget=100,
        )
        install_topology_success(
            SimpleNamespace(envs=SimpleNamespace(envs=[self.env])), spec
        )
        self.env.reset(seed=pair["reset_seed"])
        self.env._set_state(np.asarray(pair["start_state"], dtype=np.float32))
        self.env._set_goal_state(np.asarray(pair["goal_state"], dtype=np.float32))

    def start(self):
        return self.env.render()

    def goal(self):
        return self.env._target_img.permute(1, 2, 0).numpy()

    def step(self, action):
        _, _, hit, _, _ = self.env.step(action)
        return None, bool(hit)

    def close(self):
        self.env.close()


def register(fresh=False, sealed=False, confirmation=None):
    fresh = fresh or sealed or confirmation is not None
    import random
    from prepare_push import write_json

    torch.set_num_threads(1)
    out = STUDY / "panels"
    out.mkdir(exist_ok=True)
    assert all(not p.is_symlink() for p in (out, *out.parents))
    panels = [
        (42, 43, 44),
        (105, 106, 107),
        (208, 209, 210),
        (301, 302, 303),
        (401, 402, 403),
        (501, 502, 503),
    ]
    index = (
        panels.index(tuple(range(confirmation, confirmation + 3)))
        if confirmation is not None
        else (2 if sealed else int(fresh))
    )
    seeds = panels[index]
    if all((out / f"pusht-{s}.json").exists() for s in seeds):
        return
    length = np.load(PUSH_DIR / "lengths.npy")
    offsets = np.load(PUSH_DIR / "offsets.npy")
    states = np.concatenate(
        [np.load(PUSH_DIR / "state.npy"), np.load(PUSH_DIR / "velocity.npy")], axis=1
    )
    actions = np.load(PUSH_DIR / "action.npy") / 100.0
    blocked = set()
    if fresh:
        prior = [seed for group in panels[:index] for seed in group]
        blocked = {
            (p["episode"], p["start_step"])
            for s in prior
            for p in json.loads((out / f"pusht-{s}.json").read_text())
        }
    for seed in seeds:
        rng = random.Random(seed)
        cases = []
        env = push_type()(with_velocity=True, with_target=True)
        while len(cases) < 50:
            i = len(cases)
            ep = rng.randint(0, len(length) - 1)
            while length[ep] < 26:
                ep = rng.randint(0, len(length) - 1)
            t = rng.randint(0, int(length[ep]) - 26)
            if fresh and (ep, t) in blocked:
                continue
            blocked.add((ep, t))
            row = offsets[ep] + t
            reset_seed = seed * 1000 + i
            obs, start = env.prepare(reset_seed, states[row])
            for a in actions[row : row + 25]:
                goal, _, _, info = env.step(a)
            goal_state = info["state"]
            prefix = "sealed-" if sealed else ("fresh-" if fresh else "")
            name = f"{prefix}push-goal-{seed}-{i}.npy"
            np.save(out / name, goal["visual"])
            cases.append(
                dict(
                    case=i,
                    episode=ep,
                    start_step=t,
                    reset_seed=reset_seed,
                    start_state=states[row].tolist(),
                    goal_state=goal_state.tolist(),
                    goal_rgb=name,
                    initially_solved=bool(env.eval_state(goal_state, start)["success"]),
                )
            )
        env.close()
        write_json(out / f"pusht-{seed}.json", cases)

    if fresh:
        marker = "sealed-push-ready.json" if sealed else "fresh-push-ready.json"
        if confirmation is not None:
            marker = f"pusht-confirmation-{confirmation}-ready.json"
        write_json(
            out / marker,
            dict(
                new_windows=150,
                training_episodes=0,
                original_val_episodes=len(length),
                panels={
                    s: hashlib.sha256(
                        (out / f"pusht-{s}.json").read_bytes()
                    ).hexdigest()
                    for s in seeds
                },
            ),
        )


def register_all_recorded():
    """Enumerate every legal 25-step start in the official validation trajectories."""
    from prepare_push import write_json
    import random

    folder = STUDY / "panels"
    assert all(not p.is_symlink() for p in (folder, *folder.parents))
    folder.mkdir(exist_ok=True, parents=True)
    lengths = np.load(PUSH_DIR / "lengths.npy")
    offsets, states, velocities, _ = recorded_push_validation()
    windows = [
        (episode, t) for episode, n in enumerate(lengths) for t in range(int(n) - 25)
    ]
    random.Random(20261203).shuffle(windows)
    info = {}
    for offset in range(0, len(windows), 50):
        seed = 10000 + offset // 50
        panel = []
        for case, (ep, t) in enumerate(windows[offset : offset + 50]):
            row = int(offsets[ep]) + t
            start = np.concatenate((states[row], velocities[row]))
            goal = np.concatenate((states[row + 25], velocities[row + 25]))
            panel.append(
                dict(
                    case=case,
                    episode=ep,
                    start_step=t,
                    reset_seed=seed * 1000 + case,
                    start_state=start.tolist(),
                    goal_state=goal.tolist(),
                )
            )
        file = folder / f"pusht-{seed}.json"
        if file.exists():
            if json.loads(file.read_text()) != panel:
                raise ValueError(
                    f"An incompatible case registry already exists at {file}"
                )
        else:
            write_json(file, panel)
        info[seed] = len(panel)
    write_json(
        folder / "pusht-all-recorded.json",
        dict(
            total=len(windows),
            episodes=len(lengths),
            panels=info,
            goal_source="recorded",
            goal_offset=25,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--fresh", action="store_true")
    panel.add_argument("--sealed", action="store_true")
    panel.add_argument("--confirmation", type=int, choices=(301, 401, 501))
    panel.add_argument("--all-recorded", action="store_true")
    a = p.parse_args()
    if a.all_recorded:
        register_all_recorded()
    else:
        register(a.fresh, a.sealed, a.confirmation)
