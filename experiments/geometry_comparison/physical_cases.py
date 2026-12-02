"""Protected simulators and fixed pairs. The learner never imports this module."""

import importlib.util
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


class PushCase:
    def __init__(self, pair):
        self.env = push_type()(with_velocity=True, with_target=True)
        self.goal_state = np.asarray(pair["goal_state"])
        self.start_obs, self.state = self.env.prepare(
            pair["reset_seed"], np.asarray(pair["start_state"])
        )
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


def register():
    import random
    from prepare_push import write_json

    torch.set_num_threads(1)
    out = STUDY / "panels"
    out.mkdir(exist_ok=True)
    assert all(not p.is_symlink() for p in (out, *out.parents))
    if all((out / f"pusht-{s}.json").exists() for s in (42, 43, 44)):
        return
    length = np.load(PUSH_DIR / "lengths.npy")
    offsets = np.load(PUSH_DIR / "offsets.npy")
    states = np.concatenate(
        [np.load(PUSH_DIR / "state.npy"), np.load(PUSH_DIR / "velocity.npy")], axis=1
    )
    actions = np.load(PUSH_DIR / "action.npy") / 100.0
    for seed in (42, 43, 44):
        rng = random.Random(seed)
        cases = []
        env = push_type()(with_velocity=True, with_target=True)
        for i in range(50):
            ep = rng.randint(0, len(length) - 1)
            while length[ep] < 26:
                ep = rng.randint(0, len(length) - 1)
            t = rng.randint(0, int(length[ep]) - 26)
            row = offsets[ep] + t
            reset_seed = seed * 1000 + i
            obs, start = env.prepare(reset_seed, states[row])
            for a in actions[row : row + 25]:
                goal, _, _, info = env.step(a)
            goal_state = info["state"]
            name = f"push-goal-{seed}-{i}.npy"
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


if __name__ == "__main__":
    register()
