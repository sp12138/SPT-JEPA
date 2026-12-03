"""Simulator-only evaluation registries for new reachable goals and held-out geometries."""

import argparse
import json
import math
import random
import cv2
import numpy as np
import torch
from physical_cases import STUDY, heldout_actions, push_type
from prepare_push import write_json


def register_resets(panel):
    folder = STUDY / "panels"
    name = folder / f"pusht-{panel}.json"
    assert all(not q.is_symlink() for q in (name, *name.parents))
    if name.exists():
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    env = push_type()(with_velocity=True, with_target=True)
    accepted = []
    trial = 0
    while len(accepted) < 50:
        if trial >= 20000:
            raise RuntimeError("Insufficient accepted manipulation goals")
        trial += 1
        r = np.random.default_rng([20261203, 711, panel, trial])
        c = r.uniform(110, 402, 2)
        theta = r.uniform(-math.pi, math.pi)
        radius = r.uniform(76, 160)
        agent = c + radius * np.array([math.cos(theta), math.sin(theta)])
        if np.min(agent) < 35 or np.max(agent) > 477:
            continue
        state = np.array([*agent, *c, r.uniform(0, 2 * math.pi), 0, 0], dtype=float)
        reset = panel * 100000 + trial
        _, start = env.prepare(reset, state)
        if np.linalg.norm(start[:4] - state[:4]) > 1:
            continue
        u = r.normal(0, 20, 2)
        commands = []
        for _ in range(25):
            u = 0.85 * u + math.sqrt(1 - 0.85**2) * r.normal(0, 20, 2)
            commands.append(np.clip(u, -75, 75) / 100.0)
        for cmd in commands:
            goal, _, _, info = env.step(cmd)
        target = info["state"]
        distance = float(np.linalg.norm(target[2:4] - start[2:4]))
        angle = abs((target[4] - start[4] + math.pi) % (2 * math.pi) - math.pi)
        if distance < 20 or angle < math.pi / 9:
            continue
        _, second = env.prepare(reset, state)
        for cmd in commands:
            again, _, _, replayed = env.step(cmd)
        assert (
            np.array_equal(start, second)
            and np.array_equal(goal["visual"], again["visual"])
            and np.array_equal(target, replayed["state"])
        )
        assert (
            not env.eval_state(target, start)["success"]
            and env.eval_state(target, replayed["state"])["success"]
        )
        i = len(accepted)
        key = f"reset-transfer-{panel}-{i}.npy"
        np.save(folder / key, goal["visual"])
        accepted.append(
            dict(
                case=i,
                episode=reset,
                start_step=0,
                reset_seed=reset,
                start_state=state.tolist(),
                goal_state=target.tolist(),
                goal_rgb=key,
                initially_solved=False,
            )
        )
    env.close()
    write_json(name, accepted)
    write_json(
        folder / f"reset-transfer-{panel}.json",
        dict(
            panel=panel,
            eligible=50,
            random_proposals=trial,
            controls="25 independent-of-scene AR(1) commands, rho=.85; target requires 20px translation and 20deg rotation",
            base=20261203,
        ),
    )
    print(panel, len(accepted), trial, flush=True)


FIRST = {"T": 20000, "L": 20100, "Z": 20200, "small_tee": 20300}


def register_shape(shape, remaining=False):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = STUDY / "panels"
    assert all(not q.is_symlink() for q in (folder, *folder.parents))
    label = "remaining-transfer" if remaining else "transfer"
    manifest = folder / f"{label}-{shape}.json"
    if manifest.is_file():
        return
    original = json.loads((folder / "pusht-all-recorded.json").read_text())
    cases = [
        p
        for panel in original["panels"]
        for p in json.loads((folder / f"pusht-{panel}.json").read_text())
    ]
    assert len(cases) == 1989
    offsets, actions = heldout_actions()
    rng = random.Random(816513)
    rng.shuffle(cases)
    env = push_type()(with_velocity=True, with_target=True)
    env.update_env({"shape": shape})
    valid = []
    for p in cases:
        _, start = env.prepare(p["reset_seed"], np.asarray(p["start_state"]))
        t = int(offsets[p["episode"]]) + p["start_step"]
        for a in actions[t : t + 25]:
            _, _, _, info = env.step(a / 100.0)
        goal = info["state"]
        d = float(np.linalg.norm(goal[2:4] - start[2:4]))
        theta = float(abs((goal[4] - start[4] + np.pi) % (2 * np.pi) - np.pi))
        if d >= 20 and theta >= math.pi / 9:
            valid.append({**p, "goal_state": goal.tolist(), "initially_solved": False})
    env.close()
    selected = valid[150:] if remaining else valid[:150]
    panels = {}
    for i in range(0, len(selected), 50):
        seed = FIRST[shape] + (1000 if remaining else 0) + i // 50
        group = [{**p, "case": j} for j, p in enumerate(selected[i : i + 50])]
        write_json(folder / f"pusht-{seed}.json", group)
        panels[seed] = len(group)
    write_json(
        manifest,
        dict(
            shape=shape,
            total_candidates=len(cases),
            eligible=len(valid),
            selected=len(selected),
            panels=panels,
            min_translation=20,
            min_radians=math.pi / 9,
            seed=816513,
        ),
    )
    print(shape, len(valid), len(selected), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--reset-panel", type=int, choices=(701, 702, 703, 801, 802, 803, 901, 902, 903)
    )
    group.add_argument("--shape", choices=tuple(FIRST))
    p.add_argument("--remaining", action="store_true", help="Register eligible shape windows after the original 150")
    args = p.parse_args()
    if args.remaining and not args.shape:
        p.error("--remaining requires --shape")
    if args.shape:
        register_shape(args.shape, args.remaining)
    else:
        register_resets(args.reset_panel)
