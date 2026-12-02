"""Choose 150 distinct held-out crossing windows from the registered TwoRoom split."""

import argparse
import hashlib, json
import numpy as np
import torch
import h5py
import hdf5plugin  # noqa: F401 - registers compressed dataset filters
from physical_cases import STUDY, ROOM_DIR
from prepare_push import write_json
from clear_lewm.datasets import valid_pairs
from clear_lewm.tasks import (
    pair_diagnostics,
    tworoom_invalid_transition_prefix,
    tworoom_source_window_clean,
)
import clear_lewm.tasks as tasks


def main(fresh=False, sealed=False):
    fresh = fresh or sealed
    torch.set_num_threads(1)
    out = STUDY / "panels"
    out.mkdir(exist_ok=True)
    seeds = (105, 106, 107) if fresh else (42, 43, 44)
    selection = 916237 if fresh else 832790
    marker = "fresh-room-ready.json" if fresh else "ready.json"
    if sealed:
        seeds, selection, marker = (208, 209, 210), 887321, "sealed-room-ready.json"
    if (out / marker).exists():
        return
    data = json.loads((ROOM_DIR / "dataset_card.json").read_text())
    split = "validation" if fresh else "test"
    test = np.load(ROOM_DIR / f"{split}_episodes.npy")
    if fresh:
        assert not set(test) & set(np.load(ROOM_DIR / "test_episodes.npy"))
    train = np.load(ROOM_DIR / "train_episodes.npy")
    assert not set(test) & set(train)
    with h5py.File(data["h5_path"], "r") as ds:
        tab = {k: ds[k][:] for k in ["ep_idx", "step_idx", "proprio", "pos_agent"]}

    def read_pair(dataset, key, starts, goals):
        return dataset[key][starts], dataset[key][goals]

    tasks._read_pair = read_pair
    starts, goals, episodes, steps = valid_pairs(tab, 25)
    keep = np.isin(episodes[starts], test)
    starts, goals = starts[keep], goals[keep]
    diag = pair_diagnostics(tab, "tworoom", starts, goals)
    prefix = tworoom_invalid_transition_prefix(tab)
    x = diag.extras
    allowed = (
        ~diag.initial_success
        & x["cross_room"]
        & x["start_clear"]
        & x["goal_clear"]
        & tworoom_source_window_clean(prefix, starts, goals)
    )
    starts = starts[allowed]
    if sealed:
        seen = {
            (p["episode"], p["start_step"])
            for k in (42, 43, 44, 105, 106, 107)
            for p in json.loads((out / f"tworoom-{k}.json").read_text())
        }
        starts = np.array(
            [row for row in starts if (int(episodes[row]), int(steps[row])) not in seen]
        )
    eligible = np.unique(episodes[starts])
    print(
        "eligible distinct episodes", len(eligible), "windows", len(starts), flush=True
    )
    if len(starts) < 150:
        raise ValueError("Insufficient unique eligible start-goal pairs")
    rng = np.random.default_rng(selection)
    remaining = {
        int(ep): list(map(int, rng.permutation(starts[episodes[starts] == ep])))
        for ep in eligible
    }
    # Use every eligible physical episode before drawing a second window from it.
    ordered = []
    while len(ordered) < 150:
        available = [ep for ep, rows in remaining.items() if rows]
        for ep in rng.permutation(available):
            ordered.append((int(ep), remaining[int(ep)].pop()))
            if len(ordered) == 150:
                break
    assert len(set(ordered)) == 150
    for j, seed in enumerate(seeds):
        cases = []
        for i, (ep, row) in enumerate(ordered[50 * j : 50 * j + 50]):
            cases.append(
                dict(
                    case=i,
                    episode=ep,
                    start_step=int(steps[row]),
                    reset_seed=seed * 1000 + i,
                    start_state=tab["pos_agent"][row].tolist(),
                    goal_state=tab["pos_agent"][row + 25].tolist(),
                    initially_solved=False,
                )
            )
        write_json(out / f"tworoom-{seed}.json", cases)
    tasks_for_manifest = ["tworoom"] if fresh else ["pusht", "tworoom"]
    names = [f"{task}-{seed}.json" for task in tasks_for_manifest for seed in seeds]
    sums = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in names}
    write_json(
        out / marker,
        dict(
            panel_sha256=sums,
            tworoom_eligible=int(len(eligible)),
            eligible_windows=len(starts),
            selection=selection,
        ),
    )
    print("registered", sums, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    panel = p.add_mutually_exclusive_group()
    panel.add_argument("--fresh", action="store_true")
    panel.add_argument("--sealed", action="store_true")
    a = p.parse_args()
    main(a.fresh, a.sealed)
