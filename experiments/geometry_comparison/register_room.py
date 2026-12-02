"""Choose 150 distinct held-out crossing windows from the registered TwoRoom split."""

import hashlib, json
import numpy as np
import torch
import h5py
from physical_cases import STUDY, ROOM_DIR
from prepare_push import write_json
from clear_lewm.datasets import valid_pairs
from clear_lewm.tasks import (
    pair_diagnostics,
    tworoom_invalid_transition_prefix,
    tworoom_source_window_clean,
)
import clear_lewm.tasks as tasks


def main():
    torch.set_num_threads(1)
    out = STUDY / "panels"
    out.mkdir(exist_ok=True)
    if (out / "ready.json").exists():
        return
    data = json.loads((ROOM_DIR / "dataset_card.json").read_text())
    test = np.load(ROOM_DIR / "test_episodes.npy")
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
    eligible = np.unique(episodes[starts])
    print(
        "eligible distinct episodes", len(eligible), "windows", len(starts), flush=True
    )
    if len(starts) < 150:
        raise ValueError("Insufficient unique eligible start-goal pairs")
    rng = np.random.default_rng(832790)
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
    for j, seed in enumerate((42, 43, 44)):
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
    names = [
        f"{task}-{seed}.json" for task in ["pusht", "tworoom"] for seed in (42, 43, 44)
    ]
    sums = {n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in names}
    write_json(
        out / "ready.json",
        dict(
            panel_sha256=sums,
            tworoom_eligible=int(len(eligible)),
            eligible_windows=len(starts),
            selection=832790,
        ),
    )
    print("registered", sums, flush=True)


if __name__ == "__main__":
    main()
