"""Summarize complete, paired simulator panels by training seed and physical trajectory."""

import json
import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from paths import STUDY


def read(path):
    return json.loads(path.read_text())


def paired_interval(delta, episodes):
    # Resample physical episodes and independent training seeds on the paired differences.
    unique, index = np.unique(episodes, return_inverse=True)
    n, e = len(delta), len(unique)
    totals = np.stack([np.bincount(index, weights=x, minlength=e) for x in delta])
    cases = np.bincount(index, minlength=e)
    rng = np.random.default_rng(32717)
    ew = rng.multinomial(e, np.full(e, 1 / e), 4096)
    sw = rng.multinomial(n, np.full(n, 1 / n), 4096)
    draws = ((ew @ totals.T) * sw).sum(1) / ((ew @ cases) * n) * 100
    return dict(
        points=round(float(delta.mean()) * 100, 3),
        interval=np.quantile(draws, [0.025, 0.975]).round(3).tolist(),
    )


def collect(task, root, panel_seeds):
    panels = {s: read(STUDY / "panels" / f"{task}-{s}.json") for s in panel_seeds}
    episodes = [p["episode"] for s in panel_seeds for p in panels[s]]
    windows = [(p["episode"], p["start_step"]) for s in panel_seeds for p in panels[s]]
    values = defaultdict(dict)
    incomplete = 0
    for d in sorted((STUDY / root / task).iterdir()):
        match = re.fullmatch(r"(.+)-(\d+)-(\d+)", d.name)
        if not match:
            continue
        name, seed, step = match[1], int(match[2]), int(match[3])
        views = (
            [(v, panel_seeds) for v in ("translate", "exposure")]
            if root == "perturbation"
            else [("native", panel_seeds), ("exposure", [panel_seeds[-1]])]
        )
        for view, seeds in views:
            files = [d / f"{view}-{s}.json" for s in seeds]
            if not all(x.exists() for x in files):
                if view == "native" and any(x.exists() for x in files):
                    incomplete += 1
                continue
            hits = []
            for path, ps in zip(files, seeds):
                doc = read(path)
                rows = doc["cases"]
                expect = panels[ps]
                assert (doc["task"], doc["view"], doc["planning_seed"]) == (
                    task,
                    view,
                    ps,
                )
                assert len(rows) == len(expect) == doc["count"] == 50
                assert [(p["case"], p["episode"], p["start_step"]) for p in expect] == [
                    (p["case"], p["episode"], p["start_step"]) for p in rows
                ]
                assert sum(p["success"] for p in rows) == doc["successes"]
                assert all(
                    type(p["success"]) is bool
                    and p["success"] == (1 <= p["hit_step"] <= 100)
                    for p in rows
                )
                hits.extend(p["hit_step"] or 101 for p in rows)
            values[name, step, view][seed] = np.array(hits)
    rows = {}
    for (k, step, view), d in values.items():
        keys = sorted(d)
        y = np.stack([d[s] for s in keys])
        counts = (y <= 100).sum(1)
        means = counts * 100 / y.shape[1]
        rows[f"{k}/{step}/{view}"] = dict(
            seeds=keys,
            counts=counts.tolist(),
            cases=y.shape[1],
            mean=round(float(means.mean()), 3),
            sd=round(float(means.std(ddof=1)), 3) if len(y) > 1 else None,
            cap25=(y <= 25).sum(1).tolist(),
            cap50=(y <= 50).sum(1).tolist(),
            steps=np.minimum(y, 100).mean(1).round(3).tolist(),
        )
    compare = {}

    def test(k1, t1, k0, t0, ss):
        a = values.get((k1, t1, "native"), {})
        b = values.get((k0, t0, "native"), {})
        if not all(s in a and s in b for s in ss):
            return
        diff = np.stack([(a[s] <= 100).astype(float) - (b[s] <= 100) for s in ss])
        key = f"{k1}@{t1}-{k0}@{t0}/{','.join(map(str, ss))}"
        compare[key] = paired_interval(diff, episodes)

    family = ["", "prefix-", "ordered-", "field-", "mass-", "moving-", "reference-"]
    paired = [1, 2, 3] if root == "results" else [4, 5, 6]
    for fam in family:
        for z in ["s", "m", "l"]:
            k = fam + z
            for a, b in [
                (50000, 5000),
                (25000, 5000),
                (50000, 25000),
                (75000, 50000),
                (100000, 50000),
                (100000, 75000),
            ]:
                test(k, a, k, b, paired)
            test(k, 50000, "slow", 50000, paired)
        for step in (5000, 25000, 50000, 75000, 100000):
            for small, big in [("s", "m"), ("m", "l"), ("s", "l")]:
                test(fam + big, step, fam + small, step, paired)
    for k in ["m", "l", "mass-l"]:
        test(k, 50000, "slow", 50000, [1, 2, 3, 4, 5, 6])
        test(k, 50000, "l", 50000, [4, 5, 6])
        test(k, 50000, "l", 50000, [1, 2, 3, 4, 5, 6])
    for group in ([1, 2, 3], [4, 5, 6]):
        for step in (5000, 25000, 50000, 75000, 100000):
            for small, big in [("m", "views2"), ("views2", "views4"), ("m", "views4")]:
                test(big, step, small, step, group)
            for k in ("m", "views2", "views4", "mass-l"):
                test(k, step, "slow", 50000, group)
        for k in ("m", "views2", "views4", "mass-l"):
            for a, b in [
                (50000, 5000),
                (25000, 5000),
                (50000, 25000),
                (75000, 50000),
                (100000, 50000),
                (100000, 75000),
            ]:
                test(k, a, k, b, group)
    for step in (5000, 25000, 50000, 75000, 100000):
        for small, big in [
            ("cells8", "mass-m"),
            ("mass-m", "cells64"),
            ("cells8", "cells64"),
        ]:
            test(big, step, small, step, [1, 2, 3])
    for k in ("cells8", "mass-m", "cells64"):
        for hi, lo in [(25000, 5000), (50000, 5000), (50000, 25000), (100000, 50000)]:
            test(k, hi, k, lo, [1, 2, 3])
    return dict(
        rows=rows,
        comparisons=compare,
        windows=len(set(windows)),
        episodes=len(set(episodes)),
        initially_solved=sum(
            p["initially_solved"] for s in panel_seeds for p in panels[s]
        ),
        incomplete_groups=incomplete,
    )


def main():
    out = {}
    for task in ("pusht", "tworoom"):
        d = out[task] = {}
        for root, seeds in [
            ("results", [42, 43, 44]),
            ("confirmation", [105, 106, 107]),
            ("sealed", [208, 209, 210]),
            ("perturbation", [42, 43, 44]),
        ]:
            if (STUDY / root / task).is_dir() and all(
                (STUDY / "panels" / f"{task}-{s}.json").exists() for s in seeds
            ):
                d[root] = collect(task, root, seeds)
        main = {
            tuple(p[a] for a in ("episode", "start_step"))
            for s in (42, 43, 44)
            for p in read(STUDY / "panels" / f"{task}-{s}.json")
        }
        fresh = {
            tuple(p[a] for a in ("episode", "start_step"))
            for s in (105, 106, 107)
            for p in read(STUDY / "panels" / f"{task}-{s}.json")
        }
        d["overlap"] = dict(
            windows=len(main & fresh),
            episodes=len({i for i, _ in main} & {i for i, _ in fresh}),
        )
        if "sealed" in d:
            last = {
                tuple(p[a] for a in ("episode", "start_step"))
                for s in (208, 209, 210)
                for p in read(STUDY / "panels" / f"{task}-{s}.json")
            }
            overlap = last & (main | fresh)
            assert not overlap
        d["minutes"] = {}
        for run in (STUDY / "training" / task).iterdir():
            k, _, seed = run.name.rpartition("-seed")
            long = STUDY / "training-long" / task / run.name
            if not seed.isdigit():
                continue
            rates = {}
            for lo, hi in (
                (5000, 25000),
                (25000, 50000),
                (5000, 50000),
                (75000, 100000),
            ):
                parent = long if lo >= 50000 else run
                a, b = [parent / f"step-{step:06d}" / "ready.json" for step in (lo, hi)]
                if a.exists() and b.exists():
                    rates[f"{lo}-{hi}"] = round(
                        (b.stat().st_mtime - a.stat().st_mtime) / 60, 3
                    )
            log = long / "progress.json"
            if log.exists() and (long / "done.json").exists():
                p = read(log)
                if p["step"] == 100000:
                    rates["long_average_secs_per_step"] = round(p["sec_per_step"], 5)
            if rates:
                d["minutes"][run.name] = rates
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
