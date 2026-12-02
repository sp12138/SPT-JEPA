"""Plot matched planning results from summarize.py; each line uses the same three seeds."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STEPS = (5000, 25000, 50000, 75000, 100000)
COLORS = ("#126782", "#cc653b", "#513f91")


def series(task, models, field, ax):
    for label, color, model in zip(("small", "medium", "large"), COLORS, models):
        x, y, sd = [], [], []
        for step in STEPS:
            d = task.get(f"{model}/{step}/native")
            if d is None:
                continue
            by_seed = dict(zip(d["seeds"], d[field]))
            if not all(s in by_seed for s in (1, 2, 3)):
                continue
            z = np.array([by_seed[s] for s in (1, 2, 3)])
            if field != "steps":
                z = z * 100 / d["cases"]
            x.append(step / 1000)
            y.append(z.mean())
            sd.append(z.std(ddof=1))
        x, y, sd = map(np.asarray, (x, y, sd))
        if len(x):
            ax.fill_between(
                x,
                np.clip(y - sd, 0, 100),
                np.clip(y + sd, 0, 100),
                color=color,
                alpha=0.10,
                linewidth=0,
            )
            ax.plot(
                x,
                y,
                marker="o",
                linestyle="-",
                ms=4.5,
                linewidth=2.1,
                color=color,
                label=label,
                zorder=4,
            )


def marker(ax, y, err, color, symbol, label):
    ax.errorbar(
        [50],
        [y],
        yerr=[err],
        fmt=symbol,
        color=color,
        linewidth=1.4,
        markeredgewidth=1.3,
        markerfacecolor="white",
        ms=6,
        capsize=3,
        zorder=5,
        label=label,
    )


def draw(data, output):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.labelcolor": "#243647",
            "text.color": "#243647",
            "xtick.color": "#344756",
            "ytick.color": "#344756",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#adbac5",
            "figure.facecolor": "white",
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.1, 7.8))
    fig.subplots_adjust(
        left=0.086, right=0.98, top=0.84, bottom=0.135, hspace=0.48, wspace=0.22
    )
    fig.text(
        0.087,
        0.957,
        "Planning success as training and model size increase",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.087,
        0.911,
        "Matched RGB trajectories and MPC budgets  ·  each point uses the same three training seeds",
        fontsize=11,
        color="#4a5c68",
    )
    push = data["pusht"]["results"]["rows"]
    room = data["tworoom"]["results"]["rows"]
    setups = [
        ("A   PushT   ·   standard observer", push, ["s", "m", "l"], "counts"),
        (
            "B   PushT   ·   mass-weighted observer",
            push,
            ["mass-s", "mass-m", "mass-l"],
            "counts",
        ),
        (
            "C   PushT   ·   number of visual regions",
            push,
            ["cells8", "mass-m", "cells64"],
            "counts",
        ),
        ("D   TwoRoom   ·   time to reach the goal", room, ["s", "m", "l"], "steps"),
    ]
    for i, (ax, (title, d, models, field)) in enumerate(zip(axes.ravel(), setups)):
        ax.set_title(title, loc="left", fontsize=12.3, weight="bold", pad=10)
        series(d, models, field, ax)
        ax.set(
            xlim=(0, 105),
            ylim=(-1, 102),
            xticks=[5, 25, 50, 75, 100],
            yticks=[0, 25, 50, 75, 100],
        )
        ax.grid(axis="y", color="#dfe5e8", linewidth=0.8)
        ax.tick_params(length=3)
        if i % 2 == 0:
            ax.set_ylabel("Success (%)")
        if i == 3:
            xslow = []
            yslow = []
            for step in [5000, 25000, 50000]:
                dslow = room[f"slow/{step}/native"]
                lookup = dict(zip(dslow["seeds"], dslow["steps"]))
                xslow.append(step / 1000)
                yslow.append(np.mean([lookup[j] for j in (1, 2, 3)]))
            ax.plot(xslow, yslow, color="#70767b", marker="s", ms=4, ls="--", lw=1.4)
            ax.set(
                ylim=(0, 55),
                yticks=[0, 10, 20, 30, 40, 50],
                ylabel="Environment steps (lower is better)",
            )
        if i >= 2:
            ax.set_xlabel("Optimizer updates (thousands)")
        sizes = (
            ("1.72M", "4.05M", "9.96M")
            if i != 2
            else ("8 · 2.93M", "27 · 4.05M", "64 · 6.24M")
        )
        handles = [
            Line2D([0], [0], color=c, lw=2, marker="o", ms=3.5, label=s)
            for c, s in zip(COLORS, sizes)
        ]
        if i == 3:
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color="#70767b",
                    ls="--",
                    marker="s",
                    ms=3,
                    label="Slow SVReg",
                )
            )
        ax.legend(
            handles=handles,
            ncol=4 if i == 3 else 3,
            loc="lower right",
            bbox_to_anchor=(1, 0.011),
            frameon=True,
            facecolor="white",
            edgecolor="none",
            fontsize=8.6,
            handlelength=1.1,
            handletextpad=0.35,
            columnspacing=0.8,
        )
    marker(axes[0, 0], 87.3, 3.8, "#262d32", "D", "Slow SVReg, paper")
    b = push["slow/50000/native"]
    marker(axes[0, 0], b["mean"], b["sd"], "#6c737a", "s", "Slow SVReg, local")
    fig.text(
        0.086,
        0.062,
        "Lines and shading show mean ± 1 SD across training seeds. PushT at 50k: ◇ published Slow SVReg, □ local reconstruction (six seeds each).",
        fontsize=9.1,
    )
    fig.text(
        0.086,
        0.034,
        "Panel D counts an unsuccessful rollout as 100 steps. Each line is shown only at checkpoints with all three training seeds and all 150 trials.",
        fontsize=9.1,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=155,
        facecolor="white",
        metadata={"Title": "SPT-JEPA planning and scaling comparison"},
    )
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("summary", nargs="?", type=Path)
    a = p.parse_args()
    data = json.loads(a.summary.read_text()) if a.summary else json.load(sys.stdin)
    draw(data, a.out)
