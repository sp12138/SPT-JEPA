"""Paired MPC on raw simulator RGB. Cost, candidates, action bounds, resets and scoring are shared."""

import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
import cv2

from physical_cases import ROOT, STUDY, RoomCase, PushCase, ShapeTransferCase
from fit_matched import stats, json_write
from variants import MODEL_TYPES, JointWorld
from intrinsic_world import IntrinsicWorld
from projected_world import ProjectedWorld


def load_model(checkpoint, task):
    config = json.loads((checkpoint / "config.json").read_text())
    target = config.pop("_target_")
    slow = target == "world_model.WorldModel"
    model = MODEL_TYPES[target](**config).cuda().eval().requires_grad_(False)
    model.load_state_dict(
        torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    )
    return model, slow


def encode(model, slow, images, nuisance, readout):
    if nuisance == "translate":
        shifted = []
        for im in images:
            h, w = im.shape[:2]
            transform = np.float32([[1, 0, round(w / 24)], [0, 1, -round(h / 32)]])
            shifted.append(
                cv2.warpAffine(
                    im,
                    transform,
                    (w, h),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_REPLICATE,
                )
            )
        images = shifted
    if not slow:
        images = [
            cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA) for im in images
        ]
    x = torch.from_numpy(np.stack(images)).cuda().permute(0, 3, 1, 2).float() / 255
    if nuisance == "channel-cycle":
        x = x[:, [1, 2, 0]]
    if nuisance == "combined":
        x = x[:, [2, 0, 1]].pow(1.5)
    if nuisance in ("occlude", "offset-occlusion", "combined"):
        location = (
            (36, 46, 36, 46) if nuisance == "offset-occlusion" else (23, 33, 26, 36)
        )
        y0, y1, x0, x1 = [round(coord * x.shape[-1] / 64) for coord in location]
        x[:, :, y0:y1, x0:x1] = 0.5
    if nuisance == "exposure":
        x = x.pow(1.5)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if slow:
            return model.encoder((x - model.mean) / model.std).float()
        measure = model.tokens if readout == "observer" else model.reference
        return measure(x).float()


def rollout(model, slow, h, prev, controls):
    # Candidate actions are future proposals, never sampled from an expert or goal path.
    b, n, t, _ = controls.shape
    hist = h[:, None].expand(b, n, -1, -1).reshape(b * n, 3, -1)
    ctr = controls.reshape(b * n, t, 10)
    if not slow:
        return model.simulate(hist, ctr).reshape(b, n, t, -1)
    past = prev[:, None].expand(b, n, -1, -1).reshape(b * n, 2, 10)
    all_actions = model.action_encoder(torch.cat([past, ctr], 1))
    z = []
    for j in range(t):
        nxt = model.predict(hist, all_actions[:, j : j + 3])[:, -1].float()
        hist = torch.cat([hist[:, 1:], nxt[:, None]], 1)
        z.append(nxt)
    return torch.stack(z, 1).reshape(b, n, t, -1)


def cosine_basis(length, device):
    t = torch.arange(length, device=device, dtype=torch.float64)[:, None]
    f = torch.arange(length, device=device, dtype=torch.float64)[None]
    q = torch.cos(torch.pi * (t + 0.5) * f / length) * (2 / length) ** 0.5
    q[:, 0] /= 2**0.5
    return q.float()


def change_basis(x, transform):
    # Two actuator coordinates share a temporal basis, but keep independent variances.
    return (transform @ x.reshape(*x.shape[:-2], -1, 2)).reshape(x.shape)


def transition_scale(model, slow, task, whiten=False, episode=0):
    """Estimate one factual model step of movement using only the initial training clip."""
    train = STUDY / (task + "-data") / "train"
    start = int(np.load(train / "offsets.npy")[episode])
    count = int(np.load(train / "lengths.npy")[episode])
    video = np.load(train / ("rgb224.npy" if slow else "rgb64.npy"), mmap_mode="r")
    f = encode(
        model, slow, list(video[start : start + count : 5]), "native", "observer"
    )
    if slow:
        dims = f.shape[-1]
        spread = False
    else:
        if hasattr(model.head, "anchor") and hasattr(model, "fields"):
            complex_modes = hasattr(model.head, "orders") or hasattr(model.head, "freq")
            dims = getattr(model, "dim", model.fields * (8 if complex_modes else 4))
            spread = hasattr(model.head, "expectation")
        else:
            dims, spread = f.shape[-1], False
    shifts = f[1:, :dims] - f[:-1, :dims]
    transform = None
    if whiten:
        from coordinates import transition_whitening

        transform = transition_whitening(shifts)
        shifts = shifts.double() @ transform
    change = shifts.square().sum(-1)
    scale = float(change.mean())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Calibration clip has no measurable transition scale")
    return (dims, spread, scale, transform.float()) if whiten else (dims, spread, scale)


class Costs:
    def __init__(
        self, model, slow, h, g, previous, metric="euclidean", scale_info=None
    ):
        self.metric = metric
        self.scale_info = scale_info
        self.h = torch.empty_like(h)
        self.g = torch.empty_like(g)
        self.p = torch.empty_like(previous)
        self.c = torch.empty(len(h), 200, 5, 10, device="cuda")
        self.graph = torch.cuda.CUDAGraph()
        self.model = model
        self.slow = slow
        self.h.copy_(h)
        self.g.copy_(g)
        self.p.copy_(previous)
        self.c.zero_()
        self.w = torch.tensor([1, 2, 4, 8, 16], device="cuda", dtype=torch.float32)
        # Warm up allocations and all kernels before capturing fixed shapes.
        preload = torch.cuda.Stream()
        preload.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(preload):
            self.compute()
            self.compute()
        torch.cuda.current_stream().wait_stream(preload)
        with torch.cuda.graph(self.graph):
            self.last, self.weighted = self.compute()

    def compute(self):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            trajectory = rollout(self.model, self.slow, self.h, self.p, self.c)
        if self.metric in ("transition-kernel", "reachable-kernel", "reachable-linear"):
            dims, spread, scale = self.scale_info[:3]
            diff = trajectory[..., :dims] - self.g[:, None, None, :dims]
            spread_gain = 1.0
            if self.metric in ("reachable-kernel", "reachable-linear"):
                transform = self.scale_info[3]
                diff = diff @ transform
                spread_gain = transform.square().sum() / dims
            error = diff.square().sum(-1)
            if spread:
                error = (
                    error
                    + spread_gain
                    * (trajectory[..., -1] - self.g[:, None, None, -1]).square()
                )
            # 1/(1+d²/s²) is a positive-definite kernel; the omitted additive constant is common to all proposals.
            if self.metric == "reachable-linear":
                return error[:, :, -1], (error * self.w).sum(-1)
            similarity = scale / (scale + error)
            return error[:, :, -1], -(similarity * self.w).sum(-1)
        if isinstance(self.model, (ProjectedWorld, IntrinsicWorld)):
            diff=self.model.goal_distance(trajectory,self.g[:, None, None])
        else:
            diff = (trajectory - self.g[:, None, None]).square().mean(-1)
        return diff[:, :, -1], (diff * self.w).sum(-1)

    def setup(self, h, g, p):
        self.h.copy_(h)
        self.g.copy_(g)
        self.p.copy_(p)

    def score(self, controls, terminal):
        self.c.copy_(controls)
        self.graph.replay()
        return (
            self.last if terminal or self.metric == "terminal-only" else self.weighted
        )


def evaluate(
    task,
    checkpoint,
    seed,
    first,
    count,
    out,
    nuisance,
    readout="observer",
    members=1,
    goal_source="replay",
    heldout_shape=None,
    metric="euclidean",
    proposal="commands",
    calibration_episode=0,
    orientation="training",
):
    if heldout_shape and (task != "pusht" or goal_source != "replay"):
        raise ValueError("Held-out geometries require a feasible replay goal in PushT")
    if task == "pusht" and 10000 <= seed < 10100 and goal_source != "recorded":
        raise ValueError("The full-window registry uses recorded RGB targets")
    if goal_source == "recorded" and task != "pusht":
        raise ValueError("Recorded RGB goals are available on PushT")
    cases = json.loads((STUDY / "panels" / f"{task}-{seed}.json").read_text())[
        first : first + count
    ]
    assert len(cases) == count and len(cases) <= 50
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    model, slow = load_model(checkpoint, task)
    if orientation == "episode":
        from region_dynamics import EpisodeOrientation, ImageEncoder

        encoder = getattr(getattr(model, "world", model), "encoder", None)
        if not isinstance(encoder, ImageEncoder) or type(encoder).forward is not ImageEncoder.forward:
            raise ValueError("Episode orientation requires a visual angular-template encoder")
        if members != 1 or readout != "observer" or metric != "euclidean":
            raise ValueError("Episode orientation uses one observer and Euclidean planning")

    scale_info = (
        transition_scale(
            model,
            slow,
            task,
            metric in ("reachable-kernel", "reachable-linear"),
            calibration_episode,
        )
        if metric in ("transition-kernel", "reachable-kernel", "reachable-linear")
        else None
    )
    if metric in ("transition-kernel", "reachable-kernel") and (
        members != 1 or readout != "observer"
    ):
        raise ValueError(
            "The transition metric uses one calibrated model and its native observer"
        )
    if members > 1:
        name = checkpoint.parent.name
        if not name.startswith("m-seed") or readout != "observer":
            raise ValueError(
                "The parallel views use the medium checkpoint and its calibrated observer"
            )
        group = int(name.split("m-seed")[1])
        siblings = [
            STUDY / "training" / task / f"m-view{i}-seed{group}" / checkpoint.name
            for i in range(1, members)
        ]
        model = JointWorld(
            [model, *[load_model(path, task)[0] for path in siblings]]
        ).eval()
    if readout == "reference" and (slow or not hasattr(model, "reference")):
        raise ValueError("The reference readout is defined only for the SPT observer")
    units_mean, units_std = stats(task, None)
    scale = 100.0 if task == "pusht" else 1.0
    mean = units_mean / scale
    std = units_std / scale
    checkpoint_config = json.loads((checkpoint / "config.json").read_text())
    checkpoint_config = checkpoint_config.get("inner", checkpoint_config)
    if isinstance(model, (ProjectedWorld, IntrinsicWorld)):
        # The dataset loader already normalizes PushT and TwoRoom actions. The two
        # constructor buffers describe an internal linear layer, not external action units.
        gain=np.ones_like(units_std)
        bias=np.zeros_like(units_mean)
    elif "action_mean" in checkpoint_config and "action_std" in checkpoint_config:
        # A calibrated copy may live outside the training directory. Its declared raw action
        # units travel with the weights and are independent of the checkpoint's path.
        trained_mean = np.float32(checkpoint_config["action_mean"])
        trained_std = np.float32(checkpoint_config["action_std"])
        gain = units_std / trained_std
        bias = (units_mean - trained_mean) / trained_std
    elif (
        task == "pusht"
        and (ROOT / "data/pusht/dataset_card.json").is_file()
        and "geometry_paper_compare/training" not in str(checkpoint)
    ):
        card = json.loads((ROOT / "data/pusht/dataset_card.json").read_text())
        target_mean = np.float32(card["action_mean"])
        target_std = np.float32(card["action_std"])
        gain = std / target_std
        bias = (mean - target_mean) / target_std
    else:
        gain = np.ones(2, np.float32)
        bias = np.zeros(2, np.float32)

    def gt(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float32).repeat(5)

    gain, bias = gt(gain), gt(bias)
    if task == "pusht":
        lo, hi = -4.0, 4.0
    else:
        lo, hi = gt((-1 - mean) / std), gt((1 - mean) / std)
    basis = cosine_basis(25, "cuda") if proposal == "cosine" else None
    outputs = []
    start = time.monotonic()
    for offset in range(0, count, 10):
        group = cases[offset : offset + 10]
        worlds = [
            (
                ShapeTransferCase(p, heldout_shape)
                if heldout_shape
                else PushCase(p, goal_source)
            )
            if task == "pusht"
            else RoomCase(p)
            for p in group
        ]
        try:
            if orientation == "episode":
                tracker = EpisodeOrientation()
                encoder.episode_orientation = tracker
            h = (
                encode(model, slow, [w.start() for w in worlds], nuisance, readout)[
                    :, None
                ]
                .expand(-1, 3, -1)
                .contiguous()
            )
            if orientation == "episode":
                tracker.reading_goal = True
            g = encode(model, slow, [w.goal() for w in worlds], nuisance, readout)
            if orientation == "episode":
                tracker.reading_goal = False
            b = len(group)
            prev = gt(-mean / std).expand(b, 2, 10).contiguous()
            # Each episode owns its draws; cases remain paired when other cases finish early.
            generators = [
                torch.Generator(device="cuda").manual_seed(seed * 100003 + p["case"])
                for p in group
            ]
            mu = torch.zeros((b, 5, 10), device="cuda")
            hit_step = np.zeros(b, np.int32)
            scorer = Costs(model, slow, h, g, prev * gain + bias, metric, scale_info)
            for replan in range(20):
                if np.all(hit_step):
                    break
                scorer.setup(h, g, prev * gain + bias)
                sigma = torch.ones_like(mu)
                for iteration in range(30):
                    noise = torch.stack(
                        [
                            torch.randn((200, 5, 10), device="cuda", generator=r)
                            for r in generators
                        ]
                    )
                    if basis is not None and iteration > 0:
                        delta = change_basis(
                            change_basis(noise, basis.T) * sigma[:, None], basis
                        )
                    else:
                        delta = noise * sigma[:, None]
                    controls = torch.clamp(delta + mu[:, None], min=lo, max=hi)
                    controls[:, 0] = mu
                    cost = scorer.score(
                        controls * gain + bias, task == "pusht" and iteration < 15
                    )
                    indices = cost.topk(30, dim=1, largest=False).indices
                    elite = controls.gather(
                        1, indices[:, :, None, None].expand(-1, -1, 5, 10)
                    )
                    mu = elite.mean(1)
                    sigma = (
                        elite if basis is None else change_basis(elite, basis.T)
                    ).std(1)
                chosen = mu[:, 0].contiguous()
                commands = chosen.reshape(b, 5, 2).cpu().numpy() * std + mean
                images = []
                for j, w in enumerate(worlds):
                    if hit_step[j]:
                        images.append(w.start() if task == "pusht" else w.env.render())
                        continue
                    for k, a in enumerate(commands[j]):
                        image, hit = w.step(a)
                        if hit:
                            hit_step[j] = replan * 5 + k + 1
                            break
                    images.append(image if task == "pusht" else w.env.render())
                h = torch.cat(
                    [h[:, 1:], encode(model, slow, images, nuisance, readout)[:, None]],
                    1,
                )
                prev = torch.cat([prev[:, 1:], chosen[:, None]], 1)
                mu = torch.cat([mu[:, 1:], torch.zeros_like(mu[:, :1])], 1)
            for pair, world, at in zip(group, worlds, hit_step):
                outputs.append(
                    dict(
                        case=pair["case"],
                        episode=pair["episode"],
                        start_step=pair["start_step"],
                        initially_solved=(
                            world.is_success(world.state)
                            if goal_source == "recorded" or heldout_shape
                            else pair["initially_solved"]
                        ),
                        **(
                            {
                                "block_distance": float(
                                    np.linalg.norm(
                                        world.goal_state[2:4] - world.state[2:4]
                                    )
                                ),
                                "block_rotation": float(
                                    np.abs(
                                        (world.goal_state[4] - world.state[4] + np.pi)
                                        % (2 * np.pi)
                                        - np.pi
                                    )
                                ),
                            }
                            if heldout_shape
                            else {}
                        ),
                        hit_step=int(at),
                        success=bool(at),
                    )
                )
            del scorer
        finally:
            for w in worlds:
                w.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    json_write(
        out,
        dict(
            task=task,
            checkpoint=str(checkpoint),
            planning_seed=seed,
            cases=outputs,
            successes=sum(row["success"] for row in outputs),
            count=count,
            view=nuisance,
            goal_source=goal_source,
            heldout_shape=heldout_shape,
            metric=metric,
            transition_scale=scale_info[:3] if scale_info is not None else None,
            proposal=proposal,
            orientation=orientation,
            calibration_episode=calibration_episode,
            readout=readout,
            members=members,
            seconds=time.monotonic() - start,
            planner={
                "candidates": 200,
                "elites": 30,
                "iterations": 30,
                "horizon": 5,
                "raw_per_replan": 5,
                "raw_budget": 100,
                "terminal_iterations": 30
                if metric == "terminal-only"
                else (15 if task == "pusht" else 0),
            },
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["pusht", "tworoom"])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--first", default=0, type=int)
    p.add_argument("--count", default=50, type=int)
    p.add_argument(
        "--view",
        choices=[
            "native",
            "exposure",
            "translate",
            "channel-cycle",
            "occlude",
            "offset-occlusion",
            "combined",
        ],
        default="native",
    )
    p.add_argument("--readout", choices=["observer", "reference"], default="observer")
    p.add_argument("--members", choices=(1, 2, 4), type=int, default=1)
    p.add_argument("--goal-source", choices=("recorded", "replay"), default="replay")
    p.add_argument(
        "--heldout-shape", choices=("T", "L", "Z", "small_tee", "I", "square")
    )
    p.add_argument(
        "--metric",
        choices=(
            "euclidean",
            "transition-kernel",
            "terminal-only",
            "reachable-kernel",
            "reachable-linear",
        ),
        default="euclidean",
    )
    p.add_argument("--proposal", choices=("commands", "cosine"), default="commands")
    p.add_argument("--calibration-episode", type=int, default=0)
    p.add_argument("--orientation", choices=("training", "episode"), default="training")
    a = p.parse_args()
    with torch.inference_mode():
        evaluate(
            a.task,
            a.checkpoint.resolve(),
            a.seed,
            a.first,
            a.count,
            a.out,
            a.view,
            a.readout,
            a.members,
            a.goal_source,
            a.heldout_shape,
            a.metric,
            a.proposal,
            a.calibration_episode,
            a.orientation,
        )
