"""Combine a visual goal displacement with an estimated direction of increased responsiveness."""
import os
from pathlib import Path
import torch

from response import LocalResponse
from readout import PairReadout
from geometry import LocalGeometry, PulseCoordinates

root = Path(os.environ["SPT_WORKSPACE"]) / "runs/visual_dynamics_20261209"
STUDY = root / "visual-bridge-study"


class Observation:
    def __init__(self, tag, step):
        def read(name, index):
            path = STUDY / "models" / name / f"step-{index}" / "weights.pt"
            return torch.load(path, map_location="cpu", weights_only=True)

        child = read(tag, step)
        cfg = child["config"]
        source = read(cfg["parent"], cfg["parent_step"])
        width = source["config"]["width"]
        self.backbone = LocalGeometry(width)
        self.backbone.load_state_dict(source["model"])
        pair = read("mixed-duration-w128-s31", 16384)
        assert all(cfg[k] == pair["config"][k] for k in ("parent", "parent_step"))
        self.head = PairReadout(2 * width, pair["config"]["width"], pair["config"]["rule"], pair["config"]["rank"])
        self.noise = LocalResponse(2 * width, cfg["width"])
        self.head.load_state_dict(pair["model"])
        self.noise.load_state_dict(child["model"])
        for net in (self.backbone, self.head, self.noise):
            net.cuda().eval().requires_grad_(False)

    @torch.inference_mode()
    def see(self, images):
        theta = self.backbone
        vision = theta.vision
        features = vision.trunk(images.float() / 127.5 - 1)
        return (self.head.encode(features), self.noise.base(features), self.noise.active(features))


class Planner:
    def __init__(self, tag, step, mode):
        self.world = Observation(tag, step)
        self.mode = mode

    @torch.inference_mode()
    def act(self, old, start, goal, dims, seed):
        head = self.world.head
        here, prior, focus = start
        v = head.between(here, goal[0])[:, :dims].clamp(-1, 1)
        if self.mode == "free":
            correction = torch.zeros_like(focus)
        elif self.mode == "ordinary":
            correction = -prior
        elif self.mode == "active":
            correction = -focus
        elif self.mode == "relative":
            correction = prior - focus
        elif self.mode == "no-goal":
            correction = -focus
            v = torch.zeros_like(v)
        else:
            raise ValueError(self.mode)
        v = v + correction[:, :dims]
        return v.clamp(-1, 1)[:, None].expand(-1, 5, -1).contiguous()


class TangentObservation:
    def __init__(self, tag, step):
        snap = STUDY / "models" / tag / f"step-{step}" / "weights.pt"
        state = torch.load(snap, map_location="cpu", weights_only=True)
        width = state["config"]["width"]
        self.calibration = PulseCoordinates(width)
        self.geometry = LocalGeometry(width)
        for net, key in ((self.calibration, "readout"), (self.geometry, "model")):
            net.load_state_dict(state[key])
            net.cuda().eval().requires_grad_(False)

    @torch.no_grad()
    def see(self, image):
        z = self.calibration(image)
        relation, correction = self.geometry.features(image)
        return z, relation, correction


class TangentPlanner:
    def __init__(self, tag, step, mode):
        self.world = TangentObservation(tag, step)
        self.mode = mode

    @torch.no_grad()
    def act(self, previous, start, goal, dims, seed):
        z, matrix, correction = start
        delta = (goal[0] - z)[:, :dims]
        line = matrix[:, :dims, :dims]
        correction = correction[:, :dims]
        if self.mode in ("scaled", "principal"):
            # A mean of projectors is generally not a projector. Keep the most
            # strongly supported motion at unit gain; remove negative eigenvalues.
            value, basis = torch.linalg.eigh(line.float())
            if self.mode == "principal":
                line = basis[:, :, -1:] @ basis[:, :, -1:].transpose(-1,-2)
            else:
                value = value.clamp_min(0) / value[:, -1:].clamp_min(1.e-6)
                line = (basis * value[:, None, :]) @ basis.transpose(-1, -2)
            move = correction + (line @ (delta-correction)[..., None]).squeeze(-1)
        elif self.mode == "endpoint":
            move = delta
        elif self.mode == "denoise":
            move = correction
        elif self.mode == "symmetric":
            move = torch.bmm(line, delta[..., None]).squeeze(-1)
        elif self.mode == "projection":
            move = correction + torch.bmm(line, (delta - correction)[..., None]).squeeze(-1)
        else:
            raise ValueError(self.mode)
        # z is measured in units of ten simulator ticks. The native controller executes five.
        motor = (2 * move).clamp(-1, 1)
        return motor[:, None].expand(-1, 5, -1).contiguous()
