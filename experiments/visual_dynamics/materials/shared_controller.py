"""One image-goal controller. The measured independent motions determine the next intervention."""

import os, sys
from pathlib import Path
import torch

R = Path(os.environ.get("SPT_WORKSPACE", Path.cwd())) / "runs/visual_dynamics_20261209"
# Native planning can invoke the module with its scoring directory as the process cwd.
modules = [
    "explained-goals-v1",
    "coherent-goals-v1",
    "material-coherence-v1",
    "solid-dynamics-v1",
    "stereo-materials-v1",
    "measured-working-span-v1",
    "metric-material-transport-v1",
    "visual-transport-geometry-v1",
    "relative-workspace-chart-v1",
    "metric-workspace-chart-v1",
    "self-contact-landmark-v2",
    "deformation-feedback-v1",
    "bounded-motor-allocation-v1",
    "functional-boundary-v1",
    "observed-relations-v1",
    "inferred-surface-v1",
    "transfer-contact-v2",
    "transmission-field-v1",
    "coupling-release-model-v1",
    "observed-aperture-model-v1",
    "mutually-visible-materials-v2",
]
sys.path.extend(str(R / m) for m in modules)
from explained_plan import Controller as MaterialMPC, resolve
from stereo_policy import StereoEye
from goal_pixel import camera_inverse
from workspace_chart import WorkspaceChart
from pinch_net import PinchNet
from working_span import Span
from observed_stroke import extent
from material_servo import OutcomeControl


class ActuatedVision(StereoEye):
    def __init__(self, root, seed):
        super().__init__(root, f"w24-s{seed}-site2048-body4096", 4096)
        self.experiment = Path(root) / "runs/visual_dynamics_20261209"
        self.seed = seed

    def articulated(self):
        if hasattr(self, "pinch"):
            return
        s = self.seed
        w = 80 if s == 31 else 40
        self.chart3 = WorkspaceChart(w).cuda().eval().requires_grad_(False)
        self.chart3.load_state_dict(
            torch.load(
                self.experiment
                / "workspace-chart/relative-models"
                / f"w{w}-s{s}-n240"
                / "step-8192/weights.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        self.pinch = PinchNet(32).cuda().eval().requires_grad_(False)
        self.pinch.load_state_dict(
            torch.load(
                self.experiment / "pinch/models" / f"w32-s{s}" / "step-8192/weights.pt",
                weights_only=True,
                map_location="cpu",
            )
        )
        self.span = Span(40).cuda().eval().requires_grad_(False)
        self.span.load_state_dict(
            torch.load(
                self.experiment
                / "working-span/models"
                / f"w40-s{s}"
                / "step-2048/weights.pt",
                weights_only=True,
                map_location="cpu",
            )
        )

    def localized(self, x):
        p, d, _ = self.pinch(x["rgb"])
        return dict(x, pinch=p, extension=d)


class Controller:
    def __init__(self, root, tag, step, dims, seed=91817, mode="swept"):
        self.root = root
        self.tag = tag
        self.step = step
        self.d = dims
        self.seed = seed
        self.mode = mode
        ss = 47 if "sensor47" in mode else 31
        self.eye = ActuatedVision(root, ss)
        self.regular = None
        self.lanes = {}
        self.choices = {}

    @torch.inference_mode()
    def solve(self, frames, goals, H=5, lane=0, commit=1):
        x = self.eye.observe(list(frames[-1]), self.d)
        if lane not in self.lanes:
            _, null = camera_inverse(x["J"][:, :2])
            strength = null.square().sum(0).clamp(0, 1) * x["strength"].mean(0)
            self.lanes[lane] = bool(
                strength.max() > 0.35 and x["uniqueness"].mean() > 0.35
            )
            if self.lanes[lane]:
                self.eye.articulated()
                xx = self.eye.localized(x)
                gg = self.eye.localized(self.eye.observe(list(goals), self.d))
                measured = (
                    self.eye.span(xx["rgb"], xx["pinch"], xx["extension"]).cpu().numpy()
                )
                size = extent(xx, gg, measured)
                first = "volume-direct" if size > 0.5 else "volume-survey"
                self.lanes[lane] = (
                    OutcomeControl(self.eye, self.d, self.eye.device, first),
                    gg,
                )
                self.choices[lane] = first
            else:
                self.choices[lane] = "predict-materials"
        local = self.lanes[lane]
        if not local:
            if self.regular is None:
                self.regular = MaterialMPC(
                    self.root, self.tag, self.step, self.d, self.seed, "explained-deep"
                )
            return self.regular.solve(frames, goals, H)
        ctl, goal = local
        u = ctl.commands(self.eye.localized(x), goal, 1)[0]
        return u[None, None].expand(H, 5, -1).contiguous()
