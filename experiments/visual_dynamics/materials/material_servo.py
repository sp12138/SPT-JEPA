"""Closed-loop material transport in coordinates learned from actual motor interventions."""

import torch
from torch.nn import functional as F
from transport_geometry import MotorFrame, Appearance, pair_materials
from goal_pixel import material_radius


class OutcomeControl:
    def __init__(self, effect, dims, device, mode, seed=71393):
        self.eye = effect
        self.d = dims
        self.device = device
        self.mode = mode
        self.phase = "survey"
        self.age = 0
        self.n = 0
        self.try_id = 0
        self.queries = []
        self.poses = []
        self.record = []
        self.history = []
        self.last = None
        self.errorlog = []
        self.held = False

    def phase_to(self, name):
        self.phase = name
        self.age = 0
        self.errorlog = []

    def qsite(self, x):
        return self.frame.xyz(x["pinch"])

    def identify(self, x, g):
        src, dst, c = pair_materials(
            self.eye, x, g, self.history, self.record, self.mode
        )
        self.chosen = src
        self.last_material = src, dst
        self.a = self.frame.xyz(src)
        self.b = self.frame.xyz(dst)
        self.normal = self.frame.clearance(
            x, self.a, self.b, self.qsite(x), x["extension"]
        )
        self.look = Appearance(x, src, c)
        self.start_source = self.a.clone()
        size = material_radius(x["rgb"], src).mean().clamp(0.024, 0.12)
        J = self.frame.jacobian(self.a)[:, :, self.frame.active.bool()]
        scale = torch.linalg.matrix_norm(J.flatten(0, 1), ord=2).clamp(0.13, 1.6)
        self.radius = (size / scale).clamp(0.065, 0.32)
        self.scale = float(self.radius)
        self.around = 0

    def setup(self, p):
        move = self.b - self.a
        self.length = move.norm()
        self.dir = F.normalize(move, dim=0, eps=0.01)
        tangent = move - self.normal * (self.normal @ move)
        self.tan = F.normalize(tangent, dim=0, eps=0.04)
        radius = self.radius
        q = self.try_id % 4
        if q == 0:
            shift = self.normal * (-0.17 * radius)
        elif q == 1:
            shift = -self.normal * radius * 0.74
        elif q == 2:
            shift = -self.tan * radius * 0.62
        else:
            shift = self.normal * 0.36 * radius
        self.contact = self.a + shift
        self.end = self.b + shift
        self.h = (2.5 * radius + 0.30 * self.length).clamp(0.26, 0.80)
        self.drift = p * 0
        if ("direct" in self.mode and self.try_id % 3 == 0) or self.try_id % 3 == 2:
            self.phase_to("behind")
        else:
            self.phase_to("above")

    def run_motor(self, p, desired, close, N):
        active = self.frame.active.bool()
        I = torch.eye(int(active.sum()), device=p.device)
        unit = 32 / N
        feedback = desired[active] - p[active]
        if self.last is not None:
            previous, motor = self.last
            du = motor[active] * N / 32
            dp = p[active] - previous[active]
            if du.norm() > 0.027 and dp.norm() > 0.010 and dp.norm() < 0.55:
                self.queries.append(du)
                self.poses.append(dp)
                self.queries = self.queries[-35:]
                self.poses = self.poses[-35:]
            self.last = None
        if self.queries:
            U = torch.stack(self.queries)
            Y = torch.stack(self.poses)
            B = torch.linalg.solve(0.14 * I + U.T @ U, 0.14 * I + U.T @ Y).T
            M = torch.linalg.solve(0.045 * I + B.T @ B, B.T)
        else:
            M = I
        drive = unit * (M @ feedback)
        u = p.new_zeros(4)
        u[active] = drive.clamp(-1, 1)
        u[self.frame.j] = self.open * (-1 if close else 1)
        self.last = p.clone(), u.clone()
        return u[: self.d]

    def done(self, e, limit=40, eps=0.065):
        self.errorlog.append(float(e))
        stuck = (
            len(self.errorlog) >= 4
            and min(self.errorlog[-3:]) >= self.errorlog[-4] - 0.018
        )
        return e < eps or stuck or self.age >= limit

    def commands(self, x, g, blocks, block_size=5, commit_blocks=1):
        N = block_size
        if self.n == 0:
            self.frame = MotorFrame(self.eye.chart3, x, self.d)
            self.record = [x]
            self.open = float(x["polarity"][:, self.frame.j].mean().sign()) or 1.0
            p = self.qsite(x)
            self.retreat = -self.frame.directed(p, x["extension"])
            self.clear = p + 0.54 * self.retreat
            self.site_goal = self.qsite(g)
            if "survey" not in self.mode:
                self.identify(x, g)
                self.setup(p)
        p = self.qsite(x)
        self.n += N
        self.age += N
        if self.phase == "survey":
            tgt = self.clear
            close = False
            if self.done((p - tgt).norm(), 25):
                self.record.append(x)
                self.identify(x, g)
                self.setup(p)
        elif self.phase == "above":
            tgt = self.contact + self.normal * self.h
            close = False
            if self.done((tgt - p).norm()):
                self.phase_to("touch")
        elif self.phase == "touch":
            tgt = self.contact
            close = False
            if self.done((tgt - p).norm(), 45):
                self.phase_to("close")
        elif self.phase == "close":
            tgt = self.contact
            close = True
            if self.age >= 20:
                self.clamped = p.clone()
                self.phase_to("lift")
        elif self.phase == "lift":
            tgt = self.clamped + self.h * self.normal
            close = True
            if self.done((tgt - p).norm(), 40):
                expected = self.frame.uv(self.a + p - self.clamped)
                remain, pos, seen = self.look.measure(x, expected)
                # Looking again after the test displacement separates a miss from a transported object.
                self.held = bool(remain.mean() < 0.65 and (seen > 1.4).any())
                if self.held:
                    est = (
                        self.frame.xyz(pos)
                        if bool((seen > 1.4).all())
                        else self.a + p - self.clamped
                    )
                    pred = self.a + p - self.clamped
                    if (est - pred).norm() > 0.44:
                        est = pred
                    self.attached = p - est
                    self.phase_to("carry")
                elif "repeat" in self.mode and self.try_id % 3 == 0:
                    self.try_id += 1
                    self.setup(p)
                else:
                    self.phase_to("behind")
        elif self.phase == "carry":
            tgt = self.b + self.attached + self.normal * self.h
            close = True
            if self.done((tgt - p).norm(), 45):
                self.phase_to("align")
        elif self.phase == "align":
            expected = self.frame.uv(p - self.attached)
            _, pos, z = self.look.measure(x, expected)
            if bool((z > 1.4).all()):
                current = self.frame.xyz(pos)
                if (current - (p - self.attached)).norm() < 0.29:
                    self.attached = 0.65 * self.attached + 0.35 * (p - current)
            tgt = self.b + self.attached
            close = True
            if self.done((tgt - p).norm(), 45, 0.045):
                self.phase_to("release")
        elif self.phase == "behind":
            tgt = (
                self.a
                - self.tan * (self.radius * 1.38)
                + self.normal * (self.radius * 0.15)
            )
            close = self.try_id % 2 == 0
            if self.done((tgt - p).norm(), 40):
                self.phase_to("through")
        elif self.phase == "through":
            tgt = (
                self.b
                - self.tan * self.radius * 0.33
                - self.normal * self.radius * 0.26
            )
            close = True
            if self.done((tgt - p).norm(), 55):
                self.phase_to("finish")
        elif self.phase == "finish":
            tgt = self.site_goal
            close = True
            if self.done((tgt - p).norm(), 35):
                self.phase_to("release")
        else:
            tgt = p
            close = False
            if self.age >= 10:
                self.try_id += 1
                self.history.append(self.chosen)
                self.history = self.history[-4:]
                self.record = [self.record[0], x]
                self.identify(x, g)
                self.setup(p)
        u = self.run_motor(p, tgt, close, N)
        return u[None].expand(blocks, -1)
