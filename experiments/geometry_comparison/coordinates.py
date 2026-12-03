"""Invertible visual coordinates measured in units of one observed temporal transition."""

import torch
from torch import nn


def transition_whitening(shifts):
    """Oracle-approximating shrinkage of the second moment of signed within-clip steps."""
    x = shifts.double()
    n, d = x.shape
    cov = x.T @ x / n
    trace, trace2 = cov.trace(), cov.square().sum()
    numerator = (1 - 2 / d) * trace2 + trace.square()
    denominator = (n + 1 - 2 / d) * (trace2 - trace.square() / d)
    shrink = 1.0 if denominator <= 0 else min(1.0, float(numerator / denominator))
    covariance = (1 - shrink) * cov + shrink * trace / d * torch.eye(
        d, dtype=x.dtype, device=x.device
    )
    values, vectors = torch.linalg.eigh(covariance)
    if values.min() <= 0:
        raise ValueError("The training clip has no positive temporal scale")
    return vectors * values.rsqrt()


class CalibratedWorld(nn.Module):
    def __init__(self, inner, transform, spread):
        super().__init__()
        from variants import MODEL_TYPES

        parameters = dict(inner)
        target = parameters.pop("_target_")
        self.world = MODEL_TYPES[target](**parameters)
        w = torch.as_tensor(transform, dtype=torch.float32)
        self.register_buffer("project", w)
        self.register_buffer("unproject", torch.linalg.inv(w.double()).float())
        self.register_buffer("spread_scale", w.square().sum().div(w.shape[0]).sqrt())
        self.spread = spread

    def coordinates(self, state, forward):
        d = len(self.project)
        with torch.autocast(state.device.type, enabled=False):
            core = state[..., :d].float() @ (
                self.project if forward else self.unproject
            )
            rest = state[..., d:].float()
            if self.spread:
                uncertainty = rest[..., -1:]
                uncertainty = (
                    uncertainty * self.spread_scale
                    if forward
                    else uncertainty / self.spread_scale
                )
                rest = torch.cat((rest[..., :-1], uncertainty), -1)
            return torch.cat((core, rest), -1)

    def tokens(self, frames):
        return self.coordinates(self.world.tokens(frames), True)

    reference = tokens

    def simulate(self, history, actions):
        raw = self.coordinates(history, False)
        return self.coordinates(self.world.simulate(raw, actions), True)
