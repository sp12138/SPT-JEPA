"""Read persistent signed changes from matched inspections of one physical scene.

The inspection axis contains exactly three observations. Other leading dimensions
can represent independent recordings, programs or cameras and are never mixed.
"""

import torch


def persistent_change(before: torch.Tensor, after: torch.Tensor, inspection_dim: int) -> torch.Tensor:
    """Return features with a consistent change of sign and magnitude across inspections."""
    if before.shape != after.shape or before.size(inspection_dim) != 3:
        raise ValueError("Three matched before/after inspections are required")
    delta = after.float() - before.float()
    a, b, c = delta.unbind(inspection_dim)
    energy = torch.minimum(torch.minimum(a * b, a * c), b * c).clamp_min(0)
    return (a + b + c).sign() * energy.sqrt()
