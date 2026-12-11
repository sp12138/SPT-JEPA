"""Losses for action-conditioned predictions of learned visual features.

Each function returns one value per example. The target is the observed visual
endpoint after the supplied controls. Its realized motion never sets its weight.
"""
import torch
from torch.nn import functional as F


def feature_mse(forecast: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Score tensors with trailing feature-channel and feature-coordinate axes."""
    if forecast.shape != observed.shape or forecast.ndim < 2:
        raise ValueError("Forecast and outcome must have matching feature axes")
    return (forecast.float() - observed.float()).square().mean(dim=(-2, -1))


def spatial_feature_mse(forecast: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
    """Score dense visual features at the four resolutions used in training."""
    if forecast.shape != observed.shape or forecast.ndim != 4:
        raise ValueError("Expected matching [example, feature, height, width] tensors")
    residual = forecast.float() - observed.float()
    errors = [
        F.avg_pool2d(residual, size).square().mean(dim=(1, 2, 3))
        for size in (1, 2, 4, 8)
    ]
    return torch.stack(errors).mean(dim=0)
