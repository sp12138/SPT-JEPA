"""Finite-horizon visual support target, computed within each factual transition."""

import math

import torch


def clip_gain(origin, directions, gain):
    """Limit attainable changes in overlap for codes on a sphere of radius sqrt(D)."""
    normalizer = math.sqrt(origin.shape[-1])
    alignment = (origin[:, None] * directions).sum(-1) / normalizer
    radius = directions.norm(dim=-1)
    return gain.clamp(min=(-radius - alignment).unsqueeze(-1),
                      max=(radius - alignment).unsqueeze(-1))


@torch.no_grad()
def support_target(current, observed, directions, following_gains, operator):
    """Compute targets for [batch, queries] without sharing data across recordings.

    current and observed are the factual before/after codes [batch, features].
    following_gains are target-head predictions [batch, queries, proposals]
    for a synthetic motor bank from the observed successor. Training does
    not read the next logged command. Stopping at the observed frame is allowed.
    """
    bounded = clip_gain(observed, directions, following_gains)
    if operator == "max":
        continuation = bounded.amax(dim=-1)
    elif operator == "mean":
        continuation = bounded.mean(dim=-1)
    else:
        raise ValueError("operator must be max or mean")

    immediate = (directions * (observed - current)[:, None]).sum(dim=-1)
    immediate = immediate / math.sqrt(current.shape[-1])
    target = immediate + continuation.clamp_min(0)
    return clip_gain(current, directions, target.unsqueeze(-1)).squeeze(-1)
