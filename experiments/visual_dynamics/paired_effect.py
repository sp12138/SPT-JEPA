"""Auxiliary JEPA loss for two executions of the same input within one physical recording."""


def effect_loss(world, context, targets, executed_actions, paired=True):
    """Return a loss per recording. Frames are start, end, second start, second end.

    context and targets are [recording, four frames, feature]. The same executed
    action tape, [recording, blocks, primitive steps, motor], drove both transitions.
    The caller separately supervises ordinary action-conditioned visual prediction.
    """
    starts = context[:, (0, 2)]
    observed = targets[:, (1, 3)].detach() - targets[:, (0, 2)].detach()
    commands = executed_actions[:, None].expand(-1, 2, -1, -1, -1)
    predictions = world.outcomes(starts, starts, commands).mean(dim=-2)
    residuals = predictions - starts - observed
    if paired:
        residuals = 0.5 * (residuals[:, 1:] - residuals[:, :1])
    # Use the same per-recording scale in the ordinary two-transition control.
    scale = observed.square().mean(dim=(1, 2)).clamp_min(0.0025)
    return residuals.square().mean(dim=(1, 2)) / scale
