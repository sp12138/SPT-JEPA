"""Per-recording transition likelihood on learned categorical feature maps."""
from torch.nn import functional as F


def edit_loss(before, after, leave_logits, arrival_logits):
    """Return one loss per recording for tensors shaped [B, channels, H, W].

    The encoder outputs a probability distribution over channels at each site.
    The predictor receives the observed start and the actual motor interval.
    """
    delta = after - before
    departing = (-delta).clamp_min(0)
    arriving = delta.clamp_min(0)
    persistent = before - departing
    leave_cost = departing * F.softplus(-leave_logits)
    stay_cost = persistent * F.softplus(leave_logits)
    arrival_cost = -arriving * F.log_softmax(arrival_logits, dim=1)
    return (leave_cost + stay_cost + arrival_cost).sum(1).mean((1, 2))


def edit_log_ratio(before, goal, leave_logits, arrival_logits):
    """Log likelihood of the requested edit relative to copying, averaged over sites."""
    delta = goal - before
    departing = (-delta).clamp_min(0)
    arriving = delta.clamp_min(0)
    evidence = departing * leave_logits + arriving * F.log_softmax(arrival_logits, dim=1)
    return evidence.sum(1).mean((1, 2))
