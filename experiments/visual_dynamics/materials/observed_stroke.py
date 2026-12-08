"""Ask whether a compact object can geometrically explain the independently visible change."""

import cv2, numpy as np, torch
from torch.nn import functional as F


def extent(x, g, observed_span):
    n = 160
    rgb = lambda a: F.interpolate(a["rgb"].float() / 255, (n, n), mode="area")

    def free(a):
        h = F.interpolate(
            a["foot"][:, None], (n, n), mode="bilinear", align_corners=True
        )
        local = F.interpolate(
            a["local"][:, None], (n, n), mode="bilinear", align_corners=True
        )
        return 1 - F.max_pool2d(torch.maximum(h, local), 7, 1, 3)[:, 0]

    xx, gg = rgb(x), rgb(g)
    known = free(x) * free(g)
    chroma = lambda im: im / (im.sum(1, keepdim=True) + 0.08)
    lum = (xx - gg).abs().mean(1)
    color = (chroma(xx) - chroma(gg)).abs().sum(1)
    change = (
        (lum - 0.055).clamp_min(0) + 0.35 * (color - 0.09).clamp_min(0)
    ) * known.square()
    score = []
    for i, field in enumerate(change.cpu().numpy()):
        binary = cv2.morphologyEx(
            (field > 0.060).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)
        )
        count, labels, stat, cent = cv2.connectedComponentsWithStats(binary)
        if count <= 1:
            score.append(0.0)
            continue
        metrics = []
        for k in range(1, count):
            area = stat[k, cv2.CC_STAT_AREA]
            w = stat[k, cv2.CC_STAT_WIDTH]
            h = stat[k, cv2.CC_STAT_HEIGHT]
            if area < 4:
                continue
            # A narrow illumination edge has little area and a small second spatial dimension.
            diameter = 2 * np.sqrt(area / np.pi) * (2 / (n - 1))
            metrics.append(diameter / max(0.012, observed_span[i]))
        score.append(max(metrics, default=0.0))
    return float(np.median(score))
