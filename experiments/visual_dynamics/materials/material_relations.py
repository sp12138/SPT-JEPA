"""Identify changed material and persistent landmarks in the same pair of physical observations."""

import cv2, numpy as np, torch
from torch.nn import functional as F


def features(rgb, other, selfmask):
    n = 224
    im = cv2.resize(rgb, (n, n), interpolation=cv2.INTER_AREA)
    go = cv2.resize(other, (n, n), interpolation=cv2.INTER_AREA)
    own = cv2.resize(selfmask, (n, n))
    a = im.astype(np.float32) / 255
    y = go.astype(np.float32) / 255
    maps = [im[:, :, k] for k in range(3)] + [
        np.rint(127.5 * (1 + a[:, :, k] - a[:, :, (k + 1) % 3])).astype(np.uint8)
        for k in range(3)
    ]
    maps.append(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))
    detector = cv2.MSER_create(4, 6, 1800, 0.38, 0.14)
    proposals = []
    seen = set()
    H = n / 2
    for plane in maps:
        for pts, box in zip(*detector.detectRegions(np.ascontiguousarray(plane))):
            x, z, w, h = box
            if (
                min(w, h) < 2
                or max(w, h) > 84
                or x < 1
                or z < 1
                or x + w >= n - 1
                or z + h >= n - 1
            ):
                continue
            num = len(pts)
            uv = pts.mean(0)
            key = (int(uv[0] / 2), int(uv[1] / 2), int(2 * np.log(num)))
            if key in seen:
                continue
            seen.add(key)
            xx, yy = pts.T
            c = a[yy, xx]
            diff = np.mean(np.abs(c - y[yy, xx]), axis=1)
            margin = int(max(3, min(12, np.sqrt(num) * 0.45)))
            lx = max(0, x - margin)
            ly = max(0, z - margin)
            ux = min(n, x + w + margin)
            uy = min(n, z + h + margin)
            ring = np.ones((uy - ly, ux - lx), np.uint8)
            ring[yy - ly, xx - lx] = 0
            ring = (
                cv2.dilate(
                    1 - ring, np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
                )
                & ring
            )
            around = a[ly:uy, lx:ux][ring > 0]
            if not len(around):
                continue
            col = np.median(c, axis=0)
            distance = np.sqrt(((around - col) ** 2).mean(1))
            contrast = np.percentile(distance, 65)
            cohesion = np.mean(np.linalg.norm(c - col, axis=1))
            compact = num / (w * h)
            # All scalar image channels participate symmetrically. A landmark is a locally
            # distinct connected material, whose observed invariance is evaluated separately.
            intrinsic = (
                np.log(0.03 + contrast) - 1.5 * cohesion + 0.28 * np.log(0.12 + compact)
            )
            selfprob = own[yy, xx].mean()
            props = [
                *(uv / (H - 0.5) - 1),
                *col,
                np.sqrt(num) / (H - 0.5),
                np.log(max(w, h) / max(1, min(w, h))),
                intrinsic,
                diff.mean(),
                selfprob,
            ]
            proposals.append(props)
    if not proposals:
        return np.zeros((0, 10), np.float32)
    return np.asarray(proposals, np.float32)


def match_regions(eye, x, g, previous=None, n=72):
    v = len(x["site"])
    first = x["rgb"].permute(0, 2, 3, 1).cpu().numpy()
    last = g["rgb"].permute(0, 2, 3, 1).cpu().numpy()
    f0 = (
        torch.maximum(
            x["foot"],
            F.interpolate(
                x["local"][:, None],
                x["foot"].shape[-2:],
                mode="bilinear",
                align_corners=True,
            )[:, 0],
        )
        .cpu()
        .numpy()
    )
    f1 = (
        torch.maximum(
            g["foot"],
            F.interpolate(
                g["local"][:, None],
                g["foot"].shape[-2:],
                mode="bilinear",
                align_corners=True,
            )[:, 0],
        )
        .cpu()
        .numpy()
    )
    now = [
        torch.from_numpy(features(a, b, o)).to(x["site"])
        for a, b, o in zip(first, last, f0)
    ]
    later = [
        torch.from_numpy(features(a, b, o)).to(x["site"])
        for a, b, o in zip(last, first, f1)
    ]
    if min(map(len, now + later)) < 1:
        return None
    cloud, _ = eye.cloud(x, 2048)
    cflat = cloud.transpose(0, 1).flatten(1)

    def group(records, which):
        best = []
        sg = []
        for cam, fs in enumerate(records):
            uv = fs[:, :2]
            contrast = fs[:, 7]
            diff = fs[:, 8]
            vis = (1 - fs[:, 9]).clamp(0.008, 1)
            if which == "landmark":
                near = (uv - g["site"][cam]).norm(dim=1)
                old = (uv - x["site"][cam]).norm(dim=1)
                z = (
                    1.0 * contrast
                    - 1.65 * (near / 0.16).clamp_max(5)
                    + 0.30 * (old / 0.18).clamp_max(1)
                    + vis.log()
                    + 0.2 * (diff + 0.025).log()
                )
            else:
                z = 0.65 * contrast + (diff + 0.01).log() + 1.5 * vis.log()
            ids = z.topk(min(n, len(fs))).indices
            best.append(fs[ids])
            sg.append(z[ids])
        if v == 1:
            indices = torch.arange(len(best[0]), device=cflat.device)[None]
        else:
            indices = torch.cartesian_prod(
                *[torch.arange(len(q), device=cflat.device) for q in best]
            ).T
        groups = torch.stack([q[ix] for q, ix in zip(best, indices)])
        score = torch.stack([q[ix] for q, ix in zip(sg, indices)]).mean(0)
        xy = groups[:, :, :2]
        col = groups[:, :, 2:5]
        rad = groups[:, :, 5]
        shape = groups[:, :, 6]
        pairs = xy.transpose(0, 1).flatten(1)
        remote = torch.cat([torch.cdist(t, cflat).amin(1) for t in pairs.split(384)])
        spread = (col - col.mean(0)).square().mean((0, 2))
        different = (
            (rad.clamp_min(0.004).log() - rad.clamp_min(0.004).log().mean(0))
            .abs()
            .mean(0)
        )
        score = (
            score
            - 1.6 * (remote / 0.065).clamp_max(9)
            - spread / 0.016
            - 0.5 * different
        )
        left = score.argsort(descending=True)
        kept = []
        for _ in range(36):
            if not len(left):
                break
            i = left[0]
            kept.append(i)
            left = left[
                (xy[:, left] - xy[:, i : i + 1]).square().sum(-1).mean(0) > 0.018**2
            ]
        ix = torch.stack(kept)
        return xy[:, ix], col[:, ix], rad[:, ix], score[ix]

    return [group(now, "source"), group(later, "dest"), group(now, "landmark")]


def relation(eye, x, g, history, mode, oldsrc, olddst):
    obs = match_regions(eye, x, g)
    if obs is None:
        return oldsrc, olddst
    (src, col, r, w), (dst, c2, r2, v), (marks, cm, rm, wm) = obs

    def near(q, p):
        return (q - p[:, None]).square().sum(-1).mean(0).sqrt()

    for prior in history:
        w = w - 0.85 * (-(near(src, prior) / 0.09).square()).exp()
    if "source" in mode:
        agree = near(src, oldsrc)
        j = (w - 0.45 * (agree / 0.12).clamp_max(2)).argmax()
        a = src[:, j]
        color = col[:, j]
        radius = r[:, j]
    else:
        a = oldsrc
        j = near(src, oldsrc).argmin()
        color = col[:, j]
        radius = r[:, j]
    matchcost = (c2 - color[:, None]).square().mean((0, 2)) / 0.023 + 0.24 * (
        r2.clamp_min(0.005).log() - radius[:, None].clamp_min(0.005).log()
    ).abs().mean(0)
    motion = near(dst, a)
    terminal = v - matchcost - 0.9 * (-(motion / 0.09).square()).exp()
    best = terminal.argmax()
    land = wm - 0.7 * (-(near(marks, a) / 0.08).square()).exp()
    anchor = land.argmax()
    if "visible" in mode:
        b = dst[:, best]
    elif "hybrid" in mode:
        # A visible material correspondence predicts its own endpoint; an occluded one is anchored by the newly formed spatial relation.
        evidence = float(matchcost[best])
        b = (
            dst[:, best]
            if evidence < 0.45 and float(near(dst, g["site"])[best]) < 0.22
            else marks[:, anchor]
        )
    else:
        b = marks[:, anchor]
    return a, b
