"""Cross-record means are used only to average independent factual per-record prediction losses."""

from pathlib import Path
import os, sys, json, random, fcntl, time
import numpy as np, torch

sys.path.append(
    str(Path.cwd() / "runs/visual_dynamics_20261209/relative-workspace-chart-v1")
)
from relative_chart import WorkspaceChart, relative_loss
from workspace_chart import loss as boundary_loss


def loss(model, cmd, time, site, valid, origin, scene):
    relative, diagnostic = relative_loss(model, cmd, time, site, valid, origin, scene)
    absolute, _ = boundary_loss(model, cmd, time, site, valid, origin, scene)
    return relative + absolute, diagnostic


r = Path.cwd() / "runs/visual_dynamics_20261209/workspace-chart"


def sets(dom, n):
    tr = [[] for _ in range(6)]
    dv = [[] for _ in tr]
    for i in range(n):
        f = r / "points" / dom / f"{i:06d}.npz"
        for _ in range(600):
            if f.exists():
                break
            time.sleep(1)
        else:
            continue
        with np.load(f) as z:
            for col, k in zip(
                dv if i % 11 == 10 else tr,
                ("cmd", "time", "site", "valid", "origin", "scene"),
            ):
                col.append(torch.from_numpy(z[k]))
    return [[torch.cat(col).cuda() for col in group] for group in (tr, dv)]


def fit(w, seed, total, n=180, resume=0):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    data = [sets(d, k) for d, k in [("pusht", 30), ("tworoom", 30), ("metaworld", n)]]
    gen = torch.Generator(device="cuda").manual_seed(8817 + seed)
    m = WorkspaceChart(w).cuda()
    base = r / "models" / f"w{w}-s{seed}-n{n}" / "step-2048"
    m.load_state_dict(
        torch.load(base / "weights.pt", map_location="cpu", weights_only=True)
    )
    opt = torch.optim.AdamW(m.parameters(), lr=0.00035, weight_decay=0.002, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min(1, (i + 1) / 64) / (1 + i / 3072) ** 0.5
    )
    folder = r / "anchored-relative-models" / f"w{w}-s{seed}-n{n}"
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / "train.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if resume:
        origin_file = folder / f"step-{resume}/train.pt"
        if resume == 8192 and not origin_file.exists():
            origin_file = r / "relative-models" / folder.name / "step-8192/train.pt"
        z = torch.load(origin_file, map_location="cpu", weights_only=False)
        assert z["id"] == (w, seed, n, resume)
        m.load_state_dict(z["net"])
        opt.load_state_dict(z["opt"])
        sch.load_state_dict(z["sch"])
        gen.set_state(z["data_rng"])
        torch.set_rng_state(z["torch"])
        torch.cuda.set_rng_state(z["cuda"])
        np.random.set_state(z["np"])
        random.setstate(z["py"])
    elif any(folder.glob("step-*")):
        raise FileExistsError(folder)
    for i in range(resume + 1, total + 1):
        args = []
        for pair in data:
            z = pair[0]
            idx = torch.randint(len(z[0]), (20,), device="cuda", generator=gen)
            args.append([v[idx] for v in z])
        ordered = [torch.cat(c) for c in zip(*args)]
        e, p = loss(m, *ordered)
        opt.zero_grad(set_to_none=True)
        e.mean().backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.5)
        opt.step()
        sch.step()
        if i % 256 == 0:
            print(i, float(e.mean().detach()), flush=True)
        if i in (8704, 10240, 16384, total) or i % 16384 == 0:
            with torch.no_grad():
                held = []
                for _, z in data:
                    err = []
                    for j in range(0, len(z[0]), 24):
                        zz = [v[j : j + 24] for v in z]
                        _, (rep, step, weights) = loss(m, *zz)
                        metric = rep[zz[3].bool()]
                        err.extend(metric.cpu().tolist())
                    held.append(np.round(np.percentile(err, [50, 85, 95]), 4).tolist())
            tmp = folder / f"writing-{os.getpid()}"
            tmp.mkdir()
            torch.save(m.state_dict(), tmp / "weights.pt")
            torch.save(
                dict(
                    id=(w, seed, n, i),
                    net=m.state_dict(),
                    opt=opt.state_dict(),
                    sch=sch.state_dict(),
                    data_rng=gen.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(),
                    np=np.random.get_state(),
                    py=random.getstate(),
                ),
                tmp / "train.pt",
            )
            (tmp / "ready.json").write_text(
                json.dumps(
                    dict(
                        width=w,
                        seed=seed,
                        step=i,
                        recordings=n,
                        parent=str(origin_file if resume else base),
                        objective="relative visual response and observed boundary excursion",
                        held_reprojection=held,
                    )
                )
            )
            tmp.rename(folder / f"step-{i}")
            print("held", i, held, flush=True)


if __name__ == "__main__":
    fit(*map(int, sys.argv[1:]))
