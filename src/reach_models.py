"""Conditional trajectory prediction. Subject-held-out ridge regression and temporal convolution."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch import nn

from device import require_device

require_device(0.36)
device = "cuda"
root = Path("data/processed/reach")
qc = pd.read_csv("results/reaching_qc.csv")
ids = qc.pid.to_numpy(dtype=str)
groups = qc.level.to_numpy()
A = [dict(np.load(root / (p + ".npz"))) for p in ids]


def cat(key):
    return torch.as_tensor(np.concatenate([a[key] for a in A]), device=device)


sub = np.repeat(np.arange(len(A)), [len(a["c"]) for a in A])
cond = cat("c").long()
T = 96
ix = torch.tensor(sub, device=device)
dur = (cat("end") - cat("start")).float()
Y = cat("y")
raw = cat("raw")
thick = torch.as_tensor(qc.thickness.to_numpy("f"), device=device)[ix, None, None]
Y = torch.cat([Y, raw[:, :, :2], Y[:, :, :2] / thick], 2)
X = {"a": cat("a"), "e": cat("e"), "m": cat("m")}
# Break temporal alignment within each participant, without moving signals across splits.
X["j"] = torch.cat(
    [
        torch.roll(
            X["e"][ix == s].flatten(0, 1), int((ix == s).sum()) * T // 3 + 37, 0
        ).reshape(-1, T, 2)
        for s in range(len(A))
    ]
)
X["d"] = dur[:, None, None].expand(-1, T, -1)
N = len(ids)


def folds(ss, n, seed):
    for a, b in StratifiedKFold(n, shuffle=True, random_state=seed).split(
        ss, groups[ss]
    ):
        yield ss[a], ss[b]


foldlist = list(folds(np.arange(N), 6, 1217))


def mask(ss):
    return torch.isin(ix, torch.as_tensor(ss, device=device))


def targets(y):
    M = torch.zeros(N * 4, len(y), device=device)
    M[ix * 4 + cond, torch.arange(len(y), device=device)] = 1
    n = M.sum(1)
    means = (M @ y.flatten(1) / n.clamp_min(1)[:, None]).view(N, 4, T, -1)
    return means, n.view(N, 4) > 0


means, avail = targets(Y)


def template(ss):
    return (means[ss].sum(0) / avail[ss].sum(0)[:, None, None].clamp_min(1))[cond]


def expand(x):
    return torch.cat(
        [
            x,
            torch.cat([x[:, :1].expand(-1, 6, -1), x[:, :-6]], 1),
            torch.cat([x[:, :1].expand(-1, 12, -1), x[:, :-12]], 1),
        ],
        2,
    )


def design(x, tr, history=True):
    if history:
        x = expand(x)
    z = x[tr]
    x = (x - z.mean((0, 1))) / z.std((0, 1)).clamp_min(1e-6)
    x = x.clamp(-6, 6)
    t = torch.linspace(-1, 1, T, device=device)[None, :, None].expand(len(x), -1, -1)
    d = (2 * (cond // 2) - 1).float()[:, None, None]
    h = (2 * (cond % 2) - 1).float()[:, None, None]
    return torch.cat([x, x * t, x * d, x * h], dim=2)


def scores(pred, truth, base, test):
    # predictions n_seg x time x outcome x lambda
    e = (pred - truth[..., None]).square().mean((1, 2))
    d = (base - truth).square().mean((1, 2))
    return torch.stack(
        [
            1 - e[test == i].mean(0) / d[test == i].mean().clamp_min(1e-9)
            for i in torch.unique(test)
        ]
    )


def ridge(inp, tr, te, y, base, lambdas):
    x = design(inp, tr)
    xt = x[tr].flatten(0, 1)
    xv = x[te].flatten(0, 1)
    r = (y - base)[tr].flatten(0, 1)
    g = xt.T @ xt / len(xt)
    rhs = xt.T @ r / len(xt)
    B = torch.linalg.solve(
        g[None] + torch.eye(len(g), device=device)[None] * lambdas[:, None, None],
        rhs.expand(len(lambdas), -1, -1),
    )
    return base[te, ..., None] + (xv @ B.permute(1, 2, 0).reshape(len(g), -1)).view(
        int(te.sum()), T, y.size(2), -1
    )


def save(z, name):
    np.savez_compressed(
        "data/processed/" + name + ".npz",
        **{k: v.cpu().numpy() for k, v in z.items()},
        subject=sub,
        pid=ids,
        condition=cond.cpu().numpy(),
    )


def ridge_all():
    # Gates and sensitivity outcomes are fixed before looking at predictions.
    preds = {"observed": Y, "template": torch.zeros_like(Y)}
    params = []
    for fold, (train, test) in enumerate(foldlist):
        tr = mask(train)
        te = mask(test)
        b = template(train)
        preds["template"][te] = b[te]
        inners = [
            (mask(s), mask(v), template(s)) for s, v in folds(train, 5, 143 + fold)
        ]
        for name in ["ae", "a", "e", "m", "aem", "aj", "j", "d", "aed"]:
            inp = torch.cat([X[k] for k in name], -1)
            lam = torch.tensor([0.001, 0.01, 0.1, 1.0, 10.0, 100.0], device=device)
            vals = []
            for it, iv, ib in inners:
                z = ridge(inp, it, iv, Y[:, :, :2], ib[:, :, :2], lam)
                vals.append(scores(z, Y[iv, :, :2], ib[iv, :, :2], ix[iv]))
            v = torch.cat(vals).mean(0)
            best = lam[v.argmax()].reshape(1)
            params.append(
                (fold, name, best.item(), v.max().item(), ",".join(ids[test]))
            )
            pred = ridge(inp, tr, te, Y, b, best).squeeze(-1)
            preds.setdefault(name, torch.zeros_like(Y))[te] = pred
        print(time.strftime("%T"), "outer fold", fold, ids[test])
    save(preds, "ridge")
    pd.DataFrame(
        params, columns=["fold", "model", "lambda", "inner_skill", "held_out"]
    ).to_csv("results/ridge_selection.csv", index=False)
    for k, v in preds.items():
        print(
            k,
            scores(v[:, :, :2, None], Y[:, :, :2], preds["template"][:, :, :2], ix)
            .mean()
            .item(),
        )


class TCN(nn.Module):
    def __init__(self, c, dim=48):
        super().__init__()
        self.inp = nn.Conv1d(c, dim, 1)
        self.layers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.ConstantPad1d((4 * d, 0), 0),
                    nn.Conv1d(dim, dim, 5, dilation=d),
                    nn.GELU(),
                    nn.Dropout(0.15),
                    nn.Conv1d(dim, dim, 1),
                )
                for d in (1, 2, 4, 8)
            ]
        )
        self.out = nn.Conv1d(dim, 2, 1)

    def forward(self, x):
        x = self.inp(x.transpose(1, 2))
        for f in self.layers:
            x = x + f(x)
        return self.out(x).transpose(1, 2)


def fit(x, y, tr, seed, epochs=16):
    torch.manual_seed(seed)
    net = TCN(x.size(-1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.015, fused=True)
    idx = torch.where(tr)[0]
    for epoch in range(epochs):
        for j in idx[torch.randperm(len(idx), device=device)].split(96):
            out = net(x[j])
            loss = F.smooth_l1_loss(out, y[j], beta=0.7)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(v) for v in x.split(128)])
    return net, pred


def neural():
    for p in ids:
        if not (root / (p + "_frames.npy")).is_file():
            raise FileNotFoundError("Prepare ultrasound frames before neural training")
    # Fixed average pooling of ultrasound frames. Only the training participants enter the teacher.
    video = (
        torch.as_tensor(
            np.concatenate([np.load(root / (p + "_frames.npy")) for p in ids]),
            device=device,
        ).float()
        / 255
    )
    video = F.avg_pool2d(video.flatten(0, 1)[:, None], (4, 4)).view(len(Y), T, -1)
    video = video - video[:, :5].mean(1, keepdim=True)
    timevar = torch.linspace(0, 1, T, device=device)[None, :, None].expand(
        len(Y), -1, -1
    )
    ctx = torch.cat(
        [timevar, F.one_hot(cond, num_classes=4).float()[:, None, :].expand(-1, T, -1)],
        2,
    )
    preds = {
        m: torch.zeros(5, len(Y), T, 2, device=device)
        for m in ["student", "distilled", "teacher"]
    }
    for k, (train, test) in enumerate(foldlist):
        tr = mask(train)
        te = mask(test)
        b = template(train)[:, :, :2]
        y = Y[:, :, :2] - b

        def stand(x):
            return torch.cat(
                [
                    ctx,
                    (
                        (x - x[tr].mean((0, 1))) / x[tr].std((0, 1)).clamp_min(1e-5)
                    ).clamp(-5, 5),
                ],
                2,
            )

        x = stand(torch.cat([X["a"], X["e"]], 2))
        v = stand(video)
        for rep in range(5):
            seed = 230 + rep
            net, t = fit(v, y, tr, seed + 60)
            preds["teacher"][rep, te] = t[te] + b[te]
            if rep == 0:
                torch.save(net.state_dict(), f"models/teacher_{k}.pt")
            for key, target in [("student", y), ("distilled", 0.65 * y + 0.35 * t)]:
                net, z = fit(x, target, tr, seed)
                preds[key][rep, te] = z[te] + b[te]
                if rep == 0:
                    torch.save(net.state_dict(), f"models/{key}_{k}.pt")
            print(time.strftime("%T"), "outer", k, "seed", seed, flush=True)
        save(preds, "net_partial")
    save(preds, "net")


if __name__ == "__main__":
    if "ridge" in sys.argv:
        ridge_all()
    if "neural" in sys.argv:
        neural()
