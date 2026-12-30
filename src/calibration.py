"""Secondary within-person calibration using the earliest repetitions, always evaluated on later movements."""

import numpy as np
import pandas as pd
import torch

from reach_models import X, Y, cond, device, foldlist, ids, ix, mask, ridge, template

rows = []
perm = []
criteria = pd.read_csv("results/ridge_selection.csv")
for fold, (train, test) in enumerate(foldlist):
    base = template(train)[:, :, :2]
    y = Y[:, :, :2]
    inp = torch.cat([X["a"], X["e"]], -1)
    # A participant-level mismatch in the outer training set, aligned only on condition and phase.
    rng = np.random.default_rng(408 + fold)
    order = rng.permutation(train)
    yt = y.clone()
    for i, j in zip(order, np.roll(order, 1)):
        assert i != j
        for c in range(4):
            ii = torch.where((ix == i) & (cond == c))[0]
            jj = torch.where((ix == j) & (cond == c))[0]
            if len(jj):
                yt[ii] = y[jj[torch.arange(len(ii), device=device) % len(jj)]]
            else:
                yt[ii] = base[ii]
    lam = torch.tensor(
        criteria.query("model=='ae' and fold==@fold")["lambda"].values,
        dtype=torch.float,
        device=device,
    )
    tr = mask(train)
    te = mask(test)
    z = ridge(inp, tr, te, yt, base, lam).squeeze(-1)
    pr = base.clone()
    pr[te] = z
    for s in test:
        m = ix == s
        perm.append(
            (
                ids[s],
                1
                - ((y[m] - pr[m]) ** 2).mean().item()
                / ((y[m] - base[m]) ** 2).mean().item(),
            )
        )
        for k in [1, 3, 5]:
            a = []
            b = []
            c = []
            for condition in range(4):
                idx = torch.where(m & (cond == condition))[0]
                if len(idx) < 7:
                    continue
                c.append(y[idx[:k]].mean(0).expand(len(idx) - 5, -1, -1))
                a.append(y[idx[5:]])
                b.append(base[idx[5:]])
            if not a:
                continue
            v, r, t = [torch.cat(parts) for parts in [a, b, c]]
            ref = (v - r).square().mean().item()
            err = (v - t).square().mean().item()
            rows.append([ids[s], k, len(v), np.sqrt(ref), np.sqrt(err), 1 - err / ref])
pd.DataFrame(perm, columns=["pid", "mismatch_skill"]).to_csv(
    "results/mismatch.csv", index=False
)
d = pd.DataFrame(
    rows, columns=["pid", "k", "test_segments", "base_rmse", "individual_rmse", "skill"]
)
d.to_csv("results/calibration.csv", index=False)
print(d.groupby("k").skill.describe())
