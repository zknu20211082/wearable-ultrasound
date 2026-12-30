"""Participant-held-out tests for independent signal targets. Archive timing sensitivity for D4."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.model_selection import KFold, StratifiedKFold
from statsmodels.stats.multitest import multipletests

from device import require_device
from reach_stats import test

require_device(0.28)


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32, device="cuda")


def fit_predict(x, y, u, train, outer, idx):
    # All strides/trials of a participant remain together. Use paired inner scores for shrinkage.
    def fit(tr, te, alphas):
        mask = np.isin(u, tr) & idx
        ti = np.isin(u, te)
        b = torch.stack([y[(u == i) & idx].mean(0) for i in tr]).mean(0)
        x0 = x[mask]
        z = ((x - x0.mean((0, 1))) / x0.std((0, 1)).clamp_min(1e-5)).clamp(-6, 6)
        z0 = z[mask].flatten(0, 1)
        r = (y[mask] - b).flatten()
        gram = z0.T @ z0 / len(z0)
        rhs = z0.T @ r / len(z0)
        w = torch.linalg.solve(
            gram[None] + torch.eye(len(gram), device="cuda") * alphas[:, None, None],
            rhs[None, :, None].expand(len(alphas), -1, -1),
        )
        pred = b[None, :, None] + z[ti] @ w.squeeze(-1).T
        return pred, b, ti

    alpha = tensor([0.001, 0.01, 0.1, 1.0, 10.0, 100.0])
    inner = []
    for aa, bb in KFold(4, shuffle=True, random_state=21).split(train):
        tr = train[aa]
        te = train[bb]
        p, b, ti = fit(tr, te, alpha)
        for j in te:
            m = (u[ti] == j) & idx[ti]
            v = y[ti][m]
            inner.append(
                1
                - (p[m] - v[..., None]).square().mean((0, 1))
                / (v - b).square().mean().clamp_min(1e-10)
            )
    a = alpha[torch.stack(inner).mean(0).argmax()].reshape(1)
    pred, b, ti = fit(train, outer, a)
    return pred[:, :, 0].cpu().numpy(), b.cpu().numpy(), ti, float(a.item())


def features(x, lag):
    t = np.linspace(-1, 1, x.shape[1])[None, :, None]
    v = np.concatenate(
        [x]
        + [
            np.pad(x, ((0, 0), (offset, 0), (0, 0)), mode="edge")[:, : x.shape[1]]
            for offset in lag
        ],
        2,
    )
    return tensor(
        np.concatenate([v, v * t, v * np.sin(t * np.pi), v * np.cos(t * np.pi)], 2)
    )


def skill(y, p, b):
    return 1 - ((y - p) ** 2).mean() / ((y - b) ** 2).mean()


def gait():
    root = Path("data/processed/gait")
    fs = sorted(root.glob("P*.npz"))
    if "check" not in sys.argv:
        assert len(list(root.glob("P*.csv"))) == 42
    arr = [dict(np.load(f)) for f in fs]
    pids = np.array([f.stem for f in fs])
    print("gait", len(pids))
    u = np.concatenate([np.repeat(j, len(d["x"])) for j, d in enumerate(arr)])
    x0, y, c, tr = [
        np.concatenate([a[k] for a in arr]) for k in ["x", "y", "condition", "trial"]
    ]
    ids = np.unique(u[c == "Ideal"])
    age = np.array([int(p[1:]) > 30 for p in pids])
    trn = c == "Ideal"
    Y = tensor(y)
    xx = features(x0, [2, 4])
    rows = []
    n = min(6, np.bincount(age[ids].astype(int)).min())
    for k, (i, j) in enumerate(
        StratifiedKFold(n, shuffle=True, random_state=412).split(ids, age[ids])
    ):
        pred, b, ti, lam = fit_predict(xx, Y, u, ids[i], ids[j], trn)
        for s in ids[j]:
            for condition in np.unique(c[u == s]):
                m = (u[ti] == s) & (c[ti] == condition)
                v = y[ti][m]
                pr = pred[m]
                t = tr[ti][m]
                row = dict(
                    pid=pids[s],
                    group="older" if age[s] else "younger",
                    fold=k,
                    condition=condition,
                    strides=len(v),
                    reg=lam,
                    skill=skill(v, pr, b),
                    rmse=np.mean((v - pr) ** 2) ** 0.5,
                    base_rmse=np.mean((v - b) ** 2) ** 0.5,
                )
                if condition == "Ideal" and len(np.unique(t)) >= 2:
                    first = t == sorted(set(t))[0]
                    personal = v[first].mean(0)
                    row.update(
                        personal=skill(v[~first], personal, b),
                        emg_later=skill(v[~first], pr[~first], b),
                    )
                rows.append(row)
    out = pd.DataFrame(rows)
    allrows = []
    for cond, z in out.groupby("condition"):
        allrows.append(test(z.skill, cond))
    norm = out[out.condition == "Ideal"].set_index("pid")
    for cond, z in out.groupby("condition"):
        if cond == "Ideal":
            continue
        z = z.set_index("pid")
        a = z.skill - norm.loc[z.index].skill
        allrows.append(test(a, cond + " − Ideal"))
    for name in ["personal", "emg_later"]:
        alls = norm[name].dropna()
        allrows.append(test(alls, name))
    for group, z in norm.groupby("group"):
        allrows.append(test(z.skill, group))
    if sum(age[ids]) and sum(~age[ids]) >= 5:
        pred, b, ti, lam = fit_predict(xx, Y, u, ids[~age[ids]], ids[age[ids]], trn)
        a = [
            skill(y[ti][(u[ti] == s) & trn[ti]], pred[(u[ti] == s) & trn[ti]], b)
            for s in ids[age[ids]]
        ]
        allrows.append(test(a, "younger_to_older"))
    tab = pd.DataFrame(allrows)
    print(tab.round(4).to_string(index=False))
    if "check" not in sys.argv:
        out.to_csv("results/gait_participants.csv", index=False)
        tab.to_csv("results/gait_summary.csv", index=False)
        pd.concat([pd.read_csv(f) for f in sorted(root.glob("P*.csv"))]).to_csv(
            "results/gait_qc.csv", index=False
        )


def ankle():
    src = sorted(Path("data/raw/D4/ScientificData/Task 3").glob("*/*FL*mat"))
    assert len(src) == 45
    rows = []
    qc = []
    for p in src:
        a = sio.loadmat(
            p, simplify_cells=True, variable_names=["FL", "MAV", "Delay", "time_new"]
        )
        pid = p.name[:3]
        qc.append(
            [
                pid,
                p.name,
                len(a.get("FL", [])),
                len(a.get("MAV", [])),
                a.get("Delay", np.nan),
            ]
        )
        if "FL" not in a:
            continue
        fl = a["FL"][:9900].reshape(198, 50).mean(1)
        fl = 100 * (fl / fl[:4].mean() - 1)
        emg = a["MAV"]
        assert len(emg) >= 10700 and np.isfinite(fl).all()
        rows.append((pid, fl, emg))
    pd.DataFrame(
        qc,
        columns=[
            "pid",
            "file",
            "fascicle_length_samples",
            "emg_mav_samples",
            "stored_delay",
        ],
    ).to_csv("results/ankle_qc.csv", index=False)
    subs = np.array([a[0] for a in rows])
    y = np.stack([a[1] for a in rows])
    groups = np.unique(subs)
    results = []
    for offset in [0, 400, 800]:
        v = np.stack(
            [
                np.log1p(a[2][offset : offset + 9900].reshape(198, 50).mean(1))
                for a in rows
            ]
        )
        x = features(v[..., None], [2, 4])
        allrows = []
        for j in groups:
            pred, b, ti, lam = fit_predict(
                x, tensor(y), subs, groups[groups != j], [j], np.ones(len(rows), bool)
            )
            a = y[ti]
            per = a[:2].mean(0)
            allrows.append(
                dict(
                    pid=j,
                    offset_ms=offset,
                    reg=lam,
                    skill=skill(a, pred, b),
                    personal=skill(a[2:], per, b),
                    later_emg=skill(a[2:], pred[2:], b),
                )
            )
        results.extend(allrows)
    tab = pd.DataFrame(results)
    tab.to_csv("results/ankle_participants.csv", index=False)
    sm = pd.DataFrame(
        [
            test(a[v], str(k) + "_" + v)
            for k, a in tab.groupby("offset_ms")
            for v in ["skill", "personal", "later_emg"]
        ]
    )
    sm.to_csv("results/ankle_summary.csv", index=False)
    print(sm.round(3).to_string(index=False))


if __name__ == "__main__":
    if "ankle" in sys.argv:
        ankle()
    if "gait" in sys.argv:
        gait()
    if "holm" in sys.argv:
        a = pd.read_csv("results/skill_summary.csv").set_index("model")
        b = pd.read_csv("results/gait_summary.csv").set_index("model")
        main = pd.concat([a.loc[["student", "distillation_gain"]], b.loc[["Ideal"]]])
        main["holm"] = multipletests(main.p, method="holm")[1]
        main.to_csv("results/main_contrasts.csv")
        print(main)
