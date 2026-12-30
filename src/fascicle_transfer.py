"""Cross-task transport of 100-ms relative length change, and a separate gait phase benchmark."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
import torch
from sklearn.model_selection import KFold

from reach_stats import test
from replications import features, skill, tensor


def code(e, f):
    # Pool within 50-ms bins in physical time. Inputs are standardized within the observed trial.
    t = e[0] - f[0, 0]
    n = int(np.floor((f[0, -1] - f[0, 0] + np.median(np.diff(f[0]))) / 0.05 + 1e-5))
    s = 50 if np.median(np.diff(f[0])) < 0.002 else 5
    m = min(n, len(f[0]) // s)
    j = np.floor(t * 20 + 1e-6).astype(int)
    valid = (j >= 0) & (j < m)
    count = np.bincount(j[valid], minlength=m)
    assert count.min() > 0
    a = np.bincount(j[valid], np.maximum(e[1, valid], 0), minlength=m) / count
    x = np.log(np.maximum(a, max(np.max(a) * 1e-4, 1e-12)))
    x = (x - x.mean()) / max(x.std(), 1e-8)
    f = f[1, : s * m].reshape(m, s).mean(1)
    assert np.min(f) > 0 and m >= 8
    xx = np.stack([x[4 - k : m - k] for k in range(5)], 1)
    return xx, 100 * (f[4:] / f[2:-2] - 1), x, f


def fit(x, y, origin=0):
    xt = tensor(x)
    yt = tensor(y)
    A = xt.T @ xt / len(x)
    B = xt.T @ yt / len(x)
    return (
        torch.linalg.solve(
            A + 0.1 * torch.eye(5, device="cuda"),
            B + 0.1 * torch.as_tensor(origin, device="cuda", dtype=xt.dtype),
        )
        .cpu()
        .numpy()
    )


def gain(a, b):
    return 1 - np.mean((a - b) ** 2) / np.mean(a * a)


def study():
    root = Path("data/processed/fascicle")
    src = []
    s = []
    phase = []
    for p in sorted(root.glob("P*.csv")):
        q = pd.read_csv(p)
        d = np.load(p.with_suffix(".npz"))
        for r in q[q.status == "ok"].itertuples():
            e = d["x%d" % r.index]
            f = d["y%d" % r.index]
            xx, yy, x, v = code(e, f)
            src.append(np.c_[xx, yy])
            s.extend([p.stem] * len(xx))
            b = np.linspace(0, 1, 32)
            t = np.linspace(0, 1, len(x))
            phase.append(
                (
                    p.stem,
                    r.condition,
                    np.interp(b, t, x),
                    np.interp(b, t, 100 * (v / v[:2].mean() - 1)),
                )
            )
    x = np.vstack(src)
    s = np.array(s)
    ids = np.unique(s)
    ws = fit(x[:, :5], x[:, 5])
    np.save("models/TA_transfer.npy", ws)
    print("source", len(ids), len(src), len(x), ws, flush=True)
    u, cond, emg, y = map(np.array, zip(*phase))
    fe = features(emg[..., None], [2, 4])
    Y = tensor(y)
    a = []
    for tr, te in KFold(5, shuffle=True, random_state=39).split(ids):
        ix = np.isin(s, ids[tr])
        w = fit(x[ix, :5], x[ix, 5])
        sel = np.isin(u, ids[tr])
        # Per-condition, participant-weighted phase templates; a fixed penalty in the residual model.
        b = torch.zeros_like(Y)
        for k in np.unique(cond):
            b[cond == k] = torch.stack(
                [
                    Y[(u == i) & (cond == k)].mean(0)
                    for i in ids[tr]
                    if ((u == i) & (cond == k)).any()
                ]
            ).mean(0)
        z = (fe - fe[sel].mean((0, 1))) / fe[sel].std((0, 1)).clamp_min(1e-6)
        zt = z[sel].flatten(0, 1)
        wt = torch.linalg.solve(
            zt.T @ zt / len(zt) + 0.1 * torch.eye(zt.shape[1], device="cuda"),
            zt.T @ (Y - b)[sel].flatten() / len(zt),
        )
        pred = (b + z @ wt).cpu().numpy()
        base = b.cpu().numpy()
        for i in ids[te]:
            v = x[s == i]
            q = u == i
            a.append(
                [
                    i,
                    len(v),
                    gain(v[:, 5], v[:, :5] @ w),
                    skill(y[q], pred[q], base[q]),
                    np.sqrt(np.mean((y[q] - pred[q]) ** 2)),
                ]
            )
    a = pd.DataFrame(
        a, columns=["pid", "n_bins", "delta_skill", "phase_skill", "phase_rmse"]
    )
    a.to_csv("results/TA_source.csv", index=False)
    stats = [test(a[k], "D3_" + k) for k in ("phase_skill", "delta_skill")]
    clock = pd.read_csv("results/trigger_qc.csv").set_index("file").offset
    dest = {}
    for p in sorted(Path("data/raw/D4/ScientificData/Task 3").glob("*/*FL*mat")):
        z = sio.loadmat(p, simplify_cells=True, variable_names=["FL", "MAV"])
        if "FL" not in z:
            continue
        dest.setdefault(p.name[:3], []).append(
            (z["FL"][:9850], z["MAV"], int(clock[p.name]))
        )
    rows = []
    for pid, trials in dest.items():
        assert len(trials) == 5
        for off in (0, 400, 800, -1):
            v = []
            for fl, mav, trigger in trials:
                offset = trigger if off < 0 else off
                t = np.arange(len(fl)) / 1000
                xx, yy, *_ = code(
                    np.stack([t, mav[offset : offset + len(fl)]]), np.stack([t, fl])
                )
                v.append(np.c_[xx, yy])
            te = np.vstack(v[3:])
            allv = np.vstack(v)
            for k in range(4):
                if k:
                    tr = np.vstack(v[:k])
                    w = fit(tr[:, :5], tr[:, 5], ws)
                    w0 = fit(tr[:, :5], tr[:, 5])
                else:
                    w = ws
                    w0 = np.zeros(5)
                y0 = te[:, 5]
                pred = te[:, :5] @ w
                rows.append(
                    [
                        pid,
                        off,
                        k,
                        len(te),
                        gain(y0, pred),
                        gain(y0, te[:, :5] @ w0),
                        np.sqrt(np.mean((pred - y0) ** 2)),
                        np.sqrt(np.mean(y0**2)),
                        gain(allv[:, 5], allv[:, :5] @ ws),
                    ]
                )
    tab = pd.DataFrame(
        rows,
        columns=[
            "pid",
            "offset_ms",
            "n_calibration",
            "n_bins",
            "skill",
            "local_only",
            "rmse",
            "null_rmse",
            "all_zero_shot",
        ],
    )
    tab.to_csv("results/TA_transfer.csv", index=False)
    for (off, k), g in tab.groupby(["offset_ms", "n_calibration"]):
        stats.append(test(g.skill, "D4_%d_k%d" % (off, k)))
        if k == 0:
            stats.append(test(g.all_zero_shot, "D4_%d_all" % off))
        else:
            stats.append(test(g.skill - g.local_only, "D4_%d_k%d_vs_local" % (off, k)))
    r = pd.DataFrame(stats)
    r.to_csv("results/TA_summary.csv", index=False)
    print(r.round(4).to_string(index=False))


if __name__ == "__main__":
    study()
