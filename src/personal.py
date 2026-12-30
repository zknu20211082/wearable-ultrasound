"""Temporal holdout within each annotated condition. Compare templates and residual sensors on identical movements."""

import numpy as np
import pandas as pd

from reach_stats import test

r = dict(np.load("data/processed/ridge.npz"))
z = dict(np.load("data/processed/net.npz"))
y = r["observed"][:, :, :2]
s = r["subject"]
c = r["condition"]
b = r["template"][:, :, :2]
ids = r["pid"]
out = []
mut = []
traces = []
pred = {
    "fusion": r["ae"][:, :, :2],
    "student": z["student"].mean(0),
    "distilled": z["distilled"].mean(0),
}
for i, p in enumerate(ids):
    blocks = [np.where((s == i) & (c == a))[0] for a in range(4)]
    for n in [1, 2, 3, 4, 5]:
        obs = []
        fcast = {
            k: []
            for k in [
                "population",
                "personal",
                "reverse_phase",
                "fusion",
                "student",
                "distilled",
                "fusion_adj",
                "student_adj",
                "distilled_adj",
            ]
        }
        for label, indices in enumerate(blocks):
            if len(indices) < 7:
                continue
            t = indices[5:]
            h = indices[:n]
            obs.append(y[t])
            base = y[h].mean(0)
            fcast["population"].append(b[t])
            fcast["personal"].append(np.repeat(base[None], len(t), 0))
            fcast["reverse_phase"].append(np.repeat(base[None, ::-1], len(t), 0))
            for m, v in pred.items():
                fcast[m].append(v[t])
                fcast[m + "_adj"].append(base + v[t] - v[h].mean(0))
            if n == 3:
                for j in t:
                    traces.append(
                        (p, label, j, len(t), np.mean((base - y[j]) ** 2) ** 0.5)
                    )
        a = np.concatenate(obs)
        pr = {k: np.concatenate(v) for k, v in fcast.items()}
        mse = {k: np.mean((v - a) ** 2) for k, v in pr.items()}
        o = {"pid": p, "n": n, "evaluated": len(a)}
        for k, v in mse.items():
            o[k] = 1 - v / mse["population"]
            o["rmse_" + k] = v**0.5
            if k.endswith("_adj"):
                o["increment_" + k] = 1 - v / mse["personal"]
        # A sensitivity analysis on the two axes separately.
        for axis in [0, 1]:
            o["axis" + str(axis)] = 1 - np.mean(
                (a - pr["personal"])[:, :, axis] ** 2
            ) / np.mean((a - pr["population"])[:, :, axis] ** 2)
        out.append(o)
        if n == 3:
            # A complete donor matrix, retaining only conditions with enough repetitions in the donor.
            for j in range(len(ids)):
                e = []
                e0 = []
                for label, indices in enumerate(blocks):
                    d = np.where((s == j) & (c == label))[0]
                    if len(indices) < 7 or len(d) < 3:
                        continue
                    e.extend(
                        np.mean((y[indices[5:]] - y[d[:3]].mean(0)) ** 2, axis=(1, 2))
                    )
                    e0.extend(
                        np.mean((y[indices[5:]] - b[indices[5:]]) ** 2, axis=(1, 2))
                    )
                mut.append(
                    [
                        p,
                        ids[j],
                        len(e),
                        np.sqrt(np.mean(e)),
                        1 - np.mean(e) / np.mean(e0),
                    ]
                )
d = pd.DataFrame(out)
d.to_csv("results/personalization.csv", index=False)
m = pd.DataFrame(mut, columns=["pid", "donor", "n", "rmse", "skill"])
m.to_csv("results/donors.csv", index=False)
ma = m.pivot(index="pid", columns="donor", values="rmse").to_numpy()
rank = (ma < np.diag(ma)[:, None]).sum(1) + 1
print("self closest", sum(rank == 1), "median rank", np.median(rank))
pd.DataFrame(traces, columns=["pid", "condition", "index", "n_later", "rmse"]).to_csv(
    "results/later_strokes.csv", index=False
)
sm = []
for k, g in d.groupby("n"):
    for v in [
        "personal",
        "fusion_adj",
        "student_adj",
        "distilled_adj",
        "increment_fusion_adj",
        "increment_student_adj",
        "increment_distilled_adj",
        "axis0",
        "axis1",
        "reverse_phase",
    ]:
        sm.append(dict(k=k, **test(g[v], v)))
a = pd.DataFrame(sm)
a.to_csv("results/personal_summary.csv", index=False)
print(a.query("k==3").round(4).to_string(index=False))
print("later", d[d.n == 3].evaluated.sum())
