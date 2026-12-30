"""Trace-level controls with the same movements as the sensor and three-repeat experiments."""

import numpy as np
import pandas as pd

from reach_stats import test

z = np.load("data/processed/ridge.npz")
y = z["observed"][:, :, :2]
b = z["template"][:, :, :2]
g = pd.read_csv("results/participant_scores.csv")


def mse(x):
    return np.mean(x * x)


rows = []
for i, s in enumerate(z["pid"]):
    ix = z["subject"] == i
    assert s == g.pid[i]
    a = []
    t = []
    for j in range(4):
        d = np.where(ix & (z["condition"] == j))[0]
        if len(d) < 7:
            continue
        a.extend(d[5:])
        t.extend([y[d[:3]].mean(0)] * (len(d) - 5))
    rows.append(
        [
            s,
            1 - mse(y[ix] - b[ix]) / mse(y[ix]),
            1 - mse(y[ix]) / mse(y[ix] - b[ix]),
            1 - mse(y[a] - np.array(t)) / mse(y[a]),
            np.sqrt(mse(y[ix])),
            len(a),
        ]
    )
r = pd.DataFrame(
    rows,
    columns=[
        "pid",
        "population_vs_zero",
        "zero_vs_population",
        "personal_vs_zero",
        "zero_rmse",
        "n_later",
    ],
)
r.to_csv("results/zero_baseline.csv", index=False)
t = pd.DataFrame([test(r[c], c) for c in r.columns[1:-1]])
t.to_csv("results/zero_summary.csv", index=False)
print(t.round(5).to_string(index=False))
