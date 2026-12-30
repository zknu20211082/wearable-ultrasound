"""Apply each participant's first acceptable Ideal trial to the remaining sessions."""

import numpy as np
import pandas as pd

from reach_stats import test

s = pd.read_csv("results/gait_participants.csv")
r = s[s.condition == "Ideal"].set_index("pid")
A = {p: dict(np.load("data/processed/gait/" + p + ".npz")) for p in r.index}
base = {i: d["y"][d["condition"] == "Ideal"].mean(0) for i, d in A.items()}
o = []
for i, d in A.items():
    c = d["condition"]
    t = d["trial"]
    y = d["y"]
    b = np.stack([base[j] for j in r.index[r.fold != r.loc[i, "fold"]]]).mean(0)
    f = (c == "Ideal") & (t == sorted(np.unique(t[c == "Ideal"]))[0])
    p = y[f].mean(0)
    for cond in np.unique(c):
        v = y[(c == cond) & ~f]
        if not len(v):
            continue
        m = np.mean((v - b) ** 2)
        err = np.mean((v - p) ** 2)
        o.append(
            [
                i,
                cond,
                len(v),
                np.sqrt(m),
                np.sqrt(err),
                1 - err / m,
                1 - np.mean((v - p[::-1]) ** 2) / m,
            ]
        )
a = pd.DataFrame(
    o,
    columns=[
        "pid",
        "condition",
        "strides",
        "base_rmse",
        "personal_rmse",
        "skill",
        "reversed",
    ],
)
assert np.isclose(
    a[a.condition == "Ideal"].set_index("pid").skill.sort_index(),
    r.personal.dropna().sort_index(),
    atol=1e-5,
).all()
a.to_csv("results/gait_calibration.csv", index=False)
b = pd.DataFrame([test(g.skill, k) for k, g in a.groupby("condition")])
b.to_csv("results/gait_calibration_summary.csv", index=False)
print(b.round(4).to_string(index=False))
