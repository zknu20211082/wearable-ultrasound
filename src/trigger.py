"""The first positive trigger index is in a nominal 10 kHz record. Alignment is a sensitivity analysis."""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as io

rows = []
for p in sorted(Path("data/raw/D4/ScientificData/Task 3").glob("*/*FL*mat")):
    q = io.loadmat(
        p,
        simplify_cells=True,
        variable_names=[
            "FL",
            "MAV",
            "time_new",
            "trig",
            "time",
            "emg_1",
            "emg_1_new",
            "Delay",
            "echo",
        ],
    )
    r = np.asarray(q.get("trig", [])).ravel()
    ii = np.flatnonzero(r > 0.5)
    dt = np.diff(ii)
    t = q["time_new"]
    off = round(ii[0] / 10) if len(ii) else -1
    rows.append(
        [
            p.name,
            len(q.get("FL", [])),
            len(q["MAV"]),
            len(r),
            len(ii),
            ii[0] if len(ii) else None,
            np.median(dt) if len(dt) else None,
            off,
            len(t) - off - 9900,
            t[0],
            t[-1],
            q.get("Delay", np.nan),
        ]
    )
a = pd.DataFrame(
    rows,
    columns=[
        "file",
        "fl",
        "mav",
        "n_raw_trigger",
        "positive",
        "first",
        "sample_step",
        "offset",
        "spare",
        "start",
        "end",
        "delay",
    ],
)
a.to_csv("results/trigger_qc.csv", index=False)
print(a[a.fl > 0].describe().T.round(4).to_string())
print(a[a.spare < 0].to_string(index=False))
