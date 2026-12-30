"""Derive an A-mode temporal echo-change index. Never interpret this index as tissue thickness."""

import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, hilbert, sosfiltfilt

base = Path("data/raw/D2/ProcessedData")
dst = Path("data/processed/gait")
dst.mkdir(exist_ok=True, parents=True)


def process(p):
    rows = []
    out = []
    pid = p.stem
    with h5py.File(p) as f:
        main = f[pid]["OriginalData"]
        for condition in list(main):
            if condition not in [
                "Ideal",
                "Fatigue",
                "InterDay",
                "ShiftInitial",
                "ShiftUpward",
                "ShiftDownward",
                "ShiftLeftward",
                "ShiftRightward",
            ]:
                continue
            path = condition + "/LG_0/S_1"
            if path not in main:
                continue
            for key, g in main[path].items():
                row = {
                    "pid": pid,
                    "condition": condition,
                    "trial": key,
                    "reason": "ok",
                    "strides": 0,
                }
                rows.append(row)
                if any(
                    k not in g
                    for k in ["USData", "EMGData", "Events/EventTime/Left_Foot_Strike"]
                ):
                    row["reason"] = "missing_stream"
                    continue
                us = g["USData"][0]
                emg = g["EMGData"][9:13].T.astype(float)
                lag = len(us) / 20 - len(emg) / 2000
                row["duration_difference_s"] = lag
                if abs(lag) > 0.25 or emg.shape[1] != 4:
                    row["reason"] = "length"
                    continue
                strikes = g["Events/EventTime/Left_Foot_Strike"][:].ravel()
                valid = [
                    (i, j)
                    for i, j in zip(strikes, strikes[1:])
                    if 0.65 <= j - i <= 1.70 and i >= 9 and j < (len(us) - 2) / 20
                ]
                if len(valid) < 4:
                    row["reason"] = "events"
                    continue
                if not np.isfinite(emg).all():
                    row["reason"] = "nonfinite"
                    continue
                try:
                    rr = np.array([f[r][()] for r in us], dtype=np.float32)
                except Exception:
                    row["reason"] = "echo_ref"
                    continue
                if rr.shape[1:] != (1000, 4):
                    row["reason"] = "echo_shape"
                    continue
                a = np.abs(hilbert(rr[:, 100:900] - 128, axis=1))
                v = np.log1p(a.reshape(len(a), 80, 10, 4).mean(2))
                v -= v.mean(1, keepdims=True)
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
                change = 1 - (v[1:] * v[:-1]).sum(1)
                # One measurement per scan pair. Average four sensor channels without selecting a favourable depth.
                y = change.mean(1)
                if not np.isfinite(y).all() or np.std(y) < 1e-6:
                    row["reason"] = "flat"
                    continue
                emg = sosfiltfilt(
                    butter(4, [20, 450], btype="bandpass", output="sos", fs=2000),
                    emg,
                    axis=0,
                )
                e = np.log(
                    np.maximum(
                        np.abs(emg[: len(emg) // 100 * 100])
                        .reshape(-1, 100, 4)
                        .mean(1),
                        1e-12,
                    )
                )
                e = (e - e[180:].mean(0)) / np.maximum(e[180:].std(0), 1e-6)
                t = np.array([np.linspace(i, j, 24, endpoint=False) for i, j in valid])
                xx = interp1d(
                    (np.arange(len(e)) + 0.5) / 20,
                    e,
                    axis=0,
                    bounds_error=False,
                    fill_value="extrapolate",
                )(t)
                yy = np.interp(t, (np.arange(len(y)) + 0.5) / 20, y)
                out.append(
                    (xx, yy, np.repeat(condition, len(t)), np.repeat(key, len(t)))
                )
                row["strides"] = len(t)
    if out:
        x, y, c, r = map(np.concatenate, zip(*out))
        np.savez(
            dst / (pid + ".npz"), x=x.astype("f"), y=y.astype("f"), condition=c, trial=r
        )
    pd.DataFrame(rows).to_csv(dst / (pid + ".csv"), index=False)
    print(
        time.strftime("%T"), pid, len(rows), sum(i["strides"] for i in rows), flush=True
    )


if __name__ == "__main__":
    files = sorted(base.glob("P*.mat"))
    if len(files) != 42:
        raise RuntimeError("Expected 42 K2MUSE MAT files")
    for p in files:
        process(p)
