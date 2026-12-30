"""Harmonize the deposited, time-stamped streams. All outcome measurements stay out of sensor inputs."""

import concurrent.futures as cf
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt

cv2.setNumThreads(1)
base = Path("data/raw/D1")
out = Path("data/processed/reach")
out.mkdir(exist_ok=True, parents=True)
meta = pd.read_csv(base / "dataset.csv").sort_values("participant_id")
assert len(meta) == meta.participant_id.nunique() == 36


def filt(x, rate, freq, typ="lowpass"):
    return sosfiltfilt(butter(4, freq, fs=rate, btype=typ, output="sos"), x, axis=0)


def sample(g, x, t):
    return interp1d(
        g["time"][:], x, axis=0, bounds_error=False, fill_value=(x[0], x[-1])
    )(t)


def prepare(row):
    pid = row.participant_id
    h = h5py.File(base / "hdf5_files" / f"{pid}.h5")
    s = h["timeseries"]
    u = s["us_tracked_pts"]
    t = u["time"][:]
    pts = u["data"][:].astype(float)
    names = list(u.attrs["tracker_names"])
    assert (
        names[-3:] == ["fascia", "fasciabone", "sidebone"] and u.attrs["units"] == "mm"
    )
    side = -1 if row.probe_side == "Right" else 1
    pts[:, :, 0] *= side
    y = pts[:, :-2] - pts[:, -2:].mean(1, keepdims=True)
    soft = y.mean(1)
    target = np.column_stack([soft, y[:, -1], pts[:, :-2].mean(1)])
    slow = filt(target, u.attrs["sr"], 2)
    acc = s["acc"]
    emg = s["emg"]
    arm = s["arm_speed"]
    assert (
        list(acc.attrs["locations"][:2])
        == list(emg.attrs["locations"][:2])
        == ["triceps", "biceps"]
    )
    acc0 = acc["data"][:, :2].astype(float).reshape(len(acc["time"]), 6)
    emg0 = emg["data"][:, :2].astype(float)
    assert np.isfinite(acc0).all() and np.isfinite(emg0).all() and np.isfinite(y).all()
    accf = filt(acc0, acc.attrs["sr"], 15)
    env = np.log(
        np.clip(
            filt(
                abs(filt(emg0, emg.attrs["sr"], [20, 450], "bandpass")),
                emg.attrs["sr"],
                8,
            ),
            1e-10,
            None,
        )
    )
    v = cv2.VideoCapture(str(base / "us_videos" / f"{pid}.mp4"))
    nf = int(v.get(cv2.CAP_PROP_FRAME_COUNT))
    v.release()
    ev = h["events"]
    bad = []
    segments = []
    for k in ["extension", "retraction"]:
        for a, b in ev[k][:]:
            mid = (a + b) / 2
            hand = [
                j
                for j, key in enumerate(["palm_up", "palm_down"])
                if any(start <= mid <= r for start, r in ev[key][:])
            ]
            if len(hand) != 1 or a < t[0] or b > t[-1] or b - a < 0.8 or b - a > 5:
                bad.append((k, float(a), float(b)))
                continue
            segments.append((a, b, 2 * int(k == "retraction") + hand[0]))
    segments.sort()
    a, b, c = np.array(segments).T
    ts = a[:, None] + (b - a)[:, None] * np.linspace(0, 1, 96)
    yy = sample(u, slow, ts)
    yy -= yy[:, :5].mean(axis=1, keepdims=True)
    raw = sample(u, target, ts)
    raw -= raw[:, :5].mean(axis=1, keepdims=True)
    aa = sample(acc, accf, ts)
    ee = sample(emg, env, ts)
    mm = sample(arm, arm["data"][:].ravel(), ts)[..., None]
    assert np.isfinite(yy).all() and np.isfinite(mm).all()
    idx = np.searchsorted(t, ts).clip(0, len(t) - 1)
    np.savez(
        out / f"{pid}.npz",
        y=yy.astype("f"),
        raw=raw.astype("f"),
        a=aa.astype("f"),
        e=ee.astype("f"),
        m=mm.astype("f"),
        c=c.astype(int),
        start=a,
        end=b,
        idx=idx,
        thick=row.muscle_thickness_mm,
    )
    deviations = np.sqrt(
        np.mean((pts[:, -1] - pts[:, -2] - (pts[:, -1] - pts[:, -2]).mean(0)) ** 2)
    )
    return dict(
        pid=pid,
        level=row.expertise_level,
        tracks=len(names) - 2,
        regular=int(
            len(names) == 11
            and sum(x.startswith("br") for x in names) == 4
            and sum(x.startswith("tr") for x in names) == 4
        ),
        h5=len(t),
        video=nf,
        segments=len(a),
        skipped=len(bad),
        excluded=str(bad),
        emg_hz=emg.attrs["sr"],
        acc_hz=acc.attrs["sr"],
        us_hz=u.attrs["sr"],
        median_duration=np.median(b - a),
        bone_difference_rms_mm=deviations,
        lateral_rms_mm=np.sqrt(np.mean(yy[..., 0] ** 2)),
        highfreq_rms_mm=np.sqrt(np.mean((target[:, :2] - slow[:, :2]) ** 2)),
        tremor_band_rms_mm=np.sqrt(
            np.mean(filt(target[:, :2], u.attrs["sr"], [6, 12], "bandpass") ** 2)
        ),
        subthreshold=float(np.mean(np.ptp(yy[:, :, :2], axis=1) < 0.2)),
        acc_min_sd=acc0.std(0).min(),
        thickness=row.muscle_thickness_mm,
    )


def video(row):
    pid = row.participant_id
    z = np.load(out / f"{pid}.npz")
    idx = z["idx"]
    frames = np.unique(idx)
    v = cv2.VideoCapture(str(base / "us_videos" / f"{pid}.mp4"))
    v.set(cv2.CAP_PROP_N_THREADS, 1) if hasattr(cv2, "CAP_PROP_N_THREADS") else None
    feat = np.empty((len(frames), 24, 20), np.uint8)
    j = 0
    n = 0
    while v.grab():
        if j < len(frames) and n == frames[j]:
            ok, frame = v.retrieve()
            assert ok
            f = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if row.probe_side == "Right":
                f = f[:, ::-1]
            feat[j] = cv2.resize(f, (20, 24), interpolation=cv2.INTER_AREA)
            j += 1
        n += 1
    v.release()
    assert j == len(frames), (pid, j, len(frames))
    np.save(out / f"{pid}_frames.npy", feat[np.searchsorted(frames, idx)])
    print(pid, n, j, flush=True)
    return (pid, n)


if __name__ == "__main__":
    if "video" not in sys.argv:
        q = pd.DataFrame([prepare(row) for row in meta.itertuples()])
        q.to_csv("results/reaching_qc.csv", index=False)
        print(q.describe().T)
        print(q[q.h5 != q.video])
        print(q.groupby("level").size())
    else:
        with cf.ThreadPoolExecutor(2) as ex:
            rec = list(ex.map(video, meta.itertuples()))
        q = pd.read_csv("results/reaching_qc.csv")
        q["decoded"] = q.pid.map(dict(rec))
        q.to_csv("results/reaching_qc.csv", index=False)
        assert (q.h5 == q.decoded).all()
