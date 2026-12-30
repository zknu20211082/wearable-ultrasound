"""Read the authors' MCOS tables in the v5 MAT subsystem with field, ID and event checks."""

import io
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat


def parse(p):
    with p.open("rb") as f:
        header = f.read(128)
    a = loadmat(p, simplify_cells=True)
    b = a["__function_workspace__"].tobytes()
    assert b[:4] == b"\x00\x01IM" and b[8:12] == b"\x0e\0\0\0"
    z = loadmat(
        io.BytesIO(header + b[8 : 16 + int.from_bytes(b[12:16], "little")]),
        struct_as_record=False,
        squeeze_me=True,
    )
    v = z["__function_workspace__"].item().MCOS[0][3].ravel()
    blocks = {
        int(w[0][3][-2]): k
        for k, w in a["Processed_data"].items()
        if hasattr(w, "dtype") and w.dtype.names and "arr" in w.dtype.names
    }

    def table(j):
        start = 2 + 7 * j
        assert v[start + 1] == 2 and int(v[start + 4]) == len(v[start + 5])
        return dict(zip(v[start + 5], v[start])), int(v[start + 2])

    start = 1
    collected = set()
    for j in range((len(v) - 3) // 7):
        if not isinstance(v[7 * j + 7], np.ndarray) or v[7 * j + 7].size != 26:
            continue
        tab, n = table(j)
        assert "Trial" in tab and "Fasciclelength_earlystance" in tab
        assert start in blocks, (start, j, blocks)
        cond = blocks[start]
        collected.add(cond)
        for i in range(n):

            def cell(x):
                return tab[x][i] if n > 1 else tab[x]

            record = dict(
                pid=p.stem, condition=cond, trial=str(cell("Trial")), status="ok"
            )

            def series(name, col):
                data = []
                for phase in ["earlystance", "latestance", "swing"]:
                    ref = cell(name + "_" + phase)
                    if np.size(ref) != 6 or ref[0] != 3707764736:
                        return None
                    k = int(ref[-2]) - 2
                    assert start - 1 <= k < j, (k, start, j, cond)
                    sub, m = table(k)
                    t = np.atleast_1d(sub["Time"])
                    s = np.atleast_1d(sub[col])
                    assert len(s) == len(t) == m
                    data.append(np.stack([t, s]))
                return np.hstack(data)

            e = series("Enveloped_EMG", "Env_EMG_TA")
            y = series("Fasciclelength", "Var1")
            if e is None or y is None:
                record["status"] = "missing"
            elif (
                not np.isfinite(e).all() or not np.isfinite(y).all() or y[1].min() <= 0
            ):
                record["status"] = "nonfinite_or_nonpositive"
            else:
                dt = np.abs(e[0, [0, -1]] - y[0, [0, -1]])
                record.update(
                    n_fl=len(y[0]),
                    n_emg=len(e[0]),
                    start_error=dt[0],
                    end_error=dt[1],
                    duration=y[0, -1] - y[0, 0],
                    median_fl=np.median(y[1]),
                    emg_dt=np.median(np.diff(e[0])),
                    fl_dt=np.median(np.diff(y[0])),
                )
                if (
                    dt.max() > 0.025
                    or np.min(np.diff(e[0])) <= 0
                    or np.min(np.diff(y[0])) <= 0
                ):
                    record["status"] = "clock"
                elif np.ptp(y[1]) <= 1e-5 or np.ptp(e[1]) <= 1e-12:
                    record["status"] = "flat"
                elif not 0.45 <= record["duration"] <= 3:
                    record["status"] = "duration"
            yield record, e, y
        start = j + 2
    assert collected == set(blocks.values()), (collected, blocks)


if __name__ == "__main__":
    dst = Path("data/processed/fascicle")
    dst.mkdir(exist_ok=True)
    for p in sorted(Path("data/raw/D3/Processed_update").glob("P*.mat")):
        rows = []
        buf = {}
        for j, (r, e, y) in enumerate(parse(p)):
            r["index"] = j
            rows.append(r)
            if r["status"] == "ok":
                buf["x%d" % j] = e
                buf["y%d" % j] = y
        df = pd.DataFrame(rows)
        print(p.stem, len(df), df.status.value_counts().to_dict(), flush=True)
        np.savez_compressed(dst / (p.stem + ".npz"), **buf)
        df.to_csv(dst / (p.stem + ".csv"), index=False)
    files = sorted(dst.glob("P*.csv"))
    assert len(files) == 26
    r = pd.concat([pd.read_csv(p) for p in files])
    r.to_csv("results/fascicle_qc.csv", index=False)
    print(r.status.value_counts())
    print(r.describe().round(5).T)
