import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st

rng = np.random.default_rng(49215)


def test(v, name, n=20000):
    a = np.array(v, float)
    assert np.isfinite(a).all() and a.ndim == 1
    lo, hi = np.percentile(
        a[rng.integers(len(a), size=(10000, len(a)))].mean(1), [2.5, 97.5]
    )
    p = (
        1
        + np.sum(
            np.abs((rng.choice([-1, 1], size=(n, len(a))) * a).mean(1)) >= abs(a.mean())
        )
    ) / (n + 1)
    return dict(
        model=name,
        n=len(a),
        mean=a.mean(),
        lo=lo,
        hi=hi,
        median=np.median(a),
        positive=int(sum(a > 0)),
        p=p,
    )


if __name__ == "__main__":
    z = dict(np.load("data/processed/ridge.npz"))
    nets = dict(np.load("data/processed/net.npz"))
    assert np.array_equal(z["subject"], nets["subject"])
    q = pd.read_csv("results/reaching_qc.csv")
    ids = z["pid"]
    ii = z["subject"]
    cc = z["condition"]
    assert np.array_equal(q.pid.to_numpy(), ids)
    met = pd.read_csv("data/raw/D1/dataset.csv").set_index("participant_id").loc[ids]
    cal = pd.read_csv("results/calibration.csv").set_index(["pid", "k"])
    mis = pd.read_csv("results/mismatch.csv").set_index("pid")
    obs = z["observed"][:, :, :2]
    base = z["template"][:, :, :2]
    preds = {
        k: z[k][:, :, :2]
        for k in ["template", "ae", "a", "e", "m", "aem", "aj", "j", "d", "aed"]
    }
    preds.update({k: nets[k].mean(0) for k in ["student", "distilled", "teacher"]})
    records = []
    seedrows = []
    for i, pid in enumerate(ids):
        m = ii == i
        rec = dict(pid=pid, level=q.level[i])

        def metrics(y, b, p, idx, name):
            err = np.mean((y[idx] - p[idx]) ** 2)
            var = np.mean((y[idx] - y[idx].mean((0, 1))) ** 2)
            ref = np.mean((y[idx] - b[idx]) ** 2)
            rec[name] = 1 - err / ref
            rec["rmse_" + name] = np.sqrt(err)
            rec["r2_" + name] = 1 - err / var

        indices = [np.where(m & (cc == c))[0] for c in range(4)]
        late = np.concatenate([block[5:] for block in indices if len(block) >= 7])
        assert len(late) == cal.loc[(pid, 3), "test_segments"]
        for key, v in preds.items():
            metrics(obs, base, v, m, key)
            metrics(obs, base, v, late, "later_" + key)
        for rep in range(5):
            for name in ["student", "teacher", "distilled"]:
                v = nets[name][rep]
                seedrows.append(
                    [
                        pid,
                        rep,
                        name,
                        1
                        - np.mean((obs[m] - v[m]) ** 2)
                        / np.mean((obs[m] - base[m]) ** 2),
                    ]
                )
        for j, key in enumerate(
            ["centroid", "fascia", "unreferenced", "unfiltered", "scaled"]
        ):
            sl = slice(2 * j, 2 * j + 2)
            metrics(
                z["observed"][:, :, sl],
                z["template"][:, :, sl],
                z["ae"][:, :, sl],
                m,
                key,
            )
        for k in (1, 3, 5):
            rec["cal" + str(k)] = cal.loc[(pid, k), "skill"]
            rec["rmse_cal" + str(k)] = cal.loc[(pid, k), "individual_rmse"]
        rec["mismatch"] = mis.loc[pid, "mismatch_skill"]
        rec["distillation_gain"] = rec["distilled"] - rec["student"]
        rec["emg_increment"] = rec["ae"] - rec["a"]
        rec["paired_cal3_vs_student"] = rec["cal3"] - rec["later_student"]
        rec["paired_cal3_vs_fusion"] = rec["cal3"] - rec["later_ae"]
        records.append(rec)
    d = pd.DataFrame(records)
    d.to_csv("results/participant_scores.csv", index=False)
    pd.DataFrame(seedrows, columns=["pid", "rep", "model", "skill"]).to_csv(
        "results/seed_scores.csv", index=False
    )
    allsum = []
    for k in d.columns[2:]:
        if k.startswith(("r2", "rmse")):
            continue
        a = test(d[k], k)
        for j in ["rmse", "r2"]:
            if j + "_" + k in d:
                a[j] = d[j + "_" + k].mean()
        allsum.append(a)
    allsum.append(test(d.ae[q.regular == 1], "regular_only"))
    # Pool errors in a sensitivity analysis. This is distinct from the mean of participant-level ratios.
    overall = {
        k: float(1 - np.mean((obs - v) ** 2) / np.mean((obs - base) ** 2))
        for k, v in preds.items()
    }
    Path("results/pooled_sensitivity.json").write_text(json.dumps(overall, indent=2))
    out = pd.DataFrame(allsum)
    out.to_csv("results/skill_summary.csv", index=False)
    print(out.iloc[:13].round(4).to_string(index=False))
    print(out.tail(12).round(4).to_string(index=False))
    ranks = q.level.map({"nonexpert": 0, "intermediate": 1, "expert": 2}).to_numpy()
    m = np.column_stack(
        [np.ones(len(q))]
        + [
            st.rankdata(x)
            for x in [met.age, q.thickness, q.lateral_rms_mm, q.bone_difference_rms_mm]
        ]
    )

    def resid(v):
        return v - m @ np.linalg.lstsq(m, v, rcond=None)[0]

    rows = []
    for label, v in [
        ("lateral", q.lateral_rms_mm),
        ("tremor", q.tremor_band_rms_mm),
        ("student", d.student),
        ("fusion", d.ae),
        ("personal", d.cal3),
    ]:
        r, p = st.spearmanr(ranks, v)
        a = resid(st.rankdata(ranks))
        b = resid(st.rankdata(v))
        pr = np.corrcoef(a, b)[0, 1] if label not in ["lateral", "tremor"] else np.nan
        rows.append([label, r, p, pr])
    pd.DataFrame(
        rows, columns=["outcome", "spearman_rho", "p_unadjusted", "partial_spearman"]
    ).to_csv("results/expertise.csv", index=False)
    print(
        "Model calibration target",
        d[["rmse_later_template", "rmse_cal3", "rmse_later_student"]].mean(),
    )
    print(q.groupby("level").size(), q[["segments", "skipped", "decoded"]].sum())
