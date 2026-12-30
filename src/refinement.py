"""Post hoc calibration comparisons on fixed test repetitions.

Each fit uses only one person and condition. No model selection uses repetitions
six onward. Mean squared errors are pooled over a person's observations before
forming any ratio. The test-set mean in the decomposition is descriptive only.
"""

from pathlib import Path

import numpy as np
import pandas as pd

GRID = np.r_[10.0 ** np.arange(-3, 3), np.inf]
PHASE = np.linspace(0, 1, 96)
ENDPOINTS = ["centroid", "fascia", "unreferenced", "unfiltered", "scaled"]


def partition(indices, k):
    if not 1 <= k <= 5 or len(indices) < 7:
        raise ValueError("Use 1–5 early repetitions from an eligible block")
    return indices[:k], indices[5:]


def mse(x):
    return np.mean(np.square(x), axis=(1, 2))


def candidates(x, y, train, test):
    """Return predictions of within-block deviations for each penalty."""
    xc = x[train].mean(0)
    yc = y[train].mean(0)
    sd = (x[train] - xc).std((0, 1)).clip(min=1e-6)
    z = np.clip((x - xc) / sd, -6, 6)
    design = z[train].reshape(-1, z.shape[-1])
    residual = (y[train] - yc).reshape(-1, 2)
    gram = design.T @ design / len(design)
    rhs = design.T @ residual / len(design)
    weights = np.linalg.solve(
        gram[None] + GRID[:-1, None, None] * np.eye(len(gram)),
        np.broadcast_to(rhs, (len(GRID) - 1,) + rhs.shape),
    )
    pred = np.einsum("ntf,dfk->dntk", z[test], weights)
    return np.concatenate((pred, np.zeros_like(pred[:1]))) + yc


def adaptive(x, y, k):
    train, test = partition(np.arange(len(y)), k)
    if k < 3:
        raise ValueError("Need two or more repetitions per inner fit")
    cv = np.zeros(len(GRID))
    for held in train:
        val = [held]
        pred = candidates(x, y, train[train != held], val)
        cv += ((pred - y[val]) ** 2).mean((1, 2, 3))
    best = cv.argmin()
    return candidates(x, y, train, test)[best], GRID[best]


def warp(trajectory, delta):
    """Endpoint-preserving, monotonic displacement of normalized time."""
    t = PHASE + delta * np.sin(np.pi * PHASE)
    assert (np.diff(t) > 0).all()
    return np.column_stack([np.interp(t, PHASE, v) for v in trajectory.T])


def summarize(frame, names, seed=1717):
    rng = np.random.default_rng(seed)
    bs = rng.integers(len(frame), size=(10000, len(frame)))
    out = []
    for name in names:
        x = frame[name].to_numpy(float)
        assert np.isfinite(x).all()
        lo, hi = np.percentile(x[bs].mean(1), [2.5, 97.5])
        out.append((name, len(x), x.mean(), lo, hi, np.median(x), int((x > 0).sum())))
    return pd.DataFrame(
        out, columns=["model", "n", "mean", "lo", "hi", "median", "positive"]
    )


def analyze(root=Path(".")):
    result = root / "results"
    data = root / "data/processed"
    a = np.load(data / "ridge.npz")
    rows = []
    detail = []
    examples = []
    for i, pid in enumerate(a["pid"]):
        ii = np.flatnonzero(a["subject"] == i)
        d = np.load(data / "reach" / f"{pid}.npz")
        assert np.all(d["c"] == a["condition"][ii]) and np.all(np.diff(d["start"]) >= 0)
        z = np.concatenate((d["a"], d["e"]), -1).astype(float)
        z = np.concatenate(
            [z[:, np.maximum(0, np.arange(96) - h)] for h in (0, 6, 12)], axis=-1
        )
        for c in range(4):
            local = np.flatnonzero(d["c"] == c)
            if len(local) < 7:
                continue
            idx = ii[local]
            early, late = partition(idx, 3)
            all_y = a["observed"][idx].astype(float)
            y = all_y[:, :, :2]
            ref = a["template"][idx[0]].astype(float)
            assert np.allclose(a["template"][idx], ref)
            pop = ref[:, :2]
            person = y[:3].mean(0)
            truth = y[5:]
            avg = truth.mean(0)
            scalar = np.sum(pop * person) / np.sum(pop * pop)
            axis = (pop * person).sum(0) / (pop**2).sum(0)
            linear = np.linalg.lstsq(pop, person, rcond=None)[0]
            preds = {
                "pop": pop,
                "own": person,
                "gain": scalar * pop,
                "axes": pop * axis,
                "linear": pop @ linear,
                "flat": person.mean(0),
                "reversed": person[::-1],
                "late_mean": avg,
                "five": y[:5].mean(0),
            }
            for shift in (-20, -10, -5, 5, 10, 20):
                preds["warp" + str(shift)] = warp(person, shift / 100)
            block = dict(
                pid=pid,
                condition=c,
                available=len(idx),
                test=len(late),
                first_test_gap_s=d["start"][local[5]] - d["end"][local[2]],
            )
            for k in (3, 5):
                for signal, channels in [
                    ("joint", np.arange(24)),
                    ("acc", np.where(np.arange(24) % 8 < 6)[0]),
                    ("emg", np.where(np.arange(24) % 8 >= 6)[0]),
                ]:
                    name = signal + str(k)
                    preds[name], penalty = adaptive(z[local][:, :, channels], y, k)
                    block[name] = "null" if np.isinf(penalty) else str(penalty)
                delayed = z[local].copy()
                emg_cols = np.where(np.arange(24) % 8 >= 6)[0]
                delayed[:, :, emg_cols] = np.roll(delayed[:, :, emg_cols], 32, axis=1)
                name = "shift" + str(k)
                preds[name], penalty = adaptive(delayed, y, k)
                block[name] = "null" if np.isinf(penalty) else str(penalty)
            detail.append(block)
            errors = {name: mse(truth - pred) for name, pred in preds.items()}
            errors["between"] = np.full(len(truth), np.mean((avg - pop) ** 2))
            errors["estimation"] = np.full(len(truth), np.mean((avg - person) ** 2))
            for j, name in enumerate(ENDPOINTS):
                sl = slice(j * 2, j * 2 + 2)
                errors[name + "_pop"] = mse(all_y[5:, :, sl] - ref[:, sl])
                errors[name + "_own"] = mse(all_y[5:, :, sl] - all_y[:3, :, sl].mean(0))
            rows.append(
                pd.DataFrame(
                    dict(
                        pid=pid,
                        condition=c,
                        trial=np.arange(6, len(y) + 1),
                        last=np.arange(len(truth)) == len(truth) - 1,
                        **errors,
                    )
                )
            )
            if c == 0:
                for j, t in enumerate(PHASE):
                    examples.append(
                        [
                            pid,
                            t,
                            *pop[j],
                            *(pop @ linear)[j],
                            *person[j],
                            *truth[0, j],
                            *avg[j],
                        ]
                    )
    blocks = pd.DataFrame(detail)
    blocks.to_csv(result / "calibration_blocks.csv", index=False)
    pd.DataFrame(
        examples,
        columns=["pid", "phase"]
        + [
            f"{m}_{ax}"
            for m in ["population", "linear", "own", "sixth", "mean"]
            for ax in ["x", "y"]
        ],
    ).to_csv(result / "example_traces.csv", index=False)
    trial = pd.concat(rows, ignore_index=True)
    trial.to_csv(result / "heldout_errors.csv", index=False)
    g = trial.groupby("pid").mean(numeric_only=True)
    assert np.allclose(g["pop"], g.late_mean + g.between)
    assert np.allclose(g.own, g.late_mean + g.estimation)
    output = {
        k: 1 - g[k] / g["pop"]
        for k in [
            "gain",
            "axes",
            "linear",
            "flat",
            "own",
            "reversed",
            "five",
            "joint3",
            "joint5",
        ]
        + [f"warp{h}" for h in [-20, -10, -5, 5, 10, 20]]
    }
    output.update(
        between_share=g.between / g["pop"],
        within_share=g.late_mean / g["pop"],
        estimation_share=g.estimation / g["pop"],
        own_minus_linear=(g.linear - g.own) / g["pop"],
        rmse_drop=np.sqrt(g["pop"]) - np.sqrt(g.own),
        rmse_linear=np.sqrt(g.linear),
        rmse_own=np.sqrt(g.own),
        rmse_pop=np.sqrt(g["pop"]),
    )
    for k in (3, 5):
        baseline = g.own if k == 3 else g.five
        for channel in ("joint", "acc", "emg", "shift"):
            name = channel + str(k)
            output["increment_" + name] = 1 - g[name] / baseline
        output[f"alignment{k}"] = (g["shift" + str(k)] - g["joint" + str(k)]) / baseline
        output[f"add_emg{k}"] = (g["acc" + str(k)] - g["joint" + str(k)]) / baseline
    for name in ENDPOINTS:
        output["outcome_" + name] = 1 - g[name + "_own"] / g[name + "_pop"]
    last = trial[trial["last"]].groupby("pid").mean(numeric_only=True)
    output["last_repetition"] = 1 - last.own / last["pop"]
    scores = pd.DataFrame(output)
    p = (
        pd.read_csv(result / "personalization.csv")
        .query("n==3")
        .set_index("pid")
        .loc[scores.index]
    )
    assert len(trial) == p.evaluated.sum() and np.allclose(
        scores.own, p.personal, atol=1e-6
    )
    scores.to_csv(result / "refinement_individual.csv")
    estimates = summarize(scores, scores.columns)
    estimates.to_csv(result / "refinement_summary.csv", index=False)
    print(estimates.round(5).to_string(index=False))
    print(
        blocks[["joint3", "joint5"]].apply(lambda v: sum(v == "null")),
        blocks.first_test_gap_s.describe(),
    )
    walk = pd.read_csv(result / "gait_calibration.csv").pivot(
        index="pid", columns="condition", values="skill"
    )
    pairs = []
    for condition in walk.columns.drop("Ideal"):
        subset = walk[["Ideal", condition]].dropna().copy()
        subset["difference"] = subset[condition] - subset.Ideal
        out = summarize(subset, subset.columns)
        out.insert(0, "comparison", condition)
        pairs.append(out)
    from itertools import product

    influence = []
    for name, series in [
        ("walking_day", walk.InterDay.dropna()),
        ("walking_day_change", (walk.InterDay - walk.Ideal).dropna()),
    ]:
        influence.extend((name, idx, series.drop(idx).mean()) for idx in series.index)
    pd.DataFrame(influence, columns=["analysis", "omitted", "skill"]).to_csv(
        result / "day_influence.csv", index=False
    )
    ankle = pd.read_csv(result / "TA_transfer.csv").query(
        "offset_ms==-1 and n_calibration==3"
    )
    contrasts = {
        "walking_day_change": (walk.InterDay - walk.Ideal).dropna(),
        "ankle_source_increment": ankle.skill - ankle.local_only,
    }
    exact = []
    for name, values in contrasts.items():
        x = values.to_numpy()
        flips = np.asarray(list(product([-1, 1], repeat=len(x))))
        exceed = (np.abs((flips * x).mean(1)) >= abs(x.mean()) - 1e-13).sum()
        exact.append((name, len(x), x.mean(), len(flips), exceed, exceed / len(flips)))
    pd.DataFrame(
        exact, columns=["analysis", "n", "mean", "patterns", "extreme", "p_exact"]
    ).to_csv(result / "small_samples.csv", index=False)
    pd.concat(pairs).to_csv(result / "paired_walking.csv", index=False)


if __name__ == "__main__":
    analyze()
