"""Check sample counts, held-out sets and statistical identities across outputs."""

from pathlib import Path

import numpy as np
import pandas as pd


def load(name):
    return pd.read_csv(Path("results") / (name + ".csv"))


def verify():
    q = load("reaching_qc")
    assert q.pid.nunique() == len(q) == 36
    assert (q.decoded == q.h5).all() and q.decoded.sum() == 281920
    assert q.segments.sum() == 1458 and q.skipped.sum() == 12
    folds = load("ridge_selection").query("model=='ae'")
    ids = [pid for item in folds.held_out for pid in item.split(",")]
    assert len(folds) == 6 and len(ids) == len(set(ids)) and set(ids) == set(q.pid)
    h = load("heldout_errors")
    assert len(h) == 737 and h.trial.min() == 6
    assert len(h.groupby(["pid", "condition"])) == 143
    for _, p in load("personalization").groupby("n"):
        assert len(p) == 36 and p.evaluated.sum() == len(h)
    scores = load("refinement_individual")
    assert np.allclose(scores.between_share + scores.within_share, 1)
    assert np.allclose(scores.own, scores.between_share - scores.estimation_share)
    donors = load("donors")
    assert len(donors) == 36**2 and (donors.groupby("pid").n.nunique() == 1).all()
    g = load("gait_participants").query("condition=='Ideal'")
    assert len(g) == 41 and g.strides.sum() == 6097 and g.personal.notna().sum() == 39
    d = load("gait_calibration").query("condition=='Ideal'")
    assert len(d) == 39 and d.strides.sum() == 4757
    assert len(load("fascicle_qc").query("status=='ok'")) == 2420
    t = load("TA_transfer")
    assert len(t) == 128 and t.pid.nunique() == 8 and t.n_bins.nunique() == 1
    assert set(t.offset_ms) == {-1, 0, 400, 800}
    m = load("main_contrasts")
    assert (m.holm >= m.p).all() and (m.holm <= 1).all()
    for stem in [
        "Fig1",
        "Fig2",
        "Fig3",
        "Fig4",
        "Fig5",
        "Fig6",
        "FigS1",
        "FigS2",
        "FigS3",
    ]:
        for ext, magic in [("pdf", b"%PDF"), ("png", b"\x89PNG")]:
            paths = list(Path("figures").glob(stem + "_*." + ext))
            assert len(paths) == 1
            with paths[0].open("rb") as file:
                assert file.read(4) == magic
    print(
        "Input counts, participant folds, temporal holdouts, error identities and figures verified."
    )


if __name__ == "__main__":
    verify()
