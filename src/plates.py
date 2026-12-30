"""Typeset the six main and three supplementary plates from participant estimates."""

import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from plotstyle import (
    axmm,
    ci,
    cmap,
    deep,
    forest,
    frost,
    grey,
    grid,
    ice,
    ink,
    light,
    mid,
    new,
    pale,
    save,
    silver,
    soft,
    swarm,
    zeros,
)

cv2.setNumThreads(1)
teal = "#32787C"
aqua = "#DDEEEF"
plum = "#382551"
white = "#FFFFFF"
lav = "#EDE9F6"
mist = "#F4F5F8"


def read(stem):
    return pd.read_csv(Path("results") / (stem + ".csv"))


def summary(stem):
    return read(stem).set_index("model")


def limits(frame, keys):
    return frame.loc[keys, ["mean", "lo", "hi"]].to_numpy()


def dots(x):
    x = np.asarray(x)
    return [x.mean(), *ci(x)]


def trail(x):
    return np.linspace(0, 100, len(x))


def rawax(f, x, y, w, h):
    return f.add_axes([x / 190, 1 - (y + h) / f.mmheight, w / 190, h / f.mmheight])


def sheet(f):
    a = rawax(f, 0, 0, 190, f.mmheight)
    a.set(xlim=(0, 190), ylim=(f.mmheight, 0))
    a.axis("off")
    return a


def txt(a, x, y, label, size=7, col=ink, bold=False, align="center", **kw):
    a.text(
        x,
        y,
        label,
        ha=align,
        va="center",
        fontsize=size,
        color=col,
        weight="bold" if bold else "normal",
        **kw,
    )


def head(a, x, y, letter, text):
    txt(a, x, y, letter, 9, plum, True, "left")
    txt(a, x + 5.8, y, text, 8.25, ink, True, "left")


def box(a, x, y, w, h, fc=lav, ec="none", r=1.1, lw=0.55):
    a.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc,
            edgecolor=ec,
            lw=lw,
        )
    )


def line(a, xy, col=deep, lw=0.85, ls="-"):
    a.plot(
        *np.array(xy).T,
        color=col,
        lw=lw,
        ls=ls,
        solid_capstyle="round",
        solid_joinstyle="round",
    )


def arrow(a, x, y, u, v, col=grey, style="-|>", ls="-", lw=0.7):
    a.add_patch(
        FancyArrowPatch(
            (x, y),
            (u, v),
            arrowstyle=style,
            mutation_scale=6.7,
            lw=lw,
            color=col,
            shrinkA=0,
            shrinkB=0,
            linestyle=ls,
        )
    )


def circ(a, x, y, r, fc=white, ec=deep, lw=0.7):
    a.add_patch(Circle((x, y), r, facecolor=fc, edgecolor=ec, lw=lw))


def person(a, x, y, s=1, col=deep):
    circ(a, x, y - 3.4 * s, 1.5 * s, col, "none")
    box(a, x - 2.45 * s, y - 1.2 * s, 4.9 * s, 5.6 * s, col, r=1.1 * s)
    for b in [-1, 1]:
        line(a, [(x + b * 1.7 * s, y), (x + b * 3.5 * s, y + 3.5 * s)], col, 1.25 * s)
        line(
            a,
            [(x + b * 1.1 * s, y + 3 * s), (x + b * 1.4 * s, y + 7 * s)],
            col,
            1.45 * s,
        )


def runner(a, x, y, s=1, col=deep):
    circ(a, x + 1.35 * s, y - 6 * s, 1.55 * s, col, "none")
    for points, lw in [
        ([(1, -3.6), (-0.7, 0.7)], 2.6),
        ([(-0.7, 0.8), (2.6, 2.4), (4.8, 6)], 1.7),
        ([(-0.7, 0.8), (-3, 4), (-5.5, 4)], 1.7),
        ([(1, -3.4), (-2.5, -3.2), (-4.3, -0.8)], 1.3),
        ([(1, -3.4), (3, -1), (5, -2.3)], 1.3),
    ]:
        line(a, [(x + p * s, y + q * s) for p, q in points], col, lw * s)


def trace(a, x, y, w, h, col=deep, mode=0):
    t = np.linspace(0, 1, 125)
    z = (
        np.sin(t * np.pi * 2.3) * 0.6 + 0.25 * np.sin(t * 9 + 0.6)
        if not mode
        else np.exp(-20 * (t - 0.45) ** 2)
        * (0.7 * np.sin(82 * t) + 0.32 * np.sin(141 * t))
    )
    a.plot(x + w * t, y - h * z, color=col, lw=0.72)


def icon_arm(a, x, y):
    poly = np.array(
        [
            (0, 3),
            (4, 0),
            (9, 0.4),
            (12, 3.5),
            (19, 4.7),
            (23, 3.6),
            (26, 4.6),
            (30, 4.3),
            (31, 5.9),
            (28, 7.1),
            (22.4, 7.5),
            (14, 8.4),
            (9, 8.6),
            (4.7, 6.6),
            (0.3, 7.1),
        ]
    )
    a.add_patch(
        Polygon(poly + [x, y], fc="#E8E5EF", ec=deep, lw=0.72, joinstyle="round")
    )
    a.add_patch(
        Polygon(
            np.array([(2, 3.9), (5, 2.3), (7.9, 2.4), (11, 5.6), (7, 5.7), (4, 4.9)])
            + [x, y],
            fc=frost,
            ec=deep,
            lw=0.45,
        )
    )
    for j in [0, 0.7, 1.4]:
        line(a, [(x + 3.8, y + 3.1 + j * 0.4), (x + 8.9, y + 3.9 + j)], white, 0.42)
    for j in [0, 1]:
        circ(a, x + 2.6 + 3 * j, y + 6.3, 1, teal, white, 0.4)
    box(a, x + 9.5, y - 3.4, 5.2, 5.5, deep, r=0.6)
    line(a, [(x + 9, y + 2.1), (x + 14.9, y + 2.1)], plum, 1.3)
    line(
        a,
        [(x + 12, y - 3.4), (x + 12, y - 5), (x + 10, y - 6), (x + 7, y - 6)],
        deep,
        0.66,
    )
    for j in range(3):
        a.add_patch(
            Arc(
                (x + 12, y + 2.1),
                2.4 + 2 * j,
                1.8 + 1.2 * j,
                theta1=33,
                theta2=147,
                color=teal,
                lw=0.58,
            )
        )


def icon_ankle(a, x, y):
    a.add_patch(
        Polygon(
            np.array(
                [
                    [-3, -6],
                    [2, -6],
                    [1, 1],
                    [6, 3],
                    [7, 4],
                    [6, 5],
                    [-3, 5],
                    [-4, 3],
                    [-3, 1],
                ]
            )
            + [x, y],
            fc=lav,
            ec=deep,
            lw=0.8,
        )
    )
    line(a, [(x - 0.5, y - 5), (x - 1, y + 2.4), (x + 4.4, y + 3.8)], frost, 1.3)
    circ(a, x - 1, y + 2.4, 0.85, white, deep)
    arrow(a, x + 5, y + 0.6, x + 4.6, y - 3, teal)


def leg(a, ncol=2, loc="best", **kw):
    a.legend(ncol=ncol, loc=loc, columnspacing=1.1, borderpad=0.3, **kw)


def scatter_diag(a, x, y, xlabel, ylabel, limit=None):
    m = limit or max(np.max(x), np.max(y)) * 1.06
    a.plot([0, m], [0, m], "--", color=silver, lw=0.7)
    mask = np.asarray(y) < np.asarray(x)
    a.scatter(
        x,
        y,
        c=np.where(mask, deep, teal),
        s=12,
        alpha=0.83,
        lw=0.3,
        edgecolor=white,
        zorder=3,
    )
    a.set(xlabel=xlabel, ylabel=ylabel, xlim=(0, m), ylim=(0, m))
    grid(a, "both")


q = read("reaching_qc")
r = read("participant_scores")
p = read("personalization")
v = p[p.n == 3]
sm = summary("skill_summary")
rs = summary("refinement_summary")
ri = read("refinement_individual")
pid = v.sort_values("personal").iloc[17].pid
ex = read("example_traces").query("pid==@pid")


def ultrasound(a):
    z = np.load(f"data/processed/reach/{pid}.npz")
    n = z["idx"][np.where(z["c"] == 0)[0][5], 45]
    with h5py.File(f"data/raw/D1/hdf5_files/{pid}.h5") as h:
        u = h["timeseries/us_tracked_pts"]
        pts = u["data"][n]
        pix = u.attrs["pixel_size_mm"]
    cap = cv2.VideoCapture(f"data/raw/D1/us_videos/{pid}.mp4")
    cap.set(1, int(n))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError("Could not decode example frame")
    a.imshow(
        frame[:, :, 0],
        cmap="gray",
        extent=[0, frame.shape[1] * pix, frame.shape[0] * pix, 0],
        vmin=0,
        vmax=255,
    )
    a.set_ylim(29, 0)
    a.set_xlim(0, 37.5)
    a.set_axis_off()
    a.scatter(
        *pts[:-2].T, s=17, marker="o", color="#E1D6FF", linewidths=0.5, edgecolor=plum
    )
    a.scatter(
        *pts[-2:].T,
        s=23,
        marker="D",
        facecolors=teal,
        edgecolors="white",
        linewidths=0.7,
    )
    a.plot([2, 7], [26.5, 26.5], color="white", lw=1.1)
    a.text(8, 26.5, "5 mm", color="white", fontsize=6.3, va="center")
    a.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker=m,
                ls="",
                markersize=4,
                color=k,
                markeredgecolor=deep,
                markeredgewidth=0.4,
                label=t,
            )
            for m, k, t in [("o", soft, "Soft tissue"), ("D", teal, "Bone")]
        ],
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.025),
        columnspacing=0.9,
        borderaxespad=0,
    )


def workflow():
    f = new(138)
    a = sheet(f)
    head(a, 2, 4, "a", "Which information is available when a movement is estimated?")
    for x, w, title in [
        (2, 38, "Synchronized recording"),
        (46, 36, "Known task and phase"),
        (89, 52, "Reference available"),
        (148, 40, "Evaluation"),
    ]:
        box(a, x, 9, w, 7, deep, r=0.9)
        txt(a, x + w / 2, 12.6, title, 7.3, white, True)
    icon_arm(a, 5, 24)
    txt(a, 21, 36.3, "36 adults  ·  1,458 reaches", 6.9, plum, True)
    trace(a, 5, 42.3, 16, 2.8, teal, 1)
    txt(a, 23, 42.3, "EMG", 6.6, ink, False, "left")
    trace(a, 5, 49, 16, 2.8)
    txt(a, 23, 49, "Acceleration", 6.6, ink, False, "left")
    arrow(a, 40, 34, 45, 34)
    box(a, 46, 18, 36, 35, mist)
    for j, t in enumerate(["Extension", "Retraction"]):
        y = 22 + j * 6
        txt(a, 48, y, t, 6.6, ink, False, "left")
        arrow(a, 65 + 14 * j, y, 79 - 14 * j, y, deep)
    txt(a, 64, 33.7, "Palm up or down", 6.8, plum, True)
    for j in range(17):
        line(
            a,
            [(50 + j * 1.75, 38), (50 + j * 1.75, 42.2 if j % 4 == 0 else 40.5)],
            frost,
            0.5,
        )
    txt(a, 64, 47.5, "96 phase samples", 6.7)
    line(a, [(82, 35), (85, 35), (85, 26.5), (85, 44.5)], grey, 0.65)
    for y in [26.5, 44.5]:
        arrow(a, 85, y, 89, y)
        arrow(a, 141, y, 147.5, y)
    box(a, 89, 18, 52, 17, lav)
    box(a, 89, 36.5, 52, 16.5, aqua)
    for i in [-1, 1, 0]:
        person(
            a,
            98 + i * 3.5,
            25.4 + (0.9 if i == 0 else -0.7),
            0.73,
            deep if i == 0 else frost,
        )
    person(a, 98, 43.8, 0.82, teal)
    for cy, tt, desc, col in [
        (23.5, "Other participants", "Training-fold template", deep),
        (42, "Same participant", "1–5 repeats per condition", teal),
    ]:
        txt(a, 106, cy, tt, 7.1, col, True, "left")
        txt(a, 106, cy + 5.4, desc, 6.55, ink, False, "left")
    for y, tt, st, col in [
        (26.5, "Unseen adults", "6 participant folds", deep),
        (44.5, "Later repetitions", "737 test reaches", teal),
    ]:
        box(a, 148, y - 8.1, 40, 16.2, white, col)
        txt(a, 168, y - 2.4, tt, 7.25, col, True)
        txt(a, 168, y + 3, st, 6.6)
    head(a, 2, 59, "b", "Tests in separate archives")
    for x, long, label, desc, n in [
        (2, 61, "Walking at 1 m/s", "A-mode echo change", 41),
        (65, 60, "11 walking conditions", "Fascicle length", 26),
        (127, 61, "Ankle exercise", "100-ms length change", 8),
    ]:
        box(a, x, 63, long, 19, mist)
        if n == 8:
            icon_ankle(a, x + 9, 72.7)
        else:
            runner(a, x + 9, 73, 0.88, deep if n == 41 else teal)
        txt(a, x + 17, 69.5, label, 7.35, deep, True, "left")
        txt(a, x + 17, 75.3, f"{desc}  ·  n = {n}", 6.55, ink, False, "left")
    arrow(a, 122.5, 72, 130, 72, teal)
    b = axmm(f, 8, 93, 43, 33.3, "c", "Imaging reference", 2)
    ultrasound(b)
    c = axmm(f, 67, 93, 54, 33.3, "d", "Between-person variation", 55)
    z = np.load("data/processed/ridge.npz")
    traces = np.stack(
        [
            z["observed"][(z["subject"] == i) & (z["condition"] == 0), :, 0].mean(0)
            for i in range(len(q))
        ]
    )
    c.plot(trail(traces[0]), traces.T, lw=0.48, color=mid, alpha=0.76)
    c.plot(trail(traces[0]), traces.mean(0), lw=1.55, c=deep, label="Mean")
    c.set(
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
        xlabel="Palm-up extension (%)",
        ylabel="Lateral displacement (mm)",
    )
    grid(c)
    leg(c, 1)
    d = axmm(f, 138, 93, 48, 33.3, "e", "Does phase help?", 126)
    zb = read("zero_baseline")
    scatter_diag(
        d, zb.zero_rmse, r.rmse_template, "Zero-motion RMSE (mm)", "Phase RMSE (mm)"
    )
    txt(
        d,
        0.16,
        d.get_ylim()[1] * 0.91,
        "24 of 36 below identity",
        6.45,
        deep,
        False,
        "left",
    )
    save(f, "Fig1_workflow")


def architecture():
    f = new(137)
    a = sheet(f)
    head(a, 2, 4, "a", "Learning a correction to the population trajectory")
    box(a, 2, 9, 125, 45, pale)
    box(a, 130, 9, 58, 45, "#F0F7F7")
    txt(a, 5, 13.4, "Training participants only", 7.4, deep, True, "left")
    txt(a, 133, 13.4, "Held-out participant", 7.4, teal, True, "left")
    for j in range(3):
        box(a, 5 + j * 1.2, 19 - j * 0.6, 11, 9, "#4B465D", white, 0.3, 0.4)
        for t in range(4):
            line(
                a,
                [
                    (6 + j * 1.2, 21 + t * 1.5 - j * 0.6),
                    (10 + j * 1.2, 22 + t * 1.45 - j * 0.6),
                    (15 + j * 1.2, 20.5 + t * 1.6 - j * 0.6),
                ],
                mid,
                0.42,
            )
    txt(a, 20, 21, "B-mode video", 6.8, ink, True, "left")
    txt(a, 20, 26, "5 × 6 features", 6.5, grey, False, "left")
    trace(a, 5, 40, 13, 2.7, teal, 1)
    trace(a, 5, 46.4, 13, 2.2)
    txt(a, 20, 40, "EMG + ACC", 6.8, ink, True, "left")
    txt(a, 20, 45.4, "8 channels", 6.5, grey, False, "left")
    for y, name, col in [(23, "Video teacher", deep), (42.5, "Sensor student", teal)]:
        arrow(a, 38, y, 43, y, col)
        box(a, 43, y - 5.5, 25, 11, white, col)
        txt(a, 55.5, y - 1.8, name, 6.8, col, True)
        txt(a, 55.5, y + 2.35, "Residual TCN", 6.3)
    arrow(a, 68, 23, 77, 23, deep)
    box(a, 77, 17.5, 46, 11, lav)
    txt(a, 100, 21, "Distillation target", 6.9, deep, True)
    txt(a, 100, 25.5, "0.65 measured + 0.35 teacher", 6.55)
    box(a, 77, 37, 46, 11, white, silver)
    txt(a, 100, 40.6, "Smooth L1 loss", 6.85, ink, True)
    txt(a, 100, 45, "Measured or distilled residual", 6.55)
    arrow(a, 100, 28.5, 100, 37, deep, ls="--")
    arrow(a, 68, 42.5, 77, 42.5, teal)
    txt(
        a,
        5,
        33,
        "Both branches receive phase and condition.",
        6.35,
        grey,
        False,
        "left",
    )
    box(a, 134, 17.5, 50, 8, white, teal)
    txt(a, 159, 21.5, "EMG + ACC, phase and condition", 6.65, teal, True)
    arrow(a, 159, 25.5, 159, 29.2, teal)
    box(a, 134, 29.2, 50, 8, teal)
    txt(a, 159, 33.1, "Student residual + phase template", 6.65, white, True)
    arrow(a, 159, 37.2, 159, 41, teal)
    trace(a, 135, 46.5, 14, 3, teal)
    txt(a, 151, 46, "2D displacement (mm)", 6.55, ink, False, "left")
    head(a, 2, 60, "b", "Temporal convolutional network")
    for x, w, t, u in [
        (2, 31, "Projection", "1 × 1 · 48 channels"),
        (40, 37, "Causal convolution", "Width 5 · left padding"),
        (84, 37, "GELU and dropout", "Probability 0.15"),
        (128, 23, "1 × 1", "48 channels"),
        (166, 22, "Readout", "2 channels"),
    ]:
        box(a, x, 65, w, 12, lav if x in (40, 84, 128) else mist)
        txt(a, x + w / 2, 68.8, t, 7, deep, True)
        txt(a, x + w / 2, 73.7, u, 6.4)
    for start, end in [(33, 40), (77, 84), (121, 128), (151, 156.8), (161, 166)]:
        arrow(a, start, 71, end, 71)
    circ(a, 159, 71, 2.1, white, deep)
    txt(a, 159, 70.9, "+", 8.1, deep, True)
    line(a, [(36, 71), (36, 81), (159, 81), (159, 73.1)], deep, 0.6)
    txt(
        a,
        97.5,
        84.4,
        "Four residual blocks with dilations 1, 2, 4 and 8",
        6.8,
        deep,
        True,
    )
    c = axmm(f, 14, 96, 54, 30, "c", "Unseen participants", 2)
    swarm(
        c,
        [
            r["rmse_" + key]
            for key in ("template", "ae", "student", "distilled", "teacher")
        ],
        ["Phase", "Ridge", "TCN", "Distilled", "Video"],
        [silver, teal, deep, frost, grey],
        sz=6,
        paired=True,
    )
    c.set(ylabel="RMSE (mm)", ylim=(0, None))
    d = axmm(f, 90, 96, 40, 30, "d", "Relative to phase", 72)
    forest(
        d,
        limits(sm, ["student", "distilled", "teacher", "ae"]),
        ["TCN", "Distilled", "Video", "Ridge"],
        colors=[deep, frost, grey, teal],
    )
    d.set(xlim=(-52, 32), xticks=[-50, -25, 0, 25], xlabel="Skill (%)")
    e = axmm(f, 147, 96, 39, 30, "e", "Distillation gain", 135)
    x = 100 * np.sort(r.distillation_gain)
    e.bar(range(1, 37), x, width=0.8, color=np.where(x >= 0, deep, teal))
    zeros(e, False)
    e.set(
        xlabel="Participant rank",
        xticks=[1, 12, 24, 36],
        ylabel="Change (points)",
        xlim=(0, 37),
    )
    grid(e)
    save(f, "Fig2_architecture")


def calibration():
    f = new(137)
    a = sheet(f)
    head(
        a, 2, 4, "a", "Change the calibration budget and keep the test movements fixed"
    )
    for x, title, col in [
        (32, "Early recordings", deep),
        (83, "Held-out repetitions", teal),
    ]:
        txt(a, x, 10, title, 6.9, col, True, "left")
    for j, k in enumerate([1, 3, 5]):
        y = 14 + 6.7 * j
        txt(a, 3, y + 2.6, f"{k} per condition", 6.65, ink, False, "left")
        for i in range(10):
            color = deep if i < k else (teal if i > 4 else ice)
            box(a, 32 + 10 * i, y, 9.1, 5.4, color, r=0.6)
            txt(
                a,
                36.55 + 10 * i,
                y + 2.7,
                str(i + 1) if i < 9 else "10+",
                6.6,
                white if color != ice else grey,
            )
    line(a, [(134, 10), (134, 33)], light, 0.6)
    txt(a, 138, 13, "143 eligible blocks", 7.3, deep, True, "left")
    txt(a, 138, 19, "At least 7 repetitions each", 6.65, ink, False, "left")
    txt(a, 138, 25, "36 participants  ·  737 reaches", 6.65, ink, False, "left")
    txt(a, 138, 31, "Grey cells are unused", 6.45, grey, False, "left")
    b = axmm(f, 14, 45, 47, 31, "b", "Calibration curve", 2)
    for _, g in p.groupby("pid"):
        b.plot(g.n, g.personal * 100, color=soft, lw=0.45)
    ss = read("personal_summary").query("model=='personal'")
    b.fill_between(ss.k, ss.lo * 100, ss.hi * 100, color=frost, alpha=0.38, lw=0)
    b.plot(ss.k, ss["mean"] * 100, "o-", lw=1.25, ms=3.1, color=deep)
    b.set(
        xlabel="Early repetitions per condition",
        ylabel="Skill (%)",
        xticks=range(1, 6),
        yticks=[0, 25, 50, 75, 100],
    )
    grid(b)
    c = axmm(f, 76, 45, 45, 31, "c", "Identical test set", 65)
    swarm(
        c,
        [v.rmse_population, v.rmse_student, v.rmse_fusion, v.rmse_personal],
        ["Phase", "TCN", "Ridge", "Personal"],
        [silver, mid, frost, teal],
        sz=7,
        paired=True,
    )
    c.set(ylabel="RMSE (mm)", ylim=(0, None))
    d = axmm(f, 139, 45, 41, 31, "d", "Template substitution", 126)
    mat = read("donors").pivot(index="pid", columns="donor", values="rmse")
    x = mat.to_numpy()
    order = np.argsort(x.mean(1))
    im = d.imshow(
        x[order][:, order],
        cmap=cmap,
        aspect="auto",
        vmin=0,
        vmax=np.ceil(x.max()),
        interpolation="nearest",
    )
    d.set(
        xticks=[0, 11, 23, 35],
        xticklabels=[1, 12, 24, 36],
        yticks=[0, 11, 23, 35],
        yticklabels=[1, 12, 24, 36],
        xlabel="Template donor",
        ylabel="Recipient",
    )
    cb = f.colorbar(im, cax=rawax(f, 182, 45, 1.7, 31))
    cb.ax.tick_params(labelsize=6.1, pad=1.5, length=1.5)
    cb.outline.set_visible(False)
    txt(a, 182, 41, "mm", 6.2, grey)
    for i, ax in enumerate(("x", "y")):
        z = axmm(
            f,
            [14, 76][i],
            96,
            47,
            29,
            "ef"[i],
            ["Lateral displacement", "Depth displacement"][i],
            [2, 65][i],
        )
        for name, col, ls, lab in [
            ("sixth", ink, "-", "Observed"),
            ("population", frost, "--", "Population"),
            ("own", teal, "-.", "Personal"),
        ]:
            z.plot(
                ex.phase * 100,
                ex[name + "_" + ax],
                color=col,
                ls=ls,
                lw=1.15,
                label=lab,
            )
        z.set(
            xlabel="Extension phase (%)",
            ylabel="Displacement (mm)",
            xticks=[0, 25, 50, 75, 100],
            xlim=(0, 100),
        )
        grid(z)
        if i == 0:
            leg(z, 1, loc="best", fontsize=6.15)
    h = axmm(f, 140, 96, 46, 29, "g", "Best other donor", 126)
    other = x.copy()
    np.fill_diagonal(other, np.inf)
    scatter_diag(h, other.min(1), np.diag(x), "Best other RMSE (mm)", "Own RMSE (mm)")
    txt(
        h,
        0.08,
        h.get_ylim()[1] * 0.91,
        "36 of 36 below identity",
        6.3,
        deep,
        False,
        "left",
    )
    save(f, "Fig3_calibration")


def structure():
    f = new(122)
    a = axmm(f, 14, 10, 52, 38, "a", "What does calibration recover?", 2)
    keys = ["gain", "axes", "linear", "own"]
    swarm(
        a,
        [ri[k] for k in keys],
        ["Single\ngain", "Axis\ngains", "2 × 2\nmap", "Personal\ntrace"],
        [silver, mid, frost, teal],
        estimates=limits(rs, keys),
        scale=100,
        paired=True,
        sz=7,
    )
    a.set(ylabel="Skill (%)", yticks=[0, 25, 50, 75, 100], ylim=(-6, 103))
    b = axmm(f, 82, 10, 45, 38, "b", "Trajectory shape", 70)
    for k, col, ls, label in [
        ("population", grey, ":", "Population"),
        ("linear", frost, "--", "2 × 2 map"),
        ("own", teal, "-", "Personal"),
        ("mean", plum, "-.", "Later mean"),
    ]:
        b.plot(ex[k + "_x"], ex[k + "_y"], ls=ls, c=col, lw=1.15, label=label)
        b.scatter(
            ex[k + "_x"].iloc[-1],
            ex[k + "_y"].iloc[-1],
            c=col,
            s=9,
            marker="o",
            edgecolor=white,
            lw=0.25,
            zorder=3,
        )
    b.set(xlabel="Lateral displacement (mm)", ylabel="Depth displacement (mm)")
    grid(b, "both")
    leg(b, 1, fontsize=6.1)
    c = axmm(f, 143, 10, 42, 38, "c", "Error components", 132)
    for j, (left, right) in enumerate(
        [
            (ri.between_share.mean(), ri.within_share.mean()),
            (ri.estimation_share.mean(), ri.within_share.mean()),
        ]
    ):
        c.bar(j, left * 100, 0.55, color=[deep, teal][j])
        c.bar(j, right * 100, 0.55, bottom=left * 100, color=soft)
        c.text(
            j,
            left * 50,
            f"{100 * left:.1f}",
            va="center",
            ha="center",
            color=white,
            fontsize=6.6,
            weight="bold",
        )
        c.text(
            j,
            (left + right / 2) * 100,
            f"{100 * right:.1f}",
            va="center",
            ha="center",
            color=ink,
            fontsize=6.3,
        )
    c.set(
        ylim=(0, 104),
        yticks=[0, 25, 50, 75, 100],
        xticks=[0, 1],
        xticklabels=["Population", "Personal"],
        ylabel="Population MSE (%)",
        xlim=(-0.64, 1.64),
    )
    grid(c)
    d = axmm(f, 15, 72, 51, 38, "d", "Sensitivity to phase error", 2)
    shifts = [-20, -10, -5, 0, 5, 10, 20]
    keys = ["warp" + str(k) if k else "own" for k in shifts]
    means, lo, hi = limits(rs, keys).T * 100
    d.fill_between(shifts, lo, hi, color=soft, lw=0)
    d.plot(shifts, means, "o-", ms=3, lw=1.2, c=deep)
    d.set(
        xlabel="Midpoint shift (phase points)",
        ylabel="Skill (%)",
        xticks=[-20, -10, 0, 10, 20],
    )
    grid(d)
    e = axmm(f, 89, 72, 39, 38, "e", "Local sensor correction", 70)
    rows = ["increment_" + k + str(j) for j in [3, 5] for k in ["acc", "emg", "joint"]]
    forest(
        e,
        limits(rs, rows),
        ["ACC · 3", "EMG · 3", "Both · 3", "ACC · 5", "EMG · 5", "Both · 5"],
        colors=[frost, frost, deep, teal, teal, teal],
    )
    e.axhline(2.5, color=light, lw=0.5)
    e.set(
        xlabel="Gain over personal trace (%)",
        xlim=(-31, 11),
        xticks=[-30, -20, -10, 0, 10],
    )
    h = axmm(f, 151, 72, 34, 38, "f", "Value of aligned EMG", 132)
    forest(
        h,
        limits(rs, ["add_emg3", "alignment3", "add_emg5", "alignment5"]),
        ["ACC · 3", "Shift · 3", "ACC · 5", "Shift · 5"],
        colors=[deep, frost, teal, teal],
    )
    h.axhline(1.5, color=light, lw=0.5)
    h.set(xlim=(-2.6, 9.2), xticks=[-2, 0, 2, 4, 6, 8], xlabel="Difference (points)")
    save(f, "Fig4_structure")


def walking():
    f = new(123)
    g = read("gait_participants")
    u = g[g.condition == "Ideal"]
    a = axmm(f, 15, 10, 45, 38, "a", "Echo change by gait phase", 2)
    vs = []
    for pid0 in u.pid:
        arr = np.load(f"data/processed/gait/{pid0}.npz")
        vs.append(arr["y"][arr["condition"] == "Ideal"].mean(0))
    z = np.array(vs)
    xx = np.arange(24) * 100 / 24
    for v0 in z:
        a.plot(xx, v0, color=soft, lw=0.47)
    a.plot(xx, z.mean(0), color=deep, lw=1.45)
    grid(a)
    a.set(
        xlabel="Stride phase (%)",
        ylabel="Echo decorrelation",
        xlim=(0, 100),
        xticks=[0, 25, 50, 75, 100],
    )
    b = axmm(f, 76, 10, 44, 38, "b", "Unseen walkers", 65)
    swarm(
        b,
        [u[u.group == k].skill for k in ["younger", "older"]],
        ["Younger (29)", "Older (12)"],
        [deep, teal],
        estimates=limits(summary("gait_summary"), ["younger", "older"]),
        scale=100,
        sz=10,
    )
    b.set(ylabel="EMG skill (%)")
    zeros(b, False)
    c = axmm(f, 136, 10, 49, 38, "c", "Later reference trials", 125)
    paired = u.dropna(subset=["personal", "emg_later"])
    swarm(
        c,
        [paired.emg_later, paired.personal],
        ["EMG", "First-trial trace"],
        [frost, teal],
        estimates=limits(summary("gait_summary"), ["emg_later", "personal"]),
        scale=100,
        paired=True,
        sz=9,
    )
    zeros(c, False)
    c.set(ylabel="Skill (%)")
    wide = read("gait_calibration").pivot(
        index="pid", columns="condition", values="skill"
    )
    for j, (key, title) in enumerate(
        [("Fatigue", "Under fatigue"), ("InterDay", "On another day")]
    ):
        ax = axmm(f, [15, 76][j], 73, [45, 44][j], 38, "de"[j], title, [2, 65][j])
        pair = wide[["Ideal", key]].dropna()
        swarm(
            ax,
            [pair.Ideal, pair[key]],
            ["Reference", ("Fatigue" if j == 0 else "Other day")],
            [deep, teal],
            paired=True,
            estimates=limits(
                read("paired_walking").query("comparison==@key").set_index("model"),
                ["Ideal", key],
            ),
            scale=100,
            sz=11,
        )
        zeros(ax, False)
        ax.set_ylabel("Personal skill (%)")
        ax.text(
            0.77,
            0.10 if j == 0 else 0.15,
            f"n = {len(pair)}",
            transform=ax.transAxes,
            fontsize=6.5,
            color=grey,
        )
    h = axmm(f, 150, 73, 35, 38, "f", "Matched change in skill", 125)
    s = read("paired_walking").query("model=='difference'").set_index("comparison")
    keys = [
        "Fatigue",
        "InterDay",
        "ShiftInitial",
        "ShiftDownward",
        "ShiftUpward",
        "ShiftLeftward",
        "ShiftRightward",
    ]
    forest(
        h,
        limits(s, keys),
        ["Fatigue", "Other day", "Initial", "Down", "Up", "Left", "Right"],
        colors=[teal, deep] + [frost] * 5,
    )
    h.axhline(1.5, color=light, lw=0.5)
    h.set(xlabel="Difference (points)", xlim=(-310, 30), xticks=[-300, -200, -100, 0])
    save(f, "Fig5_walking")


def transport():
    f = new(123)
    s = read("TA_source")
    t = read("TA_transfer")
    q0 = read("trigger_qc").query("fl>0")
    a = axmm(f, 14, 10, 46, 38, "a", "Source walking data", 2)
    swarm(
        a,
        [s.phase_skill, s.delta_skill],
        ["Phase profile", "100-ms change"],
        [frost, deep],
        estimates=limits(summary("TA_summary"), ["D3_phase_skill", "D3_delta_skill"]),
        scale=100,
        paired=True,
        sz=10,
    )
    a.set_ylabel("Skill (%)")
    zeros(a, False)
    b = axmm(f, 77, 10, 43, 38, "b", "Estimated trigger offsets", 65)
    b.hist(
        q0.offset, bins=np.arange(720, 951, 20), color=frost, edgecolor=white, lw=0.5
    )
    b.axvline(q0.offset.median(), ls="--", c=deep, lw=0.8)
    b.set(xlabel="Offset (ms)", ylabel="Trials", xticks=[740, 800, 860, 920])
    grid(b)
    c = axmm(f, 136, 10, 50, 38, "c", "Transport across all trials", 125)
    w = t[t.n_calibration == 0].pivot(
        index="pid", columns="offset_ms", values="all_zero_shot"
    )
    swarm(
        c,
        [w[i] for i in [0, 400, 800, -1]],
        ["0 ms", "400 ms", "800 ms", "Trigger"],
        [silver, mid, frost, teal],
        estimates=limits(
            summary("TA_summary"), [f"D4_{k}_all" for k in (0, 400, 800, -1)]
        ),
        scale=100,
        paired=True,
        sz=12,
    )
    zeros(c, False)
    c.set_ylabel("Skill for 100-ms change (%)")
    d = axmm(f, 14, 73, 46, 38, "d", "Last two ankle trials", 2)
    grid(d)
    zeros(d, False)
    g = t[t.offset_ms == -1]
    x = np.arange(4)
    for j, var in enumerate(["skill", "local_only"]):
        h = g.groupby("n_calibration")[var]
        m = h.mean().to_numpy() * 100
        if j:
            lower, u = 100 * np.array([ci(v0) for k, v0 in h]).T
        else:
            m, lower, u = (
                100 * limits(summary("TA_summary"), [f"D4_-1_k{k}" for k in range(4)]).T
            )
        idx = x if not j else x[1:]
        x0 = idx + (0.054 if j else -0.054)
        d.errorbar(
            x0,
            m[idx],
            yerr=[(m - lower)[idx], (u - m)[idx]],
            marker="so"[j],
            markersize=3.4,
            lw=1,
            elinewidth=0.85,
            color=[deep, teal][j],
            markeredgewidth=0.7,
            markerfacecolor=[deep, white][j],
            label=["Source prior", "Local only"][j],
            ls=["-", "--"][j],
        )
    d.set(
        xticks=x,
        xlabel="Calibration trials",
        ylabel="Skill (%)",
        xlim=(-0.28, 3.28),
        ylim=(-12, 59),
    )
    leg(d, 1, "upper left", fontsize=6.1)
    e = axmm(f, 77, 73, 43, 38, "e", "Source contribution", 65)
    v0 = g.pivot(index="pid", columns="n_calibration", values="skill") - g.pivot(
        index="pid", columns="n_calibration", values="local_only"
    )
    swarm(
        e,
        [v0[j] for j in [1, 2, 3]],
        ["1", "2", "3"],
        [mid, frost, deep],
        estimates=limits(
            summary("TA_summary"), [f"D4_-1_k{k}_vs_local" for k in range(1, 4)]
        ),
        scale=100,
        paired=True,
        sz=14,
    )
    zeros(e, False)
    e.set(xlabel="Calibration trials", ylabel="Gain over local fit (points)")
    h = axmm(f, 150, 73, 36, 38, "f", "Three-trial update", 125)
    st = summary("TA_summary")
    keys = [f"D4_{k}_k3_vs_local" for k in [0, 400, 800, -1]]
    forest(
        h,
        limits(st, keys),
        ["0 ms", "400 ms", "800 ms", "Trigger"],
        colors=[grey, mid, frost, teal],
    )
    h.set_xlabel("Gain over local fit (points)")
    save(f, "Fig6_transport")


def sensitivity():
    f = new(119)
    a = axmm(f, 15, 10, 44, 36, "a", "Movements per participant", 2)
    counts = (
        r[["pid"]]
        .merge(v[["pid", "evaluated"]])
        .merge(q[["pid", "segments"]])
        .sort_values("segments")
    )
    i = np.arange(36) + 1
    a.bar(i, counts.segments, 0.83, color=soft, label="All")
    a.bar(i, counts.evaluated, 0.83, color=deep, label="Later")
    a.set(
        xticks=[1, 12, 24, 36],
        xlabel="Participant rank",
        ylabel="Reaches",
        xlim=(0, 37),
        ylim=(0, 61),
    )
    leg(a, 2, "upper left")
    b = axmm(f, 76, 10, 45, 36, "b", "Landmark configuration", 65)
    b.scatter(
        q.bone_difference_rms_mm,
        r.rmse_template,
        c=np.where(q.regular, deep, teal),
        s=14,
        ec=white,
        lw=0.3,
    )
    grid(b, "both")
    b.set(xlabel="Bone landmark variation (mm)", ylabel="Phase RMSE (mm)")
    b.axvline(q.bone_difference_rms_mm.median(), color=grey, lw=0.65, ls="--")
    c = axmm(f, 137, 10, 49, 36, "c", "Effects of initialization", 125)
    g = read("seed_scores").pivot_table(index="rep", columns="model", values="skill")
    for key, col, marker, label in [
        ("student", deep, "o", "TCN"),
        ("distilled", frost, "s", "Distilled"),
        ("teacher", teal, "^", "Video"),
    ]:
        c.plot(
            g.index + 1, g[key] * 100, marker=marker, ms=3, c=col, lw=0.95, label=label
        )
    grid(c)
    c.set(
        xticks=range(1, 6),
        xlabel="Initialization pair",
        ylabel="Mean skill (%)",
        ylim=(-45, 15),
    )
    leg(c, 3, "center", fontsize=6)
    d = axmm(f, 28, 70, 36, 36, "d", "Input controls", 2)
    forest(
        d,
        limits(sm, ["ae", "a", "e", "m", "aem", "d"]),
        ["Both", "ACC", "EMG", "Speed", "All three", "Duration"],
        colors=[deep, frost, frost, grey, grey, grey],
    )
    d.set_xlabel("Skill (%)")
    e = axmm(f, 95, 70, 29, 36, "e", "Timing and labels", 69)
    forest(
        e,
        limits(sm, ["ae", "aj", "j", "mismatch"]),
        ["Both", "Shift + ACC", "Shift alone", "Other labels"],
        colors=[deep, teal, teal, grey],
    )
    e.set_xlabel("Skill (%)")
    h = axmm(f, 153, 70, 32, 36, "f", "Ridge targets", 129)
    forest(
        h,
        limits(
            sm, ["ae", "fascia", "unreferenced", "unfiltered", "scaled", "regular_only"]
        ),
        ["Centroid", "Fascia", "No bone", "Unfiltered", "Scaled", "Regular only"],
        colors=[deep] + [frost] * 4 + [teal],
    )
    h.set_xlabel("Skill (%)")
    save(f, "FigS1_reaching_checks")


def personal_checks():
    f = new(120)
    blocks = read("calibration_blocks")
    a = axmm(f, 16, 10, 45, 37, "a", "Calibration to test interval", 2)
    a.hist(
        blocks.first_test_gap_s,
        bins=np.arange(10, 61, 5),
        color=frost,
        edgecolor=white,
        lw=0.55,
    )
    a.set(xlabel="Elapsed time (s)", ylabel="Participant–condition blocks")
    grid(a)
    b = axmm(f, 80, 10, 43, 37, "b", "Last repetition only", 66)
    scatter_diag(
        b,
        ri.own * 100,
        ri.last_repetition * 100,
        "All later skill (%)",
        "Last repetition skill (%)",
        100,
    )
    b.set(xlim=(-5, 102), ylim=(min(-5, ri.last_repetition.min() * 100 - 4), 103))
    c = axmm(f, 155, 10, 30, 37, "c", "Measurement choices", 128)
    keys = ["centroid", "fascia", "unreferenced", "unfiltered", "scaled"]
    forest(
        c,
        limits(rs, ["outcome_" + k for k in keys]),
        ["Centroid", "Fascia", "No bone", "Unfiltered", "Scaled"],
        colors=[deep] + [frost] * 4,
    )
    c.set(xlim=(65, 88), xticks=[65, 75, 85], xlabel="Skill (%)")
    d = axmm(f, 16, 71, 45, 37, "d", "Expertise groups", 2)
    groups = ["nonexpert", "intermediate", "expert"]
    swarm(
        d,
        [v[v.pid.isin(q[q.level == g].pid)].personal for g in groups],
        ["Nonexpert", "Intermediate", "Expert"],
        [silver, frost, deep],
        scale=100,
        sz=12,
    )
    d.set(ylabel="Personal skill (%)", ylim=(0, 103))
    e = axmm(f, 79, 71, 44, 37, "e", "Local ridge selection", 66)
    labels = ["0.001", "0.01", "0.1", "1.0", "10.0", "100.0", "null"]
    for j, k in enumerate([3, 5]):
        cts = (
            blocks[f"joint{k}"]
            .map(lambda x: "null" if pd.isna(x) else str(float(x)))
            .value_counts()
            .reindex(labels, fill_value=0)
        )
        assert cts.sum() == len(blocks)
        e.bar(
            np.arange(7) + 0.38 * (j - 0.5),
            cts,
            width=0.37,
            color=[deep, teal][j],
            label=f"{k} repeats",
        )
    e.set(
        xticks=range(7),
        xticklabels=[".001", ".01", ".1", "1", "10", "100", "Off"],
        ylabel="Blocks",
        xlabel="Penalty or no correction",
    )
    leg(e, 1, loc="upper left")
    grid(e)
    h = axmm(f, 140, 71, 46, 37, "f", "Corrections learned locally", 129)
    swarm(
        h,
        [ri.increment_joint3, ri.increment_joint5],
        ["3 repeats", "5 repeats"],
        [deep, teal],
        estimates=limits(rs, ["increment_joint3", "increment_joint5"]),
        scale=100,
        paired=True,
        sz=9,
    )
    zeros(h, False)
    h.set_ylabel("Gain over own trace (%)")
    save(f, "FigS2_calibration_checks")


def stability():
    f = new(116)
    a = axmm(f, 29, 10, 56, 35, "a", "Effect of condition on EMG prediction", 2)
    keys = [
        "Fatigue",
        "InterDay",
        "ShiftInitial",
        "ShiftDownward",
        "ShiftUpward",
        "ShiftLeftward",
        "ShiftRightward",
    ]
    forest(
        a,
        limits(summary("gait_summary"), [k + " − Ideal" for k in keys]),
        [
            "Fatigue (29)",
            "Other day (7)",
            "Initial (7)",
            "Down (7)",
            "Up (7)",
            "Left (7)",
            "Right (7)",
        ],
        colors=[teal, deep] + [frost] * 5,
    )
    a.set_xlabel("Difference from reference (points)")
    b = axmm(f, 111, 10, 75, 35, "b", "Sensitivity to one omitted participant", 97)
    g = read("day_influence").query("analysis=='walking_day'").sort_values("skill")
    x = np.arange(1, 8)
    vals = g.skill.to_numpy() * 100
    b.bar(x, vals, width=0.6, color=np.where(vals < 0, deep, teal))
    b.axhline(
        100 * summary("gait_calibration_summary").loc["InterDay", "mean"],
        ls="--",
        c=grey,
        lw=0.85,
    )
    zeros(b, False)
    b.set(
        xticks=x,
        xlabel="Omission ordered by remaining mean",
        ylabel="Other-day skill (%)",
    )
    grid(b)
    c = axmm(f, 16, 68, 69, 35, "c", "Profile estimation within AnkleImage", 2)
    a0 = read("ankle_participants").pivot(
        index="pid", columns="offset_ms", values="skill"
    )
    swarm(
        c,
        [a0[i] for i in [0, 400, 800]],
        ["0 ms", "400 ms", "800 ms"],
        [silver, frost, deep],
        estimates=limits(
            summary("ankle_summary"), [f"{k}_skill" for k in (0, 400, 800)]
        ),
        scale=100,
        paired=True,
        sz=14,
    )
    zeros(c, False)
    c.set_ylabel("Full-profile skill (%)")
    d = axmm(f, 111, 68, 75, 35, "d", "Local adaptation across clock assumptions", 97)
    for j, k in enumerate((0, 400, 800, -1)):
        tab = summary("TA_summary")
        m, lo, hi = limits(tab, [f"D4_{k}_k{i}" for i in range(4)]).T * 100
        d.errorbar(
            np.arange(4) + 0.10 * (j - 1.5),
            m,
            yerr=[m - lo, hi - m],
            color=[grey, frost, deep, teal][j],
            marker="os^D"[j],
            ms=3,
            lw=0.75,
            ls="-" if j == 3 else "--",
            label=str(k) + " ms" if k >= 0 else "Trigger",
        )
    d.set(
        xlabel="Calibration trials",
        xticks=range(4),
        ylabel="Skill on trials 4 and 5 (%)",
        ylim=(-20, 65),
    )
    leg(d, 4, "upper center", fontsize=6.15)
    grid(d)
    zeros(d, False)
    save(f, "FigS3_transport_checks")


if __name__ == "__main__":
    charts = [
        workflow,
        architecture,
        calibration,
        structure,
        walking,
        transport,
        sensitivity,
        personal_checks,
        stability,
    ]
    for n, chart in enumerate(charts, 1):
        if len(sys.argv) == 1 or str(n) in sys.argv[1:]:
            chart()
