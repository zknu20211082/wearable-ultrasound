import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.font_manager import findfont

findfont("Arial", fallback_to_default=False)
ink = "#343443"
deep = "#544079"
frost = "#8D7DB8"
mid = "#B7AED3"
soft = "#CFC8E1"
silver = "#A8ADB6"
light = "#D4D7DE"
ice = "#ECEBF1"
grey = "#686B7B"
pale = "#F7F6FA"
cmap = LinearSegmentedColormap.from_list(
    "cold", ["#FCFCFE", ice, soft, mid, frost, deep, "#382B53"]
)
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 7,
        "axes.labelsize": 7.3,
        "axes.titlesize": 8,
        "axes.titleweight": "bold",
        "axes.titlepad": 5,
        "axes.linewidth": 0.55,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "lines.linewidth": 1,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.edgecolor": grey,
        "legend.fontsize": 6.5,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.45,
        "legend.labelspacing": 0.35,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.unicode_minus": True,
    }
)


def new(height):
    f = plt.figure(figsize=(190 / 25.4, height / 25.4))
    f.mmheight = height
    return f


def axmm(f, x, y, w, h, letter, title, lx=None):
    # Coordinates in millimetres measured from the top left, preserving the trim width exactly.
    ax = f.add_axes([x / 190, 1 - (y + h) / f.mmheight, w / 190, h / f.mmheight])
    f.text(
        ((x - 6) if lx is None else lx) / 190,
        1 - (y - 3.1) / f.mmheight,
        letter,
        fontsize=9,
        fontweight="bold",
        ha="left",
        va="baseline",
        color="#24222D",
    )
    f.text(
        x / 190,
        1 - (y - 3.1) / f.mmheight,
        title,
        fontsize=8.25,
        fontweight="bold",
        ha="left",
        va="baseline",
    )
    return ax


def grid(ax, axis="y"):
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=ice, linewidth=0.45, zorder=-5)


def save(f, name):
    f.canvas.draw()
    ren = f.canvas.get_renderer()
    r = f.bbox
    visible = set(f.texts)
    for axis in f.axes:
        visible.update(axis.texts)
        visible.update([axis.xaxis.label, axis.yaxis.label, axis.title])
        if axis.get_legend() is not None:
            visible.update(axis.get_legend().get_texts())
        if axis.axison:
            for scale, bounds in (
                (axis.xaxis, axis.get_xlim()),
                (axis.yaxis, axis.get_ylim()),
            ):
                low, high = sorted(bounds)
                for tick in scale.get_major_ticks():
                    if low - 1e-8 <= tick.get_loc() <= high + 1e-8:
                        visible.update([tick.label1, tick.label2])
    for t in visible:
        if not t.get_visible() or not t.get_text():
            continue
        if not (
            6 <= t.get_fontsize() <= 8.5
            or (
                t.get_fontsize() == 9
                and len(t.get_text()) == 1
                and t.get_text().islower()
            )
        ):
            raise ValueError((t.get_text(), t.get_fontsize()))
        b = t.get_window_extent(ren)
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > r.x1 + 0.5 or b.y1 > r.y1 + 0.5:
            raise ValueError((name, t.get_text(), list(b.bounds)))
    for ext in ["pdf", "png"]:
        f.savefig("figures/" + name + "." + ext, dpi=600, transparent=False)
    plt.close(f)


def ci(v):
    a = np.asarray(v)
    return np.quantile(
        a[np.random.default_rng(992).integers(len(a), size=(10000, len(a)))].mean(1),
        [0.025, 0.975],
    )


def zeros(ax, vertical=True):
    kw = {"color": grey, "ls": (0, (3, 2.3)), "lw": 0.65, "zorder": 1}
    if vertical:
        ax.axvline(0, **kw)
    else:
        ax.axhline(0, **kw)


def swarm(ax, cols, names, colors, sz=9, scale=1, paired=False, estimates=None):
    rnd = np.random.default_rng(355)
    pos = [j + rnd.uniform(-0.20, 0.20, len(x)) for j, x in enumerate(cols)]
    if paired:
        for xx, yy in zip(np.array(pos).T, np.array(cols).T):
            ax.plot(xx, yy * scale, color=light, lw=0.40, zorder=1)
    for j, (x, c) in enumerate(zip(cols, colors)):
        v = scale * np.asarray(x)
        if estimates is None:
            lower, h = ci(v)
        else:
            mean, lower, h = estimates[j] * scale
            if not np.isclose(mean, v.mean(), rtol=1e-4, atol=1e-4):
                raise ValueError("Data do not match the reported participant summary")
        ax.scatter(
            pos[j],
            v,
            s=sz,
            color=c,
            alpha=0.5,
            edgecolor="white",
            linewidth=0.22,
            zorder=2,
        )
        ax.plot([j, j], [lower, h], lw=1.25, color=ink, zorder=3)
        ax.scatter(
            j,
            v.mean(),
            s=18,
            facecolor="white",
            edgecolor=ink,
            lw=0.85,
            zorder=4,
            marker="D",
        )
    ax.set_xticks(range(len(names)), names)
    ax.set_xlim(-0.5, len(names) - 0.5)
    grid(ax)


def forest(ax, rows, labels, mult=100, colors=None):
    zeros(ax)
    y = np.arange(len(labels))
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0, pad=3)
    for j, (m, lower, h) in enumerate(rows):
        c = colors[j] if colors else deep
        ax.plot(
            [mult * lower, mult * h], [j, j], color=c, lw=1.15, solid_capstyle="round"
        )
        ax.scatter(
            m * mult, j, s=19, c=c, edgecolors="white", linewidths=0.45, zorder=3
        )
    ax.set_ylim(len(labels) - 0.45, -0.55)
    grid(ax, "x")
