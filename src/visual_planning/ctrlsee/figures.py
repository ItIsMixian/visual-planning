"""Render data figures in vector form using the audited scalar summaries and recorded poses."""

import json

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon
from matplotlib.ticker import FormatStrFormatter

STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "pdf.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#23334a",
    "text.color": "#17263a",
    "xtick.color": "#374963",
    "ytick.color": "#374963",
    "axes.edgecolor": "#9babb8",
    "axes.linewidth": 0.6,
    "xtick.major.size": 2.7,
    "ytick.major.size": 2.7,
}
teal, orange, navy = "#046e76", "#b34924", "#1c4073"


def export(fig, out, name):
    fig.savefig(
        out / (name + ".pdf"),
        metadata={"Creator": "Team Ctrl + See", "CreationDate": None, "ModDate": None},
    )


def history_effect(ax, r):
    for k, col, m, ls in [
        ("CL", navy, "o", "-"),
        ("PL", orange, "s", "--"),
        ("PC", teal, "D", ":"),
    ]:
        d = r[r.tag == k].sort_values("step")
        xs = d.step.to_numpy()
        if len(d):
            ax.fill_between(
                xs, d.low.to_numpy(), d.high.to_numpy(), color=col, alpha=0.12, linewidth=0
            )
        ax.plot(
            xs,
            d["diff"],
            color=col,
            lw=1.45 if k in ("CL", "PL") else 1.05,
            marker=m,
            ms=3.5,
            ls=ls,
        )
    ax.set_title("Effect of true history on rank agreement", fontweight="bold", fontsize=8.5, pad=6)
    ax.set_ylim(-0.023, 0.48)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.text(6, 0.36, "Cube / LeWM", color=navy, fontsize=8.4)
    ax.text(16, 0.211, "PushT / LeWM", color=orange, fontsize=8.3)
    ax.text(15.7, 0.041, "PushT / C-JEPA", color=teal, fontsize=8.1)
    ax.set_ylabel(r"$\rho(T,E)-\rho(P,E)$", labelpad=3)


def prediction_curves(bx, r):
    bx.set_title("Agreement with replay on PushT", fontweight="bold", fontsize=8.5, pad=6)
    for k, col in [("PL", orange), ("PC", teal)]:
        d = r[r.tag == k].sort_values("step")
        for coln, marker, style in [("P", "o", "-"), ("T", "s", "--")]:
            bx.plot(
                d.step,
                d[coln],
                marker=marker,
                linestyle=style,
                ms=3.5,
                lw=1.4,
                color=col,
                markerfacecolor=col if coln == "P" else "white",
            )
    bx.set_ylim(0.745, 1.01)
    bx.set_yticks([0.75, 0.8, 0.85, 0.90, 0.95, 1])
    bx.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    bx.set_ylabel("Spearman correlation", labelpad=2.5)
    bx.text(5.4, 0.933, "C-JEPA", color=teal, fontsize=8.4)
    bx.text(18.5, 0.856, "LeWM", color=orange, fontsize=8.4)
    bx.legend(
        handles=[
            Line2D([0], [0], color="#34425a", marker="o", lw=1.3, ms=3.5, label="Free"),
            Line2D(
                [0],
                [0],
                color="#34425a",
                marker="s",
                markerfacecolor="white",
                ls="--",
                lw=1.3,
                ms=3.4,
                label="True history",
            ),
        ],
        loc="lower left",
        frameon=False,
        fontsize=7.6,
        borderpad=0.24,
        handlelength=1.7,
    )


def curveplot(results, out):
    r = pd.read_csv(results / "ranks.csv")
    r = r[r.pool == "full"]
    fig = Figure(figsize=(6.55, 2.16))
    ax, bx = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.072, right=0.978, top=0.83, bottom=0.231, wspace=0.34)
    for axis in (ax, bx):
        axis.grid(axis="y", lw=0.54, color="#e1e6ea")
        axis.set_xlim(4, 26)
        axis.set_xticks([5, 10, 15, 20, 25])
        axis.set_xlabel("Environment step", labelpad=3)
        axis.tick_params(axis="both", pad=3)
    history_effect(ax, r)
    prediction_curves(bx, r)
    export(fig, out, "history")


tee = np.array(
    [[-60, 0], [60, 0], [60, 30], [15, 30], [15, 120], [-15, 120], [-15, 30], [-60, 30]], float
)


def block(s):
    c, v = np.cos(s[4]), np.sin(s[4])
    return tee @ np.array([[c, v], [-v, c]]) + s[2:4]


def draw_replay(ax, trace, goal, mid, h, act, ok):
    start = trace[0]
    end = trace[-1]
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#fbfcfd")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#cad4de")
    ax.add_patch(Polygon(block(start), facecolor="#e7edf2", edgecolor="#a8b6c5", lw=0.68))
    ax.add_patch(Polygon(block(end), facecolor="#99acc0", edgecolor="#2c415d", lw=1))
    ax.add_patch(
        Polygon(
            block(goal),
            facecolor="none",
            edgecolor="#00694f",
            lw=1.05,
            linestyle=(0, (3, 1.5)),
        )
    )
    ax.plot(*trace[:, :2].T, color=navy, lw=0.96)
    ax.add_patch(Circle(start[:2], 5, facecolor="white", edgecolor=navy, lw=0.7))
    ax.add_patch(Circle(goal[:2], 15, facecolor="none", edgecolor="#00694f", lw=0.95))
    ax.add_patch(Circle(end[:2], 15, facecolor=navy, edgecolor="white", lw=0.55))
    ax.set_xlim(mid[0] - h * 0.588, mid[0] + h * 0.588)
    ax.set_ylim(mid[1] + h * 0.5, mid[1] - h * 0.5)
    ax.set_title(("LeWM" if not act else "C-JEPA") + " plan", fontsize=8.4, pad=3)
    ax.text(
        0.5,
        -0.155,
        "Success" if ok else "Miss",
        ha="center",
        transform=ax.transAxes,
        color=teal if ok else orange,
        fontweight="bold",
        fontsize=8.3,
    )


def pairs(data, out):
    subset = json.loads((data / "examples.json").read_text())
    exs = {s["scene"]: s for s in subset}
    fig = Figure(figsize=(6.55, 2.05))
    axs = fig.subplots(1, 4)
    fig.subplots_adjust(left=0.006, right=0.994, wspace=0.095, top=0.78, bottom=0.155)
    for panel, idx in enumerate([36, 60]):
        q = exs[idx]
        z = np.array(q["traces"])
        goal = np.array(q["goal"])
        pts = np.vstack(
            [block(g) for g in (z[0, 0], z[0, -1], z[1, -1], goal)]
            + [z[0, :, :2], z[1, :, :2], goal[:2]]
        )
        mid = (pts.max(0) + pts.min(0)) / 2
        h = max(np.ptp(pts[:, 1]) + 40, (np.ptp(pts[:, 0]) + 44) * 0.86)
        for act in [0, 1]:
            ax = axs[2 * panel + act]
            ok = act == q["good"]
            draw_replay(ax, z[act], goal, mid, h, act, ok)
    fig.text(0.25, 0.929, "Replay corrects LeWM", ha="center", fontweight="bold", fontsize=9.4)
    fig.text(
        0.75, 0.929, "C-JEPA still prefers the miss", ha="center", fontweight="bold", fontsize=9.4
    )
    export(fig, out, "two-pairs")


def render(results, data, out):
    out.mkdir()
    with mpl.rc_context(STYLE):
        curveplot(results, out)
        pairs(data, out)
