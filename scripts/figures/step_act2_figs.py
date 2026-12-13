"""Sequential click-build figures for Act III (slides 5-7) of the Transformers talk.

Each slide is a set of OPAQUE PNG layers on one fixed canvas (9.16 x 4.02 in @
200 dpi, axis 0..100, PAPER background) saved through ``style.save_fig``. Layer N
is a full redraw of layer N-1 plus exactly one new gesture, so stacking the PNGs
on one slide and revealing them with native OOXML ``clickEffect`` animations
makes the SAME figure evolve under each press of "next".

Palette: BLUE = mechanism, CORAL = problem/limit, AMBER = insight.
Every number drawn here is verified (see FILM_NARRATIF.md); none is invented.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (AMBER, BLUE, BLUE_D, BLUE_P, CORAL, GREY, GREY_L, INK,
                   PAPER, TEAL, VIOLET, save_fig)  # noqa: E402

FIGURE_KEYS = (
    "c05_1", "c05_2", "c05_3",
    "c06_1", "c06_2", "c06_3",
    "c07_1", "c07_2", "c07_3",
)


# --------------------------------------------------------------------------- #
# Canvas and drawing helpers (identical geometry for every layer).
# --------------------------------------------------------------------------- #
def cv():
    f = plt.figure(figsize=(9.16, 4.02), facecolor=PAPER, dpi=200)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    return f, a


def txt(a, x, y, t, fs=11, c=INK, bold=False, ha="left"):
    a.text(x, y, t, ha=ha, va="center", fontsize=fs, color=c,
           fontweight="bold" if bold else "normal")


def ar(a, x1, y1, x2, y2, c=GREY_L, lw=1.1):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=10, color=c, linewidth=lw,
                                shrinkA=0, shrinkB=0))


def box(a, x, y, w, h, fc=PAPER, ec=BLUE, lw=1.0, alpha=1.0, ls="-"):
    a.add_patch(Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec,
                          linewidth=lw, alpha=alpha, linestyle=ls,
                          joinstyle="miter"))


def line(a, x1, y1, x2, y2, c=INK, lw=1.2):
    a.plot([x1, x2], [y1, y2], color=c, lw=lw, solid_capstyle="butt")


def label(a, text, c=INK):
    """One fixed narrative slot, reused by every layer of a slide."""
    txt(a, 6, 7, text, fs=11, c=c, bold=True)


# --------------------------------------------------------------------------- #
# Slide 5 -- causal mask (4x4 attention grid).
# --------------------------------------------------------------------------- #
GX0, GY0 = 10.0, 20.0
CW, CH = 9.0, 18.0


def _cross(a, x, y):
    """Coral X over one cell (inset so it never touches a neighbour)."""
    pad = 1.8
    line(a, x + pad, y + pad, x + CW - pad, y + CH - pad, CORAL, 1.7)
    line(a, x + pad, y + CH - pad, x + CW - pad, y + pad, CORAL, 1.7)


def _grid(a, solid_lower=False, crosses=False):
    for i in range(4):                       # query row, i grows upward
        for j in range(4):                   # key column, j grows rightward
            x, y = GX0 + j * CW, GY0 + i * CH
            if solid_lower and j <= i:
                box(a, x, y, CW, CH, BLUE, BLUE_D, 1.0)
            else:
                box(a, x, y, CW, CH, BLUE_P, BLUE, 1.0)
    for i in range(4):
        txt(a, GX0 - 4, GY0 + i * CH + CH / 2, f"q{i}", fs=9, c=GREY, ha="right")
    for j in range(4):
        txt(a, GX0 + j * CW + CW / 2, GY0 - 5, f"k{j}", fs=9, c=GREY, ha="center")
    if crosses:                              # upper-right is j > i
        for i in range(4):
            for j in range(4):
                if j > i:
                    _cross(a, GX0 + j * CW, GY0 + i * CH)


def c05_1():
    f, a = cv()
    _grid(a)
    label(a, "If everyone sees everyone, a position can copy the next token", INK)
    save_fig(f, "c05_1")


def c05_2():
    f, a = cv()
    _grid(a, crosses=True)                   # gesture: upper-right crossed out
    label(a, "The causal mask: j <= i", CORAL)
    save_fig(f, "c05_2")


def c05_3():
    f, a = cv()
    _grid(a, solid_lower=True, crosses=True) # gesture: lower triangle stays blue
    label(a, "Trained on the whole sentence in one pass", BLUE)
    save_fig(f, "c05_3")


# --------------------------------------------------------------------------- #
# Slide 6 -- scaling by sqrt(d_k).
# --------------------------------------------------------------------------- #
BASE = 20.0
BS = 58.0 / 22.80                            # bar scale: 22.80 -> 58 axis units
BAR_X = [12.0, 26.0, 40.0]
BW = 11.0
STDS = [2.02, 7.94, 22.80]
DS = ["d=4", "d=64", "d=512"]


def _bars(a, color, stds, vals):
    line(a, 5, BASE, 48, BASE, GREY_L, 0.9)
    for x, s, v in zip(BAR_X, stds, vals):
        h = s * BS
        box(a, x - BW / 2, BASE, BW, h, color, color, 1.0)
        txt(a, x, BASE + h + 3.6, v, fs=10, c=color, bold=True, ha="center")
    for x, d in zip(BAR_X, DS):
        txt(a, x, BASE - 7, d, fs=9, c=GREY, ha="center")


def _curve(a, color, wp, sigma):
    xs = np.linspace(52, 96, 240)
    w = wp * np.exp(-((xs - 60.0) ** 2) / (2.0 * sigma ** 2))
    ys = BASE + w * 58.0                     # 1.0 weight -> 58 axis units
    line(a, 52, BASE, 96, BASE, GREY_L, 0.9)
    a.plot(xs, ys, color=color, lw=2.2)
    py = BASE + wp * 58.0
    a.plot([60.0], [py], marker="o", ms=5, color=color)
    txt(a, 65, py + 4.0, f"top {wp:.2f}", fs=10, c=color, bold=True)


def c06_1():
    f, a = cv()
    _bars(a, CORAL, STDS, [f"{s:.2f}" for s in STDS])
    label(a, "Larger d_k -> larger scores", INK)
    save_fig(f, "c06_1")


def c06_2():
    f, a = cv()
    _bars(a, CORAL, STDS, [f"{s:.2f}" for s in STDS])
    _curve(a, CORAL, 0.95, 4.5)              # gesture: softmax sharpens
    label(a, "Top weight 0.95, gradients vanish", CORAL)
    save_fig(f, "c06_2")


def c06_3():
    f, a = cv()
    _bars(a, BLUE, [1.0, 1.0, 1.0], ["~1.0", "~1.0", "~1.0"])  # gesture: tamed
    _curve(a, BLUE, 0.32, 12.0)              # gesture: curve widens
    label(a, "Divide by sqrt(d_k): top weight 0.32, std ~1.0", BLUE)
    save_fig(f, "c06_3")


# --------------------------------------------------------------------------- #
# Slide 7 -- multi-head attention.
# --------------------------------------------------------------------------- #
HEAD_X = [7.0, 25.0, 43.0, 61.0]
HEAD_W = 14.0
HC = [BLUE, TEAL, VIOLET, AMBER]


def _input_bar(a):
    box(a, 7, 76, 68, 16, BLUE_P, BLUE, 1.4)
    txt(a, 41, 84, "x  (B, T, d)", fs=12, c=BLUE, bold=True, ha="center")


def _slices(a):
    _input_bar(a)
    for x, cx, col in zip(HEAD_X, [h + HEAD_W / 2 for h in HEAD_X], HC):
        ar(a, cx, 76, cx, 64, GREY_L, 1.0)
        box(a, x, 44, HEAD_W, 20, PAPER, col, 1.6)
        txt(a, cx, 54, "d/h", fs=10, c=col, bold=True, ha="center")
    txt(a, 82, 54, "...", fs=14, c=GREY, ha="center")


def _heads(a):
    _input_bar(a)
    for x, cx, col in zip(HEAD_X, [h + HEAD_W / 2 for h in HEAD_X], HC):
        ar(a, cx, 76, cx, 66, GREY_L, 1.0)
        box(a, x, 40, HEAD_W, 26, PAPER, col, 1.8)
        txt(a, cx, 62, "Q K V", fs=9, c=col, bold=True, ha="center")
        gx = cx - 5.4
        for r in range(3):
            for c2 in range(3):
                box(a, gx + c2 * 3.6, 43 + r * 5, 3.0, 4.0, col, col, 0.5,
                    alpha=0.5)
    txt(a, 82, 53, "...", fs=14, c=GREY, ha="center")


def c07_1():
    f, a = cv()
    _slices(a)                               # gesture: split x into h slices
    label(a, "Split into h slices of width d/h", INK)
    save_fig(f, "c07_1")


def c07_2():
    f, a = cv()
    _heads(a)                                # gesture: parallel heads, own Q/K/V
    label(a, "h heads in parallel, each with its own Q/K/V", BLUE)
    save_fig(f, "c07_2")


def c07_3():
    f, a = cv()
    _heads(a)
    for cx in [h + HEAD_W / 2 for h in HEAD_X]:
        ar(a, cx, 40, 42, 28, GREY_L, 1.0)    # gesture: concat + W^O merge
    box(a, 22, 16, 40, 12, BLUE_P, BLUE, 1.6)
    txt(a, 42, 22, "MHA(x)  (B, T, d)", fs=10, c=BLUE, bold=True, ha="center")
    txt(a, 96, 96, "4d^2 = 1,048,576 params  (d=512, h=8)",
        fs=10, c=AMBER, bold=True, ha="right")
    label(a, "Concat + W^O: looking several times costs one full head", AMBER)
    save_fig(f, "c07_3")


def render():
    for key in FIGURE_KEYS:
        globals()[key]()
    print(f"Rendered {len(FIGURE_KEYS)} figures")


if __name__ == "__main__":
    render()
