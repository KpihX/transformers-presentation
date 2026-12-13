"""Act IV figures: one gesture per click, same canvas, cumulative ink.

Nine PNG layers feed three ``kind: build`` slides (08, 09, 10).  Within a
slide every layer is redrawn from the identical base so the picture never
jitters: layer N reproduces layer N-1 exactly and adds a single new gesture.
The deck stacks the PNGs and reveals 2..N with native OOXML click animations.

Canvas: 9.16 x 4.02 in @ 200 dpi, axes 0..100, PAPER background, via
``style.save_fig``.  Palette: BLUE = mechanism, CORAL = problem/limit,
AMBER = insight.  Only verified numbers appear in the labels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (AMBER, BLUE, BLUE_P, CORAL, GREY, GREY_L, INK,
                   PAPER, WASH, save_fig)  # noqa: E402

FIGURE_KEYS = (
    "c08_1", "c08_2", "c08_3",
    "c09_1", "c09_2", "c09_3",
    "c10_1", "c10_2", "c10_3",
)

# ---------------------------------------------------------------------------
# shared drawing helpers -- every layer of a slide calls the same base funcs
# ---------------------------------------------------------------------------

def cv():
    f = plt.figure(figsize=(9.16, 4.02), facecolor=PAPER, dpi=200)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    return f, a


def txt(a, x, y, t, fs=11, c=INK, bold=False, ha="left", va="center"):
    a.text(x, y, t, ha=ha, va=va, fontsize=fs, color=c,
           fontweight="bold" if bold else "normal")


def ar(a, x1, y1, x2, y2, c=GREY, lw=1.2, scale=10):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=scale, color=c, linewidth=lw,
                                shrinkA=0, shrinkB=0))


def box(a, cx, cy, w, h, face, edge, lw=1.2, r=1.0):
    a.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=face, edgecolor=edge, linewidth=lw))


# ---------------------------------------------------------------------------
# SLIDE 08 -- the tensor shape walk
# concrete B=2, T=4, d=8, h=2, d_head=4
# ---------------------------------------------------------------------------

SHAPES = [
    (10, "token ids",    "(2, 4)",       "(B, T)"),
    (30, "embed + PE",   "(2, 4, 8)",    "(B, T, d)"),
    (50, "split heads",  "(2, 2, 4, 4)", "(B, h, T, d/h)"),
    (70, "score matrix", "(2, 2, 4, 4)", "(B, h, T, T)"),
    (90, "output",       "(2, 4, 8)",    "(B, T, d)"),
]


def c08_base(a):
    txt(a, 50, 90, "one token, five shapes", fs=10, c=GREY, ha="center")
    for cx, stage, concrete, symbolic in SHAPES:
        txt(a, cx, 76, stage, fs=10, c=GREY, ha="center")
        box(a, cx, 60, 16, 14, BLUE_P, BLUE, lw=1.4)
        txt(a, cx, 61, concrete, fs=13, c=BLUE, bold=True, ha="center")
        txt(a, cx, 45, symbolic, fs=10, c=GREY, ha="center")
    for i in range(4):
        ar(a, 19 + 20 * i, 60, 21 + 20 * i, 60, c=BLUE, lw=1.6, scale=11)


def c08_same(a):
    # first and last shapes are identical -> blocks stack
    for cx in (10, 90):
        a.add_patch(FancyBboxPatch(
            (cx - 9.5, 51.5), 19, 17,
            boxstyle="round,pad=0,rounding_size=1.4",
            facecolor="none", edgecolor=AMBER, linewidth=2.4))
    txt(a, 50, 26, "input = output, so blocks stack",
        fs=11, c=AMBER, bold=True, ha="center")


def c08_cost(a):
    # the T by T score matrix is the quadratic cost
    a.add_patch(Ellipse((70, 60), 20, 20, fill=False,
                        edgecolor=CORAL, linewidth=2.2))
    txt(a, 50, 10,
        "T by T scores: double the length, four times the work; "
        "parameters unchanged",
        fs=10, c=CORAL, ha="center")


def c08_1():
    f, a = cv()
    c08_base(a)
    save_fig(f, "c08_1")


def c08_2():
    f, a = cv()
    c08_base(a)
    c08_same(a)
    save_fig(f, "c08_2")


def c08_3():
    f, a = cv()
    c08_base(a)
    c08_same(a)
    c08_cost(a)
    save_fig(f, "c08_3")


# ---------------------------------------------------------------------------
# SLIDE 09 -- the stackable block
# one full block lives low; its copy stacks above in the last layer
# ---------------------------------------------------------------------------

def residual(a, x_edge, y_from, y_to, c=GREY):
    a.add_patch(FancyArrowPatch(
        (x_edge, y_from), (x_edge, y_to),
        connectionstyle="arc3,rad=-0.55", arrowstyle="-|>",
        mutation_scale=9, color=c, linewidth=1.1,
        shrinkA=0, shrinkB=0))


def draw_block(a, y0, y1, y2, y3, y4, residual_note=False):
    """y0..y4 are the five vertical centres; the geometry is fixed."""
    # input x
    box(a, 38, y0, 20, 5, BLUE_P, BLUE, lw=1.3)
    txt(a, 38, y0, "x (2,4,8)", fs=9, c=BLUE, bold=True, ha="center")
    ar(a, 38, y0 - 2.6, 38, y1 + 4.2, c=BLUE, lw=1.3, scale=9)
    # multi-head attention
    box(a, 38, y1, 32, 8, BLUE_P, BLUE, lw=1.4)
    txt(a, 38, y1 + 1.3, "Multi-Head", fs=10, c=BLUE, bold=True, ha="center")
    txt(a, 38, y1 - 1.3, "Self-Attention", fs=10, c=BLUE, bold=True, ha="center")
    ar(a, 38, y1 - 4.2, 38, y2 + 2.8, c=BLUE, lw=1.3, scale=9)
    # add and norm 1
    box(a, 38, y2, 22, 5, WASH, GREY, lw=1.1)
    txt(a, 38, y2, "Add + LayerNorm", fs=9, c=GREY, ha="center")
    ar(a, 38, y2 - 2.8, 38, y3 + 4.2, c=BLUE, lw=1.3, scale=9)
    # feed-forward
    box(a, 38, y3, 32, 8, BLUE_P, BLUE, lw=1.4)
    txt(a, 38, y3 + 1.3, "Feed-forward", fs=9, c=BLUE, bold=True, ha="center")
    txt(a, 38, y3 - 1.3, "linear / ReLU / linear", fs=9, c=BLUE, ha="center")
    ar(a, 38, y3 - 4.2, 38, y4 + 2.8, c=BLUE, lw=1.3, scale=9)
    # add and norm 2
    box(a, 38, y4, 22, 5, WASH, GREY, lw=1.1)
    txt(a, 38, y4, "Add + LayerNorm", fs=9, c=GREY, ha="center")
    # residual paths around the right side
    residual(a, 48, y0, y2)
    residual(a, 49, y2, y4)
    if residual_note:
        txt(a, 57, (y0 + y2) / 2, "residual", fs=9, c=GREY, ha="left")


def c09_1():
    f, a = cv()
    # layer 1: only the attention sub-layer assembles on x
    box(a, 38, 43.5, 20, 5, BLUE_P, BLUE, lw=1.3)
    txt(a, 38, 43.5, "x (2,4,8)", fs=9, c=BLUE, bold=True, ha="center")
    ar(a, 38, 40.9, 38, 38.2, c=BLUE, lw=1.3, scale=9)
    box(a, 38, 34, 32, 8, BLUE_P, BLUE, lw=1.4)
    txt(a, 38, 35.3, "Multi-Head", fs=10, c=BLUE, bold=True, ha="center")
    txt(a, 38, 32.7, "Self-Attention", fs=10, c=BLUE, bold=True, ha="center")
    save_fig(f, "c09_1")


def c09_2():
    f, a = cv()
    # layer 2 reproduces layer 1 exactly, then completes the block
    box(a, 38, 43.5, 20, 5, BLUE_P, BLUE, lw=1.3)
    txt(a, 38, 43.5, "x (2,4,8)", fs=9, c=BLUE, bold=True, ha="center")
    ar(a, 38, 40.9, 38, 38.2, c=BLUE, lw=1.3, scale=9)
    box(a, 38, 34, 32, 8, BLUE_P, BLUE, lw=1.4)
    txt(a, 38, 35.3, "Multi-Head", fs=10, c=BLUE, bold=True, ha="center")
    txt(a, 38, 32.7, "Self-Attention", fs=10, c=BLUE, bold=True, ha="center")
    # new gesture: residual + norm, FFN, residual + norm
    draw_block(a, 43.5, 34, 25.5, 17, 8.5,
               residual_note=True)
    save_fig(f, "c09_2")


def c09_3():
    f, a = cv()
    # layer 3 reproduces layer 2 exactly, then stacks a copy above
    draw_block(a, 43.5, 34, 25.5, 17, 8.5,
               residual_note=True)
    draw_block(a, 93.5, 84, 75.5, 67, 58.5,
               residual_note=False)
    ar(a, 38, 47.2, 38, 55.3, c=AMBER, lw=2.0, scale=12)
    txt(a, 58, 51, "shape unchanged, so I can stack it",
        fs=10, c=AMBER, bold=True, ha="left")
    txt(a, 60, 6, "my block matches PyTorch to about 5e-7",
        fs=9, c=AMBER, ha="left")
    save_fig(f, "c09_3")


# ---------------------------------------------------------------------------
# SLIDE 10 -- what pretraining pays for
# verified: epoch 1 0.7585 / 0.6145, peaks 0.7975 / 0.7490,
#           final 0.7865 / 0.7380, on 1,600 reviews
# ---------------------------------------------------------------------------

ACC_LO, ACC_HI = 0.58, 0.82
PANEL_BOT, PANEL_TOP = 26.0, 78.0


def y_of(acc):
    return PANEL_BOT + (acc - ACC_LO) / (ACC_HI - ACC_LO) * (PANEL_TOP - PANEL_BOT)


PANELS = [(8.0, 46.0, "Pretrained", BLUE),
          (55.0, 93.0, "From scratch", CORAL)]


def c10_axes(a):
    txt(a, 50, 90, "sentiment classification on 1,600 reviews",
        fs=10, c=GREY, ha="center")
    for xl, xr, name, col in PANELS:
        txt(a, (xl + xr) / 2, 83, name, fs=11, c=col, bold=True, ha="center")
        a.add_patch(FancyBboxPatch(
            (xl, PANEL_BOT), xr - xl, PANEL_TOP - PANEL_BOT,
            boxstyle="square,pad=0", facecolor=WASH,
            edgecolor=GREY_L, linewidth=0.9))
        for tick in (0.60, 0.70, 0.80):
            yt = y_of(tick)
            a.plot([xl, xr], [yt, yt], color=GREY_L, lw=0.6, ls="-")
            txt(a, xl - 1.5, yt, f"{tick:.2f}", fs=9, c=GREY, ha="right")
        txt(a, (xl + xr) / 2, 21, "epoch", fs=9, c=GREY, ha="center")


def curve(a, x1, xp, xl, a1, ap, al, col):
    y1, yp, yl = y_of(a1), y_of(ap), y_of(al)
    ctrl_y = 2 * yp - (y1 + yl) / 2
    xs, ys = [], []
    for i in range(41):
        t = i / 40
        xs.append((1 - t) ** 2 * x1 + 2 * (1 - t) * t * xp + t ** 2 * xl)
        ys.append((1 - t) ** 2 * y1 + 2 * (1 - t) * t * ctrl_y + t ** 2 * yl)
    a.plot(xs, ys, color=col, lw=2.4)
    # axes are non-square (9.16 x 4.02 in over 0..100): stretch y so dots
    # actually read as circles on the rendered canvas.
    for x, y, r in ((x1, y1, 1.1), (xp, yp, 0.9), (xl, yl, 0.9)):
        a.add_patch(Ellipse((x, y), 2 * r, 2 * r * 2.278,
                            facecolor=col, edgecolor=PAPER, lw=0.5))


def c10_curves(a):
    curve(a, 12, 28, 44, 0.7585, 0.7975, 0.7865, BLUE)
    curve(a, 59, 75, 91, 0.6145, 0.7490, 0.7380, CORAL)
    txt(a, 28, 17, "epoch 1: 0.7585", fs=10, c=BLUE, bold=True, ha="center")
    txt(a, 73, 17, "vs 0.6145", fs=10, c=CORAL, bold=True, ha="center")


def c10_badges(a):
    txt(a, 50, 97, "pretraining acts as a regularizer",
        fs=11, c=AMBER, bold=True, ha="center")
    for y, label in ((11.0, "peaks 0.7975 vs 0.7490"),
                     (5.5, "final epoch 0.7865 vs 0.7380")):
        box(a, 50, y, 34, 5, WASH, AMBER, lw=1.5, r=1.2)
        txt(a, 50, y, label, fs=10, c=AMBER, bold=True, ha="center")


def c10_1():
    f, a = cv()
    c10_axes(a)
    save_fig(f, "c10_1")


def c10_2():
    f, a = cv()
    c10_axes(a)
    c10_curves(a)
    save_fig(f, "c10_2")


def c10_3():
    f, a = cv()
    c10_axes(a)
    c10_curves(a)
    c10_badges(a)
    save_fig(f, "c10_3")


# ---------------------------------------------------------------------------

def render():
    for fn in (c08_1, c08_2, c08_3, c09_1, c09_2, c09_3,
               c10_1, c10_2, c10_3):
        fn()
    print(f"Rendered {len(FIGURE_KEYS)} figures")


if __name__ == "__main__":
    render()
