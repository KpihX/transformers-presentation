"""Step-reveal PNG layers for Acts I and II of the Transformers lab talk.

Ten layers on three slides (c02, c03, c04). Each layer is a *complete* opaque
snapshot on the identical 9.16 x 4.02 in canvas (axis 0..100, 200 DPI, PAPER
ground) drawn through ``style.save_fig``. Layer N redraws exactly layer N-1 and
adds one gesture; the deck stacks the snapshots and reveals 2..N on click.

Palette: BLUE = mechanism, CORAL = problem / limit, AMBER = insight.

Verified numbers only: 16 tokens, 14 intermediate hops (never "16 hops").
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib import patheffects

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (AMBER, BLUE, BLUE_P, CORAL, GREY, INK, PAPER,
                   WASH, save_fig)  # noqa: E402

FIGURE_KEYS = (
    "c02_1", "c02_2", "c02_3",
    "c03_1", "c03_2", "c03_3",
    "c04_1", "c04_2", "c04_3", "c04_4",
)


# --------------------------------------------------------------------------
# canvas primitives (every layer uses the very same geometry)
# --------------------------------------------------------------------------

def cv():
    f = plt.figure(figsize=(9.16, 4.02), facecolor=PAPER, dpi=200)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    f.patch.set_facecolor(PAPER)
    a.set_facecolor(PAPER)
    return f, a


def txt(a, x, y, s, fs=10, c=INK, bold=False, ha="center", va="center",
        halo=False):
    kw = dict(ha=ha, va=va, fontsize=fs, color=c,
              fontweight="bold" if bold else "normal")
    t = a.text(x, y, s, **kw)
    if halo:
        t.set_path_effects([patheffects.withStroke(linewidth=3,
                                                   foreground=PAPER)])
    return t


def box(a, cx, cy, w, h, edge=BLUE, fill=None, fa=0.14, lw=1.3,
        rounded=0.10):
    """Rounded box centred on (cx, cy); optional translucent fill."""
    if fill is not None:
        a.add_patch(FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle=f"round,pad=0,rounding_size={rounded}",
            facecolor=fill, edgecolor="none", alpha=fa, zorder=1))
    a.add_patch(FancyBboxPatch(
        (cx - w / 2, cy - h / 2), w, h,
        boxstyle=f"round,pad=0,rounding_size={rounded}",
        facecolor="none", edgecolor=edge, linewidth=lw, zorder=2))


def arrow(a, x1, y1, x2, y2, c=BLUE, lw=1.6, ms=12, rad=0.0, alpha=1.0):
    a.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=ms,
        connectionstyle=f"arc3,rad={rad}", color=c, linewidth=lw,
        shrinkA=0, shrinkB=0, alpha=alpha,
        zorder=3))


# ==========================================================================
# ACT I — c02 : the chain that forgets
# ==========================================================================

TOKENS = [
    "The", "computer", "which", "I", "had", "just", "put", "into",
    "the", "machine", "room", "on", "the", "fifth", "floor", "crashed",
]
TX = [5.5 + i * 5.95 for i in range(16)]  # identical on all three layers
TY = 58
ANCHORS = {1, 15}  # computer, crashed


def _c02_base(a):
    """Layer-1 ink: the 16-token sentence, both anchors highlighted."""
    for i, (x, tok) in enumerate(zip(TX, TOKENS)):
        if i in ANCHORS:
            box(a, x, TY, 6.2, 9.2, edge=BLUE, fill=BLUE_P, fa=0.9,
                lw=1.4, rounded=0.22)
            txt(a, x, TY, tok, fs=9.0, c=BLUE, bold=True)
        else:
            txt(a, x, TY, tok, fs=9.0, c=INK)


def _c02_wave(a):
    """Layer-2 gesture: a coral gradient wave that fades along 14 hops."""
    for k in range(14):
        alpha = max(0.06, 1.0 - 0.068 * k)
        x1 = TX[1 + k]
        x2 = TX[2 + k]
        arrow(a, x1 + 0.6, 40, x2 - 0.6, 40, c=CORAL, lw=1.8,
              ms=9, alpha=alpha)
    txt(a, 53, 27, "14 intermediate hops", fs=11, c=CORAL, bold=True)
    txt(a, 53, 18, "the gradient fades with every hop", fs=9.5, c=GREY)


def _c02_leap(a):
    """Layer-3 gesture: one direct coral arc computer -> crashed."""
    arrow(a, TX[1], 70, TX[15], 70, c=CORAL, lw=2.4, ms=16, rad=-0.13)
    box(a, 53, 91, 20, 7, edge=AMBER, fill=WASH, fa=0.95, lw=1.4,
        rounded=0.3)
    txt(a, 53, 91, "one step", fs=11.5, c=AMBER, bold=True)


def draw_c02(a, level):
    _c02_base(a)
    if level >= 2:
        _c02_wave(a)
    if level >= 3:
        _c02_leap(a)


# ==========================================================================
# ACT II — c03 : one token, three learned roles
# ==========================================================================

ROLE_Y = {"q": 82, "k": 50, "v": 18}
ROLE_C = {"q": CORAL, "k": BLUE, "v": AMBER}
ROLE_NAME = {"q": "QUERY", "k": "KEY", "v": "VALUE"}
ROLE_EQ = {"q": r"$q = x\,W^{Q}$", "k": r"$k = x\,W^{K}$",
           "v": r"$v = x\,W^{V}$"}
ROLE_JOB = {"q": "what I look for", "k": "what I offer",
            "v": "what I pass on"}


def _c03_base(a):
    """Layer-1 ink: a single token x at centre-left."""
    box(a, 18, 50, 12, 18, edge=BLUE, fill=BLUE_P, fa=0.9, lw=1.6)
    txt(a, 18, 51, "x", fs=18, c=BLUE, bold=True)
    txt(a, 18, 36, "one token", fs=9.5, c=GREY)


def _c03_roles(a):
    """Layer-2 gesture: three arrows grow into q / k / v."""
    for key in ("q", "k", "v"):
        y = ROLE_Y[key]
        c = ROLE_C[key]
        arrow(a, 25, 50, 39, y, c=c, lw=1.8, ms=13)
        txt(a, 48, y + 3, key, fs=16, c=c, bold=True)
        txt(a, 48, y - 6, ROLE_NAME[key], fs=9.2, c=c, bold=True)


def _c03_proj(a):
    """Layer-3 gesture: the learned projections and the role in plain words."""
    for key in ("q", "k", "v"):
        y = ROLE_Y[key]
        c = ROLE_C[key]
        txt(a, 62, y + 3, ROLE_EQ[key], fs=11, c=c, ha="left")
        txt(a, 62, y - 6, ROLE_JOB[key], fs=9.2, c=GREY, ha="left")


def draw_c03(a, level):
    _c03_base(a)
    if level >= 2:
        _c03_roles(a)
    if level >= 3:
        _c03_proj(a)


# ==========================================================================
# ACT II — c04 : score -> softmax -> weighted sum
# ==========================================================================

GX = [18, 28, 38, 48]      # score-grid column centres
GY = [82, 72, 62, 52]      # score-grid row centres
GH = 4.1                   # half cell size
SCORES = [
    [0.30, 0.55, 0.85, 0.20],
    [0.10, 0.70, 0.45, 0.60],
    [0.75, 0.25, 0.90, 0.35],
    [0.40, 0.65, 0.15, 0.50],
]


def _cell(a, cx, cy, edge=GREY, fill=None, fa=1.0, lw=1.0):
    a.add_patch(Rectangle((cx - GH, cy - GH), 2 * GH, 2 * GH,
                          facecolor=fill if fill else "none",
                          edgecolor=edge, linewidth=lw,
                          alpha=fa, zorder=1))


def _c04_base(a):
    """Layer-1 ink: the 4x4 score grid with one filled cell."""
    txt(a, 10, 93, r"score(i, j) = $q_i \cdot k_j$", fs=11, c=BLUE,
        ha="left")
    for y in GY:
        for x in GX:
            _cell(a, x, y, edge=GREY, fill=WASH, fa=1.0, lw=1.0)
    _cell(a, GX[2], GY[0], edge=CORAL, fill=CORAL, fa=0.80, lw=1.4)


def _c04_fill(a):
    """Layer-2 gesture: all scores fill, then one row becomes a softmax row."""
    for r, y in enumerate(GY):
        for c_, x in enumerate(GX):
            if r == 0 and c_ == 2:
                continue  # layer-1 cell already drawn
            _cell(a, x, y, edge=CORAL, fill=CORAL,
                  fa=0.10 + 0.62 * SCORES[r][c_], lw=0.8)
    # softmax row (top) turns amber
    for x in GX:
        _cell(a, x, GY[0], edge=AMBER, fill=AMBER, fa=0.30, lw=1.6)
    txt(a, 60, 70, "softmax", fs=11.5, c=AMBER, bold=True, ha="left")
    txt(a, 60, 62, "each row sums to 1", fs=9.5, c=GREY, ha="left")


def _c04_sum(a):
    """Layer-3 gesture: the values converge into one output box b_i."""
    for i, x in enumerate((18, 36, 54, 72), start=1):
        box(a, x, 26, 9, 10, edge=AMBER, fill=AMBER, fa=0.16, lw=1.4)
        txt(a, x, 26, rf"$v_{i}$", fs=12, c=AMBER, bold=True)
        # Arc upwards out of each value box so no line crosses a later box.
        arrow(a, x, 31, 83, 26, c=AMBER, lw=1.5, ms=11,
              rad=-0.10 - 0.02 * (4 - i))
    box(a, 90, 26, 13, 12, edge=BLUE, fill=BLUE_P, fa=0.95, lw=1.6)
    txt(a, 90, 26, r"$b_i$", fs=13, c=BLUE, bold=True)
    txt(a, 90, 38, "output", fs=9, c=GREY)


def _c04_equation(a):
    """Layer-4 gesture: the single compact attention equation."""
    box(a, 50, 9, 80, 12, edge=BLUE_P, fill=WASH, fa=0.95, lw=1.3,
        rounded=0.25)
    txt(a, 50, 9,
        r"$\mathrm{Attention}=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d}}\right)V$",
        fs=13, c=BLUE, bold=True)


def draw_c04(a, level):
    _c04_base(a)
    if level >= 2:
        _c04_fill(a)
    if level >= 3:
        _c04_sum(a)
    if level >= 4:
        _c04_equation(a)


# ==========================================================================
# render
# ==========================================================================

_PLAN = {
    "c02_1": (draw_c02, 1), "c02_2": (draw_c02, 2), "c02_3": (draw_c02, 3),
    "c03_1": (draw_c03, 1), "c03_2": (draw_c03, 2), "c03_3": (draw_c03, 3),
    "c04_1": (draw_c04, 1), "c04_2": (draw_c04, 2),
    "c04_3": (draw_c04, 3), "c04_4": (draw_c04, 4),
}


def render():
    for key in FIGURE_KEYS:
        draw, level = _PLAN[key]
        f, a = cv()
        draw(a, level)
        save_fig(f, key)
    print(f"Rendered {len(FIGURE_KEYS)} step figures")


if __name__ == "__main__":
    render()
