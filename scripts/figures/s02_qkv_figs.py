"""Slide 2 progressive figures: Problem -> Q, K, V -> Exact Attention -> Flaw.

All 4 cumulative layers operate on the exact running example:
    ["Not", "a", "bad", "book"]  (T = 4, d_k = 2)
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import K_POL, Q_POL, TOKENS, V_POL, W_CAUSAL  # noqa: E402

FIGURE_KEYS = ("s02_1", "s02_2", "s02_3", "s02_4")
CANVAS = (9.16, 4.02)


def _new_ax():
    fig = S.slide_canvas(figsize=CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.4, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_layer(stage: int) -> None:
    fig, ax = _new_ax()

    # Running example badge (top-left)
    _box(ax, 1.5, 90.0, 38.0, 7.5, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
    ax.text(20.5, 93.75, 'Running Example:  ["Not", "a", "bad", "book"]   (T = 4)',
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # ------------------------------------------------------------------
    # STAGE 1: Sequential Chain Fails vs Direct Jump on "Not a bad book"
    # ------------------------------------------------------------------
    xs = [2.2, 14.0, 25.8, 37.6]
    bw, bh = 9.4, 11.0
    ty = 64.0

    for i, tok in enumerate(TOKENS):
        is_key = tok in ("Not", "bad")
        fc = S.BLUE_P if tok == "Not" else ("#FDECEE" if tok == "bad" else S.WASH)
        ec = S.BLUE if tok == "Not" else (S.CORAL if tok == "bad" else S.GREY_L)
        _box(ax, xs[i], ty, bw, bh, fc, ec, lw=1.6 if is_key else 1.0)
        ax.text(xs[i] + bw / 2, ty + 6.8, f'"{tok}"', ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=S.INK, fontfamily=S.HEAD)
        sub = "negation" if tok == "Not" else ("negative" if tok == "bad" else f"pos {i}")
        ax.text(xs[i] + bw / 2, ty + 2.4, sub, ha="center", va="center",
                fontsize=7.5, color=S.CORAL if tok == "bad" else S.GREY)

    # Fading RNN hops between tokens
    for i in range(3):
        alpha = [0.85, 0.50, 0.25][i]
        arr = FancyArrowPatch(
            (xs[i] + bw + 0.4, ty + bh / 2), (xs[i + 1] - 0.4, ty + bh / 2),
            arrowstyle="-|>", mutation_scale=10, lw=1.5, color=S.CORAL, alpha=alpha,
        )
        ax.add_patch(arr)
    ax.text(24.6, 58.0, "RNN chain: sequential hops -> gradient fades on long reviews",
            ha="center", va="center", fontsize=8.2, color=S.CORAL, fontweight="bold")

    # Direct attention arc above tokens: "Not" -> "bad"
    arc = FancyArrowPatch(
        (xs[0] + bw / 2, ty + bh + 1.0), (xs[2] + bw / 2, ty + bh + 1.0),
        connectionstyle="arc3,rad=-0.24",
        arrowstyle="-|>", mutation_scale=13, lw=2.2, color=S.BLUE,
    )
    ax.add_patch(arc)
    ax.text(18.7, 84.8, 'Direct O(1) path: "bad" -> "Not"',
            ha="center", va="center", fontsize=8.5, fontweight="bold", color=S.BLUE_D)

    # ------------------------------------------------------------------
    # STAGE 2: Three Learned Projections Q, K, V (for our exact tokens)
    # ------------------------------------------------------------------
    if stage >= 2:
        _box(ax, 1.5, 13.0, 46.0, 41.0, S.PAPER, S.GREY_L, lw=1.0, rad=1.6)
        ax.text(24.5, 50.2, "Step 1: Project each token into 3 learned roles",
                ha="center", va="center", fontsize=9.6, fontweight="bold",
                color=S.INK, fontfamily=S.HEAD)

        roles = [
            ("Q = X W_Q", "Query: what I seek", f"q_bad = [{Q_POL[2,0]:.1f}, {Q_POL[2,1]:.1f}]",
             S.CORAL, "#FDECEE", 38.5),
            ("K = X W_K", "Key: what I advertise", f"k_Not = [{K_POL[0,0]:.1f}, {K_POL[0,1]:.1f}]",
             S.BLUE, S.BLUE_P, 26.8),
            ("V = X W_V", "Value: meaning I pass", f"v_Not = [{V_POL[0,0]:.0f}, +{V_POL[0,1]:.0f}]  |  v_bad = [-1, -1]",
             S.AMBER, "#FEF6E7", 15.1),
        ]
        for eq, desc, vec, col, bg, ry in roles:
            _box(ax, 3.2, ry, 42.6, 9.2, bg, col, lw=1.2, rad=1.0)
            ax.text(5.0, ry + 6.3, eq, ha="left", va="center", fontsize=9.2,
                    fontweight="bold", color=col, fontfamily=S.HEAD)
            ax.text(19.0, ry + 6.3, desc, ha="left", va="center", fontsize=8.4,
                    color=S.INK)
            ax.text(5.0, ry + 2.3, vec, ha="left", va="center", fontsize=8.2,
                    color=S.GREY, fontweight="bold")

    # ------------------------------------------------------------------
    # STAGE 3: Exact Calculation on "bad" -> Polarity Flips (-1.0 -> +0.52)
    # ------------------------------------------------------------------
    if stage >= 3:
        _box(ax, 51.0, 13.0, 47.5, 84.5, S.WASH, S.BLUE, lw=1.4, rad=1.8)
        ax.text(74.75, 92.8, 'Exact Attention on Token "bad"',
                ha="center", va="center", fontsize=10.5, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Formula pill
        _box(ax, 54.0, 81.5, 41.5, 7.5, S.PAPER, S.BLUE_L, lw=1.0, rad=1.0)
        ax.text(74.75, 85.25,
                r"$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$",
                ha="center", va="center", fontsize=9.8, color=S.INK)

        # Weights bar breakdown for row "bad" (causal weights: [0.71, 0.09, 0.19, 0.00])
        ax.text(53.5, 75.5, 'Weights for q_bad  (scores / sqrt(2) -> softmax):',
                ha="left", va="center", fontsize=8.5, fontweight="bold", color=S.INK)
        w_bad = W_CAUSAL[2]  # [0.71, 0.09, 0.19, 0.00]
        bar_cols = [S.BLUE, S.GREY_L, S.CORAL, S.GREY_P]
        for idx, (tok, wv, bc) in enumerate(zip(TOKENS, w_bad, bar_cols)):
            by = 67.0 - idx * 8.2
            ax.text(54.0, by + 2.3, f'"{tok}"', ha="left", va="center",
                    fontsize=8.6, fontweight="bold", color=S.INK)
            # Track background
            _box(ax, 63.0, by, 25.0, 4.6, S.PAPER, S.GREY_P, lw=0.8, rad=0.6)
            if wv > 0.005:
                _box(ax, 63.0, by, 25.0 * wv, 4.6, bc, bc, lw=0.5, rad=0.6)
            lbl = f"{wv:.2f}" if idx < 3 else "0.00 (masked)"
            ax.text(89.5, by + 2.3, lbl, ha="left", va="center", fontsize=8.0,
                    fontweight="bold", color=S.BLUE_D if idx == 0 else S.GREY)

        # Output polarity flip card
        _box(ax, 53.5, 16.5, 42.5, 21.5, "#E8F6F3", S.TEAL, lw=1.5, rad=1.4)
        ax.text(74.75, 34.2, "Weighted Sum  z_bad = Sum(alpha_j * v_j)",
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)
        ax.text(74.75, 27.6, "0.71 * (+1.0)  +  0.09 * (0.0)  +  0.19 * (-1.0)  =  +0.52",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.INK)
        ax.text(74.75, 20.6, 'Sentiment of "bad" flips:   -1.0 (NEG)  -->  +0.52 (POS)',
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Next-slide narrative cliffhanger (two traps)
    # ------------------------------------------------------------------
    if stage >= 4:
        _box(ax, 1.5, 1.2, 97.0, 8.8, "#FDECEE", S.CORAL, lw=1.3, rad=1.2)
        ax.text(50.0, 5.6,
                'Two traps remain:  (1) "bad" can peek at future token "book" (cheating)   |   (2) Dot products explode when d_k grows',
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

    S.save_fig(fig, f"s02_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 02")
