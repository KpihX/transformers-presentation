"""Slide 2 (Publication Grade): Direct Access & Exact Q, K, V on "Not a bad book".

Design principles:
  - Open editorial white canvas (no heavy nested outer frames).
  - 100% real LaTeX mathtext (zero raw ASCII underscores or arrows).
  - Left: token flow on ["Not", "a", "bad", "book"] (RNN fade vs direct O(1) arc)
    + clean Q / K / V projection triad.
  - Right: real matplotlib horizontal bar chart of exact attention weights on "bad"
    + crisp LaTeX formula and polarity-flip derivation (-1.0 -> +0.52).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import K_POL, Q_POL, TOKENS, V_POL, W_CAUSAL  # noqa: E402

FIGURE_KEYS = ("s02_1", "s02_2", "s02_3", "s02_4")
CANVAS = (9.16, 4.02)


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.4, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.3,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _draw_layer(stage: int) -> None:
    fig = S.slide_canvas(figsize=CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # ------------------------------------------------------------------
    # STAGE 1: Hero Running Example — RNN Fade vs Direct O(1) Access
    # ------------------------------------------------------------------
    ax.text(1.5, 95.5, "RUNNING EXAMPLE", ha="left", va="center",
            fontsize=8.5, fontweight="bold", color=S.BLUE, fontfamily=S.HEAD)
    ax.text(19.5, 95.5, r"4-token book review ($T=4,\; d_k=2$)", ha="left", va="center",
            fontsize=9.2, color=S.GREY)

    xs = [1.8, 13.8, 25.8, 37.8]
    bw, bh = 9.6, 13.5
    ty = 66.5

    for i, tok in enumerate(TOKENS):
        if tok == "Not":
            fc, ec, lw, sub, scol = S.BLUE_P, S.BLUE, 1.8, "negation", S.BLUE_D
        elif tok == "bad":
            fc, ec, lw, sub, scol = "#FDECEE", S.CORAL, 1.8, "negative", S.CORAL
        else:
            fc, ec, lw, sub, scol = S.WASH, S.GREY_L, 1.0, f"pos {i}", S.GREY
        _rbox(ax, xs[i], ty, bw, bh, fc, ec, lw=lw, rad=1.5)
        ax.text(xs[i] + bw / 2, ty + 8.6, f'"{tok}"', ha="center", va="center",
                fontsize=11.5, fontweight="bold", color=S.INK, fontfamily=S.HEAD)
        ax.text(xs[i] + bw / 2, ty + 3.2, sub, ha="center", va="center",
                fontsize=8.2, fontweight="bold" if tok in ("Not", "bad") else "normal", color=scol)

    # Fading sequential RNN hops
    for i in range(3):
        ax.add_patch(FancyArrowPatch(
            (xs[i] + bw + 0.35, ty + bh / 2), (xs[i + 1] - 0.35, ty + bh / 2),
            arrowstyle="-|>", mutation_scale=11, lw=1.7, color=S.CORAL,
            alpha=[0.90, 0.50, 0.22][i],
        ))
    ax.text(24.6, 59.5, r"RNN chain: sequential hops $\Rightarrow$ gradient fades",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=S.CORAL)

    # Direct O(1) arc above tokens
    ax.add_patch(FancyArrowPatch(
        (xs[0] + bw / 2, ty + bh + 1.0), (xs[2] + bw / 2, ty + bh + 1.0),
        connectionstyle="arc3,rad=-0.19",
        arrowstyle="-|>", mutation_scale=14, lw=2.5, color=S.BLUE,
    ))
    ax.text(18.6, 89.8, r'Direct $\mathcal{O}(1)$ path: "bad" attends straight to "Not"',
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.BLUE_D)

    # Subtle vertical divider
    ax.plot([49.8, 49.8], [14.0, 96.0], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 2: Learned Q, K, V Projections (Clean Horizontal Strips, Real LaTeX)
    # ------------------------------------------------------------------
    if stage >= 2:
        ax.text(1.5, 51.5, "THREE LEARNED PROJECTIONS", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=S.INK, fontfamily=S.HEAD)

        strips = [
            (r"$Q = X W_Q$", "Query (what I seek)",
             rf"$\mathbf{{q}}_{{\mathrm{{bad}}}} = [{Q_POL[2,0]:.1f},\; {Q_POL[2,1]:.1f}]$",
             S.CORAL, "#FDF3F4", 37.5),
            (r"$K = X W_K$", "Key (what I match)",
             rf"$\mathbf{{k}}_{{\mathrm{{Not}}}} = [{K_POL[0,0]:.1f},\; {K_POL[0,1]:.1f}]$",
             S.BLUE, "#F0F6FC", 24.5),
            (r"$V = X W_V$", "Value (meaning passed)",
             rf"$\mathbf{{v}}_{{\mathrm{{Not}}}} = [-1, +1],\;\; \mathbf{{v}}_{{\mathrm{{bad}}}} = [-1, -1]$",
             S.AMBER, "#FEF8EC", 11.5),
        ]
        for eq, role, vec, col, bg, sy in strips:
            # Left accent bar + soft tint (editorial style, not heavy outline)
            _rbox(ax, 1.8, sy, 45.8, 10.6, bg, S.GREY_P, lw=0.8, rad=1.0)
            _rbox(ax, 1.8, sy, 1.1, 10.6, col, col, lw=0.0, rad=0.4, zorder=3)
            ax.text(4.4, sy + 7.2, eq, ha="left", va="center", fontsize=10.8, color=col)
            ax.text(18.5, sy + 7.2, role, ha="left", va="center", fontsize=9.0,
                    fontweight="bold", color=S.INK)
            ax.text(4.4, sy + 2.7, vec, ha="left", va="center", fontsize=9.2, color=S.GREY)

    # ------------------------------------------------------------------
    # STAGE 3: Real Matplotlib Bar Chart + Exact Polarity Flip Derivation
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(52.2, 95.5, 'EXACT ATTENTION ON TOKEN "bad"', ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

        # Crisp LaTeX formula card
        _rbox(ax, 52.2, 81.2, 46.2, 10.8, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
        ax.text(75.3, 86.6,
                r"$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}}\right) V$",
                ha="center", va="center", fontsize=11.5, color=S.INK)

        # Real matplotlib axes for attention weights of "bad"
        ax_bar = fig.add_axes([0.585, 0.405, 0.345, 0.320])
        w_bad = W_CAUSAL[2]  # [0.71, 0.09, 0.19, 0.00]
        y_pos = np.arange(4)[::-1]
        colors = [S.BLUE, S.GREY_L, S.CORAL, S.GREY_P]
        bars = ax_bar.barh(y_pos, w_bad, height=0.58, color=colors, edgecolor="none", zorder=3)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([f'"{t}"' for t in TOKENS], fontsize=9.8, fontweight="bold", color=S.INK)
        ax_bar.set_xlim(0, 1.0)
        ax_bar.set_xticks([0.0, 0.25, 0.5, 0.75])
        ax_bar.set_xticklabels(["0", "0.25", "0.50", "0.75"], fontsize=8.5, color=S.GREY)
        ax_bar.grid(axis="x", color=S.GREY_P, lw=0.8, zorder=0)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.spines["left"].set_color(S.GREY_L)
        ax_bar.spines["bottom"].set_color(S.GREY_L)
        ax_bar.set_title(r"Attention weights $\alpha_{\mathrm{bad}, j}$ (causal)",
                         fontsize=9.5, fontweight="bold", color=S.INK, pad=6, loc="left")

        for bar, val, idx in zip(bars, w_bad, range(4)):
            lbl = f"{val:.2f}" if idx < 3 else "0.00 (masked)"
            ax_bar.text(val + 0.025, bar.get_y() + bar.get_height() / 2, lbl,
                        va="center", ha="left", fontsize=9.0,
                        fontweight="bold" if idx == 0 else "normal",
                        color=S.BLUE_D if idx == 0 else S.GREY)

        # Polarity flip result card (clean teal accent bar)
        _rbox(ax, 52.2, 11.5, 46.2, 23.5, "#EDF8F6", S.TEAL, lw=1.2, rad=1.4)
        ax.text(75.3, 30.8, r"$\mathbf{z}_{\mathrm{bad}} = \sum_{j} \alpha_{\mathrm{bad}, j}\,\mathbf{v}_j$",
                ha="center", va="center", fontsize=11.0, color=S.TEAL)
        ax.text(75.3, 23.0,
                r"$0.71\,(+1.0) + 0.09\,(0.0) + 0.19\,(-1.0) = \mathbf{+0.52}$",
                ha="center", va="center", fontsize=10.0, color=S.INK)
        ax.text(75.3, 15.6,
                r'Polarity of "bad" flips:  $-1.0\;\mathrm{(NEG)} \;\longrightarrow\; +0.52\;\mathrm{(POS)}$',
                ha="center", va="center", fontsize=9.6, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Crisp Bottom Narrative Cliffhanger
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#FDF2F3", S.CORAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r'Two traps remain:  (1) "bad" peeks at future "book"   |   (2) Dot products explode as $d_k$ grows',
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=S.CORAL)

    S.save_fig(fig, f"s02_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 02")
