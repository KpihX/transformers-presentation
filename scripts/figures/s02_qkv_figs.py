"""Slide 2 (Lab-6-Exact): Direct Access, Fused QKV Projections & Exact Shapes.

All numbers are dynamically pulled from ``example_data.py``, computed via:
    [Q | K | V] = X W_QKV^T + b_QKV   (exact Lab 6 Cell 16 formula)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import K_POL, OUT_CAUSAL, Q_POL, TOKENS, V_POL, W_CAUSAL  # noqa: E402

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
    ax.text(1.5, 96.0, "RUNNING EXAMPLE", ha="left", va="center",
            fontsize=8.4, fontweight="bold", color=S.BLUE, fontfamily=S.HEAD)
    ax.text(19.2, 96.0, r"$X \in \mathbb{R}^{T \times d}$  ($T=4,\; d=d_k=2$)",
            ha="left", va="center", fontsize=9.0, color=S.GREY)

    xs = [1.8, 13.8, 25.8, 37.8]
    bw, bh = 9.6, 12.8
    ty = 68.5

    for i, tok in enumerate(TOKENS):
        if tok == "Not":
            fc, ec, lw, sub, scol = S.BLUE_P, S.BLUE, 1.8, "negation", S.BLUE_D
        elif tok == "bad":
            fc, ec, lw, sub, scol = "#FDECEE", S.CORAL, 1.8, "negative", S.CORAL
        else:
            fc, ec, lw, sub, scol = S.WASH, S.GREY_L, 1.0, f"pos {i}", S.GREY
        _rbox(ax, xs[i], ty, bw, bh, fc, ec, lw=lw, rad=1.4)
        ax.text(xs[i] + bw / 2, ty + 8.2, f'"{tok}"', ha="center", va="center",
                fontsize=11.0, fontweight="bold", color=S.INK, fontfamily=S.HEAD)
        ax.text(xs[i] + bw / 2, ty + 3.0, sub, ha="center", va="center",
                fontsize=8.0, fontweight="bold" if tok in ("Not", "bad") else "normal", color=scol)

    for i in range(3):
        ax.add_patch(FancyArrowPatch(
            (xs[i] + bw + 0.35, ty + bh / 2), (xs[i + 1] - 0.35, ty + bh / 2),
            arrowstyle="-|>", mutation_scale=11, lw=1.7, color=S.CORAL,
            alpha=[0.90, 0.50, 0.22][i],
        ))
    ax.text(24.6, 62.2, r"RNN chain: sequential hops $\Rightarrow$ gradient fades",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=S.CORAL)

    ax.add_patch(FancyArrowPatch(
        (xs[0] + bw / 2, ty + bh + 0.9), (xs[2] + bw / 2, ty + bh + 0.9),
        connectionstyle="arc3,rad=-0.18",
        arrowstyle="-|>", mutation_scale=13, lw=2.4, color=S.BLUE,
    ))
    ax.text(18.6, 90.2, r'Direct $\mathcal{O}(1)$ path: "bad" attends straight to "Not"',
            ha="center", va="center", fontsize=9.1, fontweight="bold", color=S.BLUE_D)

    ax.plot([49.8, 49.8], [11.5, 96.5], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 2: Exact Lab 6 Projections (Transpose + Bias + Fused W_QKV + Shapes)
    # ------------------------------------------------------------------
    if stage >= 2:
        ax.text(1.5, 55.8, r"LEARNED PROJECTIONS ($W_Q, W_K, W_V \in \mathbb{R}^{d \times d}$)",
                ha="left", va="center", fontsize=8.2, fontweight="bold",
                color=S.INK, fontfamily=S.HEAD)

        strips = [
            (r"$Q = X W_Q^\top + b_Q \in \mathbb{R}^{T \times d_k}$", "Query",
             rf"$\mathbf{{q}}_{{\mathrm{{bad}}}} = [{Q_POL[2,0]:.1f},\; {Q_POL[2,1]:.1f}]$",
             S.CORAL, "#FDF3F4", 43.2),
            (r"$K = X W_K^\top + b_K \in \mathbb{R}^{T \times d_k}$", "Key",
             rf"$\mathbf{{k}}_{{\mathrm{{Not}}}} = [{K_POL[0,0]:.1f},\; {K_POL[0,1]:.1f}]$",
             S.BLUE, "#F0F6FC", 32.0),
            (r"$V = X W_V^\top + b_V \in \mathbb{R}^{T \times d_v}$", "Value",
             rf"$\mathbf{{v}}_{{\mathrm{{Not}}}} = [{V_POL[0,0]:.1f}, +{V_POL[0,1]:.1f}],\; \mathbf{{v}}_{{\mathrm{{bad}}}} = [{V_POL[2,0]:.1f}, {V_POL[2,1]:.1f}]$",
             S.AMBER, "#FEF8EC", 20.8),
        ]
        for eq, role, vec, col, bg, sy in strips:
            _rbox(ax, 1.8, sy, 45.8, 9.4, bg, S.GREY_P, lw=0.8, rad=0.9)
            _rbox(ax, 1.8, sy, 1.1, 9.4, col, col, lw=0.0, rad=0.4, zorder=3)
            ax.text(4.2, sy + 6.4, eq, ha="left", va="center", fontsize=9.2, color=col)
            ax.text(46.2, sy + 6.4, role, ha="right", va="center", fontsize=8.2,
                    fontweight="bold", color=S.INK)
            ax.text(4.2, sy + 2.3, vec, ha="left", va="center", fontsize=8.3, color=S.GREY)

        # Compact Lab 6 Fused Implementation Box (exact Cell 16)
        _rbox(ax, 1.8, 11.2, 45.8, 7.6, S.WASH, S.BLUE_L, lw=1.0, rad=0.9)
        ax.text(24.7, 15.0,
                r"Lab 6 fused: $[Q \mid K \mid V] = X W_{QKV}^\top + b_{QKV} \in \mathbb{R}^{T \times 3d}$",
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=S.BLUE_D)

    # ------------------------------------------------------------------
    # STAGE 3: Real Matplotlib Bar Chart + Exact Polarity Flip Derivation
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(52.2, 96.0, 'EXACT ATTENTION ON TOKEN "bad"', ha="left", va="center",
                fontsize=8.4, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

        # Crisp LaTeX formula card WITH explicit shapes
        _rbox(ax, 52.2, 79.4, 46.2, 13.6, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
        ax.text(75.3, 88.2,
                r"$Z = \mathrm{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$",
                ha="center", va="center", fontsize=11.0, color=S.INK)
        ax.text(75.3, 81.2,
                r"$A \in \mathbb{R}^{T \times T},\;\; V \in \mathbb{R}^{T \times d_v} \;\Longrightarrow\; Z = A V \in \mathbb{R}^{T \times d_v}$",
                ha="center", va="center", fontsize=8.2, color=S.GREY)

        # Real matplotlib axes for attention weights of "bad"
        ax_bar = fig.add_axes([0.585, 0.418, 0.345, 0.295])
        w_bad = W_CAUSAL[2]
        y_pos = np.arange(4)[::-1]
        colors = [S.BLUE, S.GREY_L, S.CORAL, S.GREY_P]
        bars = ax_bar.barh(y_pos, w_bad, height=0.58, color=colors, edgecolor="none", zorder=3)
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels([f'"{t}"' for t in TOKENS], fontsize=9.6, fontweight="bold", color=S.INK)
        ax_bar.set_xlim(0, 1.05)
        ax_bar.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax_bar.set_xticklabels(["0", "0.25", "0.50", "0.75", "1.0"], fontsize=8.2, color=S.GREY)
        ax_bar.grid(axis="x", color=S.GREY_P, lw=0.8, zorder=0)
        ax_bar.spines["top"].set_visible(False)
        ax_bar.spines["right"].set_visible(False)
        ax_bar.spines["left"].set_color(S.GREY_L)
        ax_bar.spines["bottom"].set_color(S.GREY_L)
        ax_bar.set_title(r"Attention weights $A_{\mathrm{bad}, j}$ (causal)",
                         fontsize=9.2, fontweight="bold", color=S.INK, pad=5, loc="left")

        for bar, val, idx in zip(bars, w_bad, range(4)):
            lbl = f"{val:.2f}" if idx < 3 else "0.00 (masked)"
            ax_bar.text(val + 0.025, bar.get_y() + bar.get_height() / 2, lbl,
                        va="center", ha="left", fontsize=8.8,
                        fontweight="bold" if idx == 0 else "normal",
                        color=S.BLUE_D if idx == 0 else S.GREY)

        # Polarity flip result card (EXACT 2D vector calculation in R^2!)
        w0, w1, w2 = W_CAUSAL[2, 0], W_CAUSAL[2, 1], W_CAUSAL[2, 2]
        v0x, v0y = V_POL[0, 0], V_POL[0, 1]
        v1x, v1y = V_POL[1, 0], V_POL[1, 1]
        v2x, v2y = V_POL[2, 0], V_POL[2, 1]
        zx, zy = OUT_CAUSAL[2, 0], OUT_CAUSAL[2, 1]

        _rbox(ax, 52.2, 11.0, 46.2, 23.0, "#EDF8F6", S.TEAL, lw=1.2, rad=1.4)
        ax.text(75.3, 29.8,
                r"$\mathbf{z}_{\mathrm{bad}} = \sum_{j=1}^{4} A_{\mathrm{bad}, j}\,\mathbf{v}_j \in \mathbb{R}^{2}$",
                ha="center", va="center", fontsize=9.8, color=S.TEAL)
        ax.text(75.3, 22.0,
                rf"$\approx {w0:.2f}[{v0x:.1f},{v0y:+.1f}] + {w1:.2f}[{v1x:.1f},{v1y:+.1f}] + {w2:.2f}[{v2x:.1f},{v2y:+.1f}] = \mathbf{{[{zx:.2f},\; {zy:+.2f}]}}$",
                ha="center", va="center", fontsize=8.2, color=S.INK)
        ax.text(75.3, 14.8,
                rf'Sentiment coord. $(\mathbf{{z}}_{{\mathrm{{bad}}}})_2$:  ${v2y:+.2f}\;\mathrm{{(NEG)}} \;\longrightarrow\; {zy:+.2f}\;\mathrm{{(POS)}}$',
                ha="center", va="center", fontsize=8.8, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Crisp Bottom Narrative Cliffhanger (bridges directly to Slide 3)
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.0, "#FDF2F3", S.CORAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.8,
                r'Two questions arise:  (1) Why forbid "bad" from seeing "book"?   |   (2) Why divide by $\sqrt{d_k}$?',
                ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.CORAL)

    S.save_fig(fig, f"s02_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 02")
