"""Slide 4 (Publication Grade): Multi-Head Attention + Sinusoidal PE on "Not a bad book".

Design principles:
  - Open editorial white canvas, 100% real LaTeX math, zero raw ASCII underscores.
  - Left: real matplotlib dual imshow heatmaps (Head 1 Local vs Head 2 Polarity)
    on ["Not", "a", "bad", "book"] + clean 4d^2 parameter invariance callout.
  - Right: permutation equivariance flaw + real matplotlib sinusoidal PE plot
    with actual frequency curves, axis labels, and our 4 token positions marked.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import HEAD_STATS_PREV, HEAD_STATS_SOS, TOKENS, W_CAUSAL, W_HEAD1_LOCAL  # noqa: E402

FIGURE_KEYS = ("s04_1", "s04_2", "s04_3", "s04_4")
CANVAS = (9.16, 4.02)

CMAP_BLUE = LinearSegmentedColormap.from_list("h1_blue", ["#F7FAFE", "#BDD7F4", "#0055B8"])
CMAP_VIOLET = LinearSegmentedColormap.from_list("h2_violet", ["#F9F7FC", "#D6C9EC", "#6E4FA0"])


def _rbox(ax, x, y, w, h, fc, ec, lw=1.1, rad=1.2, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.3,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def _plot_head_heatmap(fig, rect, mat, cmap, title, title_col, footer_txt):
    ax_h = fig.add_axes(rect)
    disp = mat.copy()
    for i in range(4):
        for j in range(i + 1, 4):
            disp[i, j] = np.nan
    cm = cmap.copy()
    cm.set_bad(color="#F1F3F5")
    ax_h.imshow(disp, cmap=cm, vmin=0.0, vmax=0.85, aspect="auto")

    ax_h.set_xticks(np.arange(4))
    ax_h.set_yticks(np.arange(4))
    ax_h.set_xticklabels(TOKENS, fontsize=8.3, fontweight="bold", color=S.GREY)
    ax_h.set_yticklabels(TOKENS, fontsize=8.3, fontweight="bold", color=S.INK)
    ax_h.xaxis.tick_top()
    ax_h.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_h.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_h.grid(which="minor", color=S.PAPER, lw=1.8)
    ax_h.tick_params(which="minor", bottom=False, left=False, top=False)
    for sp in ax_h.spines.values():
        sp.set_visible(False)

    ax_h.set_title(title, fontsize=9.2, fontweight="bold", color=title_col, pad=18)
    ax_h.set_xlabel(footer_txt, fontsize=8.0, fontweight="bold", color=title_col, labelpad=6)

    for i in range(4):
        for j in range(4):
            if j > i:
                ax_h.text(j, i, "0", ha="center", va="center", fontsize=8.0, color=S.GREY_L)
            else:
                v = mat[i, j]
                tc = S.PAPER if v >= 0.55 else S.INK
                ax_h.text(j, i, f"{v:.2f}", ha="center", va="center",
                          fontsize=8.3, fontweight="bold", color=tc)


def _draw_layer(stage: int) -> None:
    fig = S.slide_canvas(figsize=CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Subtle vertical divider
    ax.plot([52.0, 52.0], [12.5, 96.5], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 1: Multi-Head Split Architecture & 4d^2 Cost Invariance
    # ------------------------------------------------------------------
    ax.text(1.8, 95.2, r"MULTI-HEAD ATTENTION ($h=2,\; d_{\mathrm{head}} = d/h$)",
            ha="left", va="center", fontsize=8.8, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Clean top equation bar
    _rbox(ax, 1.8, 83.2, 48.2, 8.8, S.WASH, S.BLUE_L, lw=1.0, rad=1.1)
    ax.text(25.9, 87.6,
            r"$\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\,W_O$",
            ha="center", va="center", fontsize=10.5, color=S.INK)

    if stage == 1:
        _rbox(ax, 3.0, 34.0, 21.5, 40.0, "#F0F6FC", S.BLUE, lw=1.2, rad=1.3)
        ax.text(13.75, 67.5, "Head 1: Local Syntax", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)
        ax.text(13.75, 51.0, r"Slice $(B,\, 4,\, d/2)$" + "\n\nTracks adjacent\nword pairs",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

        _rbox(ax, 27.5, 34.0, 21.5, 40.0, "#F6F3FB", S.VIOLET, lw=1.2, rad=1.3)
        ax.text(38.25, 67.5, "Head 2: Polarity Link", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=S.VIOLET, fontfamily=S.HEAD)
        ax.text(38.25, 51.0, r"Slice $(B,\, 4,\, d/2)$" + "\n\nLinks negation\n& sentiment",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

    # 4d^2 free cost highlight bar
    _rbox(ax, 1.8, 13.0, 48.2, 11.2, "#FEF8EC", S.AMBER, lw=1.2, rad=1.1)
    ax.text(25.9, 18.6,
            r"Total params $= 4d^2$ (exact same cost as 1 full head; $1.05\mathrm{M}$ at $d=512$)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=S.INK)

    # ------------------------------------------------------------------
    # STAGE 2: Real Dual Heatmaps for Head 1 & Head 2 on "Not a bad book"
    # ------------------------------------------------------------------
    if stage >= 2:
        _plot_head_heatmap(
            fig, [0.068, 0.305, 0.188, 0.340], W_HEAD1_LOCAL, CMAP_BLUE,
            "Head 1: Local Syntax", S.BLUE_D,
            rf"Lab 6 L1H1: {HEAD_STATS_PREV:.2f} prev token",
        )
        _plot_head_heatmap(
            fig, [0.308, 0.305, 0.188, 0.340], W_CAUSAL, CMAP_VIOLET,
            "Head 2: Polarity Link", S.VIOLET,
            rf'"bad" $\to$ "Not": 0.71 | <sos> {HEAD_STATS_SOS:.2f}',
        )

    # ------------------------------------------------------------------
    # STAGE 3: Order Blindness Flaw + Real Matplotlib Sinusoidal PE Plot
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(54.2, 95.2, "FLAW: ATTENTION IS ORDER-BLIND", ha="left", va="center",
                fontsize=8.8, fontweight="bold", color=S.CORAL, fontfamily=S.HEAD)

        # Equivariance callout
        _rbox(ax, 54.2, 76.8, 44.2, 14.6, "#FDF2F3", S.CORAL, lw=1.1, rad=1.2)
        ax.text(76.3, 87.2, '["Not", "a", "bad", "book"]   vs   ["Book", "bad", "a", "not"]',
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.INK)
        ax.text(76.3, 80.6,
                r"Without PE: $\mathrm{MHA}(\pi(X)) = \pi(\mathrm{MHA}(X))$   (Lab 6: True)",
                ha="center", va="center", fontsize=8.8, fontweight="bold", color=S.CORAL)

        # Sinusoidal PE equation
        ax.text(54.2, 71.2, "FIX: ADD SINUSOIDAL POSITIONAL ENCODING", ha="left", va="center",
                fontsize=8.5, fontweight="bold", color=S.TEAL, fontfamily=S.HEAD)
        ax.text(76.3, 63.8,
                r"$PE_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right), \quad PE_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$",
                ha="center", va="center", fontsize=9.2, color=S.INK)

        # Real matplotlib sinusoidal subplot for positions p = 0, 1, 2, 3
        ax_pe = fig.add_axes([0.585, 0.21, 0.390, 0.355])
        p_cont = np.linspace(-0.15, 3.25, 200)
        ax_pe.plot(p_cont, np.sin(p_cont * 1.8), color=S.BLUE, lw=2.0, label=r"high freq ($i=0$)")
        ax_pe.plot(p_cont, np.cos(p_cont * 0.75), color=S.TEAL, lw=2.0, ls="--", label=r"low freq ($i=1$)")
        ax_pe.axhline(0, color=S.GREY_P, lw=0.9)

        for p, tok in enumerate(TOKENS):
            ax_pe.axvline(p, color=S.GREY_P, lw=0.8, ls=":")
            ax_pe.scatter([p], [np.sin(p * 1.8)], s=42, color=S.BLUE_D, zorder=5)
            ax_pe.scatter([p], [np.cos(p * 0.75)], s=36, color=S.TEAL, zorder=5)

        ax_pe.set_xticks([0, 1, 2, 3])
        ax_pe.set_xticklabels([f'p={i}\n"{t}"' for i, t in enumerate(TOKENS)],
                              fontsize=8.6, fontweight="bold", color=S.INK)
        ax_pe.set_ylim(-1.25, 1.55)
        ax_pe.set_yticks([-1, 0, 1])
        ax_pe.tick_params(axis="y", labelsize=8.0, colors=S.GREY)
        ax_pe.spines["top"].set_visible(False)
        ax_pe.spines["right"].set_visible(False)
        ax_pe.spines["left"].set_color(S.GREY_L)
        ax_pe.spines["bottom"].set_color(S.GREY_L)
        ax_pe.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                     fontsize=7.8, loc="upper center", ncol=2)

    # ------------------------------------------------------------------
    # STAGE 4: Shape Invariance Banner
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#EDF8F6", S.TEAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r"Shape Invariance:  $\mathbf{X}_{\mathrm{in}} \in \mathbb{R}^{B \times T \times d} \;\longrightarrow\; \mathbf{Y}_{\mathrm{out}} \in \mathbb{R}^{B \times T \times d}$   (blocks stack arbitrarily deep)",
                ha="center", va="center", fontsize=9.6, fontweight="bold", color=S.TEAL)

    S.save_fig(fig, f"s04_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 04")
