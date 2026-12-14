"""Slide 4 (Lab-6-Exact): Multi-Head Attention (W_O^T + b_O) + Sinusoidal PE.

Matches Lab 6 Cell 16 & Cell 28 verbatim:
  - MHA(X) = Concat(head_1, ..., head_h) W_O^T + b_O in R^{B x T x d}
  - Total MHA params = 4d^2 weights (+ 4d biases)
  - X_in = Dropout(Embed(src) * sqrt(d) + PE)
  - Head 2 dynamically pulls W_CAUSAL from example_data.py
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

FIGURE_KEYS = ("s04_1", "s04_2", "s04_3", "s04_4", "s04_5")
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
    ax_h.set_xlabel(footer_txt, fontsize=7.9, fontweight="bold", color=title_col, labelpad=6)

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

    ax.plot([52.0, 52.0], [12.5, 96.5], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 1: Multi-Head Split Architecture & Exact W_O^T + b_O
    # ------------------------------------------------------------------
    ax.text(1.8, 95.2, r"MULTI-HEAD ATTENTION ($h=2,\; d_{\mathrm{head}} = d/h$)",
            ha="left", va="center", fontsize=8.6, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Exact Lab 6 equation with W_O^T + b_O and shapes
    _rbox(ax, 1.8, 81.8, 48.2, 10.2, S.WASH, S.BLUE_L, lw=1.0, rad=1.1)
    ax.text(25.9, 88.2,
            r"$\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\,W_O^\top + b_O$",
            ha="center", va="center", fontsize=9.8, color=S.INK)
    ax.text(25.9, 83.6,
            r"Split $(B,T,d) \to (B,h,T,d_h) \to \mathrm{Merge}\; (B,T,d),\; W_O \in \mathbb{R}^{d \times d}$",
            ha="center", va="center", fontsize=7.8, color=S.GREY)

    if stage == 1:
        _rbox(ax, 3.0, 31.0, 21.5, 42.0, "#F0F6FC", S.BLUE, lw=1.2, rad=1.3)
        ax.text(13.75, 66.0, "Head 1: Local Syntax", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)
        ax.text(13.75, 49.0, r"Slice $(B,\, 4,\, d/2)$" + "\n\nTracks adjacent\nword pairs",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

        _rbox(ax, 27.5, 31.0, 21.5, 42.0, "#F6F3FB", S.VIOLET, lw=1.2, rad=1.3)
        ax.text(38.25, 66.0, "Head 2: Polarity Link", ha="center", va="center",
                fontsize=9.5, fontweight="bold", color=S.VIOLET, fontfamily=S.HEAD)
        ax.text(38.25, 49.0, r"Slice $(B,\, 4,\, d/2)$" + "\n\nLinks negation\n& sentiment",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

    # 4d^2 (+4d biases) cost highlight bar
    _rbox(ax, 1.8, 12.6, 48.2, 10.6, "#FEF8EC", S.AMBER, lw=1.2, rad=1.1)
    ax.text(25.9, 17.9,
            r"Params: $4d^2$ weights ($+4d$ biases) = same cost as 1 head",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=S.INK)

    # ------------------------------------------------------------------
    # STAGE 2: Real Dual Heatmaps for Head 1 & Head 2 on "Not a bad book"
    # ------------------------------------------------------------------
    if stage >= 2:
        w_not = W_CAUSAL[2, 0]
        _plot_head_heatmap(
            fig, [0.068, 0.300, 0.188, 0.335], W_HEAD1_LOCAL, CMAP_BLUE,
            "Head 1: Local Syntax", S.BLUE_D,
            rf"Lab 6 L1H1: {HEAD_STATS_PREV:.2f} prev token",
        )
        _plot_head_heatmap(
            fig, [0.308, 0.300, 0.188, 0.335], W_CAUSAL, CMAP_VIOLET,
            "Head 2: Polarity Link", S.VIOLET,
            rf'"bad" $\to$ "Not": {w_not:.2f} | <sos> {HEAD_STATS_SOS:.2f}',
        )

    # ------------------------------------------------------------------
    # STAGE 3 & 4: Sinusoidal PE Plot  |  STAGE 5: Replaces PE plot with
    # Relative-Distance Proof PE_p . PE_q = sum cos(w_i (p - q)) (Lab 6 Cell 22)
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(54.2, 95.2, "FLAW: ATTENTION IS ORDER-BLIND", ha="left", va="center",
                fontsize=8.6, fontweight="bold", color=S.CORAL, fontfamily=S.HEAD)

        _rbox(ax, 54.2, 77.2, 44.2, 14.2, "#FDF2F3", S.CORAL, lw=1.1, rad=1.2)
        ax.text(76.3, 87.2, '["Not", "a", "bad", "book"]   vs   ["Book", "bad", "a", "not"]',
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=S.INK)
        ax.text(76.3, 80.8,
                r"Without PE: $\mathrm{MHA}(\pi(X)) = \pi(\mathrm{MHA}(X))$   (Lab 6: True)",
                ha="center", va="center", fontsize=8.7, fontweight="bold", color=S.CORAL)

        if stage < 4:
            ax.text(54.2, 71.5, r"FIX: $X_{\mathrm{in}} = \mathrm{Embed}(\mathrm{src})\sqrt{d} + \mathrm{PE} \in \mathbb{R}^{B \times T \times d}$",
                    ha="left", va="center", fontsize=8.4, fontweight="bold", color=S.TEAL)
            ax.text(76.3, 64.0,
                    r"$\mathrm{PE}_{(p,\,2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right), \quad \mathrm{PE}_{(p,\,2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$",
                    ha="center", va="center", fontsize=9.0, color=S.INK)

            ax_pe = fig.add_axes([0.585, 0.21, 0.390, 0.355])
            p_cont = np.linspace(-0.15, 3.25, 200)
            # Authentic Vaswani/Lab 6 PE curves for i = 0: sin(p) and cos(p)
            ax_pe.plot(p_cont, np.sin(p_cont), color=S.BLUE, lw=2.0, label=r"$\mathrm{PE}_{(p,0)} = \sin(p)$")
            ax_pe.plot(p_cont, np.cos(p_cont), color=S.TEAL, lw=2.0, ls="--", label=r"$\mathrm{PE}_{(p,1)} = \cos(p)$")
            ax_pe.axhline(0, color=S.GREY_P, lw=0.9)

            for p, tok in enumerate(TOKENS):
                ax_pe.axvline(p, color=S.GREY_P, lw=0.8, ls=":")
                ax_pe.scatter([p], [np.sin(p)], s=42, color=S.BLUE_D, zorder=5)
                ax_pe.scatter([p], [np.cos(p)], s=36, color=S.TEAL, zorder=5)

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
        else:
            # STAGE 4 & 5: Replace PE formula + plot with exact relative-distance dot-product proof
            ax.text(54.2, 71.8, "WHY IT ENCODES RELATIVE DISTANCE (Lab 6 Cell 22)",
                    ha="left", va="center", fontsize=8.3, fontweight="bold",
                    color=S.TEAL, fontfamily=S.HEAD)
            ax.text(76.3, 64.2,
                    r"$\mathrm{PE}_p \cdot \mathrm{PE}_q = \sum_{i=0}^{d/2-1} \cos(\omega_i (p - q)),\quad \omega_i = 10000^{-2i/d}$",
                    ha="center", va="center", fontsize=9.1, color=S.INK)

            # Exact Lab 6 Cell 22 computation: d = 64, 100 positions, dot product with pos = 20
            d_pe = 64
            pos = np.arange(100, dtype=float)[:, None]
            div = np.exp(np.arange(0, d_pe, 2, dtype=float) * (-np.log(10000.0) / d_pe))
            pe_mat = np.zeros((100, d_pe))
            pe_mat[:, 0::2] = np.sin(pos * div)
            pe_mat[:, 1::2] = np.cos(pos * div)
            dots = pe_mat @ pe_mat[20]

            ax_dp = fig.add_axes([0.585, 0.220, 0.390, 0.340])
            ax_dp.plot(np.arange(100), dots, color=S.BLUE, lw=2.0, zorder=4)
            ax_dp.axvline(20, color=S.CORAL, ls=":", lw=1.3, zorder=3)
            ax_dp.scatter([20], [dots[20]], s=44, color=S.CORAL, zorder=5)
            ax_dp.annotate(r"peak $= d/2 = 32$ ($p=q=20$)",
                           xy=(20, dots[20]), xytext=(36, 30.2),
                           fontsize=8.0, fontweight="bold", color=S.CORAL,
                           arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.2))
            ax_dp.set_xlim(0, 99)
            ax_dp.set_ylim(10.5, 34.5)
            ax_dp.set_xticks([0, 20, 40, 60, 80, 100])
            ax_dp.set_yticks([15, 20, 25, 30])
            ax_dp.set_xlabel(r"Position $p$ (dot product with $q = 20$, $d = 64$)",
                             fontsize=8.0, fontweight="bold", color=S.GREY)
            ax_dp.set_ylabel(r"$\mathrm{PE}_p \cdot \mathrm{PE}_{20}$",
                             fontsize=8.2, fontweight="bold", color=S.GREY)
            ax_dp.tick_params(labelsize=7.8, colors=S.GREY)
            ax_dp.grid(color=S.GREY_P, lw=0.7, zorder=0)
            ax_dp.spines["top"].set_visible(False)
            ax_dp.spines["right"].set_visible(False)
            ax_dp.spines["left"].set_color(S.GREY_L)
            ax_dp.spines["bottom"].set_color(S.GREY_L)

    # ------------------------------------------------------------------
    # STAGE 5: Shape Invariance Banner (final click)
    # ------------------------------------------------------------------
    if stage >= 5:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#EDF8F6", S.TEAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r"Shape Invariance:  $\mathbf{X}_{\mathrm{in}} \in \mathbb{R}^{B \times T \times d} \;\longrightarrow\; \mathbf{Y}_{\mathrm{out}} \in \mathbb{R}^{B \times T \times d}$   (blocks stack arbitrarily deep)",
                ha="center", va="center", fontsize=9.6, fontweight="bold", color=S.TEAL)

    S.save_fig(fig, f"s04_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4, 5):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 04")
