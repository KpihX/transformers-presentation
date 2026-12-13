"""Slide 3 (Publication Grade): Causal Mask + 1/sqrt(d_k) Scaling on "Not a bad book".

Design principles:
  - Left: real matplotlib imshow heatmap of the 4x4 attention matrix on
    ["Not", "a", "bad", "book"], transitioning from leaked future (Stage 1)
    to masked upper triangle -inf -> 0 (Stage 2).
  - Right: real matplotlib grouped bar chart of Lab 6 measured score std across
    d_k = 4, 64, 512 (raw vs scaled) + crisp LaTeX variance proof & max-weight callout.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import (  # noqa: E402
    SCALE_DK,
    SCALE_RAW_MAXW,
    SCALE_RAW_STD,
    SCALE_SCALED_MAXW,
    SCALE_SCALED_STD,
    TOKENS,
    W_CAUSAL,
    W_UNMASKED,
)

FIGURE_KEYS = ("s03_1", "s03_2", "s03_3", "s03_4")
CANVAS = (9.16, 4.02)

BLUES_CMAP = LinearSegmentedColormap.from_list("kpx_blue", ["#F7FAFE", "#BDD7F4", "#0055B8"])


def _rbox(ax, x, y, w, h, fc, ec, lw=1.1, rad=1.2, zorder=2):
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

    # Subtle vertical divider
    ax.plot([47.5, 47.5], [12.5, 96.5], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # LEFT HALF (Stages 1 & 2): Real Heatmap of 4x4 Matrix on "Not a bad book"
    # ------------------------------------------------------------------
    if stage == 1:
        ax.text(2.0, 95.2, "TRAP 1: FUTURE LEAK IN PARALLEL TRAINING",
                ha="left", va="center", fontsize=8.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)
        mat = W_UNMASKED
    else:
        ax.text(2.0, 95.2, r"FIX 1: CAUSAL MASK ($j \leq i$, lower-triangular)",
                ha="left", va="center", fontsize=8.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)
        mat = W_CAUSAL

    ax_hm = fig.add_axes([0.085, 0.22, 0.355, 0.56])
    display_mat = mat.copy()
    if stage >= 2:
        # Mask upper triangle visually as NaN for clean grey fill
        for i in range(4):
            for j in range(i + 1, 4):
                display_mat[i, j] = np.nan

    cmap = BLUES_CMAP.copy()
    cmap.set_bad(color="#F1F3F5")
    ax_hm.imshow(display_mat, cmap=cmap, vmin=0.0, vmax=0.85, aspect="auto")

    # Crisp white cell gridlines
    ax_hm.set_xticks(np.arange(4))
    ax_hm.set_yticks(np.arange(4))
    ax_hm.set_xticklabels([f'"{t}"' for t in TOKENS], fontsize=9.5, fontweight="bold", color=S.BLUE_D)
    ax_hm.set_yticklabels([f'"{t}"' for t in TOKENS], fontsize=9.5, fontweight="bold", color=S.INK)
    ax_hm.xaxis.tick_top()
    ax_hm.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax_hm.set_yticks(np.arange(-0.5, 4, 1), minor=True)
    ax_hm.grid(which="minor", color=S.PAPER, lw=2.2)
    ax_hm.tick_params(which="minor", bottom=False, left=False, top=False)
    for sp in ax_hm.spines.values():
        sp.set_visible(False)

    ax_hm.set_ylabel("Query token", fontsize=9.2, fontweight="bold", color=S.GREY, labelpad=6)
    ax_hm.set_xlabel("Key token", fontsize=8.8, fontweight="bold", color=S.GREY, labelpad=4)
    ax_hm.xaxis.set_label_position("top")

    # Annotate every cell cleanly
    for i in range(4):
        for j in range(4):
            is_future = j > i
            val = mat[i, j]
            if is_future and stage == 1:
                # Highlight leak cell with red box
                ax_hm.add_patch(FancyBboxPatch(
                    (j - 0.44, i - 0.44), 0.88, 0.88,
                    boxstyle="round,pad=0.02,rounding_size=0.08",
                    facecolor="#FDECEE", edgecolor=S.CORAL, lw=1.6, zorder=4,
                ))
                ax_hm.text(j, i, f"{val:.2f}!", ha="center", va="center",
                           fontsize=9.8, fontweight="bold", color=S.CORAL, zorder=5)
            elif is_future and stage >= 2:
                ax_hm.text(j, i, r"$-\infty \to 0$", ha="center", va="center",
                           fontsize=8.6, fontweight="bold", color=S.CORAL, zorder=5)
            else:
                tc = S.PAPER if val >= 0.55 else S.INK
                ax_hm.text(j, i, f"{val:.2f}", ha="center", va="center",
                           fontsize=10.0, fontweight="bold", color=tc, zorder=5)

    if stage == 1:
        ax.text(24.0, 14.8, r'Row "bad" sees future "book" ($0.09$) $\Rightarrow$ copies target!',
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=S.CORAL)
    else:
        ax.text(24.0, 14.8, r'Masked before softmax $\Rightarrow$ one-pass parallel LM training',
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # RIGHT HALF (Stage 3): Real Matplotlib Grouped Bar Chart (Lab 6 Cell 11)
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(50.2, 95.2, r"FIX 2: SCALE BY $1 / \sqrt{d_k}$  (Lab 6 Measured)",
                ha="left", va="center", fontsize=8.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        ax_b = fig.add_axes([0.555, 0.445, 0.420, 0.435])
        x = np.arange(len(SCALE_DK))
        w = 0.34
        b1 = ax_b.bar(x - w / 2, SCALE_RAW_STD, width=w, color=S.CORAL,
                      label=r"Raw $q \cdot k$ ($\mathrm{std} \approx \sqrt{d_k}$)", zorder=3)
        b2 = ax_b.bar(x + w / 2, SCALE_SCALED_STD, width=w, color=S.TEAL,
                      label=r"Scaled $\frac{q \cdot k}{\sqrt{d_k}}$ ($\mathrm{std} \approx 1$)", zorder=3)

        ax_b.set_xticks(x)
        ax_b.set_xticklabels([rf"$d_k = {d}$" for d in SCALE_DK], fontsize=9.8, fontweight="bold", color=S.INK)
        ax_b.set_ylim(0, 27.5)
        ax_b.set_yticks([0, 5, 10, 15, 20, 25])
        ax_b.set_ylabel("Score std", fontsize=9.2, fontweight="bold", color=S.GREY)
        ax_b.grid(axis="y", color=S.GREY_P, lw=0.8, zorder=0)
        ax_b.spines["top"].set_visible(False)
        ax_b.spines["right"].set_visible(False)
        ax_b.spines["left"].set_color(S.GREY_L)
        ax_b.spines["bottom"].set_color(S.GREY_L)
        ax_b.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P, fontsize=8.6, loc="upper left")

        for bar in b1:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}",
                      ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=S.CORAL)
        for bar in b2:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.2f}",
                      ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=S.TEAL)

        # Clean LaTeX variance & saturation insight card
        _rbox(ax, 50.2, 12.2, 48.0, 22.8, S.WASH, S.AMBER, lw=1.2, rad=1.3)
        ax.text(74.2, 31.2,
                r"$\mathrm{Var}(q \cdot k) = d_k \;\;\Longrightarrow\;\; \mathrm{Var}\!\left(\frac{q \cdot k}{\sqrt{d_k}}\right) = 1$",
                ha="center", va="center", fontsize=10.5, color=S.INK)
        ax.text(74.2, 23.0,
                rf"At $d_k = 512$ without scaling: max weight $= {SCALE_RAW_MAXW[2]:.2f}$ (vanishing gradient)",
                ha="center", va="center", fontsize=8.9, fontweight="bold", color=S.CORAL)
        ax.text(74.2, 16.0,
                rf"With $1/\sqrt{{d_k}}$: max weight $= {SCALE_SCALED_MAXW[2]:.2f}$ (healthy gradients)",
                ha="center", va="center", fontsize=9.0, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Crisp Bottom Narrative Cliffhanger
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#FDF2F3", S.CORAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r'Next flaw:  One head tracks only one link  AND  shuffling "Not a bad book" changes nothing!',
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=S.CORAL)

    S.save_fig(fig, f"s03_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 03")
