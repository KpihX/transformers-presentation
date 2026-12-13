"""Slide 3 progressive figures: Causal Mask + sqrt(d_k) Scaling on "Not a bad book".

All 4 cumulative layers reuse the exact same 4 tokens and exact Lab 6 Cell 11
measurements (d_k = 4, 64, 512).
"""

from __future__ import annotations

import sys
from pathlib import Path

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


def _new_ax():
    fig = S.slide_canvas(figsize=CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, fc, ec, lw=1.1, rad=1.0, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.25,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _draw_matrix(ax, x0, y0, cell_w, cell_h, weights, masked: bool):
    # Column headers (Keys)
    for j, tok in enumerate(TOKENS):
        ax.text(x0 + j * cell_w + cell_w / 2, y0 + 4 * cell_h + 3.0, f'k:{tok}',
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=S.BLUE_D)
    # Row headers (Queries)
    for i, tok in enumerate(TOKENS):
        ry = y0 + (3 - i) * cell_h
        ax.text(x0 - 1.4, ry + cell_h / 2, f'q:{tok}',
                ha="right", va="center", fontsize=8.0, fontweight="bold", color=S.INK)
        for j in range(4):
            cx = x0 + j * cell_w
            is_future = j > i
            val = weights[i, j]
            if is_future and masked:
                fc, ec = "#F2F4F7", S.GREY_L
                _box(ax, cx + 0.4, ry + 0.4, cell_w - 0.8, cell_h - 0.8, fc, ec, lw=0.9, rad=0.6)
                ax.text(cx + cell_w / 2, ry + cell_h / 2, "-inf -> 0",
                        ha="center", va="center", fontsize=7.2, color=S.CORAL, fontweight="bold")
            elif is_future and not masked:
                fc, ec = "#FDECEE", S.CORAL
                _box(ax, cx + 0.4, ry + 0.4, cell_w - 0.8, cell_h - 0.8, fc, ec, lw=1.3, rad=0.6)
                ax.text(cx + cell_w / 2, ry + cell_h / 2, f"{val:.2f}!",
                        ha="center", va="center", fontsize=8.2, color=S.CORAL, fontweight="bold")
            else:
                # Shade blue proportional to weight
                alpha = 0.14 + 0.72 * min(val, 1.0)
                fc = S.BLUE if val >= 0.55 else S.BLUE_P
                txt_col = S.PAPER if val >= 0.55 else S.INK
                patch = FancyBboxPatch(
                    (cx + 0.4, ry + 0.4), cell_w - 0.8, cell_h - 0.8,
                    boxstyle="round,pad=0.2,rounding_size=0.6",
                    facecolor=fc, edgecolor=S.BLUE, alpha=alpha if val < 0.55 else 0.92,
                    linewidth=0.9, zorder=2,
                )
                ax.add_patch(patch)
                ax.text(cx + cell_w / 2, ry + cell_h / 2, f"{val:.2f}",
                        ha="center", va="center", fontsize=8.4, fontweight="bold",
                        color=txt_col, zorder=3)


def _draw_layer(stage: int) -> None:
    fig, ax = _new_ax()

    # Running example badge
    _box(ax, 1.5, 90.0, 38.0, 7.5, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
    ax.text(20.5, 93.75, 'Same Review:  ["Not", "a", "bad", "book"]   (4 x 4)',
            ha="center", va="center", fontsize=8.8, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # ------------------------------------------------------------------
    # LEFT HALF: Trap 1 -> Causal Mask on "Not a bad book"
    # ------------------------------------------------------------------
    _box(ax, 1.5, 13.5, 45.5, 73.5, S.PAPER, S.BLUE_L if stage >= 2 else S.CORAL, lw=1.3, rad=1.6)

    if stage == 1:
        ax.text(24.25, 82.8, "Trap 1: Full Matrix Leaks Future Tokens",
                ha="center", va="center", fontsize=9.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)
        _draw_matrix(ax, 9.2, 26.5, 9.0, 12.2, W_UNMASKED, masked=False)
        ax.text(24.25, 18.8, 'Row "bad" sees "book" (0.09) -> copies next word!',
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.CORAL)
    else:
        ax.text(24.25, 82.8, "Fix 1: Causal Mask  (j <= i, torch.tril)",
                ha="center", va="center", fontsize=9.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)
        _draw_matrix(ax, 9.2, 26.5, 9.0, 12.2, W_CAUSAL, masked=True)
        ax.text(24.25, 18.8, 'Upper triangle = -inf before softmax -> parallel LM training',
                ha="center", va="center", fontsize=8.2, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # RIGHT HALF: Trap 2 -> Score Variance Explosion & / sqrt(d_k) Fix
    # ------------------------------------------------------------------
    if stage >= 3:
        _box(ax, 50.0, 13.5, 48.5, 84.0, S.WASH, S.BLUE, lw=1.3, rad=1.6)
        ax.text(74.25, 93.0, "Fix 2: Scale by 1 / sqrt(d_k)  (Lab 6 Measured)",
                ha="center", va="center", fontsize=9.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Bar chart of score std: raw (coral) vs scaled (teal)
        ax.text(53.0, 86.2, "Score std across key dimension d_k:",
                ha="left", va="center", fontsize=8.4, fontweight="bold", color=S.INK)
        base_y = 53.5
        max_h = 26.5
        bar_xs = [58.0, 73.5, 89.0]
        for idx, (dk, r_std, s_std) in enumerate(zip(SCALE_DK, SCALE_RAW_STD, SCALE_SCALED_STD)):
            bx = bar_xs[idx]
            rh = max(2.2, (r_std / 24.0) * max_h)
            sh = max(2.2, (s_std / 24.0) * max_h)
            # Raw bar
            _box(ax, bx - 4.2, base_y, 3.8, rh, S.CORAL, S.CORAL, lw=0.6, rad=0.4)
            ax.text(bx - 2.3, base_y + rh + 2.2, f"{r_std:.2f}", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", color=S.CORAL)
            # Scaled bar
            _box(ax, bx + 0.4, base_y, 3.8, sh, S.TEAL, S.TEAL, lw=0.6, rad=0.4)
            ax.text(bx + 2.3, base_y + sh + 2.2, f"{s_std:.2f}", ha="center", va="center",
                    fontsize=7.8, fontweight="bold", color=S.TEAL)
            ax.text(bx, base_y - 3.2, f"d_k = {dk}", ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color=S.INK)

        # Baseline axis
        ax.plot([51.5, 96.5], [base_y, base_y], color=S.GREY_L, lw=1.0)

        # Legend pills
        _box(ax, 52.5, 40.5, 20.5, 5.2, "#FDECEE", S.CORAL, lw=0.9, rad=0.8)
        ax.text(62.75, 43.1, "No scaling (std ~ sqrt(d_k))", ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=S.CORAL)
        _box(ax, 74.5, 40.5, 21.5, 5.2, "#E8F6F3", S.TEAL, lw=0.9, rad=0.8)
        ax.text(85.25, 43.1, "Divided by sqrt(d_k) (std ~ 1)", ha="center", va="center",
                fontsize=7.3, fontweight="bold", color=S.TEAL)

        # Softmax saturation box (d_k = 512)
        _box(ax, 53.0, 17.0, 42.5, 20.5, S.PAPER, S.AMBER, lw=1.3, rad=1.2)
        ax.text(74.25, 34.0, "Why it rescues training (d_k = 512):",
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.INK, fontfamily=S.HEAD)
        ax.text(74.25, 27.2, f"Raw max weight:  {SCALE_RAW_MAXW[2]:.2f}  (one-hot -> vanishing gradient)",
                ha="center", va="center", fontsize=8.2, fontweight="bold", color=S.CORAL)
        ax.text(74.25, 20.8, f"Scaled max weight:  {SCALE_SCALED_MAXW[2]:.2f}  (smooth gradients preserved)",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Next-slide cliffhanger
    # ------------------------------------------------------------------
    if stage >= 4:
        _box(ax, 1.5, 1.2, 97.0, 8.8, "#FDECEE", S.CORAL, lw=1.3, rad=1.2)
        ax.text(50.0, 5.6,
                'Next flaw:  One head tracks only one link  AND  shuffling "Not a bad book" gives the exact same vectors!',
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

    S.save_fig(fig, f"s03_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 03")
