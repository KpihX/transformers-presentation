"""Slide 4 progressive figures: Multi-Head Attention + Sinusoidal PE on "Not a bad book".

4 cumulative layers:
  s04_1: Split X (B, 4, d) into h=2 parallel heads at the exact same 4d^2 cost
  s04_2: Head 1 (Local prev-token) vs Head 2 (Polarity negation) on "Not a bad book"
  s04_3: Order blindness flaw (permutation equivariance) + Sinusoidal PE fix
  s04_4: Shape invariance banner (B, 4, d) -> (B, 4, d) ready to stack
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import HEAD_STATS_PREV, HEAD_STATS_SOS, TOKENS, W_CAUSAL, W_HEAD1_LOCAL  # noqa: E402

FIGURE_KEYS = ("s04_1", "s04_2", "s04_3", "s04_4")
CANVAS = (9.16, 4.02)


def _new_ax():
    fig = S.slide_canvas(figsize=CANVAS)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def _box(ax, x, y, w, h, fc, ec, lw=1.1, rad=1.1, zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.25,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(patch)
    return patch


def _mini_heatmap(ax, x0, y0, cw, ch, mat, col_strong, col_light):
    for j, tok in enumerate(TOKENS):
        ax.text(x0 + j * cw + cw / 2, y0 + 4 * ch + 2.1, tok,
                ha="center", va="center", fontsize=6.8, fontweight="bold", color=S.GREY)
    for i, tok in enumerate(TOKENS):
        ry = y0 + (3 - i) * ch
        ax.text(x0 - 0.9, ry + ch / 2, tok,
                ha="right", va="center", fontsize=6.8, fontweight="bold", color=S.INK)
        for j in range(4):
            cx = x0 + j * cw
            v = mat[i, j]
            if j > i:
                fc, tc = "#F2F4F7", S.GREY_L
                lbl = "."
            elif v >= 0.55:
                fc, tc = col_strong, S.PAPER
                lbl = f"{v:.2f}"
            else:
                fc, tc = col_light, S.INK
                lbl = f"{v:.2f}"
            _box(ax, cx + 0.25, ry + 0.25, cw - 0.5, ch - 0.5, fc, S.GREY_P, lw=0.6, rad=0.4)
            ax.text(cx + cw / 2, ry + ch / 2, lbl, ha="center", va="center",
                    fontsize=6.8, fontweight="bold", color=tc, zorder=3)


def _draw_layer(stage: int) -> None:
    fig, ax = _new_ax()

    # Running example badge
    _box(ax, 1.5, 90.0, 41.5, 7.5, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
    ax.text(22.25, 93.75, 'Same Review:  ["Not", "a", "bad", "book"]   (h = 2 heads)',
            ha="center", va="center", fontsize=8.6, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # ------------------------------------------------------------------
    # STAGE 1: Multi-Head Split at Free 4d^2 Cost (left panel)
    # ------------------------------------------------------------------
    _box(ax, 1.5, 13.5, 49.0, 73.5, S.PAPER, S.BLUE_L, lw=1.2, rad=1.6)
    ax.text(26.0, 83.2, "Multi-Head Split:  d_head = d / h",
            ha="center", va="center", fontsize=9.8, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Input tensor bar
    _box(ax, 6.0, 72.5, 40.0, 6.8, S.BLUE_P, S.BLUE, lw=1.2, rad=0.9)
    ax.text(26.0, 75.9, "X  shape (B, 4, d)  ->  Split into h = 2 slices",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=S.INK)

    # Arrows down to Head 1 and Head 2 boxes
    for tx in (14.5, 37.5):
        ax.add_patch(FancyArrowPatch(
            (tx, 72.0), (tx, 66.2), arrowstyle="-|>", mutation_scale=10, lw=1.4, color=S.BLUE,
        ))

    # Head 1 card
    _box(ax, 3.8, 30.0, 21.4, 35.5, S.WASH, S.BLUE, lw=1.2, rad=1.1)
    ax.text(14.5, 62.6, "Head 1: Local Syntax", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

    # Head 2 card
    _box(ax, 27.0, 30.0, 21.4, 35.5, "#F5F2FA", S.VIOLET, lw=1.2, rad=1.1)
    ax.text(37.7, 62.6, "Head 2: Polarity Link", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=S.VIOLET, fontfamily=S.HEAD)

    if stage == 1:
        ax.text(14.5, 47.0, "Slice 1\n(B, 4, d/2)\n\nTracks adjacent\nword pairs",
                ha="center", va="center", fontsize=8.0, color=S.GREY)
        ax.text(37.7, 47.0, "Slice 2\n(B, 4, d/2)\n\nTracks negation\n& sentiment",
                ha="center", va="center", fontsize=8.0, color=S.GREY)

    # Concat + W^O + 4d^2 free badge
    for tx in (14.5, 37.5):
        ax.add_patch(FancyArrowPatch(
            (tx, 29.6), (26.0, 23.2), arrowstyle="-|>", mutation_scale=10, lw=1.3, color=S.BLUE_D,
        ))
    _box(ax, 5.0, 15.8, 42.0, 6.8, "#FEF6E7", S.AMBER, lw=1.3, rad=0.9)
    ax.text(26.0, 19.2, "Concat + W_O -> (B, 4, d)   |   Total params = 4 d^2 (same as 1 head!)",
            ha="center", va="center", fontsize=7.9, fontweight="bold", color=S.INK)

    # ------------------------------------------------------------------
    # STAGE 2: Populate Concrete Attention Maps for Both Heads on "Not a bad book"
    # ------------------------------------------------------------------
    if stage >= 2:
        _mini_heatmap(ax, 8.2, 34.0, 4.0, 6.0, W_HEAD1_LOCAL, S.BLUE, S.BLUE_P)
        ax.text(14.5, 31.6, f'Lab 6 L1H1: {HEAD_STATS_PREV:.2f} prev token',
                ha="center", va="center", fontsize=7.0, fontweight="bold", color=S.BLUE_D)

        _mini_heatmap(ax, 31.4, 34.0, 4.0, 6.0, W_CAUSAL, S.VIOLET, "#E6DFF2")
        ax.text(37.7, 31.6, f'"bad"->Not 0.71 | <sos> {HEAD_STATS_SOS:.2f}',
                ha="center", va="center", fontsize=7.0, fontweight="bold", color=S.VIOLET)

    # ------------------------------------------------------------------
    # STAGE 3: Order Blindness Flaw & Sinusoidal Positional Encoding (right panel)
    # ------------------------------------------------------------------
    if stage >= 3:
        _box(ax, 53.0, 13.5, 45.5, 84.0, S.WASH, S.CORAL, lw=1.2, rad=1.6)
        ax.text(75.75, 93.0, "Flaw: Attention Is Order-Blind!",
                ha="center", va="center", fontsize=9.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Permutation equivariance demo on our exact sentence
        _box(ax, 55.2, 74.5, 41.1, 14.5, "#FDECEE", S.CORAL, lw=1.1, rad=1.0)
        ax.text(75.75, 85.4, '["Not", "a", "bad", "book"]  vs  ["Book", "bad", "a", "not"]',
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=S.INK)
        ax.text(75.75, 78.6, "Without PE: MHA(perm(X)) == perm(MHA(X))   (Lab 6 check: True!)",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.CORAL)

        # Sinusoidal PE fix card + real sine/cosine wave illustration
        _box(ax, 55.2, 16.5, 41.1, 54.5, S.PAPER, S.TEAL, lw=1.3, rad=1.2)
        ax.text(75.75, 67.2, "Fix: Add Sinusoidal Positional Encoding",
                ha="center", va="center", fontsize=9.2, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)
        ax.text(75.75, 60.5,
                r"$PE_{(p, 2i)} = \sin\!\left(\frac{p}{10000^{2i/d}}\right), \quad PE_{(p, 2i+1)} = \cos\!\left(\frac{p}{10000^{2i/d}}\right)$",
                ha="center", va="center", fontsize=8.4, color=S.INK)

        # Mini waveform plot inside the card for positions p = 0, 1, 2, 3
        xs_wave = np.linspace(0, 3.2, 120)
        px = 58.5 + (xs_wave / 3.2) * 34.5
        y_mid = 43.5
        amp = 8.5
        ax.plot(px, y_mid + amp * np.sin(xs_wave * 2.2), color=S.BLUE, lw=1.6, label="high freq")
        ax.plot(px, y_mid + amp * np.cos(xs_wave * 0.9), color=S.TEAL, lw=1.6, ls="--", label="low freq")
        ax.plot([58.0, 93.5], [y_mid, y_mid], color=S.GREY_P, lw=0.8)

        # Mark our 4 exact token positions on the wave
        for p, tok in enumerate(TOKENS):
            tx = 58.5 + (p / 3.2) * 34.5
            ty_s = y_mid + amp * np.sin(p * 2.2)
            ax.scatter([tx], [ty_s], s=36, color=S.BLUE_D, zorder=5)
            ax.plot([tx, tx], [y_mid - 10.0, ty_s], color=S.GREY_L, lw=0.7, ls=":")
            ax.text(tx, y_mid - 13.5, f'p={p}\n"{tok}"', ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=S.INK)

        ax.text(75.75, 19.8, "Unique clock signature per position -> X_in = Embed(X) + PE",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 4: Shape Invariance Bridge to Stacking
    # ------------------------------------------------------------------
    if stage >= 4:
        _box(ax, 1.5, 1.2, 97.0, 8.8, "#E8F6F3", S.TEAL, lw=1.3, rad=1.2)
        ax.text(50.0, 5.6,
                "Key Property:  Input (B, T, d)  ==  Output (B, T, d)  -->  Stack blocks into a deep Language Model!",
                ha="center", va="center", fontsize=8.9, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)

    S.save_fig(fig, f"s04_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 04")
