"""Slide 5 progressive figures: Transformer Block -> 4-Layer Causal LM -> KV Cache.

All 4 cumulative layers follow "Not a bad book" through the exact Lab 6
4-layer, 2-head, d=200, V=50,001 decoder-only LM + verified KV cache timings.
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import KV_NO_CACHE_S, KV_TOKENS, KV_WITH_CACHE_S  # noqa: E402

FIGURE_KEYS = ("s05_1", "s05_2", "s05_3", "s05_4")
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


def _draw_layer(stage: int) -> None:
    fig, ax = _new_ax()

    # Running example badge
    _box(ax, 1.5, 90.0, 44.5, 7.5, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
    ax.text(23.75, 93.75, 'Same Review:  ["<sos>", "Not", "a", "bad"] -> "book"',
            ha="center", va="center", fontsize=8.6, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # ------------------------------------------------------------------
    # STAGE 1: Inside One Transformer Block (clean vertical stack, zero overlap)
    # ------------------------------------------------------------------
    _box(ax, 1.5, 13.5, 31.5, 73.5, S.PAPER, S.BLUE_L, lw=1.2, rad=1.6)
    ax.text(17.25, 83.2, "1. One Transformer Block",
            ha="center", va="center", fontsize=9.5, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Bottom-to-top clean flow
    bx, bw = 5.5, 21.5
    layers = [
        (17.5, 6.2, S.WASH, S.GREY_L, "X_in  (B, 4, d)", S.INK),
        (28.5, 8.2, S.BLUE_P, S.BLUE, "Causal MHA\n(mixes tokens)", S.BLUE_D),
        (41.5, 6.5, "#FEF6E7", S.AMBER, "Add & LayerNorm", S.INK),
        (53.0, 8.2, "#F5F2FA", S.VIOLET, "FFN (d -> d_ff -> d)\n(refines each token)", S.VIOLET),
        (66.0, 6.5, "#FEF6E7", S.AMBER, "Add & LayerNorm", S.INK),
        (75.8, 4.5, "#E8F6F3", S.TEAL, "Y_out  (B, 4, d)", S.TEAL),
    ]
    for ly, lh, fc, ec, txt, tc in layers:
        _box(ax, bx, ly, bw, lh, fc, ec, lw=1.1, rad=0.8)
        ax.text(bx + bw / 2, ly + lh / 2, txt, ha="center", va="center",
                fontsize=7.8, fontweight="bold", color=tc)

    # Vertical connector arrows (placed cleanly in gaps!)
    for y_from, y_to in [(23.9, 28.2), (36.9, 41.2), (48.2, 52.7), (61.4, 65.7), (72.7, 75.5)]:
        ax.add_patch(FancyArrowPatch(
            (bx + bw / 2, y_from), (bx + bw / 2, y_to),
            arrowstyle="-|>", mutation_scale=9, lw=1.2, color=S.GREY,
        ))

    # Residual skip arrows on the right margin (x = 29.8)
    for y_s, y_e in [(20.6, 44.7), (44.7, 69.2)]:
        ax.add_patch(FancyArrowPatch(
            (bx + bw + 0.3, y_s), (bx + bw + 0.3, y_e),
            connectionstyle="arc3,rad=0.45",
            arrowstyle="-|>", mutation_scale=9, lw=1.3, color=S.AMBER,
        ))
    ax.text(31.2, 57.0, "+x", ha="center", va="center", fontsize=7.6,
            fontweight="bold", color=S.AMBER)

    # PyTorch verification pill
    ax.text(17.25, 14.8, "vs PyTorch: max diff 4.77e-7",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 2: 4-Layer Causal LM Pretraining (middle panel)
    # ------------------------------------------------------------------
    if stage >= 2:
        _box(ax, 35.0, 13.5, 31.0, 73.5, S.WASH, S.BLUE, lw=1.2, rad=1.6)
        ax.text(50.5, 83.2, "2. 4-Layer Causal LM",
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Shifted next-token target visual on our exact review
        _box(ax, 37.0, 61.5, 27.0, 17.5, S.PAPER, S.BLUE_L, lw=1.0, rad=1.0)
        ax.text(50.5, 75.8, "Self-Supervised Next-Token Shift",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.BLUE_D)
        in_toks = ["<sos>", "Not", "a", "bad"]
        tg_toks = ["Not", "a", "bad", "book"]
        for k in range(4):
            tx = 39.2 + k * 6.3
            ax.text(tx + 2.0, 70.5, in_toks[k], ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=S.INK)
            ax.text(tx + 2.0, 67.2, "v", ha="center", va="center",
                    fontsize=7.0, fontweight="bold", color=S.BLUE)
            ax.text(tx + 2.0, 64.0, tg_toks[k], ha="center", va="center",
                    fontsize=7.2, fontweight="bold", color=S.TEAL)

        # Stack of 4 blocks summary
        for b in range(4):
            by = 34.5 + b * 5.8
            _box(ax, 38.5, by, 24.0, 4.6, S.BLUE_P if b % 2 == 0 else S.PAPER, S.BLUE, lw=0.9, rad=0.6)
            ax.text(50.5, by + 2.3, f"Block {b + 1}   (h = 2,  d = 200)",
                    ha="center", va="center", fontsize=7.6, fontweight="bold", color=S.BLUE_D)

        # Lab 6 pretraining specs & measured loss drop
        _box(ax, 37.0, 15.8, 27.0, 15.8, "#E8F6F3", S.TEAL, lw=1.1, rad=1.0)
        ax.text(50.5, 28.4, "Lab 6 French LM (BPE V = 50,001)",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.TEAL)
        ax.text(50.5, 23.2, "Random init:  ln(50001) = 10.82",
                ha="center", va="center", fontsize=7.5, color=S.INK)
        ax.text(50.5, 18.4, "150 steps (3 s):  loss -> 7.32",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.BLUE_D)

    # ------------------------------------------------------------------
    # STAGE 3: Autoregressive Bottleneck & KV Cache 5x Speedup (right panel)
    # ------------------------------------------------------------------
    if stage >= 3:
        _box(ax, 68.0, 13.5, 30.5, 84.0, S.PAPER, S.AMBER, lw=1.3, rad=1.6)
        ax.text(83.25, 93.0, "3. Fast Decoding: KV Cache",
                ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=S.INK, fontfamily=S.HEAD)

        # Intuition strip: naive O(n^2) vs cached O(n)
        _box(ax, 70.0, 77.5, 26.5, 11.5, "#FDECEE", S.CORAL, lw=0.9, rad=0.9)
        ax.text(83.25, 85.4, "Naive generation:  O(n^2)", ha="center", va="center",
                fontsize=7.8, fontweight="bold", color=S.CORAL)
        ax.text(83.25, 80.5, "Recomputes K, V for all past tokens", ha="center", va="center",
                fontsize=7.2, color=S.INK)

        _box(ax, 70.0, 64.0, 26.5, 11.5, "#E8F6F3", S.TEAL, lw=1.0, rad=0.9)
        ax.text(83.25, 72.0, "KV Cache:  O(n)  (same text!)", ha="center", va="center",
                fontsize=7.8, fontweight="bold", color=S.TEAL)
        ax.text(83.25, 67.1, "Cache past K, V; compute only q_new", ha="center", va="center",
                fontsize=7.2, color=S.INK)

        # Real Lab 6 CPU timing chart (50, 100, 200, 400 tokens)
        px0, py0, pw, ph = 72.5, 31.0, 23.0, 25.5
        ax.plot([px0, px0 + pw], [py0, py0], color=S.GREY_L, lw=1.0)
        ax.plot([px0, px0], [py0, py0 + ph], color=S.GREY_L, lw=1.0)

        def map_x(tok):
            return px0 + (tok / 420.0) * pw

        def map_y(sec):
            return py0 + (sec / 4.3) * ph

        xs_p = [map_x(t) for t in KV_TOKENS]
        y_no = [map_y(s) for s in KV_NO_CACHE_S]
        y_kv = [map_y(s) for s in KV_WITH_CACHE_S]

        ax.plot(xs_p, y_no, color=S.CORAL, lw=2.0, marker="o", ms=4.5)
        ax.plot(xs_p, y_kv, color=S.TEAL, lw=2.0, marker="s", ms=4.5)

        ax.text(xs_p[-1] - 0.5, y_no[-1] + 2.2, "3.99 s", ha="right", va="bottom",
                fontsize=7.8, fontweight="bold", color=S.CORAL)
        ax.text(xs_p[-1] - 0.5, y_kv[-1] + 2.0, "0.79 s", ha="right", va="bottom",
                fontsize=7.8, fontweight="bold", color=S.TEAL)

        for t, xp in zip(KV_TOKENS, xs_p):
            ax.text(xp, py0 - 2.6, str(t), ha="center", va="center", fontsize=6.8, color=S.GREY)
        ax.text(px0 + pw / 2, py0 - 6.0, "Generated tokens (CPU)", ha="center", va="center",
                fontsize=7.2, color=S.GREY, fontweight="bold")

        _box(ax, 70.0, 15.2, 26.5, 5.2, "#FEF6E7", S.AMBER, lw=1.1, rad=0.8)
        ax.text(83.25, 17.8, "5x faster at 400 tokens (verified)",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.INK)

    # ------------------------------------------------------------------
    # STAGE 4: Bridge to Transfer Learning
    # ------------------------------------------------------------------
    if stage >= 4:
        _box(ax, 1.5, 1.2, 97.0, 8.8, S.BLUE_P, S.BLUE, lw=1.3, rad=1.2)
        ax.text(50.0, 5.6,
                "Now pretrained on raw French text (12 h)  -->  Swap only the final head (50,001 -> 2) to classify reviews!",
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

    S.save_fig(fig, f"s05_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 05")
