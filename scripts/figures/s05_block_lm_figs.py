"""Slide 5 (Publication Grade): Transformer Block -> 4-Layer Causal LM -> KV Cache.

Design principles:
  - Open editorial white canvas, 100% real LaTeX math, zero raw ASCII underscores.
  - Left column: crisp Transformer Block flow + PyTorch verification (4.77e-7).
  - Middle column: 4-Layer Causal LM + shifted target on "Not a bad book" + loss drop.
  - Right column: REAL matplotlib KV Cache benchmark plot (CPU 50..400 tokens)
    with shaded 5x speedup gap and real LaTeX O(n^2) vs O(n).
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


def _rbox(ax, x, y, w, h, fc, ec, lw=1.1, rad=1.1, zorder=2):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.28,rounding_size={rad}",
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

    # Subtle vertical dividers
    ax.plot([31.5, 31.5], [12.5, 96.5], color=S.GREY_P, lw=1.0)
    ax.plot([63.5, 63.5], [12.5, 96.5], color=S.GREY_P, lw=1.0)

    # ------------------------------------------------------------------
    # STAGE 1: Inside One Transformer Block (clean vertical flow, real LaTeX)
    # ------------------------------------------------------------------
    ax.text(1.8, 95.2, "1. ONE TRANSFORMER BLOCK", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

    bx, bw = 3.0, 23.0
    blocks = [
        (18.5, 6.8, S.WASH, S.GREY_L, r"$\mathbf{X}_{\mathrm{in}} \in \mathbb{R}^{B \times 4 \times d}$", S.INK),
        (30.5, 10.2, "#EDF4FC", S.BLUE, "Causal MHA\n" + r"$\mathrm{(mixes\;tokens)}$", S.BLUE_D),
        (45.8, 7.2, "#FEF8EC", S.AMBER, "Add & LayerNorm", S.INK),
        (58.0, 10.2, "#F6F3FB", S.VIOLET, "Position-wise FFN\n" + r"$(d \to d_{\mathrm{ff}} \to d,\; \mathrm{ReLU})$", S.VIOLET),
        (73.2, 7.2, "#FEF8EC", S.AMBER, "Add & LayerNorm", S.INK),
        (84.8, 6.2, "#EDF8F6", S.TEAL, r"$\mathbf{Y}_{\mathrm{out}} \in \mathbb{R}^{B \times 4 \times d}$", S.TEAL),
    ]
    for ly, lh, fc, ec, txt, tc in blocks:
        _rbox(ax, bx, ly, bw, lh, fc, ec, lw=1.2, rad=0.9)
        ax.text(bx + bw / 2, ly + lh / 2, txt, ha="center", va="center",
                fontsize=8.6, fontweight="bold", color=tc)

    # Clean vertical connectors in gaps
    for y0, y1 in [(25.6, 30.1), (41.0, 45.4), (53.3, 57.6), (68.5, 72.8), (80.7, 84.4)]:
        ax.add_patch(FancyArrowPatch(
            (bx + bw / 2, y0), (bx + bw / 2, y1),
            arrowstyle="-|>", mutation_scale=10, lw=1.3, color=S.GREY,
        ))

    # Residual skip arcs cleanly outside right edge
    for ys, ye in [(21.9, 49.4), (49.4, 76.8)]:
        ax.add_patch(FancyArrowPatch(
            (bx + bw + 0.4, ys), (bx + bw + 0.4, ye),
            connectionstyle="arc3,rad=0.42",
            arrowstyle="-|>", mutation_scale=10, lw=1.6, color=S.AMBER,
        ))
    ax.text(29.8, 63.0, r"$+x$", ha="center", va="center", fontsize=8.8,
            fontweight="bold", color=S.AMBER)

    ax.text(14.5, 13.6, r"vs PyTorch: max diff $4.77 \times 10^{-7}$",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 2: 4-Layer Causal LM Pretraining on "Not a bad book"
    # ------------------------------------------------------------------
    if stage >= 2:
        ax.text(33.5, 95.2, "2. 4-LAYER CAUSAL LM", ha="left", va="center",
                fontsize=8.6, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

        # Shifted next-token target card
        _rbox(ax, 33.5, 67.5, 28.0, 23.0, S.WASH, S.BLUE_L, lw=1.0, rad=1.2)
        ax.text(47.5, 86.8, "Next-Token Shift (Self-Supervised)", ha="center", va="center",
                fontsize=8.4, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)
        in_toks = [r"$\langle\mathrm{sos}\rangle$", '"Not"', '"a"', '"bad"']
        tg_toks = ['"Not"', '"a"', '"bad"', '"book"']
        for k in range(4):
            tx = 37.0 + k * 7.0
            ax.text(tx, 79.8, in_toks[k], ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=S.INK)
            ax.text(tx, 75.0, r"$\downarrow$", ha="center", va="center",
                    fontsize=10.5, fontweight="bold", color=S.BLUE)
            ax.text(tx, 70.6, tg_toks[k], ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=S.TEAL)

        # 4-layer stack
        for b in range(4):
            by = 36.2 + b * 7.0
            fc = "#EDF4FC" if b % 2 == 0 else S.PAPER
            _rbox(ax, 35.0, by, 25.0, 5.5, fc, S.BLUE, lw=1.0, rad=0.7)
            ax.text(47.5, by + 2.75, rf"Block {b + 1}   ($h=2,\; d=200$)",
                    ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.BLUE_D)

        # Pretraining metrics card
        _rbox(ax, 33.5, 13.0, 28.0, 19.5, "#EDF8F6", S.TEAL, lw=1.1, rad=1.1)
        ax.text(47.5, 28.6, r"BPE $V=50{,}001,\; d_{\mathrm{ff}}=d=200$", ha="center", va="center",
                fontsize=8.4, fontweight="bold", color=S.TEAL)
        ax.text(47.5, 22.4, r"Logits $\in \mathbb{R}^{B \times T \times V}$; init $\approx 10.82$",
                ha="center", va="center", fontsize=8.1, color=S.INK)
        ax.text(47.5, 16.5, r"150 steps (3 s): loss $\to \mathbf{7.32}$",
                ha="center", va="center", fontsize=8.5, fontweight="bold", color=S.BLUE_D)

    # ------------------------------------------------------------------
    # STAGE 3: Real Matplotlib KV Cache Benchmark Plot (Lab 6 Cell 68)
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(65.5, 95.2, "3. FAST DECODING: KV CACHE", ha="left", va="center",
                fontsize=8.6, fontweight="bold", color=S.INK, fontfamily=S.HEAD)

        # Compact O(n^2) vs O(n) header cards
        _rbox(ax, 65.5, 79.0, 32.8, 11.5, "#FDF2F3", S.CORAL, lw=1.0, rad=1.0)
        ax.text(81.9, 86.8, r"No Cache: $\mathcal{O}(n^2)$ recomputation",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.CORAL)
        ax.text(81.9, 81.8, r"Recomputes $K, V$ for all past tokens",
                ha="center", va="center", fontsize=8.0, color=S.INK)

        _rbox(ax, 65.5, 65.5, 32.8, 11.5, "#EDF8F6", S.TEAL, lw=1.0, rad=1.0)
        ax.text(81.9, 73.3, r"KV Cache: $\mathcal{O}(n)$ (exact same text)",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.TEAL)
        ax.text(81.9, 68.3, r"Cache $K,V \in \mathbb{R}^{1\times h\times t\times d_h}$; only $\mathbf{q}_{\mathrm{new}}$",
                ha="center", va="center", fontsize=7.8, color=S.INK)

        # Real matplotlib line chart of Lab 6 CPU timings
        ax_kv = fig.add_axes([0.705, 0.215, 0.270, 0.395])
        ax_kv.plot(KV_TOKENS, KV_NO_CACHE_S, color=S.CORAL, lw=2.3, marker="o", ms=5.5,
                   label="No cache", zorder=4)
        ax_kv.plot(KV_TOKENS, KV_WITH_CACHE_S, color=S.TEAL, lw=2.3, marker="s", ms=5.5,
                   label="KV cache", zorder=4)
        ax_kv.fill_between(KV_TOKENS, KV_WITH_CACHE_S, KV_NO_CACHE_S,
                           color=S.AMBER, alpha=0.14, zorder=2)

        ax_kv.annotate(r"$\mathbf{5\times}$ faster", xy=(380, 2.35), xytext=(220, 2.85),
                       fontsize=9.2, fontweight="bold", color=S.BLUE_D,
                       arrowprops=dict(arrowstyle="->", color=S.BLUE_D, lw=1.3))
        ax_kv.text(400, 4.12, "3.99 s", ha="right", va="bottom",
                   fontsize=8.6, fontweight="bold", color=S.CORAL)
        ax_kv.text(400, 0.96, "0.79 s", ha="right", va="bottom",
                   fontsize=8.6, fontweight="bold", color=S.TEAL)

        ax_kv.set_xlim(30, 430)
        ax_kv.set_ylim(0, 4.65)
        ax_kv.set_xticks(KV_TOKENS)
        ax_kv.set_yticks([0, 1, 2, 3, 4])
        ax_kv.set_xlabel("Generated tokens (CPU)", fontsize=8.4, fontweight="bold", color=S.GREY)
        ax_kv.set_ylabel("Time (s)", fontsize=8.4, fontweight="bold", color=S.GREY)
        ax_kv.tick_params(labelsize=8.0, colors=S.GREY)
        ax_kv.grid(color=S.GREY_P, lw=0.7, zorder=0)
        ax_kv.spines["top"].set_visible(False)
        ax_kv.spines["right"].set_visible(False)
        ax_kv.spines["left"].set_color(S.GREY_L)
        ax_kv.spines["bottom"].set_color(S.GREY_L)

    # ------------------------------------------------------------------
    # STAGE 4: Bridge to Transfer Learning
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#EDF4FC", S.BLUE, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r"Pretrained 12 h on raw French text $\;\longrightarrow\;$ Swap only the final head ($50{,}001 \to 2$) for sentiment!",
                ha="center", va="center", fontsize=9.5, fontweight="bold", color=S.BLUE_D)

    S.save_fig(fig, f"s05_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 05")
