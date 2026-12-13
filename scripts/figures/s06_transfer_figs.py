"""Slide 6 progressive figures: Transfer Learning Payoff & Honest Limits.

4 cumulative layers:
  s06_1: Head swap on "Not a bad book" -> select_last_token("book") -> Positive!
  s06_2: Lab 6 6-epoch validation accuracy (Pretrained vs From Scratch, 1,600 reviews)
  s06_3: Attention routing vs Honest Limit (maps != causal explanation; <sos> sink 84%)
  s06_4: Final synthesis badge
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import ACC_PRETRAINED, ACC_SCRATCH, EPOCHS, HEAD_STATS_SOS, TOKENS  # noqa: E402

FIGURE_KEYS = ("s06_1", "s06_2", "s06_3", "s06_4")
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
    ax.text(23.75, 93.75, 'Same Review:  ["Not", "a", "bad", "book"]  ->  POS',
            ha="center", va="center", fontsize=8.6, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # ------------------------------------------------------------------
    # STAGE 1: Head Swap & Last-Token Readout on "Not a bad book"
    # ------------------------------------------------------------------
    _box(ax, 1.5, 58.0, 45.5, 29.0, S.PAPER, S.BLUE_L, lw=1.2, rad=1.5)
    ax.text(24.25, 83.2, "1. Head Swap + select_last_token",
            ha="center", va="center", fontsize=9.4, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Pipeline: 4-layer Backbone -> last token "book" -> Linear(200->2) -> POS
    _box(ax, 3.2, 65.5, 13.5, 12.5, S.BLUE_P, S.BLUE, lw=1.1, rad=0.9)
    ax.text(9.95, 71.75, "Pretrained\n4-Layer LM\n(loaded)", ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=S.BLUE_D)

    ax.add_patch(FancyArrowPatch((17.0, 71.75), (19.8, 71.75),
                                 arrowstyle="-|>", mutation_scale=9, lw=1.3, color=S.BLUE))

    _box(ax, 20.0, 65.5, 11.8, 12.5, "#FEF6E7", S.AMBER, lw=1.1, rad=0.9)
    ax.text(25.9, 71.75, 'Last token\n"book"\n(sees all)', ha="center", va="center",
            fontsize=7.6, fontweight="bold", color=S.INK)

    ax.add_patch(FancyArrowPatch((32.1, 71.75), (34.9, 71.75),
                                 arrowstyle="-|>", mutation_scale=9, lw=1.3, color=S.TEAL))

    _box(ax, 35.1, 65.5, 10.3, 12.5, "#E8F6F3", S.TEAL, lw=1.3, rad=0.9)
    ax.text(40.25, 71.75, "2-Class\nHead\n-> POS", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=S.TEAL)

    ax.text(24.25, 61.0, "Replace LM head (200 -> 50,001) by sentiment head (200 -> 2)",
            ha="center", va="center", fontsize=7.4, color=S.GREY, fontweight="bold")

    # ------------------------------------------------------------------
    # STAGE 2: Lab 6 6-Epoch Accuracy Curves (right panel, real Cell 59 data)
    # ------------------------------------------------------------------
    if stage >= 2:
        _box(ax, 49.5, 13.5, 49.0, 84.0, S.WASH, S.BLUE, lw=1.3, rad=1.6)
        ax.text(74.0, 93.2, "2. Lab 6 Result: 1,600 Book Reviews (6 Epochs)",
                ha="center", va="center", fontsize=9.6, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Plot area
        px0, py0, pw, ph = 56.5, 36.5, 38.5, 48.0
        _box(ax, px0, py0, pw, ph, S.PAPER, S.GREY_L, lw=0.8, rad=0.5, zorder=1)

        # Y gridlines (0.60, 0.65, 0.70, 0.75, 0.80)
        ymin, ymax = 0.58, 0.83
        def map_x(ep):
            return px0 + ((ep - 0.7) / 5.6) * pw

        def map_y(acc):
            return py0 + ((acc - ymin) / (ymax - ymin)) * ph

        for yv in (0.60, 0.65, 0.70, 0.75, 0.80):
            yy = map_y(yv)
            ax.plot([px0, px0 + pw], [yy, yy], color=S.GREY_P, lw=0.8, zorder=1)
            ax.text(px0 - 1.2, yy, f"{int(yv * 100)}%", ha="right", va="center",
                    fontsize=7.4, color=S.GREY)

        for ep in EPOCHS:
            xx = map_x(ep)
            ax.text(xx, py0 - 2.6, f"Ep {ep}", ha="center", va="center",
                    fontsize=7.4, color=S.GREY, fontweight="bold")

        xs_e = [map_x(ep) for ep in EPOCHS]
        y_pre = [map_y(a) for a in ACC_PRETRAINED]
        y_scr = [map_y(a) for a in ACC_SCRATCH]

        ax.plot(xs_e, y_pre, color=S.BLUE, lw=2.3, marker="o", ms=5.5, zorder=4)
        ax.plot(xs_e, y_scr, color=S.CORAL, lw=2.1, marker="s", ms=5.0, ls="--", zorder=4)

        # Direct callout labels (no overlap!)
        ax.text(xs_e[0] + 0.6, y_pre[0] + 3.0, "75.9%", ha="left", va="bottom",
                fontsize=8.0, fontweight="bold", color=S.BLUE_D)
        ax.text(xs_e[4], y_pre[4] + 2.8, "Peak 79.8%", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color=S.BLUE_D)
        ax.text(xs_e[0] + 1.4, y_scr[0] - 2.2, "61.5%", ha="left", va="top",
                fontsize=8.0, fontweight="bold", color=S.CORAL)
        ax.text(xs_e[3], y_scr[3] + 2.6, "Peak 74.9%", ha="center", va="bottom",
                fontsize=8.0, fontweight="bold", color=S.CORAL)

        # Legend pills cleanly below plot
        _box(ax, 53.0, 24.5, 20.5, 6.2, S.BLUE_P, S.BLUE, lw=1.0, rad=0.8)
        ax.text(63.25, 27.6, "Pretrained  (+14.4 pts Ep 1)", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=S.BLUE_D)
        _box(ax, 75.5, 24.5, 20.5, 6.2, "#FDECEE", S.CORAL, lw=1.0, rad=0.8)
        ax.text(85.75, 27.6, "From scratch  (overfits)", ha="center", va="center",
                fontsize=7.5, fontweight="bold", color=S.CORAL)

        ax.text(74.0, 17.5, "Final epoch: 78.7% vs 73.8%  |  Pretraining acts as regularizer",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 3: Attention Routing vs Honest Limit (bottom-left panel)
    # ------------------------------------------------------------------
    if stage >= 3:
        _box(ax, 1.5, 13.5, 45.5, 41.5, "#FDECEE", S.CORAL, lw=1.2, rad=1.5)
        ax.text(24.25, 51.2, "3. Honest Limit: Attention != Explanation",
                ha="center", va="center", fontsize=9.4, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Last-token attention highlight on our exact review
        ax.text(24.25, 44.5, 'Last-token attention on "Not a bad book":',
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=S.INK)
        tok_ws = [("Not", 0.42, "#FAD7A0"), ("a", 0.08, S.PAPER), ("bad", 0.36, "#F8C471"), ("book", 0.14, S.WASH)]
        for idx, (tok, wv, bg) in enumerate(tok_ws):
            tx = 4.5 + idx * 10.2
            _box(ax, tx, 34.5, 9.0, 7.2, bg, S.AMBER if wv > 0.3 else S.GREY_L, lw=1.0, rad=0.7)
            ax.text(tx + 4.5, 38.1, f'"{tok}"', ha="center", va="center",
                    fontsize=8.2, fontweight="bold", color=S.INK)

        # Two crisp bullet takeaways (key terms, not prose)
        ax.text(4.0, 27.0, "- Shows information routing, NOT causal proof of decision",
                ha="left", va="center", fontsize=7.9, fontweight="bold", color=S.INK)
        ax.text(4.0, 21.0, f"- Softmax rows sum to 1 -> <sos> absorbs up to {int(HEAD_STATS_SOS*100)}% (no-op sink)",
                ha="left", va="center", fontsize=7.9, fontweight="bold", color=S.CORAL)
        ax.text(4.0, 15.8, "- Final layer mixes values through FFN + residual paths",
                ha="left", va="center", fontsize=7.8, color=S.GREY)

    # ------------------------------------------------------------------
    # STAGE 4: Final Takeaway Banner
    # ------------------------------------------------------------------
    if stage >= 4:
        _box(ax, 1.5, 1.2, 97.0, 8.8, "#E8F6F3", S.TEAL, lw=1.3, rad=1.2)
        ax.text(50.0, 5.6,
                "Takeaway:  Self-supervised syntax + direct attention = fast, regularized transfer on small labeled data",
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)

    S.save_fig(fig, f"s06_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 06")
