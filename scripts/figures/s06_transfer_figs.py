"""Slide 6 (Publication Grade): Transfer Learning Payoff & Honest Limits.

Design principles:
  - Open editorial white canvas, 100% real LaTeX math, zero raw ASCII underscores.
  - Left top: clean Head Swap pipeline on "Not a bad book" -> select_last_token("book") -> POS.
  - Left bottom: Honest Limit card with visual token-attention strip + <sos> sink (84%).
  - Right: REAL matplotlib 6-epoch validation accuracy curve (Lab 6 Cell 59 verbatim)
    with shaded transfer gain (+14.4 pts Epoch 1, +4.9 pts peak).
"""

from __future__ import annotations

import sys
from pathlib import Path

from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as S  # noqa: E402
from example_data import ACC_PRETRAINED, ACC_SCRATCH, EPOCHS, HEAD_STATS_SOS  # noqa: E402

FIGURE_KEYS = ("s06_1", "s06_2", "s06_3", "s06_4")
CANVAS = (9.16, 4.02)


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
    ax.plot([47.8, 47.8], [12.5, 96.5], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 1: Head Swap & Last-Token Readout on "Not a bad book"
    # ------------------------------------------------------------------
    ax.text(1.8, 95.2, "1. HEAD SWAP ON \"Not a bad book\"", ha="left", va="center",
            fontsize=8.8, fontweight="bold", color=S.BLUE_D, fontfamily=S.HEAD)

    # Clean 3-stage pipeline with exact shapes
    _rbox(ax, 1.8, 70.5, 13.5, 18.0, "#EDF4FC", S.BLUE, lw=1.3, rad=1.2)
    ax.text(8.55, 79.5, "Pretrained\n4-Layer LM\n" + r"$(B, T, 200)$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=S.BLUE_D)

    ax.add_patch(FancyArrowPatch((15.8, 79.5), (18.8, 79.5),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.6, color=S.BLUE))

    _rbox(ax, 19.2, 70.5, 12.2, 18.0, "#FEF8EC", S.AMBER, lw=1.3, rad=1.2)
    ax.text(25.3, 79.5, 'Last token\n"book"\n' + r"$(B, 200)$", ha="center", va="center",
            fontsize=8.3, fontweight="bold", color=S.INK)

    ax.add_patch(FancyArrowPatch((31.9, 79.5), (34.9, 79.5),
                                 arrowstyle="-|>", mutation_scale=11, lw=1.6, color=S.TEAL))

    _rbox(ax, 35.3, 70.5, 10.6, 18.0, "#EDF8F6", S.TEAL, lw=1.5, rad=1.2)
    ax.text(40.6, 79.5, "Linear\n" + r"$(B, 2)$" + "\nPOS", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=S.TEAL)

    ax.text(23.8, 63.5, r"Swap LM head ($200 \to 50{,}001$) for $W_{\mathrm{clf}}^\top + b_{\mathrm{clf}}$ ($200 \to 2$)",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color=S.GREY)

    # ------------------------------------------------------------------
    # STAGE 2: Real Matplotlib 6-Epoch Validation Accuracy Plot (Lab 6 Cell 59)
    # ------------------------------------------------------------------
    if stage >= 2:
        ax.text(50.2, 95.2, "2. LAB 6 BENCHMARK: 1,600 FRENCH BOOK REVIEWS",
                ha="left", va="center", fontsize=8.8, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        ax_acc = fig.add_axes([0.555, 0.255, 0.420, 0.620])
        pre_pct = [a * 100 for a in ACC_PRETRAINED]
        scr_pct = [a * 100 for a in ACC_SCRATCH]

        ax_acc.plot(EPOCHS, pre_pct, color=S.BLUE, lw=2.6, marker="o", ms=6.5,
                    label="Pretrained backbone (fine-tuned)", zorder=4)
        ax_acc.plot(EPOCHS, scr_pct, color=S.CORAL, lw=2.3, marker="s", ms=6.0, ls="--",
                    label="From scratch (random init)", zorder=4)
        ax_acc.fill_between(EPOCHS, scr_pct, pre_pct, color=S.BLUE_P, alpha=0.35, zorder=2)

        # Epoch 1 transfer jump annotation
        ax_acc.annotate("", xy=(1, pre_pct[0] - 0.5), xytext=(1, scr_pct[0] + 0.5),
                        arrowprops=dict(arrowstyle="<->", color=S.TEAL, lw=1.6))
        ax_acc.text(1.16, 68.5, "+14.4 pts\nEpoch 1", ha="left", va="center",
                    fontsize=8.6, fontweight="bold", color=S.TEAL)

        # Clean point callouts (zero line overlap!)
        ax_acc.text(1.0, pre_pct[0] + 1.1, "75.9%", ha="center", va="bottom",
                    fontsize=8.8, fontweight="bold", color=S.BLUE_D)
        ax_acc.text(5.0, pre_pct[4] + 1.1, "Peak 79.8%", ha="center", va="bottom",
                    fontsize=9.0, fontweight="bold", color=S.BLUE_D)
        ax_acc.text(1.0, scr_pct[0] - 1.3, "61.5%", ha="center", va="top",
                    fontsize=8.8, fontweight="bold", color=S.CORAL)
        ax_acc.text(4.0, scr_pct[3] + 0.9, "Peak 74.9%", ha="center", va="bottom",
                    fontsize=8.6, fontweight="bold", color=S.CORAL)

        ax_acc.set_xlim(0.65, 6.35)
        ax_acc.set_ylim(57.5, 84.0)
        ax_acc.set_xticks(EPOCHS)
        ax_acc.set_xticklabels([f"Ep {e}" for e in EPOCHS], fontsize=9.0, fontweight="bold", color=S.INK)
        ax_acc.set_yticks([60, 65, 70, 75, 80])
        ax_acc.set_yticklabels(["60%", "65%", "70%", "75%", "80%"], fontsize=8.6, color=S.GREY)
        ax_acc.set_ylabel("Validation accuracy", fontsize=9.2, fontweight="bold", color=S.GREY)
        ax_acc.grid(color=S.GREY_P, lw=0.8, zorder=0)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_color(S.GREY_L)
        ax_acc.spines["bottom"].set_color(S.GREY_L)
        ax_acc.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                      fontsize=8.4, loc="lower right")

        ax.text(74.2, 14.5,
                r"Final epoch: $78.7\%$ vs $73.8\%$  |  Pretraining acts as regularizer",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 3: Honest Limit Card (Attention != Causal Explanation)
    # ------------------------------------------------------------------
    if stage >= 3:
        _rbox(ax, 1.8, 13.0, 44.1, 44.5, "#FDF2F3", S.CORAL, lw=1.2, rad=1.4)
        ax.text(23.85, 53.0, r"3. HONEST LIMIT: ATTENTION $\neq$ EXPLANATION",
                ha="center", va="center", fontsize=8.8, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Last-token attention highlight strip on our exact sentence
        ax.text(23.85, 45.8, 'Last-token attention on "Not a bad book":',
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.INK)
        tok_ws = [("Not", 0.42, "#FAD7A0"), ("a", 0.08, S.PAPER),
                  ("bad", 0.36, "#F8C471"), ("book", 0.14, S.WASH)]
        for idx, (tok, wv, bg) in enumerate(tok_ws):
            tx = 3.8 + idx * 10.2
            _rbox(ax, tx, 34.8, 9.2, 7.8, bg, S.AMBER if wv > 0.3 else S.GREY_L, lw=1.0, rad=0.8)
            ax.text(tx + 4.6, 38.7, f'"{tok}"', ha="center", va="center",
                    fontsize=9.0, fontweight="bold", color=S.INK)

        # Crisp key-term takeaways
        ax.text(3.8, 27.6, r"$\bullet$ Shows routing, NOT causal proof of decision",
                ha="left", va="center", fontsize=8.4, fontweight="bold", color=S.INK)
        ax.text(3.8, 21.4,
                rf"$\bullet$ Softmax sums to 1 $\Rightarrow$ $\langle\mathrm{{sos}}\rangle$ absorbs {int(HEAD_STATS_SOS*100)}% (no-op)",
                ha="left", va="center", fontsize=8.3, fontweight="bold", color=S.CORAL)
        ax.text(3.8, 15.8, r"$\bullet$ Deep FFN + residuals mix values across layers",
                ha="left", va="center", fontsize=8.2, color=S.GREY)

    # ------------------------------------------------------------------
    # STAGE 4: Final Takeaway Banner
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#EDF8F6", S.TEAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r"Takeaway:  Direct attention + self-supervised pretraining $\Rightarrow$ fast, regularized transfer",
                ha="center", va="center", fontsize=9.6, fontweight="bold", color=S.TEAL)

    S.save_fig(fig, f"s06_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 06")
