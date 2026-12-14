"""Slide 6 — Transfer Learning, Attention Traps, and KV Caching (Spotlight Focus Wheel).

4 zoomed focus layers (s06_1..s06_4) with top/bottom faded wheel previews and a left
progress rail, matching Slide 2-4 typography (10-12 pt, zero cramped labels):
  s06_1: Sentiment Transfer Learning (Head Swap + Last Token + Accuracy curve, Lab 6 Cell 59)
  s06_2: Honest Interpretability: <sos> Attention Sink (Cell 51) + Review 175 (Cell 62)
  s06_3: Generation Bottleneck O(n^2) & KV Cache Mechanics (attention_step, Lab 6 Cell 64)
  s06_4: Empirical 5.0x CPU Speedup (Lab 6 Cell 68) & End-to-End Lab 6 Payoff
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

import style as S

FIGURE_KEYS = ("s06_1", "s06_2", "s06_3", "s06_4")

EPOCHS = [1, 2, 3, 4, 5, 6]
ACC_PRE = [75.85, 77.25, 78.30, 78.90, 79.75, 78.65]
ACC_SCR = [61.45, 67.35, 69.35, 74.90, 71.60, 73.80]

GEN_LEN = [50, 100, 200, 400]
T_NAIVE = [0.18, 0.44, 1.26, 3.99]
T_CACHE = [0.10, 0.19, 0.38, 0.79]


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.2, alpha=1.0, ls="-", zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, linestyle=ls, zorder=zorder,
    ))


def _wheel_rail(ax, active: int) -> None:
    ys = [78, 59, 40, 21]
    aspect = 12.6 / 5.75
    ax.plot([2.2, 2.2], [ys[-1], ys[0]], color=S.GREY_P, lw=2.2, zorder=1)
    for idx, y in enumerate(ys, start=1):
        if idx == active:
            rx = 1.35
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect, facecolor=S.BLUE, edgecolor=S.BLUE_D, lw=1.2, zorder=4))
            ax.text(2.2, y, str(idx), ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=S.PAPER, zorder=5)
        elif idx < active:
            rx = 1.0
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect, facecolor=S.TEAL, edgecolor="none", alpha=0.55, zorder=3))
            ax.text(2.2, y, str(idx), ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=S.PAPER, zorder=4)
        else:
            rx = 1.0
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect, facecolor=S.PAPER, edgecolor=S.GREY_L, lw=1.1, zorder=3))
            ax.text(2.2, y, str(idx), ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=S.GREY_L, zorder=4)


def _prev_peek(ax, label: str) -> None:
    _rbox(ax, 5.5, 89.5, 92.8, 12.0, "#F6F8FA", S.GREY_L, lw=0.9, rad=1.0, alpha=0.65, ls="--", zorder=2)
    ax.text(51.9, 94.6, f"▲  PREVIOUS:   {label}",
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            color=S.GREY_L, zorder=3)


def _next_peek(ax, label: str) -> None:
    _rbox(ax, 5.5, -1.5, 92.8, 12.0, "#F6F8FA", S.GREY_L, lw=0.9, rad=1.0, alpha=0.65, ls="--", zorder=2)
    ax.text(51.9, 5.4, f"▼  NEXT:   {label}",
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            color=S.GREY_L, zorder=3)


def _draw_layer(stage: int) -> None:
    fig = plt.figure(figsize=(12.6, 5.75), dpi=220, facecolor=S.PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    _wheel_rail(ax, active=stage)

    # ==================================================================
    # STAGE 1: Sentiment Transfer Learning (Lab 6 Cell 59)
    # ==================================================================
    if stage == 1:
        _rbox(ax, 5.5, 14.5, 92.8, 82.0, S.PAPER, S.BLUE, lw=1.6, rad=1.5)
        ax.text(8.0, 91.5, "STEP 1 / 4  ·  SENTIMENT TRANSFER: HEAD SWAP & CAUSAL READOUT",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Left side: Head swap + causal readout intuition
        _rbox(ax, 8.0, 52.5, 41.0, 33.5, "#EEF4FB", S.BLUE, lw=1.2, rad=1.1)
        ax.text(28.5, 81.2, "Head Swap on Pretrained Base", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.BLUE_D)
        ax.text(28.5, 73.2,
                r"Keep 4-layer $\mathrm{self.base}$ (12h checkpoint)",
                ha="center", va="center", fontsize=9.8, color=S.INK)
        ax.text(28.5, 65.4,
                r"Swap $\mathrm{Linear}(200, 50\,001) \rightarrow \mathrm{Linear}(200, 2)$",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=S.BLUE_D)
        ax.text(28.5, 57.2,
                r"Read LAST token: $y_{\mathrm{book}} = Y^{(4)}_{:,-1,:} \in \mathbb{R}^{1 \times 200} \rightarrow (1, 2)$",
                ha="center", va="center", fontsize=9.3, color=S.INK)

        _rbox(ax, 8.0, 19.0, 41.0, 29.5, "#EDF8F6", S.TEAL, lw=1.2, rad=1.1)
        ax.text(28.5, 43.8, "Why Read Only the Last Token?", ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=S.TEAL)
        ax.text(28.5, 35.4,
                'Under causal masking, "book" is the ONLY\ntoken that saw "<sos> Not a bad book".',
                ha="center", va="center", fontsize=9.6, color=S.INK)
        ax.text(28.5, 24.4,
                "Result: +14.4 pts on Epoch 1 (75.9% vs 61.5%)\nPretraining encodes syntax & regularizes small data",
                ha="center", va="center", fontsize=9.1, fontweight="bold", color=S.TEAL)

        # Right side: Large crisp accuracy plot (Lab 6 Cell 59)
        ax_acc = fig.add_axes([0.560, 0.255, 0.398, 0.590])
        ax_acc.plot(EPOCHS, ACC_PRE, color=S.TEAL, lw=2.8, marker="o",
                    markersize=6.8, label="Pretrained LM (12h checkpoint)")
        ax_acc.plot(EPOCHS, ACC_SCR, color=S.CORAL, lw=2.4, ls="--", marker="s",
                    markersize=6.0, label="Trained from scratch")
        ax_acc.annotate("Epoch 1: 75.9%\n(+14.4 pts jump!)", xy=(1, 75.85), xytext=(1.5, 81.5),
                        fontsize=8.6, fontweight="bold", color=S.TEAL,
                        arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.4))
        ax_acc.annotate("Peak: 79.8%", xy=(5, 79.75), xytext=(3.85, 83.4),
                        fontsize=8.8, fontweight="bold", color=S.TEAL,
                        arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.4))
        ax_acc.annotate("Peak: 74.9%", xy=(4, 74.90), xytext=(4.35, 65.5),
                        fontsize=8.6, fontweight="bold", color=S.CORAL,
                        arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.4))
        ax_acc.set_xlim(0.7, 6.3)
        ax_acc.set_ylim(58, 86.5)
        ax_acc.set_xticks(EPOCHS)
        ax_acc.set_yticks([60, 65, 70, 75, 80, 85])
        ax_acc.set_xlabel("Fine-tuning Epoch (1,600 book reviews, lr = 1e-4)",
                          fontsize=9.0, fontweight="bold", color=S.GREY)
        ax_acc.set_ylabel("Validation Accuracy (%)", fontsize=9.2, fontweight="bold", color=S.GREY)
        ax_acc.tick_params(labelsize=8.8, colors=S.GREY)
        ax_acc.grid(color=S.GREY_P, lw=0.8)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_color(S.GREY_L)
        ax_acc.spines["bottom"].set_color(S.GREY_L)
        ax_acc.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                      fontsize=8.5, loc="lower right")

        _next_peek(ax, "2. Honest Interpretability:  <sos> Attention Sink (0.84) & Review 175 (Lab 6 Cells 51 & 62)")

    # ==================================================================
    # STAGE 2: Honest Interpretability (<sos> Sink + Review 175)
    # ==================================================================
    elif stage == 2:
        _prev_peek(ax, "1. Sentiment Transfer:  Pretrained 79.8% vs Scratch 74.9%  (+14.4 pts on Epoch 1)")

        _rbox(ax, 5.5, 14.2, 92.8, 72.0, S.PAPER, S.CORAL, lw=1.6, rad=1.5)
        ax.text(8.0, 81.8, "STEP 2 / 4  ·  HONESTY CHECK: ATTENTION MAPS & THE <sos> SINK TRAP",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Left side: Large crisp horizontal bar chart (Lab 6 Cell 51)
        ax_sink = fig.add_axes([0.165, 0.295, 0.340, 0.440])
        labels = ["L1H1 → prev token\n(local fluidity)", "L4H1 → <sos>\n(attention sink!)"]
        vals = [0.64, 0.84]
        colors = [S.BLUE, S.CORAL]
        bars = ax_sink.barh(labels, vals, height=0.50, color=colors, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax_sink.text(v + 0.025, bar.get_y() + bar.get_height() / 2,
                         f"{v:.2f}", va="center", ha="left",
                         fontsize=10.5, fontweight="bold", color=S.INK)
        ax_sink.set_xlim(0, 1.06)
        ax_sink.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax_sink.set_xlabel("Mean attention weight (Lab 6 Cell 51)",
                           fontsize=8.8, fontweight="bold", color=S.GREY)
        ax_sink.tick_params(axis="y", labelsize=9.2, colors=S.INK)
        ax_sink.tick_params(axis="x", labelsize=8.5, colors=S.GREY)
        ax_sink.grid(axis="x", color=S.GREY_P, lw=0.8)
        ax_sink.set_axisbelow(True)
        ax_sink.spines["top"].set_visible(False)
        ax_sink.spines["right"].set_visible(False)
        ax_sink.spines["left"].set_color(S.GREY_L)
        ax_sink.spines["bottom"].set_color(S.GREY_L)

        # Right side top: Real qualitative Review 175 from Lab 6 Cell 62
        _rbox(ax, 53.5, 48.0, 42.2, 29.0, "#FEF6EA", S.AMBER, lw=1.2, rad=1.1)
        ax.text(74.6, 72.5, "Qualitative Inspection (Lab 6 Cell 62)", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=S.AMBER)
        ax.text(74.6, 63.8,
                'Review 175 (true: negative): "...est le moins réussi,\n...Très décevant."  →  Pretrained p(pos) = 0.00',
                ha="center", va="center", fontsize=9.3, color=S.INK)
        ax.text(74.6, 53.0,
                "To highlight sentiment words, Cell 62 must strip <sos>:\nweights = weights[1:] / weights[1:].max()",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.GREY)

        # Right side bottom: Core scientific takeaway
        _rbox(ax, 53.5, 18.5, 42.2, 26.0, "#FDF2F3", S.CORAL, lw=1.2, rad=1.1)
        ax.text(74.6, 39.2, "Why does <sos> absorb 84% of weight?", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=S.CORAL)
        ax.text(74.6, 31.2,
                r"Softmax rows must sum to $1$ $\Rightarrow$ idle deep heads" + "\ndump unused probability onto neutral <sos>.",
                ha="center", va="center", fontsize=9.3, color=S.INK)
        ax.text(74.6, 22.4,
                "Takeaway: attention shows ROUTING, not causal proof!",
                ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.CORAL)

        _next_peek(ax, "3. Fast Generation:  Why Decoding Is O(n²) & How KV Caching Makes It O(n) (Cell 64)")

    # ==================================================================
    # STAGE 3: Generation Bottleneck O(n^2) & KV Cache Mechanics (Cell 64)
    # ==================================================================
    elif stage == 3:
        _prev_peek(ax, "2. Honesty Check:  L4H1 dumps 0.84 on <sos> (Cell 51) — strip <sos> on Review 175 (Cell 62)")

        _rbox(ax, 5.5, 14.2, 92.8, 72.0, S.PAPER, S.TEAL, lw=1.6, rad=1.5)
        ax.text(8.0, 81.8, r"STEP 3 / 4  ·  FAST GENERATION: KV CACHE MECHANICS ($O(n^2) \rightarrow O(n)$)",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)

        # Top card: The O(n^2) Bottleneck
        _rbox(ax, 8.0, 56.5, 87.8, 20.5, "#FDF2F3", S.CORAL, lw=1.2, rad=1.1)
        ax.text(10.2, 72.5, "THE BOTTLENECK  ·  Naive Autoregressive Decoding", ha="left", va="center",
                fontsize=9.8, fontweight="bold", color=S.CORAL)
        ax.text(51.9, 64.0,
                r"At each new token $t$, re-running the full prefix $1..t$ recomputes all past $K_{1..t-1}, V_{1..t-1}$ $\Rightarrow$ $O(n^2)$ total work.",
                ha="center", va="center", fontsize=10.0, color=S.INK)
        ax.text(51.9, 58.8,
                "Completely wasteful: because of causal masking, past keys and values NEVER change once computed!",
                ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.CORAL)

        # Bottom card: The KV Cache Fix (Lab 6 Cell 64 attention_step)
        _rbox(ax, 8.0, 18.0, 87.8, 35.0, "#EDF8F6", S.TEAL, lw=1.2, rad=1.1)
        ax.text(10.2, 48.6, "THE FIX  ·  Lab 6 attention_step(layer, x_new, cache)  (Cell 64)",
                ha="left", va="center", fontsize=9.8, fontweight="bold", color=S.TEAL)
        ax.text(51.9, 41.2,
                r"1. Project ONLY the newest token:  $x_{\mathrm{new}} \in \mathbb{R}^{1 \times 1 \times d} \longrightarrow q_t, k_t, v_t \in \mathbb{R}^{1 \times h \times 1 \times d_h}$",
                ha="center", va="center", fontsize=10.4, color=S.INK)
        ax.text(51.9, 32.5,
                r"2. Append to per-layer cache:  $K_{\mathrm{cache}} \leftarrow [K_{\mathrm{cache}},\, k_t] \in \mathbb{R}^{1 \times h \times t \times d_h}, \quad V_{\mathrm{cache}} \leftarrow [V_{\mathrm{cache}},\, v_t]$",
                ha="center", va="center", fontsize=10.4, color=S.INK)
        ax.text(51.9, 23.4,
                r"3. Attend with $q_t K_{\mathrm{cache}}^\top \in \mathbb{R}^{1 \times h \times 1 \times t}$  $\Rightarrow$  $O(n)$ per token, bit-for-bit identical logits!",
                ha="center", va="center", fontsize=10.4, fontweight="bold", color=S.TEAL)

        _next_peek(ax, "4. Empirical 5.0× CPU Speedup (Lab 6 Cell 68) & End-to-End Lab 6 Payoff")

    # ==================================================================
    # STAGE 4: Empirical 5.0x Speedup (Cell 68) & Lab 6 Payoff
    # ==================================================================
    else:
        _prev_peek(ax, "3. KV Cache Mechanics:  project only x_new → O(n) per token, bit-for-bit identical logits")

        _rbox(ax, 5.5, 10.0, 92.8, 76.2, S.PAPER, S.TEAL, lw=1.6, rad=1.5)
        ax.text(8.0, 81.2, "STEP 4 / 4  ·  EMPIRICAL 5.0× SPEEDUP (CELL 68) & LAB 6 PAYOFF",
                ha="left", va="center", fontsize=10.4, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)

        # Left side: Large crisp KV Cache speedup plot
        ax_kv = fig.add_axes([0.120, 0.215, 0.420, 0.525])
        ax_kv.plot(GEN_LEN, T_NAIVE, color=S.CORAL, lw=2.6, ls="--", marker="s",
                   markersize=6.5, label=r"Without cache $O(n^2)$")
        ax_kv.plot(GEN_LEN, T_CACHE, color=S.TEAL, lw=2.8, marker="o",
                   markersize=6.8, label=r"With KV cache $O(n)$")
        ax_kv.annotate("5.0× faster!\n3.99 s → 0.79 s\n(same text: True)",
                       xy=(400, 0.79), xytext=(258, 1.15),
                       fontsize=8.8, fontweight="bold", color=S.TEAL,
                       arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.5))
        ax_kv.set_xlim(30, 425)
        ax_kv.set_ylim(0, 4.45)
        ax_kv.set_xticks(GEN_LEN)
        ax_kv.set_yticks([0, 1, 2, 3, 4])
        ax_kv.set_xlabel("Generated tokens on CPU (Lab 6 Cell 68)",
                         fontsize=9.0, fontweight="bold", color=S.GREY)
        ax_kv.set_ylabel("Wall Time (s)", fontsize=9.2, fontweight="bold", color=S.GREY)
        ax_kv.tick_params(labelsize=8.8, colors=S.GREY)
        ax_kv.grid(color=S.GREY_P, lw=0.8)
        ax_kv.spines["top"].set_visible(False)
        ax_kv.spines["right"].set_visible(False)
        ax_kv.spines["left"].set_color(S.GREY_L)
        ax_kv.spines["bottom"].set_color(S.GREY_L)
        ax_kv.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                     fontsize=8.6, loc="upper left")

        # Right side: 3 clean payoff cards
        _rbox(ax, 57.5, 57.5, 38.2, 18.0, "#EEF4FB", S.BLUE, lw=1.1, rad=1.0)
        ax.text(76.6, 70.8, "1. Transfer Learning Payoff", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=S.BLUE_D)
        ax.text(76.6, 62.5, "+14.4 pts on Epoch 1 (75.9% vs 61.5%)\nPeak 79.8% vs 74.9% on 1,600 reviews",
                ha="center", va="center", fontsize=9.1, color=S.INK)

        _rbox(ax, 57.5, 36.2, 38.2, 18.0, "#FDF2F3", S.CORAL, lw=1.1, rad=1.0)
        ax.text(76.6, 49.5, "2. Honest Interpretability", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=S.CORAL)
        ax.text(76.6, 41.2, "L4H1 dumps 0.84 on neutral <sos>\nAttention = routing, not causal proof",
                ha="center", va="center", fontsize=9.1, color=S.INK)

        _rbox(ax, 57.5, 14.8, 38.2, 18.0, "#EDF8F6", S.TEAL, lw=1.1, rad=1.0)
        ax.text(76.6, 28.1, "3. Compute vs Memory Trade-Off", ha="center", va="center",
                fontsize=10.0, fontweight="bold", color=S.TEAL)
        ax.text(76.6, 19.8, "5.0× faster CPU decoding (same text)\nScale cost: 2 GiB cache (32L, fp16 — Annex 3)",
                ha="center", va="center", fontsize=9.1, color=S.INK)

    S.save_fig(fig, f"s06_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 06")
