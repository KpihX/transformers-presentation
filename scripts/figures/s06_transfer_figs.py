"""Slide 6 — Exploiting the LM: Transfer Learning & KV-Cached Decoding.

4 progressive layers (s06_1..s06_4) answering the 2 questions from Slide 5:
  s06_1: Question (1) Sentiment Transfer — Head Swap + Last-Token Readout + Accuracy curve (79.8% vs 74.9%)
  s06_2: Zoom/swap on Left — Honest Interpretability Trap: <sos> Attention Sink (L4H1 = 0.84, Lab 6 Cell 51)
  s06_3: Question (2) Fast Generation — O(n^2) flaw + KV Cache math & shapes (attention_step, Lab 6 Cell 64)
  s06_4: Empirical 5x CPU Speedup plot (Lab 6 Cell 68) + End-to-End Takeaway Banner
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import style as S

FIGURE_KEYS = ("s06_1", "s06_2", "s06_3", "s06_4")

# Exact Lab 6 Cell 59 validation accuracy (1,600 book reviews, 6 epochs, lr=1e-4)
EPOCHS = [1, 2, 3, 4, 5, 6]
ACC_PRE = [75.85, 77.25, 78.30, 78.90, 79.75, 78.65]
ACC_SCR = [61.45, 67.35, 69.35, 74.90, 71.60, 73.80]

# Exact Lab 6 Cell 68 CPU generation timings (prompt="Ce livre est")
GEN_LEN = [50, 100, 200, 400]
T_NAIVE = [0.18, 0.44, 1.26, 3.99]
T_CACHE = [0.10, 0.19, 0.38, 0.79]


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.1, zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))


def _draw_layer(stage: int) -> None:
    fig = plt.figure(figsize=(12.6, 5.75), dpi=220, facecolor=S.PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Vertical divider between (1) Transfer Learning and (2) KV Cache
    ax.plot([51.6, 51.6], [12.0, 96.8], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 1: Question (1) — Sentiment Head Swap + Accuracy Plot
    # ------------------------------------------------------------------
    ax.text(1.8, 95.6, "(1) SENTIMENT TRANSFER: HEAD SWAP & CAUSAL READOUT",
            ha="left", va="center", fontsize=8.4, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Top card: Head swap + select_last_token on "Not a bad book"
    _rbox(ax, 1.8, 69.2, 47.6, 22.8, "#EEF4FB", S.BLUE, lw=1.1, rad=1.1)
    ax.text(25.6, 88.6,
            r"Keep 4-layer pretrained $\mathrm{self.base}$  $\rightarrow$  swap head: $\mathrm{Linear}(200, 2)$",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.BLUE_D)
    ax.text(25.6, 82.0,
            r"Read LAST token 'book':  $y_{\mathrm{book}} = Y^{(4)}_{:,-1,:} \in \mathbb{R}^{1 \times 200} \longrightarrow (1, 2) \Rightarrow$ Positive",
            ha="center", va="center", fontsize=8.1, color=S.INK)
    ax.text(25.6, 75.8,
            "Why last token? Causal mask ⇒ only 'book' saw '<sos> Not a bad book'",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=S.GREY)
    ax.text(25.6, 71.2,
            "Lab 6 (1,600 reviews, 6 ep):  Pretrained 79.8% vs Scratch 74.9% (+14.4 pts Ep 1)",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=S.TEAL)

    if stage == 1:
        # Real matplotlib accuracy curve (Lab 6 Cell 59)
        ax_acc = fig.add_axes([0.072, 0.215, 0.405, 0.405])
        ax_acc.plot(EPOCHS, ACC_PRE, color=S.TEAL, lw=2.4, marker="o",
                    markersize=5.8, label="Pretrained LM (12h ckpt)")
        ax_acc.plot(EPOCHS, ACC_SCR, color=S.CORAL, lw=2.2, ls="--", marker="s",
                    markersize=5.2, label="Trained from scratch")
        ax_acc.annotate("Ep 1: 75.9%\n(+14.4 pts)", xy=(1, 75.85), xytext=(1.55, 81.2),
                        fontsize=7.6, fontweight="bold", color=S.TEAL,
                        arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.2))
        ax_acc.annotate("Peak: 79.8%", xy=(5, 79.75), xytext=(3.75, 82.8),
                        fontsize=7.8, fontweight="bold", color=S.TEAL,
                        arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.2))
        ax_acc.annotate("Peak: 74.9%", xy=(4, 74.90), xytext=(4.35, 65.5),
                        fontsize=7.6, fontweight="bold", color=S.CORAL,
                        arrowprops=dict(arrowstyle="->", color=S.CORAL, lw=1.2))
        ax_acc.set_xlim(0.7, 6.3)
        ax_acc.set_ylim(58, 86.5)
        ax_acc.set_xticks(EPOCHS)
        ax_acc.set_yticks([60, 65, 70, 75, 80, 85])
        ax_acc.set_xlabel("Fine-tuning Epoch (1,600 book reviews, lr = 1e-4)",
                          fontsize=7.9, fontweight="bold", color=S.GREY)
        ax_acc.set_ylabel("Validation Accuracy (%)", fontsize=8.0, fontweight="bold", color=S.GREY)
        ax_acc.tick_params(labelsize=7.8, colors=S.GREY)
        ax_acc.grid(color=S.GREY_P, lw=0.7)
        ax_acc.spines["top"].set_visible(False)
        ax_acc.spines["right"].set_visible(False)
        ax_acc.spines["left"].set_color(S.GREY_L)
        ax_acc.spines["bottom"].set_color(S.GREY_L)
        ax_acc.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                      fontsize=7.6, loc="lower right")
    else:
        # STAGE 2+: Zoom/swap lower-left -> Honest Interpretability Trap (<sos> sink)
        ax.text(1.8, 63.8, "HONESTY CHECK: THE <sos> ATTENTION SINK TRAP (Lab 6 Sec. 9)",
                ha="left", va="center", fontsize=8.0, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Horizontal bar chart of real Lab 6 pretrained head behaviors
        ax_sink = fig.add_axes([0.135, 0.382, 0.345, 0.215])
        labels = ["L1H1 → prev token\n(local fluidity)", "L4H1 → <sos>\n(attention sink!)"]
        vals = [0.64, 0.84]
        colors = [S.BLUE, S.CORAL]
        bars = ax_sink.barh(labels, vals, height=0.52, color=colors, edgecolor="none")
        for bar, v in zip(bars, vals):
            ax_sink.text(v + 0.025, bar.get_y() + bar.get_height() / 2,
                         f"{v:.2f}", va="center", ha="left",
                         fontsize=8.8, fontweight="bold", color=S.INK)
        ax_sink.set_xlim(0, 1.04)
        ax_sink.set_xticks([0.0, 0.25, 0.50, 0.75, 1.0])
        ax_sink.set_xlabel("Mean attention weight (Lab 6 Cell 51)",
                           fontsize=7.6, fontweight="bold", color=S.GREY)
        ax_sink.tick_params(axis="y", labelsize=7.9, colors=S.INK)
        ax_sink.tick_params(axis="x", labelsize=7.5, colors=S.GREY)
        ax_sink.grid(axis="x", color=S.GREY_P, lw=0.7)
        ax_sink.set_axisbelow(True)
        ax_sink.spines["top"].set_visible(False)
        ax_sink.spines["right"].set_visible(False)
        ax_sink.spines["left"].set_color(S.GREY_L)
        ax_sink.spines["bottom"].set_color(S.GREY_L)

        # Crisp takeaway card below bar chart (linking Cell 51 sink + Cell 62 review 175)
        _rbox(ax, 1.8, 12.6, 47.6, 15.8, "#FDF2F3", S.CORAL, lw=1.1, rad=1.0)
        ax.text(25.6, 25.0,
                r"Why? Softmax sums to $1$ $\Rightarrow$ idle deep heads dump mass on neutral <sos>",
                ha="center", va="center", fontsize=7.6, color=S.INK)
        ax.text(25.6, 20.1,
                "Cell 62 (Rev 175 'Très décevant', p_pos=0.00): strip <sos> (weights[1:]) to read words",
                ha="center", va="center", fontsize=7.3, fontweight="bold", color=S.GREY)
        ax.text(25.6, 15.4,
                "Takeaway: attention maps show ROUTING, not causal proof of prediction!",
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.CORAL)

    # ------------------------------------------------------------------
    # STAGE 3: Question (2) — O(n^2) Bottleneck & KV Cache Math/Shapes
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(53.8, 95.6, r"(2) FAST GENERATION: KV CACHE ($O(n^2) \rightarrow O(n)$)",
                ha="left", va="center", fontsize=8.4, fontweight="bold",
                color=S.TEAL, fontfamily=S.HEAD)

        # Flaw card
        _rbox(ax, 53.8, 80.5, 44.6, 11.5, "#FDF2F3", S.CORAL, lw=1.0, rad=1.0)
        ax.text(76.1, 88.6,
                r"Bottleneck: naive decoding recomputes all past $K, V$ at each token ($O(n^2)$)",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color=S.CORAL)
        ax.text(76.1, 83.4,
                "Wasteful: under causal masking, past keys & values NEVER change!",
                ha="center", va="center", fontsize=7.8, color=S.INK)

        # Fix card: exact math & shapes of attention_step (Lab 6 Cell 64)
        _rbox(ax, 53.8, 59.0, 44.6, 19.6, "#EDF8F6", S.TEAL, lw=1.1, rad=1.0)
        ax.text(76.1, 75.6,
                r"Fix (Lab 6 attention_step): project ONLY $x_{\mathrm{new}} \in \mathbb{R}^{1 \times 1 \times d} \rightarrow q_t, k_t, v_t$",
                ha="center", va="center", fontsize=7.9, fontweight="bold", color=S.TEAL)
        ax.text(76.1, 69.3,
                r"$K_{\mathrm{cache}} \leftarrow [K_{\mathrm{cache}},\, k_t] \in \mathbb{R}^{1 \times h \times t \times d_h}, \quad V_{\mathrm{cache}} \leftarrow [V_{\mathrm{cache}},\, v_t]$",
                ha="center", va="center", fontsize=8.4, color=S.INK)
        ax.text(76.1, 62.6,
                r"Scores: $q_t K_{\mathrm{cache}}^\top \in \mathbb{R}^{1 \times h \times 1 \times t}$   ($O(n)$ per token, exact same logits)",
                ha="center", va="center", fontsize=7.9, fontweight="bold", color=S.GREY)

    # ------------------------------------------------------------------
    # STAGE 4: Empirical KV Cache Speedup Plot + End-to-End Takeaway
    # ------------------------------------------------------------------
    if stage >= 4:
        ax_kv = fig.add_axes([0.585, 0.215, 0.390, 0.335])
        ax_kv.plot(GEN_LEN, T_NAIVE, color=S.CORAL, lw=2.3, ls="--", marker="s",
                   markersize=5.5, label=r"Without cache $O(n^2)$")
        ax_kv.plot(GEN_LEN, T_CACHE, color=S.TEAL, lw=2.4, marker="o",
                   markersize=5.8, label=r"With KV cache $O(n)$")
        ax_kv.annotate("5.0× faster!\n3.99 s → 0.79 s\n(same text: True)",
                       xy=(400, 0.79), xytext=(268, 1.05),
                       fontsize=7.6, fontweight="bold", color=S.TEAL,
                       arrowprops=dict(arrowstyle="->", color=S.TEAL, lw=1.3))
        ax_kv.set_xlim(30, 425)
        ax_kv.set_ylim(0, 4.45)
        ax_kv.set_xticks(GEN_LEN)
        ax_kv.set_yticks([0, 1, 2, 3, 4])
        ax_kv.set_xlabel("Generated tokens on CPU (Lab 6 Cell 68)",
                         fontsize=7.9, fontweight="bold", color=S.GREY)
        ax_kv.set_ylabel("Wall Time (s)", fontsize=8.0, fontweight="bold", color=S.GREY)
        ax_kv.tick_params(labelsize=7.8, colors=S.GREY)
        ax_kv.grid(color=S.GREY_P, lw=0.7)
        ax_kv.spines["top"].set_visible(False)
        ax_kv.spines["right"].set_visible(False)
        ax_kv.spines["left"].set_color(S.GREY_L)
        ax_kv.spines["bottom"].set_color(S.GREY_L)
        ax_kv.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                     fontsize=7.5, loc="upper left")

        # Bottom Full-Width Payoff Banner
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#EDF8F6", S.TEAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                "Lab 6 Payoff:  Pretraining wins (+14.4 pts Ep 1, 79.8% peak)  |  KV Cache speeds decoding 5x (memory trade-off: 2 GiB, Annex 3)",
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.TEAL)

    S.save_fig(fig, f"s06_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 06")
