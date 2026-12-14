"""Slide 5 — Assembling the Transformer Block and Full LM (Spotlight Focus Wheel).

4 zoomed focus layers (s05_1..s05_4) with top/bottom faded wheel previews and a left
progress rail so every active concept gets full readability at Slide 2-4 font sizes:
  s05_1: Entry Pipeline (SentencePiece spm BPE V=50,001 -> Embed*sqrt(d) + PE ONCE)
  s05_2: Zoom INSIDE one TransformerBlock (Post-Norm: Causal MHA + LayerNorm + ReLU FFN)
  s05_3: Stacking (L=4 TransformerStack) & Shifted Next-Token Pretraining (Lab 6 Cell 41)
  s05_4: Pretrained LM Ready -> Two Open Questions launching Slide 6
"""
from __future__ import annotations

import math
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

import style as S

FIGURE_KEYS = ("s05_1", "s05_2", "s05_3", "s05_4")

STEPS_PT = [25, 50, 75, 100, 125, 150]
LOSS_PT = [9.88, 8.50, 7.75, 7.53, 7.35, 7.32]
UNIFORM_LOSS = math.log(50001)  # 10.8198

PURPLE = "#7C52A5"


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.2, alpha=1.0, ls="-", zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, alpha=alpha, linestyle=ls, zorder=zorder,
    ))


def _arrow(ax, x0, y0, x1, y1, color=S.GREY, lw=1.6):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.65,head_width=0.38",
                                color=color, lw=lw), zorder=5)


def _wheel_rail(ax, active: int, total: int = 4) -> None:
    """Subtle vertical progress rail on the far left showing wheel position."""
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
    """Faded previous-step card clipped at the top edge (wheel scrolled up)."""
    _rbox(ax, 5.5, 89.5, 92.8, 12.0, "#F6F8FA", S.GREY_L, lw=0.9, rad=1.0, alpha=0.65, ls="--", zorder=2)
    ax.text(51.9, 94.6, f"▲  PREVIOUS:   {label}",
            ha="center", va="center", fontsize=9.2, fontweight="bold",
            color=S.GREY_L, zorder=3)


def _next_peek(ax, label: str) -> None:
    """Faded next-step card clipped at the bottom edge (wheel about to scroll in)."""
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
    # STAGE 1: Entry Pipeline (SentencePiece spm BPE -> Embed*sqrt(d) + PE)
    # ==================================================================
    if stage == 1:
        _rbox(ax, 5.5, 14.5, 92.8, 82.0, S.PAPER, S.BLUE, lw=1.6, rad=1.5)
        ax.text(8.0, 91.5, "STEP 1 / 4  ·  ENTRY PIPELINE (APPLIED ONCE BEFORE BLOCKS)",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Three big horizontal flow cards
        # Card A: SentencePiece (spm) BPE
        _rbox(ax, 8.0, 42.0, 26.2, 43.0, "#EEF4FB", S.BLUE, lw=1.2, rad=1.2)
        ax.text(21.1, 79.5, "1. SentencePiece (spm)", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.BLUE_D)
        ax.text(21.1, 72.8, "BPE subword vocabulary", ha="center", va="center",
                fontsize=9.2, color=S.GREY)
        ax.text(21.1, 65.5, r"$V = 50\,001$ tokens", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.INK)
        ax.text(21.1, 56.5, '"<sos> Not a bad book"', ha="center", va="center",
                fontsize=9.6, fontweight="bold", color=S.BLUE_D)
        ax.text(21.1, 48.0, r"$\mathrm{src} \in \mathbb{N}^{1 \times 5}$  (<sos>=0, <pad>=1)",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

        _arrow(ax, 34.8, 63.5, 38.6, 63.5, S.BLUE)

        # Card B: Scaled Embedding
        _rbox(ax, 39.2, 42.0, 26.2, 43.0, "#F3EEFA", PURPLE, lw=1.2, rad=1.2)
        ax.text(52.3, 79.5, "2. Scaled Embedding", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=PURPLE)
        ax.text(52.3, 71.0, r"$E = \mathrm{Embed}(\mathrm{src})\sqrt{d}$",
                ha="center", va="center", fontsize=11.5, color=S.INK)
        ax.text(52.3, 61.5, r"Shape: $(1, 5) \longrightarrow (1, 5, 200)$",
                ha="center", va="center", fontsize=9.6, fontweight="bold", color=PURPLE)
        ax.text(52.3, 53.0, "self.encoder(src) * sqrt(d)", ha="center", va="center",
                fontsize=8.6, fontfamily="monospace", color=S.GREY)
        ax.text(52.3, 46.5, r"Balances variance: $0.0033 \rightarrow 0.67$",
                ha="center", va="center", fontsize=8.9, color=S.GREY)

        _arrow(ax, 66.0, 63.5, 69.8, 63.5, S.TEAL)

        # Card C: Positional Encoding
        _rbox(ax, 70.4, 42.0, 25.4, 43.0, "#EDF8F6", S.TEAL, lw=1.2, rad=1.2)
        ax.text(83.1, 79.5, "3. Positional Encoding", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.TEAL)
        ax.text(83.1, 70.5, r"$X^{(0)} = \mathrm{Dropout}(E + \mathrm{PE}_{0:T})$",
                ha="center", va="center", fontsize=10.6, color=S.INK)
        ax.text(83.1, 61.5, r"Shape: $(1, 5, 200)$",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=S.TEAL)
        ax.text(83.1, 53.0, "self.pos_encoder(x)", ha="center", va="center",
                fontsize=8.8, fontfamily="monospace", color=S.GREY)
        ax.text(83.1, 46.5, r"PE variance $= 0.50$ (matches $E$)",
                ha="center", va="center", fontsize=8.9, color=S.GREY)

        # Bottom highlight inside Step 1 card
        _rbox(ax, 8.0, 18.5, 87.8, 17.0, "#EDF8F6", S.TEAL, lw=1.1, rad=1.0)
        ax.text(51.9, 29.8,
                r"Key Architectural Rule:  $\mathrm{PE}$ is injected ONCE here before the blocks, never inside them.",
                ha="center", va="center", fontsize=10.4, fontweight="bold", color=S.TEAL)
        ax.text(51.9, 22.8,
                r"Every token row $x_p^{(0)} \in \mathbb{R}^{200}$ now carries both its static meaning and its position $p \in \{0, 1, 2, 3, 4\}$.",
                ha="center", va="center", fontsize=9.6, color=S.INK)

        _next_peek(ax, "2. Inside One TransformerBlock  (Causal MHA + LayerNorm + ReLU FFN, Lab 6 Cell 24)")

    # ==================================================================
    # STAGE 2: Zoom INSIDE One TransformerBlock (Post-Norm, Lab 6 Cell 24)
    # ==================================================================
    elif stage == 2:
        _prev_peek(ax, '1. Entry Pipeline:  SentencePiece BPE "<sos> Not a bad book"  →  X^(0) ∈ R^(1×5×200)')

        _rbox(ax, 5.5, 14.2, 92.8, 72.0, S.PAPER, S.BLUE_D, lw=1.6, rad=1.5)
        ax.text(8.0, 81.8, "STEP 2 / 4  ·  INSIDE ONE TRANSFORMER BLOCK (POST-NORM, LAB 6 CELL 24)",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Sub-layer 1 card (large & crystal clear)
        _rbox(ax, 8.0, 52.8, 87.8, 24.5, "#EEF4FB", S.BLUE, lw=1.2, rad=1.1)
        ax.text(10.2, 73.2, "SUB-LAYER 1  ·  Mix across tokens (Causal Multi-Head Attention)",
                ha="left", va="center", fontsize=9.8, fontweight="bold", color=S.BLUE_D)
        ax.text(51.9, 65.4,
                r"$H = \mathrm{LayerNorm}_1\!\left(X + \mathrm{Dropout}_1(\mathrm{MHA}_{\mathrm{causal}}(X))\right) \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=11.4, color=S.INK)
        ax.text(51.9, 57.2,
                "Code: h = self.norm1(x + self.dropout1(self.self_attn(x, mask)))   |   Why: +X keeps identity & gradients; LayerNorm stabilizes each token",
                ha="center", va="center", fontsize=8.8, color=S.GREY, fontweight="bold")

        _arrow(ax, 51.9, 52.3, 51.9, 48.2, PURPLE)

        # Sub-layer 2 card (large & crystal clear)
        _rbox(ax, 8.0, 23.0, 87.8, 24.6, "#F3EEFA", PURPLE, lw=1.2, rad=1.1)
        ax.text(10.2, 43.5, "SUB-LAYER 2  ·  Refine each token independently (Position-wise FFN)",
                ha="left", va="center", fontsize=9.8, fontweight="bold", color=PURPLE)
        ax.text(51.9, 35.6,
                r"$Y = \mathrm{LayerNorm}_2\!\left(H + \mathrm{Dropout}_2(\mathrm{ReLU}(H W_1^\top + b_1)\, W_2^\top + b_2)\right) \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=11.0, color=S.INK)
        ax.text(51.9, 27.4,
                r"Code: self.linear2(self.dropout(F.relu(self.linear1(h))))   |   Why: only non-linearity ($d_{\mathrm{ff}} = d = 200$) — lets 'bad' digest 'Not'",
                ha="center", va="center", fontsize=8.8, color=S.GREY, fontweight="bold")

        # Footer strip inside Step 2 card
        ax.text(51.9, 17.6,
                r"Output $Y \in \mathbb{R}^{1 \times 5 \times 200}$ (Shape Invariance)   ·   Verified PyTorch parity: $4.77 \times 10^{-7}$ (block), $5.96 \times 10^{-7}$ (stack)",
                ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.TEAL)

        _next_peek(ax, "3. 4-Layer TransformerStack & Shifted Next-Token Pretraining  (loss 10.82 → 7.32)")

    # ==================================================================
    # STAGE 3: Stacking (L=4) & Shifted Next-Token Pretraining (Cell 41)
    # ==================================================================
    elif stage == 3:
        _prev_peek(ax, "2. TransformerBlock:  Causal MHA + LayerNorm + ReLU FFN  →  Y ∈ R^(1×5×200)  (parity 4.77×10⁻⁷)")

        _rbox(ax, 5.5, 14.2, 92.8, 72.0, S.PAPER, S.AMBER, lw=1.6, rad=1.5)
        ax.text(8.0, 81.8, "STEP 3 / 4  ·  STACKING (L = 4) & SHIFTED NEXT-TOKEN PRETRAINING",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.AMBER, fontfamily=S.HEAD)

        # Left side: Stack + Shifted LM Objective
        _rbox(ax, 8.0, 48.0, 41.5, 29.5, "#FEF6EA", S.AMBER, lw=1.1, rad=1.1)
        ax.text(28.75, 73.0, "TransformerStack (4 identical blocks)", ha="center", va="center",
                fontsize=10.2, fontweight="bold", color=S.INK)
        ax.text(28.75, 65.5,
                r"$X^{(0)} \rightarrow B_1 \rightarrow B_2 \rightarrow B_3 \rightarrow B_4 = Y^{(4)} \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=9.8, color=S.INK)
        ax.text(28.75, 58.0,
                r"$h = 2$ heads, $d = 200$, $1.01\mathrm{M}$ stack parameters",
                ha="center", va="center", fontsize=9.4, color=S.GREY)
        ax.text(28.75, 51.8,
                r"LM Head: $\mathrm{Linear}(200, 50\,001) \rightarrow (1, 5, 50\,001)$",
                ha="center", va="center", fontsize=9.4, fontweight="bold", color=S.AMBER)

        _rbox(ax, 8.0, 18.0, 41.5, 26.5, "#EEF4FB", S.BLUE, lw=1.1, rad=1.1)
        ax.text(28.75, 40.2, "Shifted Next-Token Objective (Cross-Entropy)", ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=S.BLUE_D)
        ax.text(28.75, 33.0, '"<sos>"  →  "Not"        |        "<sos> Not"  →  "a"',
                ha="center", va="center", fontsize=9.3, fontweight="bold", color=S.INK)
        ax.text(28.75, 26.5, '"... Not a"  →  "bad"    |    "... a bad"  →  "book"',
                ha="center", va="center", fontsize=9.3, fontweight="bold", color=S.INK)
        ax.text(28.75, 20.8, "Self-supervised: every word is a label for the previous context",
                ha="center", va="center", fontsize=8.6, color=S.GREY)

        # Right side: Large crisp pretraining loss curve (Lab 6 Cell 41)
        ax_loss = fig.add_axes([0.565, 0.245, 0.390, 0.515])
        ax_loss.axhline(UNIFORM_LOSS, color=S.GREY, ls=":", lw=1.5,
                        label=r"Uniform guess: $\ln(50\,001) = 10.82$")
        ax_loss.plot(STEPS_PT, LOSS_PT, color=S.BLUE, lw=2.6, marker="o",
                     markersize=6.5, label="Lab 6 pretraining loss (150 steps, 3 s)")
        ax_loss.annotate("7.32 at step 150\n(12h pretrained checkpoint\nloaded for experiments)",
                         xy=(150, 7.32), xytext=(82, 8.85),
                         fontsize=8.6, fontweight="bold", color=S.BLUE_D,
                         arrowprops=dict(arrowstyle="->", color=S.BLUE_D, lw=1.4))
        ax_loss.set_xlim(18, 158)
        ax_loss.set_ylim(6.7, 11.45)
        ax_loss.set_xticks(STEPS_PT)
        ax_loss.set_yticks([7, 8, 9, 10, 11])
        ax_loss.set_xlabel("Training step (Lab 6 Cell 41, batch size 16)",
                           fontsize=9.0, fontweight="bold", color=S.GREY)
        ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=9.2, fontweight="bold", color=S.GREY)
        ax_loss.tick_params(labelsize=8.8, colors=S.GREY)
        ax_loss.grid(color=S.GREY_P, lw=0.8)
        ax_loss.spines["top"].set_visible(False)
        ax_loss.spines["right"].set_visible(False)
        ax_loss.spines["left"].set_color(S.GREY_L)
        ax_loss.spines["bottom"].set_color(S.GREY_L)
        ax_loss.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                       fontsize=8.3, loc="lower left")

        _next_peek(ax, "4. Pretrained LM Ready  →  Two Open Questions for Slide 6 (Sentiment & KV Cache)")

    # ==================================================================
    # STAGE 4: Pretrained LM Ready -> Two Open Questions (Slide 6 Bridge)
    # ==================================================================
    else:
        _prev_peek(ax, "3. 4-Layer LM Pretrained:  loss 10.82 → 7.32  (12-hour checkpoint loaded)")

        _rbox(ax, 5.5, 10.0, 92.8, 76.2, S.PAPER, S.CORAL, lw=1.6, rad=1.5)
        ax.text(8.0, 81.2, "STEP 4 / 4  ·  PRETRAINED LM READY — TWO QUESTIONS FOR SLIDE 6",
                ha="left", va="center", fontsize=10.4, fontweight="bold",
                color=S.CORAL, fontfamily=S.HEAD)

        # Question 1 Card
        _rbox(ax, 8.2, 20.0, 42.2, 54.0, "#EEF4FB", S.BLUE, lw=1.3, rad=1.3)
        ax.text(29.3, 68.0, "QUESTION (1)", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.BLUE_D)
        ax.text(29.3, 59.0, "Transfer Learning & Honesty", ha="center", va="center",
                fontsize=12.0, fontweight="bold", color=S.INK)
        ax.text(29.3, 46.5,
                'How do we adapt this 50,001-word LM\nto classify sentiment ("Not a bad book")?',
                ha="center", va="center", fontsize=10.4, color=S.INK)
        ax.text(29.3, 33.0,
                "Which token do we read under causal masking,\nand can we trust its attention maps?",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=S.BLUE_D)
        ax.text(29.3, 24.0, "→ Answered on Slide 6 (Left: Cells 51, 59, 62)",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

        # Question 2 Card
        _rbox(ax, 53.4, 20.0, 42.2, 54.0, "#EDF8F6", S.TEAL, lw=1.3, rad=1.3)
        ax.text(74.5, 68.0, "QUESTION (2)", ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=S.TEAL)
        ax.text(74.5, 59.0, "Autoregressive Generation Speed", ha="center", va="center",
                fontsize=12.0, fontweight="bold", color=S.INK)
        ax.text(74.5, 46.5,
                r"Why does naive generation scale as $O(n^2)$" + "\nas we generate token by token?",
                ha="center", va="center", fontsize=10.4, color=S.INK)
        ax.text(74.5, 33.0,
                r"How does KV Caching cut it to $O(n)$" + "\nwith bit-for-bit identical output text?",
                ha="center", va="center", fontsize=9.8, fontweight="bold", color=S.TEAL)
        ax.text(74.5, 24.0, "→ Answered on Slide 6 (Right: Cells 64, 68)",
                ha="center", va="center", fontsize=9.0, color=S.GREY)

    S.save_fig(fig, f"s05_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 05")
