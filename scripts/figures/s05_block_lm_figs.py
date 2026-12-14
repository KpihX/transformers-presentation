"""Slide 5 — Assembling the Transformer Block & Pretraining the LM.

4 progressive layers (s05_1..s05_4) on "Not a bad book":
  s05_1: Entry pipeline (SentencePiece BPE V=50,001 -> Embed*sqrt(d) + PE ONCE before blocks)
  s05_2: Zoom inside ONE TransformerBlock (exact Post-Norm math, PyTorch names, shapes, WHY)
  s05_3: Zoom out -> 4-layer TransformerStack + Next-Token Pretraining curve (Lab 6 Cell 41)
  s05_4: Cliffhanger banner posing the 2 questions answered on Slide 6 (Transfer & KV Cache)
"""
from __future__ import annotations

import math
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import style as S

FIGURE_KEYS = ("s05_1", "s05_2", "s05_3", "s05_4")

# Exact Lab 6 Cell 41 pretraining loss curve (150 steps on tiny subset, 3 s)
STEPS_PT = [25, 50, 75, 100, 125, 150]
LOSS_PT = [9.88, 8.50, 7.75, 7.53, 7.35, 7.32]
UNIFORM_LOSS = math.log(50001)  # 10.8198


def _rbox(ax, x, y, w, h, fc, ec, lw=1.2, rad=1.1, zorder=2):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.35,rounding_size={rad}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    ))


def _arrow(ax, x0, y0, x1, y1, color=S.GREY, lw=1.35):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32",
                                color=color, lw=lw), zorder=5)


def _draw_layer(stage: int) -> None:
    fig = plt.figure(figsize=(12.6, 5.75), dpi=220, facecolor=S.PAPER)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # Subtle vertical divider between Left (Entry + Block Zoom) and Right (Stack + Pretraining)
    ax.plot([51.6, 51.6], [12.0, 96.8], color=S.GREY_P, lw=1.1)

    # ------------------------------------------------------------------
    # STAGE 1: Entry Pipeline (Tokenization + Embed*sqrt(d) + PE ONCE)
    # ------------------------------------------------------------------
    ax.text(1.8, 95.6, "1. ENTRY PIPELINE (APPLIED ONCE BEFORE BLOCKS)",
            ha="left", va="center", fontsize=8.6, fontweight="bold",
            color=S.BLUE_D, fontfamily=S.HEAD)

    # Box 1a: SentencePiece BPE Tokenization
    _rbox(ax, 1.8, 80.5, 47.6, 11.4, "#EEF4FB", S.BLUE, lw=1.1, rad=1.1)
    ax.text(25.6, 88.6,
            'SentencePiece (spm) BPE (V = 50,001):   "<sos> Not a bad book"',
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.BLUE_D)
    ax.text(25.6, 83.4,
            r"$\mathrm{src} \in \mathbb{N}^{1 \times 5}$   (<sos>=0, <pad>=1, <eos>=2, <oov>=3)",
            ha="center", va="center", fontsize=8.0, color=S.GREY)

    _arrow(ax, 25.6, 80.1, 25.6, 76.9, S.BLUE)

    # Box 1b: Embedding * sqrt(d) + Positional Encoding
    _rbox(ax, 1.8, 63.6, 47.6, 12.8, "#EDF8F6", S.TEAL, lw=1.1, rad=1.1)
    ax.text(25.6, 73.0,
            r"$X^{(0)} = \mathrm{Drop}\!\left(\mathrm{Embed}(\mathrm{src})\sqrt{d} + \mathrm{PE}_{0:T}\right) \in \mathbb{R}^{1 \times 5 \times 200}$",
            ha="center", va="center", fontsize=9.2, color=S.INK)
    ax.text(25.6, 66.8,
            "Code: self.pos_encoder(self.encoder(src) * sqrt(d))   |   PE added ONCE here",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 2: Zoom INSIDE ONE TransformerBlock (Lab 6 Cell 24)
    # ------------------------------------------------------------------
    if stage >= 2:
        _arrow(ax, 25.6, 63.2, 25.6, 59.5, S.TEAL)

        # Outer TransformerBlock frame
        _rbox(ax, 1.8, 12.2, 47.6, 46.8, "#F8FAFC", S.BLUE_D, lw=1.5, rad=1.3)
        ax.text(3.2, 56.3, "2. INSIDE ONE TRANSFORMER BLOCK (Post-Norm, Lab 6 Cell 24)",
                ha="left", va="center", fontsize=8.0, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Sub-layer 1: Causal MHA + Residual + LayerNorm 1
        _rbox(ax, 3.2, 37.6, 44.8, 15.6, "#EEF4FB", S.BLUE, lw=1.0, rad=0.9)
        ax.text(25.6, 49.9,
                r"Sub-layer 1 (Mix tokens):  $H = \mathrm{LN}_1\!\left(X + \mathrm{Drop}_1(\mathrm{MHA}(X))\right) \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=8.2, color=S.INK)
        ax.text(25.6, 44.6,
                "Code: h = self.norm1(x + self.dropout1(self.self_attn(x, mask)))",
                ha="center", va="center", fontsize=7.2, fontfamily="monospace", color=S.BLUE_D)
        ax.text(25.6, 40.0,
                "Why:  +X = gradient highway & keeps identity  |  LN = per-token mean 0, var 1",
                ha="center", va="center", fontsize=7.3, fontweight="bold", color=S.GREY)

        _arrow(ax, 25.6, 37.2, 25.6, 34.4, "#7C52A5")

        # Sub-layer 2: Position-wise FFN + Residual + LayerNorm 2
        _rbox(ax, 3.2, 18.6, 44.8, 15.4, "#F3EEFA", "#7C52A5", lw=1.0, rad=0.9)
        ax.text(25.6, 30.8,
                r"Sub-layer 2 (Refine token):  $Y = \mathrm{LN}_2\!\left(H + \mathrm{Drop}_2(\mathrm{ReLU}(H W_1^\top + b_1) W_2^\top + b_2)\right)$",
                ha="center", va="center", fontsize=7.9, color=S.INK)
        ax.text(25.6, 25.4,
                "Code: y = self.norm2(h + self.dropout2(self.linear2(drop(relu(self.linear1(h))))))",
                ha="center", va="center", fontsize=6.9, fontfamily="monospace", color="#7C52A5")
        ax.text(25.6, 20.9,
                r"Why:  only non-linearity ($d_{\mathrm{ff}} = d = 200$) $\rightarrow$ digests 'Not + bad' into positive",
                ha="center", va="center", fontsize=7.3, fontweight="bold", color=S.GREY)

        # Parity strip at bottom of block
        ax.text(25.6, 14.8,
                r"Output $Y \in \mathbb{R}^{1 \times 5 \times 200}$   |   PyTorch parity: $4.77 \times 10^{-7}$ (block), $5.96 \times 10^{-7}$ (stack)",
                ha="center", va="center", fontsize=7.6, fontweight="bold", color=S.TEAL)

    # ------------------------------------------------------------------
    # STAGE 3: Zoom OUT — 4-Layer Stack & Next-Token Pretraining
    # ------------------------------------------------------------------
    if stage >= 3:
        ax.text(53.8, 95.6, "3. STACKING (L = 4) & NEXT-TOKEN PRETRAINING",
                ha="left", va="center", fontsize=8.6, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Stack + LM head summary card
        _rbox(ax, 53.8, 63.6, 44.6, 28.3, "#FEF6EA", S.AMBER, lw=1.1, rad=1.1)
        ax.text(76.1, 88.6,
                r"TransformerStack:  $X^{(0)} \rightarrow B_1 \rightarrow B_2 \rightarrow B_3 \rightarrow B_4 = Y^{(4)} \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=S.INK)
        ax.text(76.1, 82.8,
                r"4 blocks ($h=2, d=200$, $1.01\mathrm{M}$ stack params)  $\rightarrow$  LM Head: $\mathrm{Linear}(200, 50\,001)$",
                ha="center", va="center", fontsize=7.9, color=S.GREY)

        # Shifted target example on "Not a bad book"
        _rbox(ax, 55.4, 65.4, 41.4, 13.6, S.PAPER, S.AMBER, lw=0.9, rad=0.8, zorder=3)
        ax.text(76.1, 75.4, "Shifted Next-Token Objective (Cross-Entropy at every position):",
                ha="center", va="center", fontsize=7.7, fontweight="bold", color=S.AMBER, zorder=4)
        ax.text(76.1, 69.3,
                '"<sos>" → "Not"   |   "... Not" → "a"   |   "... a" → "bad"   |   "... bad" → "book"',
                ha="center", va="center", fontsize=7.8, fontweight="bold", color=S.INK, zorder=4)

        # Real matplotlib pretraining loss curve (Lab 6 Cell 41)
        ax_loss = fig.add_axes([0.585, 0.215, 0.390, 0.355])
        ax_loss.axhline(UNIFORM_LOSS, color=S.GREY, ls=":", lw=1.3,
                        label=r"Uniform guess: $\ln(50\,001) = 10.82$")
        ax_loss.plot(STEPS_PT, LOSS_PT, color=S.BLUE, lw=2.3, marker="o",
                     markersize=5.5, label="Lab 6 pretraining loss (3 s)")
        ax_loss.annotate("7.32 (step 150)\n12h ckpt loaded next",
                         xy=(150, 7.32), xytext=(95, 8.85),
                         fontsize=7.8, fontweight="bold", color=S.BLUE_D,
                         arrowprops=dict(arrowstyle="->", color=S.BLUE_D, lw=1.2))
        ax_loss.set_xlim(18, 158)
        ax_loss.set_ylim(6.7, 11.45)
        ax_loss.set_xticks(STEPS_PT)
        ax_loss.set_yticks([7, 8, 9, 10, 11])
        ax_loss.set_xlabel("Training step (Lab 6 Cell 41, batch size 16)",
                           fontsize=8.0, fontweight="bold", color=S.GREY)
        ax_loss.set_ylabel("Cross-Entropy Loss", fontsize=8.2, fontweight="bold", color=S.GREY)
        ax_loss.tick_params(labelsize=7.8, colors=S.GREY)
        ax_loss.grid(color=S.GREY_P, lw=0.7)
        ax_loss.spines["top"].set_visible(False)
        ax_loss.spines["right"].set_visible(False)
        ax_loss.spines["left"].set_color(S.GREY_L)
        ax_loss.spines["bottom"].set_color(S.GREY_L)
        ax_loss.legend(frameon=True, facecolor=S.PAPER, edgecolor=S.GREY_P,
                       fontsize=7.5, loc="lower left")

    # ------------------------------------------------------------------
    # STAGE 4: Cliffhanger Banner (2 Questions -> Slide 6)
    # ------------------------------------------------------------------
    if stage >= 4:
        _rbox(ax, 1.8, 0.8, 96.6, 8.2, "#FDF2F3", S.CORAL, lw=1.2, rad=1.0)
        ax.text(50.1, 4.9,
                r"LM pretrained. Two questions:   (1) How to adapt it for Sentiment ('Not a bad book')?   |   (2) Why is generation $O(n^2)$ slow?",
                ha="center", va="center", fontsize=8.9, fontweight="bold", color=S.CORAL)

    S.save_fig(fig, f"s05_{stage}")


def render() -> None:
    for stage in (1, 2, 3, 4):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 05")
