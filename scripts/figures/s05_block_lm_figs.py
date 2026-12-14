"""Slide 5 — Full Model Architecture & Training Objectives (Spotlight Focus Wheel).

3 zoomed modeling layers (s05_1..s05_3) — pure architecture, shapes, code, and exact
loss math (zero experimental plots here; all experiments live on Slide 6):
  s05_1: Entry Pipeline (SentencePiece spm BPE V=50,001 -> Embed*sqrt(d) + PE ONCE)
  s05_2: Inside One TransformerBlock (Post-Norm: Causal MHA + LayerNorm + ReLU FFN) & 4-Layer Stack
  s05_3: Two Output Heads & Exact Training Losses (Self-Supervised LM vs Supervised Classification)
"""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse

import style as S

FIGURE_KEYS = ("s05_1", "s05_2", "s05_3")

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


def _wheel_rail(ax, active: int) -> None:
    """3-step vertical progress rail with true geometric circles."""
    ys = [72, 50, 28]
    aspect = 12.6 / 5.75
    ax.plot([2.2, 2.2], [ys[-1], ys[0]], color=S.GREY_P, lw=2.2, zorder=1)
    for idx, y in enumerate(ys, start=1):
        if idx == active:
            rx = 1.35
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect,
                                 facecolor=S.BLUE, edgecolor=S.BLUE_D, lw=1.2, zorder=4))
            ax.text(2.2, y, str(idx), ha="center", va="center",
                    fontsize=9.5, fontweight="bold", color=S.PAPER, zorder=5)
        elif idx < active:
            rx = 1.0
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect,
                                 facecolor=S.TEAL, edgecolor="none", alpha=0.55, zorder=3))
            ax.text(2.2, y, str(idx), ha="center", va="center",
                    fontsize=8.0, fontweight="bold", color=S.PAPER, zorder=4)
        else:
            rx = 1.0
            ax.add_patch(Ellipse((2.2, y), 2 * rx, 2 * rx * aspect,
                                 facecolor=S.PAPER, edgecolor=S.GREY_L, lw=1.1, zorder=3))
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
    # STAGE 1: Entry Pipeline (SentencePiece spm BPE -> Embed*sqrt(d) + PE)
    # ==================================================================
    if stage == 1:
        _rbox(ax, 5.5, 14.5, 92.8, 82.0, S.PAPER, S.BLUE, lw=1.6, rad=1.5)
        ax.text(8.0, 91.5, "STEP 1 / 3  ·  ENTRY PIPELINE (APPLIED ONCE BEFORE BLOCKS)",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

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

        # Bottom architectural rule
        _rbox(ax, 8.0, 18.5, 87.8, 17.0, "#EDF8F6", S.TEAL, lw=1.1, rad=1.0)
        ax.text(51.9, 29.8,
                r"Key Architectural Rule:  $\mathrm{PE}$ is injected ONCE here before the blocks, never inside them.",
                ha="center", va="center", fontsize=10.4, fontweight="bold", color=S.TEAL)
        ax.text(51.9, 22.8,
                r"Every token row $x_p^{(0)} \in \mathbb{R}^{200}$ now carries both its static meaning and its position $p \in \{0, 1, 2, 3, 4\}$.",
                ha="center", va="center", fontsize=9.6, color=S.INK)

        _next_peek(ax, "2. Inside One TransformerBlock & 4-Layer TransformerStack  (Post-Norm, Lab 6 Cell 24)")

    # ==================================================================
    # STAGE 2: Inside One TransformerBlock & 4-Layer Stacking
    # ==================================================================
    elif stage == 2:
        _prev_peek(ax, '1. Entry Pipeline:  SentencePiece BPE "<sos> Not a bad book"  →  X^(0) ∈ R^(1×5×200)')

        _rbox(ax, 5.5, 14.2, 92.8, 72.0, S.PAPER, S.BLUE_D, lw=1.6, rad=1.5)
        ax.text(8.0, 81.8, "STEP 2 / 3  ·  TRANSFORMER BLOCK (POST-NORM) & 4-LAYER STACKING",
                ha="left", va="center", fontsize=10.2, fontweight="bold",
                color=S.BLUE_D, fontfamily=S.HEAD)

        # Sub-layer 1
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

        # Sub-layer 2
        _rbox(ax, 8.0, 23.0, 87.8, 24.6, "#F3EEFA", PURPLE, lw=1.2, rad=1.1)
        ax.text(10.2, 43.5, "SUB-LAYER 2  ·  Refine each token independently (Position-wise FFN)",
                ha="left", va="center", fontsize=9.8, fontweight="bold", color=PURPLE)
        ax.text(51.9, 35.6,
                r"$Y = \mathrm{LayerNorm}_2\!\left(H + \mathrm{Dropout}_2(\mathrm{ReLU}(H W_1^\top + b_1)\, W_2^\top + b_2)\right) \in \mathbb{R}^{1 \times 5 \times 200}$",
                ha="center", va="center", fontsize=11.0, color=S.INK)
        ax.text(51.9, 27.4,
                r"Code: self.linear2(self.dropout(F.relu(self.linear1(h))))   |   Why: only non-linearity ($d_{\mathrm{ff}} = d = 200$) — lets 'bad' digest 'Not'",
                ha="center", va="center", fontsize=8.8, color=S.GREY, fontweight="bold")

        # Stacking & parity strip
        ax.text(51.9, 17.6,
                r"Stacking ($L=4, h=2, d=200$):  $X^{(0)} \rightarrow B_1 \rightarrow \dots \rightarrow B_4 = Y^{(4)} \in \mathbb{R}^{1 \times 5 \times 200}$   |   $1.01\mathrm{M}$ params · PyTorch parity $4.77 \times 10^{-7}$",
                ha="center", va="center", fontsize=9.2, fontweight="bold", color=S.TEAL)

        _next_peek(ax, "3. Two Output Heads & Exact Training Losses  (Self-Supervised LM & Supervised Sentiment)")

    # ==================================================================
    # STAGE 3: Two Output Heads & Exact Mathematical Training Losses
    # ==================================================================
    else:
        _prev_peek(ax, "2. TransformerBlock & 4-Layer Stack:  X^(0) → Y^(4) ∈ R^(1×5×200)  (1.01M params, parity 4.77×10⁻⁷)")

        _rbox(ax, 5.5, 10.0, 92.8, 76.2, S.PAPER, S.AMBER, lw=1.6, rad=1.5)
        ax.text(8.0, 81.2, "STEP 3 / 3  ·  TWO OUTPUT HEADS & EXACT TRAINING LOSSES (FROM SAME BASE Y^(4))",
                ha="left", va="center", fontsize=10.1, fontweight="bold",
                color=S.AMBER, fontfamily=S.HEAD)

        # LEFT CARD: (A) Self-Supervised Next-Token Language Modeling
        _rbox(ax, 8.0, 15.0, 42.4, 61.0, "#FEF6EA", S.AMBER, lw=1.3, rad=1.2)
        ax.text(29.2, 71.2, "(A) NEXT-TOKEN LM  ·  SELF-SUPERVISED", ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=S.AMBER)
        ax.text(29.2, 62.8,
                r"LM Head:  $Z = Y^{(4)} W_{\mathrm{LM}}^\top + b_{\mathrm{LM}} \in \mathbb{R}^{B \times T \times V}$",
                ha="center", va="center", fontsize=10.2, color=S.INK)
        ax.text(29.2, 55.2,
                r"Shifted targets ($V = 50\,001$):  input $x_{0:T-2}$ predicts $x_{1:T-1}$",
                ha="center", va="center", fontsize=8.9, color=S.GREY)
        ax.text(29.2, 48.8,
                '"<sos>" → "Not"  |  "... Not" → "a"  |  "... a" → "bad"  |  "... bad" → "book"',
                ha="center", va="center", fontsize=8.3, fontweight="bold", color=S.INK)

        # Exact LM Cross-Entropy Loss Box
        _rbox(ax, 9.8, 25.0, 38.8, 19.0, S.PAPER, S.AMBER, lw=1.0, rad=0.9, zorder=3)
        ax.text(29.2, 37.8,
                r"$\mathcal{L}_{\mathrm{LM}} = -\frac{1}{T - 1}\sum_{t=0}^{T-2} \log\,\mathrm{softmax}(z_t)_{x_{t+1}}$",
                ha="center", va="center", fontsize=11.0, color=S.INK, zorder=4)
        ax.text(29.2, 28.4,
                r"Perplexity: $\mathrm{PPL} = e^{\mathcal{L}_{\mathrm{LM}}}$  (uniform guess: $\ln 50\,001 = 10.82$)",
                ha="center", va="center", fontsize=8.4, fontweight="bold", color=S.AMBER, zorder=4)

        ax.text(29.2, 19.2,
                "Learns French syntax & semantics from raw unlabelled text",
                ha="center", va="center", fontsize=8.7, fontweight="bold", color=S.GREY)

        # RIGHT CARD: (B) Supervised Sentiment Classification
        _rbox(ax, 53.2, 15.0, 42.6, 61.0, "#EEF4FB", S.BLUE, lw=1.3, rad=1.2)
        ax.text(74.5, 71.2, "(B) SENTIMENT CLASSIFIER  ·  SUPERVISED", ha="center", va="center",
                fontsize=9.8, fontweight="bold", color=S.BLUE_D)
        ax.text(74.5, 62.8,
                r"Read LAST token:  $y_{\mathrm{book}} = Y^{(4)}_{:,-1,:} \in \mathbb{R}^{B \times 200}$",
                ha="center", va="center", fontsize=10.2, color=S.INK)
        ax.text(74.5, 55.2,
                r"ClassificationHead:  $\hat{z} = y_{\mathrm{book}} W_{\mathrm{cls}}^\top + b_{\mathrm{cls}} \in \mathbb{R}^{B \times 2}$",
                ha="center", va="center", fontsize=9.8, color=S.INK)
        ax.text(74.5, 48.8,
                'Why last token? Causal mask ⇒ only "book" saw the full phrase',
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=S.BLUE_D)

        # Exact Classification Cross-Entropy Loss Box
        _rbox(ax, 55.0, 25.0, 39.0, 19.0, S.PAPER, S.BLUE, lw=1.0, rad=0.9, zorder=3)
        ax.text(74.5, 37.8,
                r"$\mathcal{L}_{\mathrm{cls}} = -\log\,\mathrm{softmax}(\hat{z})_{y_{\mathrm{true}}}, \quad y_{\mathrm{true}} \in \{0, 1\}$",
                ha="center", va="center", fontsize=10.8, color=S.INK, zorder=4)
        ax.text(74.5, 28.4,
                "Code: select_last_token(output, src)  →  nn.CrossEntropyLoss()",
                ha="center", va="center", fontsize=8.3, fontfamily="monospace", color=S.BLUE_D, zorder=4)

        ax.text(74.5, 19.2,
                "Two ways to train: From Scratch vs Pretrained Base (Slide 6)",
                ha="center", va="center", fontsize=8.7, fontweight="bold", color=S.TEAL)

    S.save_fig(fig, f"s05_{stage}")


def render() -> None:
    for stage in (1, 2, 3):
        _draw_layer(stage)


if __name__ == "__main__":
    render()
    print(f"OK: {len(FIGURE_KEYS)} layers built for slide 05")
