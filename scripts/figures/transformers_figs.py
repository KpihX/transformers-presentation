"""Annex figures for the Transformers lab talk (Q&A backup only, 100% Lab-6-exact).

Three static, publication-grade figures support the question phase:
  - a01_formulas: Exact PyTorch/Lab 6 equations with transposes, biases, Dropout, and shapes
  - a02_shapes:   Full tensor walkthrough including fused W_QKV and Embed*sqrt(d)+PE
  - a03_numbers:  Verified Lab 6 measurements including 2 GiB KV cache memory calculation
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (AMBER, BLUE, CORAL, GREY, GREY_L, INK,
                   PAPER, TEAL, save_fig)  # noqa: E402

FIGURE_KEYS = (
    "a01_formulas",
    "a02_shapes",
    "a03_numbers",
)


def cv():
    f = plt.figure(figsize=(9.16, 4.02), facecolor=PAPER, dpi=200)
    a = f.add_axes([0, 0, 1, 1])
    a.set_xlim(0, 100)
    a.set_ylim(0, 100)
    a.axis("off")
    return f, a


def txt(a, x, y, t, fs=10.5, c=INK, bold=False, ha="left"):
    a.text(x, y, t, ha=ha, va="center", fontsize=fs, color=c,
           fontweight="bold" if bold else "normal")


def ar(a, x1, y1, x2, y2, c=GREY_L, lw=1.1):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=10, color=c, linewidth=lw,
                                shrinkA=0, shrinkB=0))


def a01_formulas():
    """Six exact Lab 6 equations with transposes, biases, Dropout, and shapes."""
    f, a = cv()
    rows = [
        (89, "01",
         r"$[Q \mid K \mid V] = X W_{QKV}^\top + b_{QKV} \in \mathbb{R}^{B \times T \times 3d},\;\; W_{QKV} \in \mathbb{R}^{3d \times d}$",
         BLUE),
        (74, "02",
         r"$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\dfrac{QK^\top}{\sqrt{d_k}} + M_{\mathrm{causal}}\right)V \in \mathbb{R}^{B \times h \times T \times d_v}\;\;(M_{ij}\in\{0,-\infty\})$",
         BLUE),
        (58, "03",
         r"$\mathrm{MHA}(X) = \mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h)\,W_O^\top + b_O \in \mathbb{R}^{B \times T \times d}\;\;(4d^2\!+\!4d\;\mathrm{params})$",
         BLUE),
        (43, "04",
         r"$\mathrm{FFN}(h) = \mathrm{Dropout}(\mathrm{ReLU}(h W_1^\top + b_1))\, W_2^\top + b_2\;\;(\mathrm{Lab\;6:}\; d_{\mathrm{ff}}=d=200)$",
         BLUE),
        (28, "05",
         r"$h = \mathrm{LN}_1(x + \mathrm{Drop}_1(\mathrm{MHA}(x))),\quad y = \mathrm{LN}_2(h + \mathrm{Drop}_2(\mathrm{FFN}(h)))$",
         TEAL),
        (13, "06",
         r"$X_{\mathrm{in}} = \mathrm{Embed}(\mathrm{src})\sqrt{d} + \mathrm{PE},\quad \mathrm{PE}_{p,2i}=\sin\!\left(\frac{p}{10000^{2i/d}}\right),\;\mathrm{PE}_{p,2i+1}=\cos\!\left(\frac{p}{10000^{2i/d}}\right)$",
         AMBER),
    ]
    for y, num, eq, col in rows:
        txt(a, 3.5, y, num, fs=10.5, c=col, bold=True)
        txt(a, 10.0, y, eq, fs=10.4, c=INK)
    save_fig(f, "a01_formulas")


def a02_shapes():
    """Full shape walk for B=2, T=4, d=8, h=2, d_head=4 (exact Lab 6 ops)."""
    f, a = cv()
    rows = [
        (94, "1",  "Input token ids (src)",               r"$(2, 4)$",                     BLUE,  r"$(B, T)$"),
        (86, "2",  r"$\mathrm{Embed}(\mathrm{src})\sqrt{d} + \mathrm{PE}$", r"$(2, 4, 8)$", BLUE,  r"$(B, T, d)$"),
        (78, "3",  r"Fused $X W_{QKV}^\top + b_{QKV}$",    r"$(2, 4, 24) \to 3\times(2, 4, 8)$", BLUE, r"$\mathtt{.chunk(3, dim=-1)}$"),
        (70, "4",  r"Split into $h=2$ heads",             r"$(2, 2, 4, 4)$",               BLUE,  r"$d_{\mathrm{head}} = d/h = 4$"),
        (62, "5",  r"Scores $S = QK^\top / \sqrt{d_k}$",  r"$(2, 2, 4, 4)$",               CORAL, r"$\mathcal{O}(T^2)$ cost"),
        (54, "6",  r"Causal weights $A = \mathrm{softmax}(S)$", r"$(2, 2, 4, 4)$",         BLUE,  r"upper triangle $= 0$"),
        (46, "7",  r"Context $Z = A \cdot V$",            r"$(2, 2, 4, 4)$",               BLUE,  r"weighted sum of $V$"),
        (38, "8",  "Merge heads (transpose + reshape)",   r"$(2, 4, 8)$",                  BLUE,  r"$\mathtt{reshape}$, not $\mathtt{view}$"),
        (30, "9",  r"Output projection $W_O^\top + b_O$", r"$(2, 4, 8)$",                  BLUE,  r"$W_O \in \mathbb{R}^{8\times 8}$"),
        (22, "10", r"FFN ($W_1^\top \to \mathrm{ReLU} \to W_2^\top$)", r"$(2, 4, 16) \to (2, 4, 8)$", BLUE, r"Lab 6 LM: $d_{\mathrm{ff}}=d=200$"),
        (14, "11", "Block output = input shape",          r"$(2, 4, 8)$",                  TEAL,  "stackable blocks"),
        (6,  "12", "LM head / Clf (select_last_token)",   r"$(2, 4, V)\;/\;(2, 2)$",       AMBER, r"last non-$\langle\mathrm{pad}\rangle$ token"),
    ]
    for y, num, stage, shape, col, note in rows:
        txt(a, 2.5, y, num, fs=9.5, c=col, bold=True)
        txt(a, 7.0, y, stage, fs=9.6, c=INK)
        ar(a, 42.5, y, 47.0, y, GREY_L, 1.0)
        txt(a, 48.5, y, shape, fs=9.8, c=col, bold=True)
        if note:
            txt(a, 75.5, y, note, fs=9.0, c=GREY)
    save_fig(f, "a02_shapes")


def a03_numbers():
    """Verified Lab 6 measurements, kept ready for Q&A."""
    f, a = cv()
    lines = [
        (90, "Vocabulary & random-init loss", r"$V = 50{,}001 \;\;|\;\; \ln(50{,}001) \approx 10.82$", BLUE, ""),
        (76, "Pretraining (150 steps, 3 s)",  r"$\mathrm{loss}:\; 9.88\;(\text{step }25) \to 7.32$",   BLUE, r"4 layers, $h=2, d=200$"),
        (62, "PyTorch parity checks",         r"Block: $4.77\times 10^{-7}$ | Stack: $5.96\times 10^{-7}$", TEAL, "exact weight match"),
        (48, "Head statistics (4 layers)",    r"L1H1 prev $= 0.64$  |  L4H1 $\langle\mathrm{sos}\rangle = 0.84$", BLUE, "no-op attention sink"),
        (34, "Fine-tuning (1,600 reviews)",   r"Ep 1: $75.9\%$ vs $61.5\%$ | Peak: $79.8\%$ vs $74.9\%$", TEAL, "6 epochs, lr $= 10^{-4}$"),
        (20, "KV Cache (400 tokens, CPU)",    r"$3.99\,\mathrm{s} \to 0.79\,\mathrm{s}$ ($5\times$ faster)", AMBER, r"$\mathcal{O}(n^2) \to \mathcal{O}(n)$"),
        (6,  "KV Cache memory (32L, d=4096)", r"$32 \times 2 \times 4096 \times 4096 \times 2\,\mathrm{B} = \mathbf{2\,\mathrm{GiB}}$", CORAL, "fp16, ctx 4,096"),
    ]
    for y, lab, val, col, note in lines:
        txt(a, 3.0, y, lab, fs=9.8, c=GREY, bold=True)
        txt(a, 34.0, y, val, fs=10.2, c=col, bold=True)
        if note:
            txt(a, 78.5, y, note, fs=9.0, c=GREY)
    save_fig(f, "a03_numbers")


def render():
    a01_formulas()
    a02_shapes()
    a03_numbers()
    print(f"Rendered {len(FIGURE_KEYS)} figures")


if __name__ == "__main__":
    render()
