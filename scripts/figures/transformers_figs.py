"""Annex figures for the Transformers lab talk (Q&A backup only).

Three static, information-dense figures support the question phase. Each is
drawn on the same 9.16 x 4.02 in canvas at 200 DPI (axis 0..100) and saved
through ``style.save_fig``. They carry no title of their own: the deck draws the
slide head above them, so each figure is a clean, generous list.

Palette: BLUE = mechanism, CORAL = limit / caution, AMBER = insight.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import (AMBER, BLUE, BLUE_P, CORAL, GREY, GREY_L, INK,
                   PAPER, save_fig)  # noqa: E402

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


def txt(a, x, y, t, fs=11, c=INK, bold=False, ha="left"):
    a.text(x, y, t, ha=ha, va="center", fontsize=fs, color=c,
           fontweight="bold" if bold else "normal")


def ar(a, x1, y1, x2, y2, c=GREY_L, lw=1.1):
    a.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                mutation_scale=10, color=c, linewidth=lw,
                                shrinkA=0, shrinkB=0))


def a01_formulas():
    """Six core equations, kept ready for a mechanism question."""
    f, a = cv()
    rows = [
        (88, "01", r"$\mathrm{Attention}(Q,K,V)=\mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$", BLUE),
        (73, "02", r"$\mathrm{MultiHead}(X)=\mathrm{Concat}(\mathrm{head}_1,\ldots,\mathrm{head}_h)\,W^{O}\quad(4d^2\ \mathrm{params})$", BLUE),
        (58, "03", r"$\mathrm{FFN}(x)=f(xW_1+b_1)W_2+b_2\;,\quad d_{ff}=2\ldots8\,d$", BLUE),
        (43, "04", r"$h=\mathrm{LayerNorm}(x+\mathrm{MHA}(x))\;,\quad y=\mathrm{LayerNorm}(h+\mathrm{FFN}(h))$", BLUE),
        (28, "05", r"$\mathrm{PE}_{pos,2i}=\sin\!\left(\frac{pos}{10000^{2i/d}}\right),\ \mathrm{PE}_{pos,2i+1}=\cos\!\left(\frac{pos}{10000^{2i/d}}\right)$", BLUE),
        (13, "06", r"$\mathrm{LoRA}:\ \Delta W=BA,\ y=W_0x+(BA)x,\ \mathrm{rank}\ r\ll d$", AMBER),
    ]
    for y, num, eq, col in rows:
        txt(a, 5, y, num, fs=11, c=col, bold=True)
        txt(a, 14, y, eq, fs=12, c=INK)
    save_fig(f, "a01_formulas")


def a02_shapes():
    """Full shape walk for B=2, T=4, d=8, h=2, d_head=4."""
    f, a = cv()
    rows = [
        (94, "1",  "Input token ids",          "(2, 4)",           BLUE,  ""),
        (86, "2",  "Embed + positional enc.",  "(2, 4, 8)",        BLUE,  ""),
        (78, "3",  "Q, K, V projections",      "(2, 4, 8) each",   BLUE,  ""),
        (70, "4",  "Split into h = 2 heads",   "(2, 2, 4, 4)",     BLUE,  "d_head = 8/2 = 4"),
        (62, "5",  "Scores  Q Kᵀ",             "(2, 2, 4, 4)",     CORAL, "O(T²) cost"),
        (54, "6",  "Attention weights",        "(2, 2, 4, 4)",     BLUE,  ""),
        (46, "7",  "Context  W · V",           "(2, 2, 4, 4)",     BLUE,  ""),
        (38, "8",  "Merge heads",              "(2, 4, 8)",        BLUE,  ""),
        (30, "9",  "Output projection Wᴼ",     "(2, 4, 8)",        BLUE,  ""),
        (22, "10", "FFN (up then down)",       "(2,4,16)→(2,4,8)", BLUE,  ""),
        (14, "11", "Block output = input",     "(2, 4, 8)",        AMBER, "blocks stack"),
        (6,  "12", "Task head: LM / classifier", "(2,4,V) / (2,2)", BLUE, ""),
    ]
    for y, num, stage, shape, col, note in rows:
        txt(a, 4, y, num, fs=10, c=col, bold=True)
        txt(a, 9, y, stage, fs=10.5, c=INK)
        ar(a, 41, y, 47, y, GREY_L, 1.0)
        txt(a, 49, y, shape, fs=11, c=col, bold=True)
        if note:
            txt(a, 74, y, note, fs=10, c=GREY)
    save_fig(f, "a02_shapes")


def a03_numbers():
    """Verified lab and quiz numbers, kept for the Q&A phase."""
    f, a = cv()
    lines = [
        (90, "Vocabulary & initial loss", "50,001 tokens   ·   ln(50,001) ≈ 10.8", BLUE,  "", False),
        (75, "150-step loss",             "9.88 → 7.32",                          BLUE,  "", False),
        (63, "",                          "CAUTION: 9.88 is the step-25 reading, not step 0", CORAL, "", True),
        (49, "Head statistics",           "prev token 0.64, <sos> up to 0.84",     BLUE,  "", False),
        (34, "KV cache, 400 tokens",      "3.99 s → 0.79 s",                      AMBER, "5x faster", False),
        (19, "MHA params, d=512 h=8",     "4d² = 1,048,576",                      BLUE,  "", False),
        (5,  "Top-p 0.7 sampling",        "{w1, w2}",                             BLUE,  "from 0.5, 0.3, 0.15, 0.05", False),
    ]
    for y, lab, val, col, note, is_caution in lines:
        if is_caution:
            txt(a, 8, y, val, fs=10, c=col)
        else:
            txt(a, 5, y, lab, fs=10.5, c=GREY)
            txt(a, 48, y, val, fs=12, c=col, bold=True)
            if note:
                txt(a, 74, y, note, fs=10, c=GREY)
    save_fig(f, "a03_numbers")


def render():
    a01_formulas()
    a02_shapes()
    a03_numbers()
    print(f"Rendered {len(FIGURE_KEYS)} figures")


if __name__ == "__main__":
    render()
