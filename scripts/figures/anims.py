"""Real, process-driven looping MP4 animations for the Transformers deck.

Each movie draws a mechanism UNFOLDING in time (tokens appear, arrows grow,
cells fill, a mask sweeps, bars rise, curves are traced, blocks stack).  No
animation is a static image under a fade.  Canvas: 1280x720, 24 fps, PAPER
ground, palette imported from ``style.py``.  One representative poster PNG is
written next to every movie.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style import AMBER, ANIM, BLUE, CORAL, GREY, INK, PAPER, BLUE_P  # noqa: E402

W_IN, H_IN, DPI = 10.24, 5.76, 125  # 1280 x 720 exact
FPS = 24

# Exact order of the nine movie slides (02_problem .. 10_transfer).
MOVIE_KEYS = (
    "anim_chain_fade",
    "anim_qkv",
    "anim_attention",
    "anim_mask",
    "anim_scale",
    "anim_multihead",
    "anim_shapes",
    "anim_block",
    "anim_transfer",
)


# ---------------------------------------------------------------------------
# Small drawing helpers.  Everything is placed in normalised axes coordinates
# (0..1 in both directions) so nothing can wander off the canvas.
# ---------------------------------------------------------------------------
def step(p: float, a: float, b: float) -> float:
    """Smooth 0->1 ramp between a and b."""
    t = (p - a) / (b - a)
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def mix(c1: str, c2: str, t: float) -> str:
    a, b = c1.lstrip("#"), c2.lstrip("#")
    rgb = [int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t for i in (0, 2, 4)]
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb)


def new_canvas():
    fig = plt.figure(figsize=(W_IN, H_IN), dpi=DPI, facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def prep(ax) -> None:
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_facecolor(PAPER)
    ax.axis("off")


def box(ax, x, y, w, h, text, edge=BLUE, face=PAPER, fs=10.5, lw=1.8,
        alpha=1.0, tc=INK, rounded=True, z=3):
    if rounded:
        patch = FancyBboxPatch(
            (x - w / 2, y - h / 2), w, h,
            boxstyle="round,pad=0.004,rounding_size=0.010",
            linewidth=lw, edgecolor=edge, facecolor=face, alpha=alpha, zorder=z,
        )
    else:
        patch = Rectangle(
            (x - w / 2, y - h / 2), w, h,
            linewidth=lw, edgecolor=edge, facecolor=face, alpha=alpha, zorder=z,
        )
    ax.add_patch(patch)
    if text:
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                color=tc, fontweight="bold", alpha=alpha, zorder=z + 1)
    return patch


def arrow(ax, x1, y1, x2, y2, color=BLUE, lw=2.0, alpha=1.0, ms=13, z=5):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha,
                        shrinkA=0, shrinkB=0, mutation_scale=ms),
        zorder=z,
    )


def bezier_pts(p0, p1, p2, n=90):
    t = np.linspace(0.0, 1.0, n)
    a, b, c = np.array(p0, float), np.array(p1, float), np.array(p2, float)
    return ((1 - t) ** 2)[:, None] * a + (2 * (1 - t) * t)[:, None] * b + (t ** 2)[:, None] * c


def partial_curve(ax, pts, frac, color, lw=3.0, alpha=1.0, tip=True):
    k = max(2, int(round(frac * (len(pts) - 1))))
    ax.plot(pts[:k, 0], pts[:k, 1], color=color, lw=lw, alpha=alpha,
            solid_capstyle="round", zorder=6)
    if tip and k >= 3:
        ax.annotate(
            "", xy=pts[k - 1], xytext=pts[k - 3],
            arrowprops=dict(arrowstyle="-|>", color=color, lw=0.5, alpha=alpha,
                            shrinkA=0, shrinkB=0, mutation_scale=15),
            zorder=7,
        )


def chrome(ax, title, note, note_color=INK, note2=None):
    ax.text(0.5, 0.955, title, ha="center", va="top", fontsize=14.5,
            fontweight="bold", color=INK, zorder=10)
    ax.plot([0.04, 0.96], [0.915, 0.915], color=GREY, lw=1.0, alpha=0.45, zorder=1)
    if note:
        ax.text(0.5, 0.075 if note2 is None else 0.105, note, ha="center",
                va="bottom", fontsize=10.2, fontweight="bold", color=note_color, zorder=10)
    if note2:
        ax.text(0.5, 0.035, note2, ha="center", va="bottom", fontsize=9.2,
                color=GREY, zorder=10)


def render_frame(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def save_movie(name, frames, poster_idx):
    target = ANIM / f"{name}.mp4"
    with imageio.get_writer(
        target, fps=FPS, codec="libx264", quality=8,
        macro_block_size=1, pixelformat="yuv420p",
    ) as out:
        for frame in frames:
            out.append_data(frame)
    Image.fromarray(frames[poster_idx]).save(ANIM / f"{name}.png")
    print(f"  [MP4] {name}.mp4  {len(frames)} frames / {len(frames) / FPS:.2f}s  "
          f"poster frame {poster_idx}")


def render_anim(name, draw_fn, duration, poster_frac):
    fig, ax = new_canvas()
    n = int(round(duration * FPS))
    frames = []
    for i in range(n):
        p = i / (n - 1)
        ax.cla()
        prep(ax)
        draw_fn(ax, p)
        frames.append(render_frame(fig))
    plt.close(fig)
    save_movie(name, frames, min(n - 1, int(round(poster_frac * (n - 1)))))


# ===========================================================================
# 1. anim_chain_fade -- Act I: 16 tokens appear, a coral wave dies, a direct
#    amber arc connects "computer" to "crashed".
# ===========================================================================
TOKENS = [
    "The", "computer", "which", "I", "had", "just", "put", "into",
    "the", "machine", "room", "on", "the", "fifth", "floor", "crashed",
]


def _chain_fade(ax, p):
    xs = [0.072 + i * 0.856 / 15 for i in range(16)]
    y = 0.52

    # faint recurrent chain, drawn as tokens arrive
    for i in range(15):
        ap = step(p, 0.02 + 0.30 * i / 15, 0.07 + 0.30 * i / 15)
        if ap > 0:
            ax.plot([xs[i] + 0.026, xs[i + 1] - 0.026], [y, y],
                    color=GREY, lw=1.2, alpha=0.35 * ap, zorder=2)

    wave = step(p, 0.30, 0.63)
    wc = 1.0 + 14.0 * wave
    for i in range(15):
        d = (i + 1) - wc
        a = 0.95 * math.exp(-((d / 2.1) ** 2)) * step(p, 0.27, 0.33) * (1.0 - 0.85 * wave)
        if a > 0.03:
            ax.plot([xs[i] + 0.026, xs[i + 1] - 0.026], [y + 0.001, y + 0.001],
                    color=CORAL, lw=3.2, alpha=a, zorder=4)

    for i, tok in enumerate(TOKENS):
        a = step(p, 0.02 + 0.30 * i / 15, 0.06 + 0.30 * i / 15)
        if a <= 0:
            continue
        hl = max(0.0, math.exp(-(((i + 1 - wc) / 1.8) ** 2)) * wave)
        edge = mix(BLUE, CORAL, min(1.0, hl))
        box(ax, xs[i], y, 0.052, 0.068, tok, edge=edge, fs=7.3, lw=1.2,
            alpha=a, face=PAPER, z=3)

    arc = step(p, 0.60, 0.95)
    if arc > 0:
        pts = bezier_pts((xs[1], y + 0.038), ((xs[1] + xs[15]) / 2, 0.815),
                         (xs[15], y + 0.038))
        partial_curve(ax, pts, arc, AMBER, lw=3.2)
        if arc > 0.55:
            ax.text((xs[1] + xs[15]) / 2, 0.845, "direct access",
                    ha="center", va="bottom", fontsize=10.5,
                    color=AMBER, fontweight="bold", alpha=step(p, 0.72, 0.88))

    fade = 1.0 - step(p, 0.58, 0.70)
    if fade > 0:
        ax.text(0.5, 0.32, "16 hops: the gradient fades before it arrives",
                ha="center", fontsize=10.5, color=CORAL,
                fontweight="bold", alpha=fade)
    grow = step(p, 0.62, 0.78)
    if grow > 0:
        ax.text(0.5, 0.32, "A direct link remembers what the chain forgot",
                ha="center", fontsize=10.5, color=AMBER,
                fontweight="bold", alpha=grow)

    chrome(ax, "When the verb is 16 hops away, the chain forgets",
           "computer  ...  crashed", CORAL if p < 0.62 else AMBER)


# ===========================================================================
# 2. anim_qkv -- one token splits into three growing arrows (W_Q, W_K, W_V).
# ===========================================================================
def _qkv(ax, p):
    a = step(p, 0.0, 0.14)
    box(ax, 0.14, 0.50, 0.115, 0.105, "x", edge=BLUE, fs=15, lw=2.2, alpha=a,
        face=BLUE_P)

    roles = [
        (0.72, CORAL, "q  QUERY", r"$W^Q x$", 0.12),
        (0.50, BLUE, "k  KEY", r"$W^K x$", 0.17),
        (0.28, AMBER, "v  VALUE", r"$W^V x$", 0.22),
    ]
    for j, (yt, col, label, proj, t0) in enumerate(roles):
        f = step(p, 0.13 + t0, 0.70 + 0.03 * j)
        if f > 0:
            x2 = 0.14 + 0.058 + (0.665 - 0.198) * f
            y2 = 0.50 + (yt - 0.50) * f
            arrow(ax, 0.198, 0.50, x2, y2, color=col, lw=2.8, alpha=0.35 + 0.65 * f)
        ra = step(p, 0.58 + 0.04 * j, 0.72 + 0.04 * j)
        if ra > 0:
            xm = 0.44
            ym = 0.50 + (yt - 0.50) * 0.55 + (0.05 if j < 2 else -0.05)
            ax.text(xm, ym, proj, ha="center", va="center", fontsize=12.5,
                    color=col, fontweight="bold", alpha=ra, zorder=8)
        ba = step(p, 0.50 + 0.05 * j, 0.66 + 0.05 * j)
        if ba > 0:
            box(ax, 0.80, yt, 0.205, 0.095, label, edge=col, fs=11.0,
                lw=2.0, alpha=ba, face=PAPER)

    eq = step(p, 0.74, 0.90)
    if eq > 0:
        ax.text(0.5, 0.205, r"$q=W^Q x,\qquad k=W^K x,\qquad v=W^V x$",
                ha="center", fontsize=13.5, color=INK, alpha=eq)
    chrome(ax, "One token becomes three learned roles",
           "The model learns what to look for, offer, and pass on.", BLUE)


# ===========================================================================
# 3. anim_attention -- 4x4 grid fills cell by cell, one row softmaxes amber,
#    weighted value arrows converge into b_i.
# ===========================================================================
S = np.array([
    [0.30, 0.70, 0.20, 0.42],
    [0.52, 0.90, 0.32, 0.60],
    [0.22, 0.44, 0.80, 0.50],
    [0.62, 0.35, 0.55, 0.72],
])
ROW = 2
_gx = [0.125 + j * 0.088 for j in range(4)]
_gy = [0.628 - i * 0.088 for i in range(4)]
_e = np.exp(S[ROW] * 3.0 - (S[ROW] * 3.0).max())
_W = _e / _e.sum()


def _attention(ax, p):
    rh = step(p, 0.36, 0.52)
    for i in range(4):
        for j in range(4):
            k = i * 4 + j
            ap = step(p, 0.04 + k * 0.016, 0.085 + k * 0.016)
            if ap <= 0:
                continue
            amber = rh if i == ROW else 0.0
            fc = mix(BLUE, AMBER, amber)
            rect = Rectangle((_gx[j] - 0.035, _gy[i] - 0.037), 0.070, 0.074,
                             facecolor=fc, edgecolor=fc, lw=1.6,
                             alpha=ap * (0.12 + 0.55 * S[i, j]), zorder=2)
            ax.add_patch(rect)
            ax.text(_gx[j] - 0.035, _gy[i] - 0.037, f"{i},{j}",
                    fontsize=5.4, color=INK, alpha=ap * 0.55,
                    ha="left", va="bottom", zorder=3)
    if rh > 0:
        ax.text(0.26, 0.755, "row i  ->  softmax", ha="center", fontsize=10,
                color=AMBER, fontweight="bold", alpha=rh)

    va = step(p, 0.50, 0.64)
    for j in range(4):
        if va <= 0:
            continue
        box(ax, 0.665, _gy[j], 0.105, 0.062, rf"$v_{j+1}$",
            edge=BLUE, fs=10.5, lw=1.5, alpha=va, z=3)

    ba = step(p, 0.76, 0.90)
    if ba > 0:
        box(ax, 0.925, 0.494, 0.115, 0.10, r"$b_i$", edge=AMBER,
            fs=14, lw=2.3, alpha=ba, face=PAPER, z=5)

    for j in range(4):
        f = step(p, 0.55 + 0.03 * j, 0.85 + 0.02 * j)
        if f <= 0:
            continue
        x2 = 0.718 + (0.860 - 0.718) * f
        y2 = _gy[j] + (0.494 - _gy[j]) * f
        arrow(ax, 0.718, _gy[j], x2, y2, color=BLUE,
              lw=1.0 + 2.4 * _W[j], alpha=(0.30 + 0.70 * _W[j]) * f, ms=12)

    eq = step(p, 0.82, 0.94)
    if eq > 0:
        ax.text(0.5, 0.155, r"$b_i=\sum_j \mathrm{softmax}(s_{ij})\,v_j$",
                ha="center", fontsize=13.5, color=INK, alpha=eq)
    chrome(ax, "Score, then softmax, then a weighted sum",
           "A token's representation is the average of the tokens it attends to.", BLUE)


# ===========================================================================
# 4. anim_mask -- causal grid, forbidden upper-right cells crossed out by a
#    sweep, the lower triangle stays blue.
# ===========================================================================
_mx = [0.390 + j * 0.105 for j in range(4)]
_my = [0.625 - i * 0.105 for i in range(4)]
_FORBIDDEN = [(i, j) for i in range(4) for j in range(4) if j > i]


def _mask(ax, p):
    app = step(p, 0.0, 0.18)
    sweep = step(p, 0.14, 0.86)

    # moving sweep line across the upper-right triangle
    if 0.02 < sweep < 0.98:
        c = 1.47 - 0.55 * sweep
        ax.plot([c - 1.0, c], [1.0, c - 1.0], color=AMBER, lw=1.5,
                ls="--", alpha=0.45, zorder=1)

    for i in range(4):
        for j in range(4):
            allowed = j <= i
            glow = step(p, 0.82, 0.96) if allowed else 0.0
            fc = BLUE
            fa = 0.10 + 0.34 * glow if allowed else 0.05
            rect = Rectangle((_mx[j] - 0.042, _my[i] - 0.042), 0.084, 0.084,
                             facecolor=fc, edgecolor=fc, lw=1.7,
                             alpha=app * fa, zorder=2)
            ax.add_patch(rect)
            if allowed:
                ax.text(_mx[j], _my[i], "ok" if glow > 0.5 else "",
                        ha="center", va="center", fontsize=7.5,
                        color=BLUE, fontweight="bold", alpha=glow, zorder=3)

    for k, (i, j) in enumerate(_FORBIDDEN):
        f = step(p, 0.18 + k * 0.095, 0.28 + k * 0.095)
        if f <= 0:
            continue
        cx, cy = _mx[j], _my[i]
        d = 0.030 * f
        ax.plot([cx - d, cx + d], [cy - d, cy + d], color=GREY,
                lw=2.6, alpha=0.9, zorder=5)
        ax.plot([cx - d, cx + d], [cy + d, cy - d], color=GREY,
                lw=2.6, alpha=0.9, zorder=5)

    ax.text(0.566, 0.235, "key position j  ->", ha="center", fontsize=9.5,
            color=GREY, fontweight="bold", alpha=app)
    ax.text(0.315, 0.47, "query i", ha="center", va="center", rotation=90,
            fontsize=9.5, color=GREY, fontweight="bold", alpha=app)

    lab = step(p, 0.84, 0.95)
    if lab > 0:
        ax.text(0.5, 0.155, "position i may see only j <= i",
                ha="center", fontsize=11, color=BLUE,
                fontweight="bold", alpha=lab)
    chrome(ax, "The causal mask: no peeking forward",
           "Without it, a token could copy the very word it must predict.", CORAL)


# ===========================================================================
# 5. anim_scale -- coral std bars (2.02 / 7.94 / 22.80), softening softmax,
#    then /sqrt(d_k): bars return to ~1.0 in blue, curve widens 0.95 -> 0.32.
# ===========================================================================
_STDS = [2.02, 7.94, 22.80]
_DK = ["4", "64", "512"]
_BX = [0.150, 0.275, 0.400]
_WX = [0.620, 0.720, 0.820, 0.920]


def _peak_to_weights(peak):
    peak = min(max(peak, 0.2501), 0.98)
    L = math.log(3.0 * peak / (1.0 - peak))
    lg = np.array([0.0, 0.0, 0.0, L])
    e = np.exp(lg - lg.max())
    return e / e.sum()


def _scale(ax, p):
    g = step(p, 0.58, 0.80)  # scaling happened
    col = mix(CORAL, BLUE, g)
    for i, std in enumerate(_STDS):
        grow = step(p, 0.03 + 0.05 * i, 0.28 + 0.05 * i)
        h = (std * (1.0 - g) + 1.0 * g) * (0.58 / 24.0) * grow
        ax.add_patch(Rectangle((_BX[i] - 0.041, 0.20), 0.082, h,
                               facecolor=col, edgecolor=INK, lw=0.8,
                               alpha=0.92, zorder=3))
        ax.text(_BX[i], 0.165, rf"$d_k={_DK[i]}$", ha="center",
                fontsize=10, color=INK, fontweight="bold")
        if grow > 0.5:
            lbl = f"{std:.2f}" if g < 0.5 else "~1.0"
            ax.text(_BX[i], 0.20 + h + 0.022, lbl, ha="center",
                    fontsize=10.5, color=col, fontweight="bold", alpha=grow)

    if step(p, 0.56, 0.72) > 0:
        ax.text(0.275, 0.865, r"divide by $\sqrt{d_k}$", ha="center",
                fontsize=11, color=AMBER, fontweight="bold",
                alpha=step(p, 0.56, 0.72))

    if p < 0.30:
        peak = 0.25 + 0.20 * step(p, 0.05, 0.30)
    elif p < 0.55:
        peak = 0.45 + 0.50 * step(p, 0.30, 0.55)
    elif p < 0.80:
        peak = 0.95
    else:
        peak = 0.95 - 0.63 * step(p, 0.80, 0.97)
    w = _peak_to_weights(peak)
    xs = np.linspace(0, 3, 160)
    ys = np.interp(xs, np.arange(4), w)
    px = [_WX[0] + (_WX[3] - _WX[0]) * x / 3 for x in xs]
    py = [0.20 + 0.58 * y for y in ys]
    ccol = mix(CORAL, BLUE, g)
    ax.fill_between(px, 0.20, py, color=ccol, alpha=0.10, zorder=1)
    ax.plot(px, py, color=ccol, lw=3.0, zorder=4)
    for k in range(4):
        ax.plot([_WX[k]], [0.20 + 0.58 * w[k]], "o", color=ccol, ms=5.5, zorder=5)
        ax.text(_WX[k], 0.172, f"{k+1}", ha="center", fontsize=9, color=GREY)

    if 0.52 < p < 0.80:
        ax.text(0.77, 0.865, "max weight = 0.95", ha="center",
                fontsize=11, color=CORAL, fontweight="bold")
    if p > 0.84:
        ax.text(0.77, 0.865, "max weight = 0.32", ha="center",
                fontsize=11, color=BLUE, fontweight="bold",
                alpha=step(p, 0.84, 0.94))

    chrome(ax, "Why we divide the scores by sqrt(d_k)",
           "Unscaled scores explode and freeze the softmax; scaling keeps the gradient alive.",
           AMBER)


# ===========================================================================
# 6. anim_multihead -- x splits into h slices, heads pulse in parallel, merge
#    through W^O, and the 4d^2 badge appears.
# ===========================================================================
_HY = [0.680, 0.560, 0.440, 0.320]


def _multihead(ax, p):
    a = step(p, 0.0, 0.12)
    box(ax, 0.11, 0.50, 0.10, 0.09, "x", edge=BLUE, fs=13, lw=2.0,
        alpha=a, face=BLUE_P)
    for j in range(4):
        f = step(p, 0.05 + 0.04 * j, 0.28 + 0.03 * j)
        if f <= 0:
            continue
        arrow(ax, 0.16, 0.50, 0.16 + (0.285 - 0.16) * f,
              0.50 + (_HY[j] - 0.50) * f, color=BLUE, lw=1.8, alpha=0.85 * f, ms=11)
        box(ax, 0.315, _HY[j], 0.075, 0.048, rf"$x_{j+1}$",
            edge=BLUE, fs=8.5, lw=1.3, alpha=f)

    for j in range(4):
        t = 0.25 + 0.04 * j
        f = step(p, t, t + 0.16)
        if f <= 0:
            continue
        hc = 0.565
        arrow(ax, 0.353, _HY[j], hc - 0.070, _HY[j], color=BLUE, lw=1.6,
              alpha=0.8 * f, ms=11)
        ba = step(p, t + 0.04, t + 0.20)
        box(ax, hc, _HY[j], 0.135, 0.088, f"head {j+1}", edge=BLUE,
            fs=9.5, lw=1.6, alpha=ba)
        pulse = 0.010 + 0.005 * math.sin(2 * math.pi * (2.4 * p + 0.22 * j))
        ax.add_patch(Circle((hc + 0.049, _HY[j] + 0.026), max(0.004, pulse),
                            facecolor=AMBER, edgecolor="none", alpha=ba, zorder=7))

    f = step(p, 0.60, 0.82)
    if f > 0:
        for j in range(4):
            arrow(ax, 0.635, _HY[j], 0.635 + (0.745 - 0.635) * f,
                  0.50 + (_HY[j] - 0.50) * f, color=BLUE, lw=1.8, alpha=0.9 * f, ms=11)
    wo = step(p, 0.76, 0.88)
    if wo > 0:
        box(ax, 0.782, 0.50, 0.085, 0.075, r"$W^O$", edge=AMBER,
            fs=12, lw=2.0, alpha=wo, face=PAPER)
        arrow(ax, 0.825, 0.50, 0.865 + (0.905 - 0.865) * step(p, 0.86, 0.98),
              0.50, color=AMBER, lw=2.2, alpha=wo, ms=13)
        box(ax, 0.945, 0.50, 0.075, 0.075, "out", edge=BLUE,
            fs=9, lw=1.6, alpha=wo)

    badge = step(p, 0.88, 0.98)
    if badge > 0:
        ax.text(0.78, 0.19, r"$4d^2$", ha="center", fontsize=21,
                color=AMBER, fontweight="bold", alpha=badge)
        ax.text(0.78, 0.115, "one full head's cost", ha="center",
                fontsize=9.2, color=GREY, alpha=badge)

    chrome(ax, "Four heads in parallel, for the price of one",
           "Each head watches its own slice; W^O merges their findings.", BLUE)


# ===========================================================================
# 7. anim_shapes -- a token walks through five shape cards, each morphing;
#    first and last are highlighted as identical.
# ===========================================================================
_SHAPES = [r"$(B,\,T)$", r"$(B,\,T,\,d)$", r"$(B,\,h,\,T,\,d/h)$",
           r"$(B,\,h,\,T,\,T)$", r"$(B,\,T,\,d)$"]
_CX = [0.13, 0.32, 0.51, 0.70, 0.89]


def _mini_grid(ax, cx, base, idx, alpha):
    if idx == 0:
        for j in range(4):
            ax.add_patch(Rectangle((cx - 0.048 + j * 0.025, base),
                                   0.019, 0.015, fc=BLUE, ec="none", alpha=0.35 * alpha))
    elif idx in (1, 4):
        for d in range(3):
            for j in range(4):
                ax.add_patch(Rectangle((cx - 0.048 + j * 0.025, base + d * 0.013),
                                       0.019, 0.010, fc=BLUE, ec="none", alpha=0.28 * alpha))
    elif idx == 2:
        for h in range(2):
            for j in range(4):
                ax.add_patch(Rectangle((cx - 0.048 + j * 0.025, base + h * 0.019),
                                       0.019, 0.014, fc=BLUE, ec="none", alpha=0.34 * alpha))
    else:
        for i in range(4):
            for j in range(4):
                ax.add_patch(Rectangle((cx - 0.048 + j * 0.025, base + i * 0.011),
                                       0.019, 0.009, fc=BLUE, ec="none", alpha=0.22 * alpha))


def _shapes(ax, p):
    travel = step(p, 0.05, 0.85)
    tx = _CX[0] + (_CX[4] - _CX[0]) * travel

    for k in range(4):
        f = step(p, 0.05 + k * 0.16, 0.26 + k * 0.16)
        if f > 0:
            arrow(ax, _CX[k] + 0.082, 0.50, _CX[k] + 0.082 + 0.018 * f,
                  0.50, color=GREY, lw=1.4, alpha=0.55 * f, ms=10)

    same = step(p, 0.87, 0.97)
    for k, s in enumerate(_SHAPES):
        f = step(p, 0.05 + k * 0.16, 0.20 + k * 0.16)
        if f <= 0:
            continue
        edge = mix(BLUE, AMBER, same if k in (0, 4) else 0.0)
        box(ax, _CX[k], 0.52, 0.165, 0.185, s, edge=edge, fs=9.6,
            lw=1.8 + 1.2 * (same if k in (0, 4) else 0.0), alpha=f)
        _mini_grid(ax, _CX[k], 0.548, k, f)

    if travel < 0.995:
        ax.add_patch(Circle((tx, 0.735), 0.012, facecolor=AMBER,
                            edgecolor=INK, lw=0.6, zorder=8))
        ax.text(tx, 0.765, "token", ha="center", fontsize=8.5,
                color=AMBER, fontweight="bold")

    if same > 0:
        pts = bezier_pts((_CX[0], 0.422), (0.51, 0.255), (_CX[4], 0.422))
        partial_curve(ax, pts, same, AMBER, lw=2.6)
        ax.text(0.51, 0.275, "same shape, so blocks can stack",
                ha="center", va="bottom", fontsize=10.2,
                color=AMBER, fontweight="bold", alpha=same)

    chrome(ax, "The tensor keeps its shape, so blocks can stack",
           "Tiny example: 2 sentences, 4 words, width 8.",
           AMBER, note2="The score matrix is T x T: twice the words cost four times the compute.")


# ===========================================================================
# 8. anim_block -- block assembles bottom-up, then a copy stacks above.
# ===========================================================================
_BLOCK_ROWS = [
    (0.155, 0.050, "input x", BLUE),
    (0.255, 0.085, "Attention", BLUE),
    (0.370, 0.062, "Add & LayerNorm", BLUE),
    (0.470, 0.085, "Feed-forward", BLUE),
    (0.585, 0.062, "Add & LayerNorm", BLUE),
    (0.685, 0.050, "output", BLUE),
]


def _mini_block(ax, cx, y0, alpha, w=0.15):
    for k, lab in enumerate(["attn", "LN", "FFN", "LN"]):
        y = y0 + k * 0.055
        ax.add_patch(Rectangle((cx - w / 2, y), w, 0.040, facecolor=PAPER,
                               edgecolor=BLUE, lw=1.2, alpha=alpha, zorder=3))
        ax.text(cx, y + 0.020, lab, ha="center", va="center", fontsize=7.4,
                color=INK, alpha=alpha, zorder=4)


def _block(ax, p):
    app = [step(p, 0.02 + k * 0.135, 0.16 + k * 0.135) for k in range(6)]
    cx, w = 0.34, 0.31
    for k, (y, h, lab, col) in enumerate(_BLOCK_ROWS):
        if app[k] <= 0:
            continue
        box(ax, cx, y, w, h, lab, edge=col, fs=10 if h > 0.07 else 9,
            lw=1.8, alpha=app[k])
        if k > 0 and app[k - 1] > 0:
            arrow(ax, cx, _BLOCK_ROWS[k - 1][0] - _BLOCK_ROWS[k - 1][1] / 2,
                  cx, y + h / 2, color=BLUE, lw=1.6, alpha=0.85, ms=11)

    # residual skips: input -> 1st LN, and 1st LN -> 2nd LN
    if app[2] > 0:
        pts = bezier_pts((cx + w / 2, 0.155), (0.60, 0.255), (cx + w / 2, 0.370))
        partial_curve(ax, pts, app[2], BLUE, lw=1.8)
    if app[4] > 0:
        pts = bezier_pts((cx + w / 2, 0.370), (0.60, 0.470), (cx + w / 2, 0.585))
        partial_curve(ax, pts, app[4], BLUE, lw=1.8)

    st = step(p, 0.78, 0.92)
    if st > 0:
        _mini_block(ax, 0.78, 0.32, st)
        _mini_block(ax, 0.78, 0.56, st)
        ax.text(0.78, 0.235, "+ N more", ha="center", fontsize=10,
                color=AMBER, fontweight="bold", alpha=st)
        ax.text(0.78, 0.755, "stack", ha="center", fontsize=10.5,
                color=AMBER, fontweight="bold", alpha=st)

    note = step(p, 0.86, 0.96)
    if note > 0:
        ax.text(0.34, 0.095, "My block matches PyTorch output",
                ha="center", fontsize=9.5, color=AMBER,
                fontweight="bold", alpha=note)

    chrome(ax, "A block that keeps the shape: attention + FFN + residuals",
           "Attention mixes tokens; the feed-forward net works on each token alone.", BLUE)


# ===========================================================================
# 9. anim_transfer -- two accuracy curves drawn epoch by epoch.
# ===========================================================================
_EPOCHS = np.linspace(1, 5, 240)


def _curve(y1, peak, k):
    f = (1.0 - np.exp(-k * (_EPOCHS - 1))) / (1.0 - np.exp(-k * 4))
    return y1 + (peak - y1) * f


_PRE = _curve(0.7585, 0.7975, 1.3)
_SCR = _curve(0.6145, 0.7490, 0.95)


def _x(e):
    return 0.13 + (e - 1) / 4 * 0.71


def _y(a):
    return 0.18 + (a - 0.55) / 0.27 * 0.61


def _transfer(ax, p):
    draw = step(p, 0.03, 0.70)
    for yvals, col in [(_SCR, CORAL), (_PRE, BLUE)]:
        n = max(2, int(round(draw * (len(_EPOCHS) - 1))))
        xx = [_x(e) for e in _EPOCHS[:n]]
        yy = [_y(v) for v in yvals[:n]]
        ax.plot(xx, yy, color=col, lw=3.2, zorder=5, solid_capstyle="round")
        if draw > 0.02:
            ax.plot([xx[-1]], [yy[-1]], "o", color=col, ms=6, zorder=6)

    for axv in [0.6, 0.7, 0.8]:
        ay = _y(axv)
        ax.plot([0.13, 0.84], [ay, ay], color=GREY, lw=0.8, alpha=0.28, zorder=1)
        ax.text(0.105, ay, f"{axv:.1f}", ha="right", va="center",
                fontsize=9, color=GREY)
    for e in range(1, 6):
        ex = _x(e)
        ax.plot([ex, ex], [0.18, 0.215], color=GREY, lw=1.0, zorder=2)
        ax.text(ex, 0.155, str(e), ha="center", fontsize=9, color=GREY)
    ax.text(0.485, 0.112, "epoch", ha="center", fontsize=10,
            color=INK, fontweight="bold")

    leg = step(p, 0.10, 0.24)
    if leg > 0:
        ax.plot([0.155, 0.205], [0.775, 0.775], color=BLUE, lw=2.6, alpha=leg)
        ax.text(0.215, 0.775, "pretrained", va="center", fontsize=9.5,
                color=BLUE, fontweight="bold", alpha=leg)
        ax.plot([0.155, 0.205], [0.740, 0.740], color=CORAL, lw=2.6, alpha=leg)
        ax.text(0.215, 0.740, "from scratch", va="center", fontsize=9.5,
                color=CORAL, fontweight="bold", alpha=leg)

    m1 = step(p, 0.60, 0.74)
    if m1 > 0:
        for val, col in [(0.7585, BLUE), (0.6145, CORAL)]:
            ax.plot([_x(1)], [_y(val)], "o", color=col, ms=8,
                    mec=PAPER, mew=1.2, zorder=7)
            ax.text(_x(1) + 0.012, _y(val) + 0.028, f"{val:.4f}",
                    ha="left", fontsize=10, color=col,
                    fontweight="bold", alpha=m1, zorder=8)

    m2 = step(p, 0.83, 0.96)
    if m2 > 0:
        for val, col in [(0.7975, BLUE), (0.7490, CORAL)]:
            ax.plot([_x(5)], [_y(val)], "o", color=col, ms=8,
                    mec=PAPER, mew=1.2, zorder=7)
            ax.text(_x(5) - 0.012, _y(val) + 0.030, f"{val:.4f}",
                    ha="right", fontsize=10, color=col,
                    fontweight="bold", alpha=m2, zorder=8)

    lesson = step(p, 0.78, 0.92)
    if lesson > 0:
        ax.text(0.485, 0.205, "Representations were already learned; only a new head is trained.",
                ha="center", fontsize=9.2, color=AMBER,
                fontweight="bold", alpha=lesson)

    chrome(ax, "Pretraining pays off, even on 1,600 reviews", "", note_color=INK)


# ---------------------------------------------------------------------------
BUILDERS = {
    "anim_chain_fade": (lambda a, p: _chain_fade(a, p), 4.5, 0.86),
    "anim_qkv": (lambda a, p: _qkv(a, p), 4.0, 0.90),
    "anim_attention": (lambda a, p: _attention(a, p), 4.5, 0.92),
    "anim_mask": (lambda a, p: _mask(a, p), 4.0, 0.90),
    "anim_scale": (lambda a, p: _scale(a, p), 5.0, 0.92),
    "anim_multihead": (lambda a, p: _multihead(a, p), 4.5, 0.92),
    "anim_shapes": (lambda a, p: _shapes(a, p), 5.0, 0.95),
    "anim_block": (lambda a, p: _block(a, p), 4.5, 0.93),
    "anim_transfer": (lambda a, p: _transfer(a, p), 4.5, 0.96),
}


def build_all() -> None:
    ANIM.mkdir(parents=True, exist_ok=True)
    for key in MOVIE_KEYS:
        draw_fn, duration, poster_frac = BUILDERS[key]
        print(f"Rendering {key}...")
        render_anim(key, draw_fn, duration, poster_frac)
    print(f"SUCCESS: {len(MOVIE_KEYS)} MP4 animations + {len(MOVIE_KEYS)} posters rendered cleanly")


if __name__ == "__main__":
    build_all()
