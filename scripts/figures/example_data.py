"""Single source of truth for the running example and Lab 6 verified numbers.

Every slide in the 5-key-slide narrative reuses the exact same 4-token book
review snippet: ``["Not", "a", "bad", "book"]`` (T = 4). All Q, K, V matrices,
dot-product scores, softmax weights, and contextual outputs are computed
directly from numpy here so slides 2 through 6 are 100% mathematically exact
and internally consistent.

All benchmark measurements come verbatim from
``labs/lab6_transformers/Lab_Transformers_Sentiment_Review.ipynb``.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Running Example: 4-token book review ("Not a bad book")
# ---------------------------------------------------------------------------
TOKENS = ["Not", "a", "bad", "book"]
T = len(TOKENS)
D_K = 2

# Head 2 (Polarity / Negation head, d_k = 2):
#   dim 0 = negation cue, dim 1 = sentiment / content cue
Q_POL = np.array([
    [1.0, 0.0],   # Not
    [0.0, 0.5],   # a
    [2.0, 0.5],   # bad  (queries for negation!)
    [0.5, 2.0],   # book (queries for sentiment!)
])
K_POL = np.array([
    [1.5, 0.0],   # Not  (strong negation key)
    [0.0, 0.2],   # a    (filler key)
    [0.2, 1.5],   # bad  (sentiment key)
    [0.0, 0.5],   # book (noun key)
])
V_POL = np.array([
    [-1.0,  1.0],  # Not  (positive polarity flip)
    [ 0.0,  0.0],  # a    (neutral)
    [-1.0, -1.0],  # bad  (raw negative sentiment = -1.0)
    [ 0.0,  0.5],  # book (neutral object)
])


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


RAW_SCORES = (Q_POL @ K_POL.T) / np.sqrt(D_K)
MASK_CAUSAL = np.tril(np.ones((T, T), dtype=bool))
MASKED_SCORES = np.where(MASK_CAUSAL, RAW_SCORES, -1e9)

W_UNMASKED = softmax(RAW_SCORES)
W_CAUSAL = softmax(MASKED_SCORES)
OUT_CAUSAL = W_CAUSAL @ V_POL

# Head 1 (Local / Previous-token head, causal) on the exact same 4 tokens
W_HEAD1_LOCAL = np.array([
    [1.00, 0.00, 0.00, 0.00],  # Not  -> Not
    [0.72, 0.28, 0.00, 0.00],  # a    -> Not (prev)
    [0.14, 0.68, 0.18, 0.00],  # bad  -> a   (prev)
    [0.09, 0.11, 0.66, 0.14],  # book -> bad (prev)
])

# ---------------------------------------------------------------------------
# Lab 6 Verified Benchmark Measurements (verbatim from notebook outputs)
# ---------------------------------------------------------------------------
# Cell 11: Variance growth with d_k (2000 random queries x 10 keys)
SCALE_DK = [4, 64, 512]
SCALE_RAW_STD = [2.02, 7.94, 22.80]
SCALE_SCALED_STD = [1.01, 0.99, 1.01]
SCALE_RAW_MAXW = [0.50, 0.86, 0.95]
SCALE_SCALED_MAXW = [0.31, 0.32, 0.32]

# Cell 41: Pretraining loss on tiny French subset (150 steps, 3 s)
PRETRAIN_STEPS = [0, 25, 50, 75, 100, 125, 150]
PRETRAIN_LOSS = [10.82, 9.88, 8.50, 7.75, 7.53, 7.35, 7.32]

# Cell 51: Pretrained 4-layer x 2-head attention statistics
HEAD_STATS_PREV = 0.64   # Layer 1 Head 1 average weight on previous token
HEAD_STATS_SOS = 0.84    # Layer 4 Head 1 average weight on <sos> no-op sink

# Cell 59: Fine-tuning on 1,600 French book reviews (6 epochs, lr=1e-4)
EPOCHS = [1, 2, 3, 4, 5, 6]
ACC_PRETRAINED = [0.7585, 0.7725, 0.7830, 0.7890, 0.7975, 0.7865]
ACC_SCRATCH = [0.6145, 0.6735, 0.6935, 0.7490, 0.7160, 0.7380]

# Cell 68: Autoregressive generation speed on CPU (KV cache vs no cache)
KV_TOKENS = [50, 100, 200, 400]
KV_NO_CACHE_S = [0.18, 0.44, 1.26, 3.99]
KV_WITH_CACHE_S = [0.10, 0.19, 0.38, 0.79]
