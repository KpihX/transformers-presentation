---
kind: build
status: final
steps: s04_1, s04_2, s04_3, s04_4, s04_5
caption: Multi-head attention runs parallel views at 4d² cost; sinusoidal PE restores word order while preserving shape (B, T, d).
---

# 3. Multi-Head Attention and Positional Encoding

> parallel views at the same 4d² parameter cost, plus word order

## Notes

Click 1: Slicing width d across h parallel heads, then projecting via W_O transpose plus b_O, costs 4 d squared weights: the same budget as one head.

Click 2: On "Not a bad book", Head 1 tracks the previous token (0.64 in Layer 1 Head 1), while Head 2 links "bad" to "Not" at 0.85.

Click 3: Attention is order-blind: permuting inputs permutes outputs identically. Scaling embeddings by root d and adding sinusoidal PE restores word order.

Click 4: Crucially, the PE dot product reduces to a sum of cosines of (p minus q): it encodes relative distance, peaking at d over 2 when p equals q.

Click 5: Finally, input and output share shape (B, T, d), making blocks stackable arbitrarily deep.
