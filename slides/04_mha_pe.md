---
kind: build
status: final
steps: s04_1, s04_2, s04_3, s04_4
caption: Multi-head attention runs parallel views at 4d² cost; sinusoidal PE restores word order while preserving shape (B, T, d).
---

# 3. Multi-Head Attention and Positional Encoding

> parallel views at the same 4d² parameter cost, plus word order

## Notes

Click 1: Slicing width d across h parallel heads of width d over h, then concatenating through W_O transpose plus b_O, costs 4 d squared weights, the exact budget of one full head.

Click 2: On "Not a bad book", Head 1 tracks the previous token, mirroring Layer 1 Head 1 in my pretrained model at 0.64. Head 2 captures the long-range polarity link from "bad" to "Not" at 0.85.

Click 3: Pure attention is order-blind: I verified in the lab that permuting inputs permutes outputs identically. Scaling embeddings by root d and adding sinusoidal positional encodings gives each token a unique frequency signature.

Click 4: Input and output share shape (B, T, d), making blocks stackable.
