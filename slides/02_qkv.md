---
kind: build
status: final
steps: s02_1, s02_2, s02_3, s02_4
caption: Direct O(1) attention links "bad" back to "Not" and flips its sentiment from -0.80 to +0.84.
---

# 1. Why Attention? From Tokens to Q, K, V

> direct access replaces sequential hops on "Not a bad book"

## Notes

Click 1: Take "Not a bad book", an input matrix X of shape 4 by d. Alone, "bad" is negative; only linking back to "Not" flips the meaning to positive. Recurrent chains pass information hop by hop and fade on long reviews. Self-attention gives "bad" a direct O(1) jump to "Not".

Click 2: Each token projects into Query, Key, and Value via X W transpose plus bias. In Lab 6, for efficiency, I compute all three in one fused linear call X W_QKV transpose plus b_QKV of shape T by 3d, then chunk along the last dimension.

Click 3: Dot products, scaling by root d_k, and softmax give "bad" weight 0.85 on "Not" and 0.05 on itself. Multiplying attention weights A by V flips "bad" from minus 0.80 to plus 0.84.

Click 4: Notice two details in that calculation: why did we mask "book" to zero, and why divide scores by root d_k?
