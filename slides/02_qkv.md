---
kind: build
status: final
steps: s02_1, s02_2, s02_3, s02_4
caption: Direct O(1) attention links "bad" back to "Not" and flips its sentiment from -1.0 to +0.52.
---

# 1. Why Attention? From Tokens to Q, K, V

> direct access replaces sequential hops on "Not a bad book"

## Notes

Click 1: Take "Not a bad book". Alone, "bad" is negative; only linking back to "Not" flips it to positive. Recurrent chains pass information hop by hop and fade on long reviews. Self-attention gives "bad" a direct O(1) jump to "Not".

Click 2: Each token splits into three learned projections: Query asks what I seek, Key advertises what I match, and Value carries meaning. Here "bad" queries for negation, and "Not" offers that key.

Click 3: Dot products, scaling by root d_k, and softmax give "bad" weight 0.71 on "Not" and 0.19 on itself. The weighted sum flips "bad" from minus 1.0 to plus 0.52.

Click 4: Two traps remain: peeking at future token "book", and variance explosion as d_k grows.
