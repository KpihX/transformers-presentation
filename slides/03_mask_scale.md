---
kind: build
status: final
steps: s03_1, s03_2, s03_3, s03_4
caption: Causal masking blocks future leaks in parallel training; scaling by 1/sqrt(d_k) prevents softmax saturation.
---

# 2. Two Safeguards: Causal Mask and 1 / sqrt(d_k)

> training in one pass without cheating or vanishing gradients

## Notes

Click 1: In the four-by-four matrix on "Not a bad book", parallel training lets "bad" see future token "book" with weight 0.09, so it can simply copy the target.

Click 2: The causal mask sets the upper triangle to minus infinity before softmax, zeroing future weights while keeping one-pass parallel training.

Click 3: Second trap: I measured in the lab that as d_k grows from 4 to 512, raw score standard deviation jumps from 2.02 to 22.80, pushing top softmax weight to 0.95 and killing gradients. Dividing by root d_k restores standard deviation 1.0 and top weight 0.32.

Click 4: Still, one head tracks one link, and shuffling "Not a bad book" changes nothing.
