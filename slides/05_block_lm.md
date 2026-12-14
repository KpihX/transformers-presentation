---
kind: build
status: final
steps: s05_1, s05_2, s05_3, s05_4
caption: Stackable blocks match PyTorch to 4.77×10⁻⁷; KV caching turns quadratic O(n²) decoding into linear O(n) (5× speedup).
---

# 4. From One Block to a 4-Layer Language Model

> residual stacking, causal pretraining, and 5× faster KV-cached decoding

## Notes

Click 1: One block pairs causal multi-head attention with a token-wise FFN, wrapped in residuals and layer norm, matching PyTorch to 4.77e-7.

Click 2: Stacking four blocks (d = 200, 50,001 BPE tokens) forms our language model; shifted next-token training drops loss from 10.82 to 7.32 in 150 steps.

Click 3: Naive decoding recomputes past keys and values quadratically. KV caching makes each step linear: at 400 tokens on CPU, runtime drops from 3.99 to 0.79 seconds (5x faster, identical text).

Click 4: From the 12-hour checkpoint, we swap only the head for sentiment.
