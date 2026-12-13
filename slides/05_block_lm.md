---
kind: build
status: final
steps: s05_1, s05_2, s05_3, s05_4
caption: Stackable blocks match PyTorch to 4.77×10⁻⁷; KV caching turns quadratic O(n²) decoding into linear O(n) (5× speedup).
---

# 4. From One Block to a 4-Layer Language Model

> residual stacking, causal pretraining, and 5× faster KV-cached decoding

## Notes

Click 1: One block pairs causal multi-head attention, which mixes tokens, with a feed-forward network refining each token independently, wrapped in residuals and layer norm. My implementation matches PyTorch to 4.77e-7.

Click 2: Stacking four blocks with width 200 and 50,001 BPE tokens forms our decoder-only language model. Shifted next-token training drops loss from 10.82 to 7.32 in 150 steps.

Click 3: For generation, naive decoding recomputes past keys and values quadratically. Caching K and V per layer makes each token linear: at 400 tokens on CPU, runtime drops from 3.99 to 0.79 seconds, five times faster with identical text.

Click 4: Loading the 12-hour pretrained checkpoint, we now swap only the head for sentiment.
