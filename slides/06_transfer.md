---
kind: build
status: final
steps: s06_1, s06_2, s06_3, s06_4
caption: Pretraining wins from Epoch 1 (75.9% vs 61.5%, 79.8% peak); <sos> acts as a 0.84 sink; KV caching cuts decoding 5× (3.99s to 0.79s).
---

# 5. Transfer Learning, Attention Traps, and KV Caching

> sentiment fine-tuning, honest interpretability, and 5× faster decoding

## Notes

Click 1: For sentiment, we swap the head for Linear(200, 2) read at the last token "book", the only position seeing the full phrase. On 1,600 reviews, pretraining jumps to 75.9 percent on Epoch 1 versus 61.5 from scratch, peaking at 79.8 versus 74.9.

Click 2: Honesty check: Layer 4 Head 1 dumps 84 percent weight on neutral <sos> as a no-op sink (on Review 175 we strip <sos> to highlight sentiment words). Attention shows routing, not causal proof.

Click 3: For generation, naive decoding recomputes past K and V quadratically even though causal keys never change. Caching K and V projects only x_new, making each step O(n).

Click 4: At 400 tokens on CPU, runtime drops from 3.99 to 0.79 seconds (5x faster, identical text), trading compute for memory.
