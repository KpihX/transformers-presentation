---
kind: build
status: final
steps: s06_1, s06_2, s06_3, s06_4
caption: Pretraining (10.82 to 7.32), <sos> sink (0.84), sentiment transfer (79.8% vs 74.9%), and 5× KV-cached decoding.
---

# 5. Lab 6 Experiments: Pretraining, Transfer, and KV Cache

> pretraining, attention traps, sentiment fine-tuning, and 5× faster decoding

## Notes

Click 1: Pretraining drops loss from 10.82 to 7.32 in 150 steps before loading the 12-hour checkpoint. Yet visualizing our 8 heads reveals a trap: Layer 4 Head 1 dumps 84 percent weight on neutral <sos> (routing, not causal proof).

Click 2: On 1,600 reviews, fine-tuning jumps to 75.9 percent on Epoch 1 versus 61.5 from scratch, peaking at 79.8 versus 74.9. On Review 175, pretrained gives p(pos)=0.00, and Cell 62 strips <sos> to highlight sentiment words.

Click 3: Naive generation recomputes past K and V quadratically even though causal keys never change. Caching K and V projects only x_new, making each step O(n).

Click 4: At 400 tokens on CPU, runtime drops from 3.99 to 0.79 seconds (5x faster, identical text), trading compute for memory.
