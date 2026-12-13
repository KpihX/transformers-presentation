---
kind: build
status: final
steps: c10_1, c10_2, c10_3
caption: Fine-tuned on 1,600 reviews: 79.8 percent pretrained against 74.9 from scratch.
---

# What pretraining pays for

> same model, same 1,600 reviews, different starting weights

## Notes

Click 1: I took the pretrained base, replaced only its head, and trained on 1,600 reviews with the same four-layer model. Click 2: Pretraining reaches 75.9 percent after one epoch versus 61.5 random, and peaks at 79.8 versus 74.9. Click 3: The base already holds representations of language, so it regularizes a small set and the head learns only a boundary.
