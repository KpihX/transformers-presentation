---
kind: build
status: final
steps: s05_1, s05_2, s05_3, s05_4
caption: SentencePiece BPE, PE once, Post-Norm blocks (4.77×10⁻⁷ PyTorch parity), and shifted next-token pretraining.
---

# 4. Assembling the Transformer Block and Full LM

> from BPE tokenization to a 4-layer pretrained language model

## Notes

Click 1: SentencePiece BPE (V=50,001) prepends <sos> to "Not a bad book", giving (1, 5). Scaled embeddings plus PE are added once: (1, 5, 200).

Click 2: Inside one block, causal MHA mixes tokens, residuals keep identity, LayerNorm stabilizes scales, and the ReLU FFN adds non-linearity (PyTorch parity 4.77e-7).

Click 3: Four stacked blocks (1.01M params) plus a 50,001-word head train next-token prediction, dropping loss from 10.82 to 7.32 in 150 steps.

Click 4: With the 12-hour LM ready: how to adapt it for sentiment, and why is generation O(n^2) slow?
