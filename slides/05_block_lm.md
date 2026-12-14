---
kind: build
status: final
steps: s05_1, s05_2, s05_3
caption: SentencePiece BPE, Post-Norm 4-layer stack (4.77×10⁻⁷ PyTorch parity), and exact LM and classification losses.
---

# 4. Full Model Architecture and Training Objectives

> from BPE tokenization to exact next-token and sentiment losses

## Notes

Click 1: SentencePiece BPE (V=50,001) prepends <sos> to "Not a bad book", giving (1, 5). Scaled embeddings plus sinusoidal PE are added once before the blocks: (1, 5, 200).

Click 2: Each Post-Norm block pairs causal MHA with a ReLU FFN, residuals, and LayerNorm. Four stacked blocks yield Y^(4) of shape (1, 5, 200), matching PyTorch to 4.77e-7.

Click 3: On this same base, two heads define our losses: shifted next-token cross-entropy over 50,001 words, or 2-class sentiment read at the last token "book", the only position seeing the full phrase.
