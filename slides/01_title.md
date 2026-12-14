---
kind: title
status: final
---

# Transformers and Transfer Learning

> Lab 6: From One Review to a Pretrained Language Model (CSC_51054)

## Column {grey}
One review ("Not a bad book"), five mechanisms: QKV, Causal Mask & Scaling, Multi-Head & PE, Stackable Block & KV Cache, Transfer Learning.

Made with AI assistance.

## Notes

Good morning. In Lab 6 I built a Transformer language model from scratch in PyTorch and fine-tuned it for sentiment classification. To tell one coherent story, I follow a single four-token review, "Not a bad book", across five steps: each step exposes a concrete flaw on this sentence and introduces the mechanism that solves it.
