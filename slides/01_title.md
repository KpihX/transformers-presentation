---
kind: title
status: final
---

# Attention: how a Transformer reads a sentence

> Lab 6 - Transformer and Transfer Learning - CSC 51054

## Column {grey}
One idea in five beats: a chain that forgets, a direct look, a mask, a block, and a result.

## Notes

Hello. I built attention from scratch, checked it against PyTorch, and fine-tuned a pretrained checkpoint. My question: how does a model link a word to another far away in a 16-token sentence? Five beats: a chain that forgets, a direct look, the rules of the game, a block, and a measured result.
