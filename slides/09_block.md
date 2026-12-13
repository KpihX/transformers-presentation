---
kind: build
status: final
steps: c09_1, c09_2, c09_3
caption: Attention, residual, norm, then feed-forward, residual, norm.
---

# One block, then another

> attention mixes tokens; the feed-forward net works token by token

## Notes

Click 1: A block is two sub-layers. First multi-head attention, then a residual and LayerNorm; the residual carries gradients. Click 2: Then a small feed-forward net, linear, ReLU, linear, per token, shared weights, then another residual and LayerNorm. My checkpoint uses post-norm. Click 3: With identical weights, my block and PyTorch's agree to about five times ten to the minus seven.
