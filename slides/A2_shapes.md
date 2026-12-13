---
kind: figure
status: final
figure: a02_shapes
annexe: true
caption: The full tensor walkthrough for the tiny configuration used in the lab.
---

# If you ask me about the dimensions

> every shape from token indices to the final head

## Notes

Annexe. Kept ready for a follow-up question on dimensions. This is the complete chain for batch two, four tokens, model width eight, two heads: token indices, embedding plus positional encoding, the three projections, the head split, scores, weights, context, the merge, the output projection, the feed-forward net, and finally the language-model or classification head. The shape never changes from block to block.
