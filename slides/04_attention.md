---
kind: build
status: final
steps: c04_1, c04_2, c04_3, c04_4
caption: Query-key scores, softmax weights, then a weighted sum of the values.
---

# From scores to context

> compare, normalize, then take a weighted sum

## Notes

Click 1: I multiply one word's query by another's key for a score. Click 2: Scores form a table, one row per word. Softmax turns each row into weights that add to one; a hot cell is a strong link. Click 3: I weight the values and add them. That gives a context vector, a weighted average of what it attends to. Click 4: Crashed now carries a direct contribution from computer.
