---
kind: build
status: final
steps: c05_1, c05_2, c05_3
caption: The causal mask empties the upper triangle: no word sees a later token.
---

# The mask that prevents cheating

> a word may not look into the future

## Notes

Click 1: If every word sees every other, training lets a word peek at the answer. Click 2: The causal mask forbids looking forward: the upper triangle empties, forbidden scores become minus infinity, their weights go to zero, and the rest sum to one. Click 3: I train on a whole sentence in one pass with no leakage. That is a rule of the game.
