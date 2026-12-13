---
kind: build
status: final
steps: c08_1, c08_2, c08_3
caption: Every block preserves (B, T, d); the score matrix itself is T by T.
---

# The shape that never changes

> input and output share the same shape, so blocks stack

## Notes

Click 1: I traced one tiny tensor: two sentences, four tokens, width eight, two heads. Indices become batch by time; embedding adds width. Click 2: The split gives batch by heads by time by head width; scores are batch by heads by time by time. Click 3: Input and output match, so blocks stack. The score matrix is time by time: double the length, four times the work.
