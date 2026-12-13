---
kind: build
status: final
steps: c06_1, c06_2, c06_3
caption: Measured score spread grows with key width; dividing by sqrt(d) restores it.
---

# A surprise in the numbers

> large dot products freeze the softmax

## Notes

Click 1: I measured score spread at three key widths. It runs from 2.02 at d_k equals 4, to 7.94 at 64, to 22.80 at 512. Click 2: Large scores freeze softmax: the top weight hits 0.95 and the gradient vanishes. Click 3: Dividing by the square root of d_k brings the spread back near one and the top weight near 0.32. Scaling saves the gradient.
