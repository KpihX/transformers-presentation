---
kind: build
status: final
steps: c07_1, c07_2, c07_3
caption: With d = 512 and h = 8, all heads plus the output projection cost 4d^2.
---

# Several heads see different things

> parallel looks at the same price

## Notes

Click 1: One look has limited capacity, so I slice the width into heads, each with its own query, key and value, watching a different relation. Click 2: My model uses two heads over four layers. I concatenate and project. Click 3: All heads plus the projection cost four d squared, one full head. Looking several times is free.
