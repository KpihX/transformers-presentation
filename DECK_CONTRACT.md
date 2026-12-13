# DECK CONTRACT v4: 5 key slides, single running example, click animations

> Source: `FILM_NARRATIF.md`.
> **No video, no MP4.** Sequential click-controlled OOXML `clickEffect` animations via `kind: build` (4 cumulative PNG layers per key slide = 3 clicks per slide = **15 on-click reveals**).
> **Single running example:** `["Not", "a", "bad", "book"]` (`T = 4`, `d_k = 2`), defined once in `scripts/figures/example_data.py` with exact numpy Q, K, V, causal mask, and softmax calculations plus verbatim Lab 6 measurements.

## Slide Structure (7 main slides + 3 Q&A annexes = 10 slides)

| File | Kind | Figure / Step Keys | Role |
|---|---|---|---|
| `01_title.md` | `title` | none | Cover |
| `02_qkv.md` | `build` | `s02_1, s02_2, s02_3, s02_4` | Key 1: Problem -> Q, K, V -> polarity flip |
| `03_mask_scale.md` | `build` | `s03_1, s03_2, s03_3, s03_4` | Key 2: Causal Mask + 1/sqrt(d_k) |
| `04_mha_pe.md` | `build` | `s04_1, s04_2, s04_3, s04_4` | Key 3: Multi-Head (4d^2) + Sinusoidal PE |
| `05_block_lm.md` | `build` | `s05_1, s05_2, s05_3, s05_4` | Key 4: Block + 4-Layer LM + KV Cache |
| `06_transfer.md` | `build` | `s06_1, s06_2, s06_3, s06_4` | Key 5: Transfer Learning + Honest Limits |
| `07_statement.md` | `statement` | none | Closing thesis (stays on screen for Q&A) |
| `A1_formulas.md` | `figure` | `a01_formulas` | Q&A backup: equations |
| `A2_shapes.md` | `figure` | `a02_shapes` | Q&A backup: tensor shapes |
| `A3_numbers.md` | `figure` | `a03_numbers` | Q&A backup: verified lab numbers |

Total keys: 20 progressive layers (`s02_*` .. `s06_*`) + 3 annex figures (`a01` .. `a03`) = **23 figure keys**, **15 on-click animations**, **0 videos**.
