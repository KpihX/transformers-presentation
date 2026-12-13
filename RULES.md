# Binding rules for this deck

These rules govern the five-minute oral presentation. They are quoted here so any agent can check them.

| Rule | Requirement | Where it is honoured |
|---|---|---|
| Time | Strictly under five minutes; 600 to 670 words of notes over the 7 main slides at 140 wpm | `## Notes` in `slides/01_title.md` through `slides/07_statement.md` (currently 649 words, 4.6 min) |
| Language | English on screen and in the notes | every head, `>` sub, caption and note in all 10 files |
| Level | High-level overview, not a line-by-line code tour; the speaker says "I built", "I measured", "I checked against PyTorch" | slides 01 through 06 |
| No closing slide | No closing thanks or prompt for questions; the final thesis stays on screen and questions are handled with the three annexes | `slides/07_statement.md` is the last main slide; annexes are A1, A2, A3 |
| Numbering | 7 main slides (1 Title + 5 Key Body + 1 Statement) plus 3 Q&A annexes; fixed filenames and fixed coupling keys | `DECK_CONTRACT.md` table and the front matter of all 10 files |
| Single running example | One concrete 4-token review (`"Not a bad book"`) reused from start to finish with exact math and Lab 6 numbers | `scripts/figures/example_data.py` imported across all 5 body figure modules |
| Progressive build | No video of any kind; each key body slide stacks 4 cumulative PNG layers, layer one visible and layers 2 to 4 arriving on click | `kind: build` and `steps:` on slides 02 to 06, 20 layer keys (15 click reveals) |
| Navigation | Space or the forward arrow advances one layer; the back arrow steps back; the diagram evolves in place | native OOXML click animations in the built PPTX (`clickEffect=15, cMediaNode=0`) |
| Dashes | ASCII hyphens only; no long dash, no short dash, no spaced double hyphen, no triple hyphen outside front matter, no tilde approximation | all 10 slides, RULES.md, README.md, FILM_NARRATIF.md, DECK_CONTRACT.md |

Annexes are backup material for the question phase, announced as "If you ask me about the mechanism / the dimensions / the measurements". They are not revision sheets; they are answers kept ready when the jury asks for exact details behind the story.
