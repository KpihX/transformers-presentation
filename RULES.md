# Binding rules for this deck

These rules govern the five-minute oral presentation. They are quoted here so any agent can check them.

| Rule | Requirement | Where it is honoured |
|---|---|---|
| Time | Strictly under five minutes; 650 to 690 words of notes over the 11 main slides at 140 wpm | `## Notes` in `slides/01_title.md` through `slides/11_statement.md`, measured with the `slides.load()` word count |
| Language | English on screen and in the notes | every head, `>` sub, caption and note in all 14 files |
| Level | High-level overview, not a line-by-line code tour; the speaker says "I built", "I measured", "I checked against PyTorch" | slide 01 opening, slide 06 measurement, slide 09 PyTorch check |
| No closing slide | No closing thanks or prompt for questions; the final thesis stays on screen and questions are handled with the three annexes | `slides/11_statement.md` is the last main slide; annexes are A1, A2, A3 |
| Numbering | 11 main slides plus 3 annexes; fixed filenames and fixed coupling keys | `DECK_CONTRACT.md` table and the front matter of all 14 files |
| Progressive build | No video of any kind; each content slide stacks cumulative PNG layers, layer one visible and later layers arriving on click | `kind: build` and `steps:` on slides 02 to 10, 28 layer keys in total |
| Density | One question and one answer per slide; one short caption line; 3 or 4 layers per content slide, for 19 click reveals | `steps:` in front matter and Click labels in the notes of slides 02 to 10 |
| Navigation | Space or the forward arrow advances one layer; the back arrow steps back; the diagram evolves in place | native OOXML click animations in the built PPTX |
| Dashes | ASCII hyphens only; no long dash, no short dash, no spaced double hyphen, no triple hyphen outside front matter, no tilde approximation | all 14 slides, RULES.md and README.md |

Annexes are backup material for the question phase, announced as "If you ask me about the mechanism / the dimensions / the measurements". They are not revision sheets; they are answers I keep ready when someone asks for the detail behind the story.

The story itself has four acts: a chain that forgets, a direct look, the rules of the game, and a reusable tool that transfers. Every slide asks one question and answers it with one gesture. No number is invented: values come from the course, the lab or the in-class exercises.
