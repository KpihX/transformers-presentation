# Transformers presentation

A five-minute oral deck built from markdown. Markdown owns every word that appears on a slide: heads, sub-heads, captions and speaker notes. The Python side only places shapes; it authors no text of its own.

`AGENTS.md` is the single reference for the narrative, style, rules, pacing and deck contract. Read it before editing any slide or figure.

## Format contract

- Each file in `slides/` carries front matter with `kind`, `status` and a coupling key: `steps:` for built slides, `figure:` for annexes. There is no video key.
- `steps:` lists the cumulative PNG layers of one slide, for example `s04_1, s04_2, s04_3, s04_4, s04_5`. Layer one is visible on arrival; each later layer appears on one click over the same axes and scale, with the earlier ink still present.
- `caption:` is one short line under the diagram; `## Notes` holds all spoken text. With N layers the notes describe N clicks, the last one naming the final layer.
- `figure:` couples an annex to its image under `build/figs/`.
- Filename order is slide order. `01_title.md` to `07_statement.md` form the main deck: 1 title, 5 key body slides and 1 closing statement. `A1_formulas.md`, `A2_shapes.md` and `A3_numbers.md` are the three Q&A annexes.

## Setup

Python 3.12 or newer and `uv` are required. The PDF preview step also needs
LibreOffice (`soffice`) and `pdftoppm` on `PATH`.

```bash
uv sync
```

`uv sync` reads `pyproject.toml`, creates `.venv/` and installs the five Python
dependencies (numpy, matplotlib, python-pptx, Pillow and lxml). The virtual
environment is gitignored. Never use `pip` here.

## Build and navigation

The assembled deck is `build/Transformers_Presentation.pptx`.

From this folder, after `uv sync`:

```bash
uv run python render.py check
uv run python render.py figs
uv run python render.py all
```

`all` regenerates the 23 cumulative layer and annex PNGs, runs the dash and key gates, assembles the PPTX and exports PDF, PNGs and contact sheets. Use `check` for prose and key validation alone. The expected final line is `SUCCESS: 7 main slides + 3 proof annexes (15 on-click animations)`, followed by the speaker-note word count.

In the presentation, press Space or the forward arrow to reveal the next layer and the back arrow to go back. There are 15 click reveals across the five body slides. The diagram evolves in place, one layer at a time.

## Pacing

The seven main slides hold 693 words of notes (653 spoken words excluding the `Click N:` labels), about 4.7 minutes at 140 wpm. Slide 02 is the longest at 153 words and slide 04 has the most clicks at 5. Keep the written total between 650 and 690 words. The full per-slide budget is in `AGENTS.md` section 3.

## Known limits

- The layers are static PNGs revealed in sequence, so each one must be legible on its own and show an obvious single change from the previous layer.
- Scores grow with key width, which is why the scaling factor matters. The measured values are on slide 06 and in annex A3.
- Attention maps show where information comes from, not how the decision is made (slide 07).
- The fine-tuning result comes from a single small run on 1,600 reviews. It is evidence for transfer, not a general benchmark.
- The tiny example (`d_k = 2`, 0.85 and -0.80 to +0.84) and the Lab 6 measurements (0.71 and -1.0 to +0.52) are two distinct number families; see `AGENTS.md` section 2.
