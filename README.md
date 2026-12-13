# Transformers presentation

A five-minute oral deck built from markdown. Markdown owns every word that appears on a slide: heads, sub-heads, captions and speaker notes. The Python side only places shapes; it authors no text of its own.

## Format contract

- Each file in `slides/` carries front matter with `kind`, `status` and a coupling key: `steps:` for built slides, `figure:` for annexes. There is no video key.
- `steps:` lists the cumulative PNG layers of one slide, for example `c04_1, c04_2, c04_3, c04_4`. Layer one is visible on arrival; each later layer appears on one click over the same axes and scale, with the earlier ink still present.
- `caption:` is one short line under the diagram; `## Notes` holds all spoken text. With N layers the notes describe N clicks, the last one naming the final layer.
- `figure:` couples an annex to its image under `build/figs/`.
- Filename order is slide order. `01_title.md` to `11_statement.md` form the main deck; `A1_formulas.md`, `A2_shapes.md` and `A3_numbers.md` are numbered A1, A2, A3 and are Q&A backup.

## Build and navigation

The assembled deck is `build/Transformers_Presentation.pptx`.

From this folder, after creating the locked environment with `uv sync`:

```
uv run python render.py check
uv run python render.py figs
uv run python render.py all
```

`all` regenerates the 28 cumulative layer PNGs and the 3 annex figures, runs the dash and key gates, assembles the PPTX and exports PDF, PNGs and contact sheets. Use `check` for prose and key validation alone. The expected final line is `SUCCESS: 11 main slides + 3 proof annexes (19 on-click animations)`, followed by the speaker-note word count.

In the presentation, press Space or the forward arrow to reveal the next layer and the back arrow to go back. There are 19 click reveals across the nine content slides. The diagram evolves in place, one layer at a time.

## Known limits

- The layers are static PNGs revealed in sequence, so each one must be legible on its own and show an obvious single change from the previous layer.
- Scores grow with key width, which is why the scaling factor matters. The measured values are on slide 06 and in annex A3.
- Attention maps show where information comes from, not how the decision is made (slide 11).
- The fine-tuning result comes from a single small run on 1,600 reviews. It is evidence for transfer, not a general benchmark.
- Narration must stay between 650 and 690 words over the main slides.
