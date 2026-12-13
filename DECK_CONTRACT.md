# DECK CONTRACT v3: animations séquentielles au clic (SANS VIDÉO)

> Source : `FILM_NARRATIF.md`. Version 3 annule et remplace v2.
> **Décision utilisateur (formelle) : AUCUNE vidéo, AUCUN MP4.** Les vidéos ne peuvent pas être contrôlées ni posées sur un slide. Ce que l'utilisateur veut : des animations **séquentielles contrôlables au clic du bouton « suivant »**, où le schéma ÉVOLUE à chaque clic.
> Mécanisme retenu : le `kind: build` éprouvé du deck de référence A : N images PNG empilées sur le même slide, mêmes axes, même échelle, encre cumulative ; la couche 1 est visible, les couches 2..N apparaissent une par une par des animations OOXML natives `clickEffect` (`add_onclick_appear_animations`). L'utilisateur avance avec `Space`/`→` et peut revenir avec `←`.

## Périmètres (un agent = un périmètre, zéro chevauchement)

| Agent | Fichiers autorisés | Interdit |
|---|---|---|
| PROSE | `slides/*.md`, `RULES.md`, `README.md` | tout code Python, toute figure |
| STEP-A | `scripts/figures/step_act1_figs.py`, `build/figs/` (ses propres clés) | slides, deck.py, anims.py |
| STEP-B | `scripts/figures/step_act2_figs.py`, `build/figs/` (ses propres clés) | slides, deck.py, anims.py |
| STEP-C | `scripts/figures/step_act3_figs.py`, `build/figs/` (ses propres clés) | slides, deck.py, anims.py |
| CODE | `scripts/deck.py`, `render.py`, `scripts/check_keys.py` | slides, figures |

## Structure des 14 slides (noms figés, clés figées)

| Fichier | kind | clés de couches | Acte |
|---|---|---|---|
| `01_title.md` | `title` | none | Ouverture |
| `02_problem.md` | `build` | `c02_1, c02_2, c02_3` | I : la chaîne oublie |
| `03_qkv.md` | `build` | `c03_1, c03_2, c03_3` | II : requête / clé / valeur |
| `04_attention.md` | `build` | `c04_1, c04_2, c04_3, c04_4` | II : score → softmax → somme |
| `05_mask.md` | `build` | `c05_1, c05_2, c05_3` | III : ne pas tricher |
| `06_scale.md` | `build` | `c06_1, c06_2, c06_3` | III : mise à l'échelle |
| `07_multihead.md` | `build` | `c07_1, c07_2, c07_3` | III : têtes gratuites |
| `08_shapes.md` | `build` | `c08_1, c08_2, c08_3` | IV : forme invariante |
| `09_block.md` | `build` | `c09_1, c09_2, c09_3` | IV : brique empilable |
| `10_transfer.md` | `build` | `c10_1, c10_2, c10_3` | IV : transfert |
| `11_statement.md` | `statement` | none | Thèse finale |
| `A1_formulas.md` | `figure` | `a01_formulas` | annexe |
| `A2_shapes.md` | `figure` | `a02_shapes` | annexe |
| `A3_numbers.md` | `figure` | `a03_numbers` | annexe |

Total couches : 3+3+4+3+3+3+3+3+3 = 28 clés `c*`. Clics = 28 - 9 = **19 révélations au clic**.

Répartition des figures :
- STEP-A : `c02_*` (3), `c03_*` (3), `c04_*` (4) = 10 couches.
- STEP-B : `c05_*` (3), `c06_*` (3), `c07_*` (3) = 9 couches.
- STEP-C : `c08_*` (3), `c09_*` (3), `c10_*` (3) = 9 couches.
- FIG (déjà fait) : `a01_formulas`, `a02_shapes`, `a03_numbers` dans `transformers_figs.py`.

## Règles PROSE

1. Anglais. Une question par slide, une réponse par slide, ordre du film.
2. Interdits : `know by heart`, `memorize`, `for the exam`, `quiz question`, `revision`, `professor's exact terms`, `you must remember`, `Thank you`, `Questions?`, `16 hops`, `100x fewer`, `9.88`.
3. Voix : « I built », « I measured », « I checked against PyTorch ».
4. Front-matter : `kind: build`, `steps: cNN_1, cNN_2, ...` (3 ou 4 couches), `caption:` une ligne. Supprimer tout `movie:` et tout `reveal:` (obsolètes). `status: final`.
5. Notes : 650-690 mots sur les 11 slides principaux. `Click 1: ...` aligné avec le nombre de couches (3 couches = 3 clics décrits ; la première couche est déjà visible, les clics 2 et 3 révèlent).
6. Annexes = backup Q&A, titres « If you ask me about ... ».
7. Gate `check-dashes.sh` : ASCII uniquement, pas de tiret cadratin/demi-cadratin/`~`.

## Règles STEP-A/B/C (animation séquentielle)

- Chaque module expose un `FIGURE_KEYS` tuple avec SES clés uniquement, et une fonction `render()` qui produit `build/figs/<key>.png`.
- Canevas identique pour toutes les couches d'un même slide : **9.16 x 4.02 in @ 200 dpi**, axe 0..100, fond `PAPER` via `style.save_fig`. Zéro jitter, zéro chevauchement, zéro texte coupé.
- **Encre cumulative** : la couche N redessine exactement la couche N-1 et ajoute UN seul geste nouveau (une flèche qui se trace, une case qui se remplit, une barre qui grandit, un bloc qui s'empile). À chaque clic, l'œil voit une évolution évidente.
- Palette `style.py` : BLEU = mécanisme, CORAIL = problème/limite, AMBRE = idée/surprise, INK, GREY, BLUE_P, PAPER.
- Nombres vérifiés uniquement (voir `FILM_NARRATIF.md` et le rapport du vérificateur) : 16 tokens / 14 bonds ; std 2.02/7.94/22.80 → ~1.0 ; poids max 0.95 → 0.32 ; 4d² = 1 048 576 ; (2,4,8,h=2,d_head=4) ; 0.7585/0.7975 vs 0.6145/0.7490 ; prev 0.64, `<sos>` 0.84 ; 3.99s → 0.79s.
- Interdit : aucun MP4, aucun GIF, aucun `movie:`.

## Règles CODE

- RESTAURER `kind_build` tel quel (il est déjà correct dans le deck de référence : couches progressives + `add_onclick_appear_animations`).
- Ne pas utiliser `kind_movie`. Laisser le code mort sans effet ou le neutraliser, mais aucun slide ne l'utilise.
- `render.py` : `figs`/`all` appelle `transformers_figs.py`, `step_act1_figs.py`, `step_act2_figs.py`, `step_act3_figs.py`. Plus aucun appel à `anims.py`.
- `check_keys.py` : lit les registres `FIGURE_KEYS` des 4 modules de figures ; n'attend aucun `MOVIE_KEYS` (0 vidéo). Vérifie zéro orphelin dans les deux sens.

## Vérification finale (agent QA)

`render.py all` doit afficher : `check-dashes OK`, `check_keys OK`, `SUCCESS: 11 main slides + 3 proof annexes (19 on-click animations)`, `Speaker notes: 6xx words (~4.x min)`, `OK: 14 slide PNGs + 3 contact sheets`. Puis inspection des 3 contact sheets. Itérer jusqu'à ce que chaque slide soit 10/10.
