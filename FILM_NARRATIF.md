# Film narratif : expose Lab 6 (Transformers)

> **CSC_51054_EP | oral de 5 min | anglais a l'ecran et dans les notes**
> Refonte complete en **5 slides cles de corps** (+ couverture, these finale, et 3 annexes Q&A), entierement construite autour d'un **seul et meme exemple fil rouge** du debut a la fin : la critique de livre `"Not a bad book"` (`T = 4` tokens).

---

## Le fil unique en une phrase

**Une meme phrase (`"Not a bad book"`) traverse 5 mecanismes : chaque slide revele un defaut concret sur cette phrase et introduit le mecanisme exact du Lab 6 qui le corrige.**

| Slide cle | Defaut sur `"Not a bad book"` | Mecanisme introduit | Resultat exact sur l'exemple & Lab 6 |
|---|---|---|---|
| **1. Why Attention? Q, K, V** (`02_qkv.md`) | Chaine RNN : l'information de `"Not"` s'etiole jusqu'a `"bad"` | Acces direct O(1) via projections apprises Q, K, V + softmax | `"bad"` regarde `"Not"` a 0.71 -> polarite inversee `-1.0` -> `+0.52` |
| **2. Causal Mask & 1/sqrt(d_k)** (`03_mask_scale.md`) | `"bad"` triche en voyant `"book"` ; scores explosent avec `d_k` | Masque triangulaire causal (`tril`, `-inf`) + division par `sqrt(d_k)` | Triangle superieur a 0 ; std `22.80 -> 1.01`, max weight `0.95 -> 0.32` |
| **3. Multi-Head & Positional Encoding** (`04_mha_pe.md`) | 1 tete ne voit qu'un lien ; permuter la phrase ne change rien | `h` tetes paralleles au meme cout `4d^2` + encodage sinusoidal `PE` | Head 1 local (`0.64` prev Lab 6), Head 2 polarite (`0.71` `"Not"`) ; forme `(B, T, d)` conservee |
| **4. Stackable Block, LM & KV Cache** (`05_block_lm.md`) | 1 couche trop faible ; generation autoregressive en O(n^2) | Bloc residuel (MHA + Add&Norm + FFN + Add&Norm), pile 4 couches, KV Cache | Match PyTorch `4.77e-7` ; loss `10.82 -> 7.32` ; KV Cache `3.99s -> 0.79s` (5x) |
| **5. Transfer Learning & Honest Limits** (`06_transfer.md`) | 1 600 avis etiquetes surapprennent from scratch | Remplacement de la tete (`50,001 -> 2`) sur `select_last_token("book")` | Pretrained `75.9%` Ep 1 / `79.8%` pic vs `61.5%` / `74.9%` ; limite : attention != explication causale |

---

## Structure totale (strictement < 5 minutes)

- **Slide 1** (`01_title.md`) : Titre & annonce de l'exemple fil rouge (`"Not a bad book"`).
- **Slides 2 a 6** (`02_qkv.md` .. `06_transfer.md`) : **5 slides cles** (`kind: build`, 4 couches cumulatives par slide = **15 animations progressives au clic**).
- **Slide 7** (`07_statement.md`) : These finale qui reste a l'ecran pour les questions (aucune slide "Thank you / Questions?").
- **Annexes A1, A2, A3** : Reserves Q&A (equations exactes, promenade des shapes, mesures verifiees du Lab 6).
