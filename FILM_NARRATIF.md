# Film narratif : exposé Lab 6 (Transformers)

> **CSC_51054_EP · oral de 5 min · anglais obligatoire**
> Ce document est la source de vérité du fil. Aucun slide, aucune figure, aucune note ne doit être écrit avant qu'il soit validé. Il raconte **une seule chose** : comment une phrase devient une représentation que la machine peut utiliser. Tout le reste en découle.

---

## Le fil en une phrase

**Une chaîne oublie ; un regard direct se souvient ; ce regard s'entraîne sans tricher ; empilé et pré-entraîné, il devient un outil qui transfère.**

Le fil est un mouvement en quatre actes, pas une liste de notions. Chaque slide pose **une question** et apporte **le geste qui répond**. Le jury doit pouvoir, à la fin, raconter l'histoire avec moi.

| Acte | Tension | Question posée | Gestes de réponse |
|---|---|---|---|
| I : La chaîne | Une phrase où le verbe est loin du sujet | *Comment l'information fait-elle 16 bonds sans se perdre ?* | RNN chaîne → gradient qui s'étiole → saut direct |
| II : Le regard | On veut que chaque mot voie les autres | *Comment un mot « regarde » un autre mot ?* | Requête / clé / valeur → score → softmax → somme pondérée |
| III : Les règles du jeu | Si tout le monde se voit, on triche | *Comment entraîner sans laisser copier la réponse ?* | Masque causal ; mise à l'échelle par √d ; plusieurs têtes |
| IV : L'outil | Un bloc qui ne change pas de forme | *Comment empiler, puis réutiliser ce qu'on a appris ?* | Bloc empilable → pré-entraînement → transfert → limite honnête |

---

## Acte I : La chaîne qui oublie

**Slide 1 · Ouverture.** Je ne commence pas par une définition. Je commence par une phrase entendue dans le cours : *« The computer which I had just put into the machine room on the fifth floor crashed. »* Le verbe `crashed` s'accorde avec `computer`, pas avec `floor` : seize mots les séparent.

*Question : comment un réseau récurrent garde-t-il cette information sur seize bonds ?*

**Slide 2 · La cassure.** Le gradient est un produit de seize Jacobiens. Quand le facteur dominant est sous 1, ce produit décroît exponentiellement : l'information du début s'évapore. Je montre la chaîne, puis le trait rouge qui s'estompe, puis le saut direct de `computer` vers `crashed`. Ce saut est la promesse de tout le reste.

*Transition : « Et si, au lieu de transmettre de proche en proche, chaque mot pouvait regarder tous les autres ? »*

---

## Acte II : Le regard

**Slide 3 · Trois rôles.** Un mot ne devient pas un vecteur unique, il devient trois rôles. J'emprunte le langage du cours, mais je le raconte : la **requête**, c'est la question que je pose ; la **clé**, c'est la carte de visite que je présente ; la **valeur**, c'est ce que j'ai à transmettre. Les trois matrices sont apprises : le modèle décide lui-même ce que « chercher » veut dire.

*Question : comment deux mots se disent-ils qu'ils se correspondent ?*

**Slide 4 · Le score puis le poids.** On multiplie la requête de l'un par la clé de l'autre : un score. Tous les scores forment un tableau ; chaque ligne est une distribution après softmax. Une case chaude signifie « ce mot regarde fort celui-là ». On multiplie alors ces poids par les valeurs et on additionne : **la représentation d'un mot est la moyenne pondérée des mots qu'il regarde**. C'est le cœur, l'équation unique de l'exposé.

*Transition : « Mais si tout le monde se voit, comment entraîner un modèle à prédire le mot suivant ? »*

---

## Acte III : Les règles du jeu

**Slide 5 · Ne pas tricher.** Entraîner sur une phrase entière en une passe, c'est risquer que la position `i` copie la position `i+1`, qu'elle doit justement prédire. Le masque causal interdit de regarder vers l'avant : le triangle supérieur se vide. Ce n'est pas un détail d'implémentation, c'est la règle du jeu.

**Slide 6 · La surprise de la mise à l'échelle.** Je raconte une mesure que j'ai faite dans le lab : plus la dimension des clés augmente, plus les scores sont grands (2,02 → 7,94 → 22,80), et plus le softmax se fige (poids max 0,95). Diviser par √d ramène tout autour de 1 et le poids max à 0,32. Un softmax figé n'a presque plus de gradient : l'apprentissage s'arrête. Le facteur d'échelle n'est pas une convention, c'est un sauvetage.

**Slide 7 · Plusieurs regards.** Un seul regard ne peut pas tout voir. Je raconte la parallélisation en têtes : chacune dans sa tranche, chacune son motif. Puis la surprise agréable : toutes les têtes加上 la projection finale coûtent **4d²**, exactement le prix d'une seule tête pleine. Regarder plusieurs fois est *gratuit*. C'est le trait d'esprit du modèle.

*Transition : « Maintenant, empilons ça. »*

---

## Acte IV : L'outil

**Slide 8 · La forme qui ne bouge pas.** Je montre la promenade du tenseur sur un exemple minuscule (2 phrases, 4 mots, largeur 8). L'entrée et la sortie ont la même forme : c'est pour ça qu'on peut empiler des blocs comme des briques. Je note au passage le coût réel : la matrice de scores est T × T, donc deux fois plus de mots coûtent quatre fois plus de calcul.

**Slide 9 · La brique.** Attention, résidu, normalisation ; puis réseau de feed-forward, résidu, normalisation. L'attention mélange les mots entre eux, le FFN travaille chaque mot séparément. J'ajoute une phrase de vérification : à poids égaux, ma brique écrite à la main et celle de PyTorch donnent la même sortie. Ce n'est pas une revendication, c'est une preuve que j'ai compris.

**Slide 10 · Le paiement.** On prend ce modèle pré-entraîné sur du texte brut, on remplace seulement la tête, et on l'entraîne sur 1 600 avis. En une époque : 75,9 % contre 61,5 % pour le modèle from scratch ; meilleur résultat 79,8 % contre 74,9 %. La leçon : le pré-entraînement fournit déjà des représentations, la nouvelle tête n'apprend qu'une frontière, et il agit comme régularisateur sur un petit jeu.

**Slide 11 · La limite honnête, puis la thèse.** Je termine par ce que les cartes d'attention *ne* disent pas : elles montrent d'où vient l'information, pas comment la décision est prise. C'est cette distance qui montre que j'ai compris l'outil. Puis la phrase qui reste à l'écran pendant les questions : **l'accès direct a remplacé la récurrence ; le pré-entraînement rend les représentations transférables.**

---

## Annexes = réponses aux questions, pas fiches de révision

Les trois slides de fin ne sont **pas** des « formules à connaître par cœur ». Ce sont des réserves pour la phase de questions, annoncées comme telles :

- **A1 : « Si vous me demandez le mécanisme exact »** : les équations, présentées comme le détail que je peux donner.
- **A2 : « Si vous me demandez les dimensions »** : la promenade complète des formes.
- **A3 : « Si vous me demandez les mesures »** : les chiffres du lab et du quiz.

Aucun slide de remerciement, aucun slide « Questions ? ». La dernière thèse reste affichée.

---

## Contraintes de mise en scène (à respecter à l'exécution)

1. **Une question par slide**, une réponse par slide. Si un slide n'a pas de question, il est à refaire.
2. **Anglais à l'écran et dans les notes.** Langue officielle du cours.
3. **Sous 5 minutes** : 650 à 690 mots de notes sur les 11 slides principaux (140 wpm). Les annexes ne comptent pas.
4. **Pas de langage de fiche de révision** : interdits « know by heart », « memorize », « for the exam », « quiz question », « the professor's exact terms ». Je présente mon travail, je n'enseigne pas mes enseignants.
5. **Formes et figures au service du fil** : chaque figure porte un acte et la question qu'elle résout ; zéro chevauchement, zéro texte coupé, couleurs cohérentes (bleu = mécanisme, corail = problème/limite, ambre = idée).
6. **Tout nombre vérifiable** : tiré du cours, du lab ou des quiz, jamais inventé.
7. **12 clics au total** : le révélé progressif accompagne l'histoire, il ne la remplace pas.
