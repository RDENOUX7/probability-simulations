# probability-simulations

Des problèmes de probabilité classiques, chacun résolu **deux fois** : par une formule exacte, puis par une simulation Monte Carlo vectorisée avec son intervalle de confiance. La formule n'est acceptée que si elle tombe dans l'intervalle de la simulation.

| | |
|---|---|
| Problèmes | Monty Hall, anniversaires, secrétaire, collectionneur de coupons, aiguille de Buffon, anniversaires proches, indépendance deux à deux |
| Résultat | 7 formules sur 7 dans l'IC à 95 % (environ 6,6 attendues) |
| Code | Python 3.12+, NumPy, SciPy, Matplotlib, aucune boucle sur les répétitions |
| Qualité | 62 tests (pytest, Hypothesis), `mypy --strict`, ruff |

![Convergence des estimations Monte Carlo](docs/figures/convergence.png)

## La méthode : un outil Monte Carlo commun

Toutes les simulations passent par `src/probability_simulations/mc.py`. Pour $`N`$ réalisations indépendantes $`X_1, \dots, X_N`$ (des 0 et des 1 pour une probabilité, des nombres pour une espérance) :

```math
\hat\mu = \frac{1}{N} \sum_{i=1}^{N} X_i, \qquad \mathrm{es} = \frac{s}{\sqrt{N}}, \qquad \mathrm{IC}_{95\%} = \hat\mu \pm 1{,}96 \; \mathrm{es}
```

où $`s`$ est l'écart-type empirique. On rapporte aussi l'écart en erreurs standard, $`z = (\hat\mu - \mu_{\text{exact}}) / \mathrm{es}`$.

**Deux critères différents, volontairement.**
- Les scripts appliquent le critère du programme : la formule est-elle dans l'IC à 95 % ? Même avec un code parfait, elle en sort environ **une fois sur 20**. Sur les 69 tailles de groupe du paradoxe des anniversaires, on observe 66 réussites pour environ 66 attendues.
- Les tests automatiques exigent $`\lvert z \rvert < 4`$ : un test ne doit pas échouer par malchance (environ 6 fois sur 100 000 seulement). La couverture réelle de 95 % est vérifiée à part, sur des milliers de répétitions.

## Résultats

| Simulation | Formule | Exact | Estimation | IC à 95 % | z | Dans l'IC | N |
|---|---|---|---|---|---|---|---|
| Monty Hall, rester | $`1/3`$ | 0.3333 | 0.3338 | ± 0.0021 | +0.48 | oui | 200 000 |
| Monty Hall, changer | $`2/3`$ | 0.6667 | 0.6662 | ± 0.0021 | -0.48 | oui | 200 000 |
| Monty Hall ignorant, changer | $`1/2`$ | 0.5000 | 0.4989 | ± 0.0027 | -0.78 | oui | 133 255 |
| Anniversaires, n = 23 | $`1 - \prod_{k<n} (365-k)/365`$ | 0.5073 | 0.5087 | ± 0.0022 | +1.25 | oui | 200 000 |
| Secrétaire, n = 100, r = 37 | $`\frac{r}{n} \sum_{i>r} \frac{1}{i-1}`$ | 0.3710 | 0.3702 | ± 0.0021 | -0.74 | oui | 200 000 |
| Coupons, n = 50 | $`n H_n`$ | 224.9603 | 224.8537 | ± 0.2708 | -0.77 | oui | 200 000 |
| Buffon, π (l = d) | $`2l / (d\,P)`$ | 3.1416 | 3.1388 | ± 0.0046 | -1.18 | oui | 1 000 000 |

Tableau régénéré par `scripts/convergence.py` dans [`docs/synthesis.md`](docs/synthesis.md).

### Monty Hall : changer de porte gagne 2 fois sur 3

Simulation de millions de parties en quelques tableaux NumPy. Le résultat se généralise à $`n`$ portes : on gagne avec probabilité $`(n-1)/n`$ en changeant. Contre-expérience : si l'animateur ouvre une porte **au hasard** et qu'on ne garde que les parties où il ne révèle pas la voiture, l'avantage disparaît (1/2 contre 1/2).

### Paradoxe des anniversaires : 23 personnes suffisent

```math
P(\text{au moins un anniversaire commun}) = 1 - \prod_{k=0}^{n-1} \frac{365 - k}{365} \approx 1 - e^{-n(n-1)/730}
```

Ce qui compte, c'est le nombre de **paires** : 23 personnes forment 253 paires. Le produit est calculé en logarithmes, et l'approximation s'écarte d'au plus 0,011 de la formule exacte.

![Paradoxe des anniversaires](docs/figures/birthday.png)

### Problème du secrétaire : observer 37 % des candidats

On refuse les $`r`$ premiers candidats, puis on prend le premier qui bat tous les précédents. La probabilité de choisir le meilleur vaut

```math
P(r, n) = \frac{r}{n} \sum_{i=r+1}^{n} \frac{1}{i-1} \;\approx\; -x \ln x \quad \text{avec } x = r/n
```

maximale pour $`x = 1/e`$ : on choisit alors le meilleur avec une probabilité d'environ 37 %, **quel que soit** $`n`$. La formule est vérifiée par énumération des 120 ordres possibles pour $`n = 5`$.

![Problème du secrétaire](docs/figures/secretary.png)

### Collectionneur de coupons : les dernières images coûtent cher

Avec $`k-1`$ images déjà obtenues, une nouvelle image arrive avec probabilité $`(n-k+1)/n`$. Le temps total est une somme de lois géométriques :

```math
E[T] = n \sum_{i=1}^{n} \frac{1}{i} = n H_n \approx n \ln n
```

soit 225 achats en moyenne pour 50 images. Une seconde simulation, achat par achat, confirme la décomposition en lois géométriques.

![Collectionneur de coupons](docs/figures/coupons.png)

### Aiguille de Buffon : estimer π sans utiliser π

Une aiguille de longueur $`l`$ coupe une latte de largeur $`d \ge l`$ avec probabilité $`P = 2l/(\pi d)`$, d'où l'estimateur $`\hat\pi = 2l/(d \hat P)`$.
- **Sans tricher** : l'angle de l'aiguille n'est pas tiré dans $`[0, \pi/2]`$, ce qui utiliserait π. On tire un point uniforme dans un quart de disque (par rejet dans le carré), ce qui donne une direction uniforme.
- **L'intervalle de π** vient de la méthode delta : $`\mathrm{es}(\hat\pi) \approx \hat\pi \; \mathrm{es}(\hat P) / \hat P`$.

Avec un million d'aiguilles : $`\hat\pi = 3{,}139 \pm 0{,}005`$.

### L'erreur décroît en 1/√N, pour tous les problèmes

![Vitesse de convergence](docs/figures/error_rate.png)

En échelle log-log, toutes les demi-largeurs relatives sont des droites de pente $`-1/2`$ : gagner une décimale coûte 100 fois plus de simulations. Seule la hauteur change, fixée par la variance relative. Pour une précision de 1 %, il faut environ 2 900 collections de coupons, mais 77 000 parties pour estimer P(gagner en restant) = 1/3 : plus une probabilité est petite, plus elle est coûteuse à estimer.

## Exercice de modélisation : anniversaires à ±1 jour près

**Question.** Sur 10 personnes, quelle est la probabilité que deux anniversaires soient à un jour près ou moins ?

**Modèle.** 365 jours, naissances uniformes et indépendantes, calendrier **circulaire** (le 31 décembre et le 1er janvier sont voisins), ce qui donne le même nombre de voisins à chaque jour. On compte le complémentaire, « tous espacés de plus de $`k`$ jours » (Naus, 1974) :

```math
P(\text{aucune paire à } k \text{ jours près}) = \frac{(d - nk - 1)!}{d^{\,n-1} \, (d - n(k+1))!}
```

Pour $`k = 0`$, on retrouve le paradoxe classique. La formule est vérifiée par énumération exhaustive sur de petits calendriers, puis par simulation.

**Réponse.** 0,3147, contre 0,1169 pour le même jour exact. Le seuil de 50 % est atteint avec 23 personnes pour le même jour, 14 personnes à ±1 jour et 7 personnes à ±7 jours.

![Anniversaires proches](docs/figures/near_birthdays.png)

## Questions de compréhension

**Pourquoi changer de porte au Monty Hall double-t-il les chances ?**
Le premier choix est mauvais avec probabilité 2/3. Dans ce cas, l'animateur, qui **sait** où est la voiture, est obligé d'ouvrir l'autre porte perdante, et la porte restante cache la voiture. Changer gagne donc dans les 2/3 des cas, rester dans 1/3. C'est l'information de l'animateur qui crée l'avantage : un animateur qui ouvre au hasard ramène à 1/2 contre 1/2, comme le montre la simulation.

**L'indépendance deux à deux implique-t-elle l'indépendance mutuelle ?**
Non. On lance deux pièces $`X, Y`$ et on pose $`Z = X \oplus Y`$ (XOR). Les quatre issues $`000, 011, 101, 110`$ ont chacune la probabilité 1/4.
- Chaque paire est indépendante : $`P(X = 1, Y = 1) = 1/4 = 1/2 \times 1/2`$, et de même pour les deux autres paires.
- Mais $`P(X = 1, Y = 1, Z = 1) = 0 \neq 1/8`$ : deux variables déterminent la troisième.

Le projet en montre une version liée aux anniversaires : « 1 et 2 sont nés le même jour » et « 1 et 3 aussi » imposent « 2 et 3 aussi ». Les coïncidences de paires sont indépendantes deux à deux mais pas mutuellement, d'où le statut d'approximation de $`1 - e^{-n(n-1)/730}`$.

**Comment dénombrer le complémentaire pour simplifier un calcul ?**
On utilise $`P(A) = 1 - P(\bar A)`$ quand $`\bar A`$ est plus simple que $`A`$. « Au moins deux personnes partagent un anniversaire » regroupe beaucoup de cas qui se chevauchent (une paire, deux paires, un triplet…), qu'il faudrait additionner sans les compter deux fois. Le complémentaire, « tous différents », est un seul cas qui se compte par un produit : $`365 \times 364 \times \cdots \times (365 - n + 1)`$. La même idée donne la formule des anniversaires proches.

## Structure

```
src/probability_simulations/
    mc.py              estimation Monte Carlo, IC, z, estimation cumulée
    monty_hall.py      n portes, animateur ignorant
    birthday.py        formule exacte, approximation, simulation
    secretary.py       règle 1/e
    coupons.py         n H_n, variance, simulation directe
    buffon.py          estimation de π, méthode delta
    near_birthdays.py  anniversaires à k jours près (Naus)
    independence.py    indépendance deux à deux sans indépendance mutuelle
scripts/               une expérience par script, figures dans docs/figures
tests/                 un fichier de tests par module
```

## Reproduire

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q
python scripts/monty_hall.py
python scripts/birthday.py
python scripts/classics.py
python scripts/convergence.py
python scripts/modelling.py
```

Graines fixées : les chiffres ci-dessus sont reproduits à l'identique.

## Licence

MIT
