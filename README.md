# Combien coûte le risque de défaut sur un swap de taux ?

**XVA d'un swap de taux d'intérêt : CVA, DVA et FVA par Monte-Carlo dans le modèle de Vasicek, effet du collatéral et du risque de corrélation défavorable.**
Finance de marché · modèle de taux · risque de contrepartie · simulation Monte-Carlo · Python, NumPy

![Profil d'exposition du swap payeur à 10 ans](figures/profil_exposition.png)

📄 [Rapport PDF (6 pages)](rapport/rapport.pdf) · 🇬🇧 [Version anglaise de ce projet](https://github.com/Ashraf-Parasha/xva-interest-rate-swap)

## Problématique

Le prix d'un produit dérivé enseigné dans les manuels suppose que personne ne fait défaut et que le financement est
gratuit. En pratique, une banque corrige ce prix « propre » du risque de contrepartie et du coût de financement : ce sont
les XVA. Sur un swap payeur à 10 ans, **de combien le risque de défaut change-t-il la valeur du contrat, quelle part de
cette correction le collatéral efface-t-il, et quelle part s'ajoute quand défaut et taux évoluent ensemble ?**

## Réponse en une ligne

Le risque de contrepartie coûte **24,6 points de base** du nominal (ajustement total −20,1 pb avec la DVA et la FVA) ; un
seuil de collatéral à 1 % du nominal en efface **78 %**, et une dépendance défavorable entre taux et crédit peut le **doubler**.

## Méthode

1. **Taux.** Taux court de Vasicek `dr = a(b - r)dt + sigma dW`, simulé avec la transition gaussienne exacte et des
   variables antithétiques (40 000 trajectoires, 240 pas de temps).
2. **Revalorisation du swap.** À chaque date trimestrielle, le swap est réévalué sur chaque trajectoire avec le prix
   zéro-coupon de Vasicek en formule fermée : `V(t) = 1 - P(t,T_n) - K * delta * somme P(t,T_j)`.
   Le taux fixe `K` est le taux au pair, donc `V(0) = 0`.
3. **Exposition.** `EE(t) = E[max(V,0)]`, `ENE(t) = E[max(-V,0)]`, `PFE 95 %` = 95e centile de `V`.
4. **Ajustements.**
   - `CVA = (1 - R_C) * somme E[D(0,t) V+(t)] * dPD_C(t)`
   - `DVA = (1 - R_B) * somme E[D(0,t) V-(t)] * dPD_B(t)`
   - `FVA = somme (s_emprunt * E[D V+] - s_prêt * E[D V-]) * dt`

   Les probabilités de défaut viennent d'une intensité constante `lambda = spread / (1 - R)`.
5. **Collatéral.** Un seuil de CSA `H` plafonne l'exposition à `min(V+, H)`.
6. **Corrélation défavorable.** L'intensité de défaut devient aléatoire et liée aux taux :
   `lambda_t = lambda_0 * exp(beta * z_t - beta^2 / 2)`, où `z_t` est le taux court centré réduit.
   Sa moyenne reste `lambda_0` : seule la dépendance change, pas la qualité de crédit moyenne.

## Résultats

Paramètres illustratifs : `a = 0,10`, `b = 3 %`, `sigma = 1 %`, `r0 = 2,5 %` ; écart de crédit de la contrepartie 150 pb,
de la banque 60 pb, recouvrement 40 % ; écarts de financement 50 / 20 pb. Graine 42.

| Contrôle | Valeur |
|---|---|
| `P(0, 10 ans)` Monte-Carlo contre formule fermée | 0,77114 contre 0,77106 (écart 0,010 %) |
| Taux de swap au pair | 2,6062 % |

| Ajustement | points de base du nominal |
|---|---|
| CVA | 24,57 |
| DVA | 10,03 |
| FVA | 5,58 |
| Total (−CVA + DVA − FVA) | **−20,12** |

| Seuil du CSA (% du nominal) | CVA (pb) | Baisse |
|---|---|---|
| aucun | 24,57 | – |
| 5,0 % | 18,28 | 25,6 % |
| 2,0 % | 9,72 | 60,4 % |
| 1,0 % | 5,36 | **78,2 %** |
| 0,5 % | 2,82 | 88,5 % |

| beta (dépendance taux / défaut) | CVA (pb) | par rapport à l'indépendance |
|---|---|---|
| −0,5 (favorable) | 13,38 | −45,5 % |
| 0,0 | 24,57 | 0,0 % |
| +0,5 (défavorable) | 38,79 | +57,9 % |
| +1,0 (défavorable) | 52,31 | **+112,9 %** |

Un swap payeur gagne de la valeur quand les taux montent. Si le crédit de la contrepartie se dégrade aussi quand les
taux montent (`beta > 0`), l'exposition et la probabilité de défaut grimpent ensemble et la CVA double.

## Limites

- Vasicek à un facteur et à paramètres constants, non calibré sur une courbe de marché ; les taux peuvent devenir négatifs.
- Une seule courbe pour l'actualisation et les taux variables.
- Collatéral idéalisé (plafond instantané) : ni période de marge en risque, ni montant minimal de transfert.
- Intensité de défaut déterministe dans le cas de base ; CVA et DVA calculées sans tenir compte de l'ordre des défauts.
- Exposition mesurée aux seules dates de paiement.

## Reproduire

```bash
pip install -r requirements.txt
python xva_swap.py               # simulation, XVA, collatéral, corrélation, figure
```

Rapport : `python rapport/donnees.py && cd rapport && pdflatex rapport.tex` (figures pgfplots, style commun `rapport-ash.sty`).

## Structure du dépôt

| Fichier | Rôle |
|---|---|
| `xva_swap.py` | Simulation de Vasicek, revalorisation du swap, CVA, DVA, FVA, collatéral, corrélation défavorable, figure |
| `figures/profil_exposition.png` | Profil d'exposition EE, ENE, PFE 95 % |
| `rapport/rapport.pdf`, `rapport/` | Rapport de 6 pages, sa source LaTeX et les données de ses figures |

## Références

O. Vasicek (1977), *An equilibrium characterization of the term structure*, Journal of Financial Economics.
J. Gregory (2020), *The xVA Challenge*, 4e édition, Wiley.

---

Bilal Ashraf · Master en Ingénierie Mathématique, Université Côte d'Azur
