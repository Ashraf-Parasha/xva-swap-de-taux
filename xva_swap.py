"""
XVA d'un swap de taux d'intérêt dans le modèle de taux court de Vasicek.

Calcule par Monte-Carlo la CVA, la DVA et la FVA d'un swap payeur, puis
étudie l'effet d'un seuil de collatéral (CSA) et du risque de corrélation
défavorable (wrong-way risk).

    CVA = (1 - R_C) * somme_k  E[D(0,t_k) V+(t_k)] * dPD_C(t_k)
    DVA = (1 - R_B) * somme_k  E[D(0,t_k) V-(t_k)] * dPD_B(t_k)
    FVA = somme_k  ( s_emprunt * E[D V+] - s_prêt * E[D V-] ) * dt

Usage :  python xva_swap.py
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ----------------------------------------------------------------- paramètres
A, B_LONG, SIGMA, R0 = 0.10, 0.03, 0.01, 0.025   # Vasicek : dr = a(b - r)dt + sigma dW
MATURITE, DELTA = 10.0, 0.25                     # swap 10 ans, paiements trimestriels
NOMINAL = 1.0
N_TRAJ, SOUS_PAS = 40_000, 6                     # 6 pas de simulation par trimestre
SPREAD_C, REC_C = 0.0150, 0.40                   # spread CDS et taux de recouvrement de la contrepartie
SPREAD_B, REC_B = 0.0060, 0.40                   # spread CDS et taux de recouvrement de la banque
FIN_EMPRUNT, FIN_PRET = 0.0050, 0.0020           # spreads de financement (emprunt, prêt)
GRAINE = 42


# --------------------------------------------------------- modèle de Vasicek
def prix_zero_coupon(r, tau):
    """Prix P(t, t+tau) de l'obligation zéro-coupon sachant le taux court r (formule fermée)."""
    b_fn = (1.0 - np.exp(-A * tau)) / A
    a_fn = np.exp((B_LONG - SIGMA**2 / (2 * A**2)) * (b_fn - tau)
                  - SIGMA**2 * b_fn**2 / (4 * A))
    return a_fn * np.exp(-b_fn * r)


def simuler_taux_court(n_traj, n_pas, dt, rng):
    """Simulation exacte de trajectoires de Vasicek. Renvoie un tableau (n_traj, n_pas+1)."""
    amort = np.exp(-A * dt)
    ecart = SIGMA * np.sqrt((1.0 - amort**2) / (2 * A))
    r = np.empty((n_traj, n_pas + 1))
    r[:, 0] = R0
    moitie = n_traj // 2
    for i in range(n_pas):
        z = rng.standard_normal(moitie)
        z = np.concatenate([z, -z])                       # variables antithétiques
        r[:, i + 1] = r[:, i] * amort + B_LONG * (1.0 - amort) + ecart * z
    return r


# --------------------------------------------------------------------- swap
def taux_pair(dates_paiement):
    """Taux fixe qui annule la valeur du swap en t = 0."""
    p = prix_zero_coupon(R0, dates_paiement)
    return (1.0 - p[-1]) / (DELTA * p.sum())


def valeurs_swap(r_paie, dates_paiement, taux_fixe):
    """Valeur du swap payeur sur chaque trajectoire à chaque date de paiement (juste après le paiement).

    V(t_k) = N * [ (1 - P(t_k, T_n)) - K * delta * somme_{j>k} P(t_k, T_j) ]
    """
    n = len(dates_paiement)
    valeurs = np.zeros((r_paie.shape[0], n + 1))
    for k in range(n):                                    # k = 0 : aujourd'hui
        t_k = 0.0 if k == 0 else dates_paiement[k - 1]
        tau = dates_paiement[k:] - t_k                    # paiements restants
        p = prix_zero_coupon(r_paie[:, k][:, None], tau[None, :])
        valeurs[:, k] = NOMINAL * ((1.0 - p[:, -1]) - taux_fixe * DELTA * p.sum(axis=1))
    return valeurs                                        # V(T_n) = 0


# ---------------------------------------------------------------------- XVA
def increments_defaut(spread, recouvrement, grille):
    """Probabilité de défaut sur chaque intervalle, intensité constante = s / (1 - R)."""
    survie = np.exp(-spread / (1.0 - recouvrement) * grille)
    return survie[:-1] - survie[1:]


def xva(expo_pos_act, expo_neg_act, grille):
    """CVA, DVA, FVA à partir des profils d'exposition positive et négative actualisés."""
    cva = (1 - REC_C) * np.sum(expo_pos_act[1:] * increments_defaut(SPREAD_C, REC_C, grille))
    dva = (1 - REC_B) * np.sum(expo_neg_act[1:] * increments_defaut(SPREAD_B, REC_B, grille))
    fva = np.sum((FIN_EMPRUNT * expo_pos_act[1:] - FIN_PRET * expo_neg_act[1:]) * np.diff(grille))
    return cva, dva, fva


def cva_correlation_defavorable(actu, expo_pos, r_paie, grille, beta):
    """CVA avec une intensité de défaut stochastique corrélée au taux court.

    lambda_t = lambda_0 * exp(beta * z_t - beta^2 / 2),  z_t = r_t centré réduit,
    à t > 0. La normalisation vise une intensité moyenne constante. La survie peut varier.
    beta > 0 : le crédit de la contrepartie se dégrade quand les taux montent,
    d'où un risque de corrélation défavorable pour un swap payeur.
    """
    lam0 = SPREAD_C / (1.0 - REC_C)
    ecart = r_paie.std(axis=0)
    ecart[0] = 1.0                                        # r_0 est déterministe
    z = (r_paie - r_paie.mean(axis=0)) / ecart
    lam = lam0 * np.exp(beta * z - 0.5 * beta**2)
    integrale = np.cumsum(0.5 * (lam[:, 1:] + lam[:, :-1]) * np.diff(grille), axis=1)
    survie = np.hstack([np.ones((len(lam), 1)), np.exp(-integrale)])
    print(f"beta = {beta:+.1f}   probabilité cumulée de défaut à 10 ans = {1 - survie[:, -1].mean():.2%}")
    d_pd = survie[:, :-1] - survie[:, 1:]
    return (1 - REC_C) * np.mean(np.sum(actu[:, 1:] * expo_pos[:, 1:] * d_pd, axis=1))


# ------------------------------------------------------------- simulation
def simuler(rng):
    """Simule les taux et revalorise le swap. Renvoie grille, taux, actualisation, valeurs, taux fixe."""
    n_paie = int(round(MATURITE / DELTA))
    dates_paiement = DELTA * np.arange(1, n_paie + 1)
    grille = np.concatenate([[0.0], dates_paiement])
    dt = DELTA / SOUS_PAS

    r = simuler_taux_court(N_TRAJ, n_paie * SOUS_PAS, dt, rng)
    integrale = np.cumsum(0.5 * (r[:, 1:] + r[:, :-1]) * dt, axis=1)
    actu_fin = np.hstack([np.ones((N_TRAJ, 1)), np.exp(-integrale)])
    r_paie, actu = r[:, ::SOUS_PAS], actu_fin[:, ::SOUS_PAS]
    k_fixe = taux_pair(dates_paiement)
    v = valeurs_swap(r_paie, dates_paiement, k_fixe)
    return grille, r_paie, actu, v, k_fixe


# ------------------------------------------------------------------ main
def main():
    rng = np.random.default_rng(GRAINE)
    grille, r_paie, actu, v, k_fixe = simuler(rng)

    # --- validation : facteurs d'actualisation Monte-Carlo contre formule fermée
    zc_mc, zc_exact = actu[:, -1].mean(), prix_zero_coupon(R0, MATURITE)
    print(f"P(0,{MATURITE:.0f} ans)  MC = {zc_mc:.5f}   formule fermée = {zc_exact:.5f}"
          f"   erreur = {abs(zc_mc - zc_exact) / zc_exact:.3%}")

    pos, neg = np.maximum(v, 0.0), np.maximum(-v, 0.0)
    print(f"Taux de swap au pair = {k_fixe:.4%}")

    pb = 1e4 / NOMINAL                                    # conversion en points de base du nominal
    cva, dva, fva = xva((actu * pos).mean(axis=0), (actu * neg).mean(axis=0), grille)
    cva_traj = (1 - REC_C) * np.sum((actu * pos)[:, 1:]
                                    * increments_defaut(SPREAD_C, REC_C, grille), axis=1)
    print("\n--- Sans collatéral (points de base du nominal) ---")
    moitie = N_TRAJ // 2                                  # les paires antithétiques ne sont pas indépendantes :
    cva_paire = 0.5 * (cva_traj[:moitie] + cva_traj[moitie:])  # l'erreur type se calcule sur les moyennes de paires
    print(f"CVA = {cva * pb:6.2f}  (erreur type MC {cva_paire.std(ddof=1) / np.sqrt(moitie) * pb:.2f})")
    print(f"DVA = {dva * pb:6.2f}")
    print(f"FVA = {fva * pb:6.2f}")
    print(f"Ajustement total (-CVA + DVA - FVA) = {(-cva + dva - fva) * pb:6.2f}")

    print("\n--- Collatéral : seuil H du CSA (exposition plafonnée à H) ---")
    for h in [0.05, 0.02, 0.01, 0.005]:
        cva_h, _, _ = xva((actu * np.minimum(pos, h * NOMINAL)).mean(axis=0),
                          (actu * neg).mean(axis=0), grille)
        print(f"H = {h:5.1%} du nominal   CVA = {cva_h * pb:6.2f}   baisse = {1 - cva_h / cva:5.1%}")

    print("\n--- Corrélation défavorable : intensité de défaut liée aux taux ---")
    for beta in [-0.5, 0.0, 0.5, 1.0]:
        c = cva_correlation_defavorable(actu, pos, r_paie, grille, beta)
        print(f"beta = {beta:+.1f}   CVA = {c * pb:6.2f}   par rapport au cas indépendant = {c / cva - 1:+6.1%}")

    # --- profil d'exposition
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(grille, pos.mean(axis=0) * 100, color="#1F5A8C", lw=2, label="EE  (exposition positive attendue)")
    ax.plot(grille, -neg.mean(axis=0) * 100, color="#D9822B", lw=2, label="ENE (exposition négative attendue)")
    ax.plot(grille, np.percentile(v, 95, axis=0) * 100, "--", color="#9C3D6B", lw=2, label="PFE 95 %")
    ax.axhline(0, color="grey", lw=0.5)
    ax.set_xlabel("Temps (années)")
    ax.set_ylabel("Exposition (% du nominal)")
    ax.set_title("Swap payeur 10 ans : profil d'exposition (modèle de Vasicek)")
    ax.set_ylim(-4, 16)
    ax.legend(loc="upper right")
    fig.tight_layout()
    os.makedirs("figures", exist_ok=True)
    fig.savefig("figures/profil_exposition.png", dpi=150)
    print("\nFigure enregistrée : figures/profil_exposition.png")


if __name__ == "__main__":
    main()
