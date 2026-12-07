"""Données des figures du rapport (pgfplots). Reprend la simulation de xva_swap.py sans la modifier.
Usage : python rapport/donnees.py (depuis la racine du dépôt)."""
import os, sys
import numpy as np
ici = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(ici))
import xva_swap as x

grille, r_paie, actu, v, k = x.simuler(np.random.default_rng(x.GRAINE))
pos, neg = np.maximum(v, 0), np.maximum(-v, 0)
out = os.path.join(ici, "donnees")
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "exposition.dat"), "w") as f:
    f.write("t ee ene pfe\n")
    for i, t in enumerate(grille):
        f.write(f"{t:.2f} {pos[:, i].mean()*100:.4f} {-neg[:, i].mean()*100:.4f} {np.percentile(v[:, i], 95)*100:.4f}\n")
with open(os.path.join(out, "taux.dat"), "w") as f:
    f.write("t q05 q50 q95 r1 r2 r3 r4\n")
    for i, t in enumerate(grille):
        q = np.percentile(r_paie[:, i], [5, 50, 95]) * 100
        f.write(f"{t:.2f} {q[0]:.4f} {q[1]:.4f} {q[2]:.4f} " + " ".join(f"{r_paie[j, i]*100:.4f}" for j in (0, 1, 2, 3)) + "\n")
i = int(np.argmax(pos.mean(axis=0)))
print("pic EE", grille[i], pos.mean(axis=0)[i]*100, "pic PFE", grille[np.argmax(np.percentile(v,95,axis=0))], np.percentile(v,95,axis=0).max()*100)
print("PD 10 ans C/B", 1-np.exp(-0.025*10), 1-np.exp(-0.01*10))
