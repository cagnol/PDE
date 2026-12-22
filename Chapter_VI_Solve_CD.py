# CE SCRIPT EST AUSSI DISPONIBLE ICI : https://github.com/cagnol/PDE/blob/main/Chapter_VI_Solve_CD.py
"""
Chapter 6, Exercise IV, Question 3: finite difference solution of
    (CD)   -nu u''(x) + b u'(x) + c(x) u(x) = f(x)  on ]0,1[,
           u(0) = 1,  u(1) = 0.
The scheme for u' is chosen from lambda = b h / nu, as in Question 2.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np               # tableaux et fonctions mathématiques
import matplotlib.pyplot as plt  # figures


# ---- 1. Les données du problème (CD) -------------------------------------

nu = 1.0     # coefficient de diffusion, nu > 0
b = 10.0     # coefficient de transport
u0 = 1.0     # condition aux limites en x = 0 : u(0) = u0
u1 = 0.0     # condition aux limites en x = 1 : u(1) = u1


def c(x):
    """Coefficient c(x), positif ou nul."""
    return 1.0


def f(x):
    """Second membre f(x)."""
    return 0.0


# ---- 2. Le maillage --------------------------------------------------------

J = 100                    # nombre de noeuds intérieurs
h = 1 / (J + 1)            # pas du maillage
x = h * np.arange(J + 2)   # noeuds x_j = j h : x[0] = 0, ..., x[J+1] = 1


# ---- 3. Le choix du schéma pour u' (question 2) ----------------------------

# Pour 1 <= j <= J, la ligne j du schéma s'écrit
#     sous * v_{j-1} + (diag + c(x_j)) * v_j + sur * v_{j+1} = f(x_j),
# où sous, diag et sur dépendent de la discrétisation choisie pour u'.
lbda = b * h / nu
if abs(lbda) < 2:     # schéma centré, d'ordre 2 : monotone si |lambda| < 2
    schema = "centré"
    sous, diag, sur = -nu/h**2 - b/(2*h), 2*nu/h**2, -nu/h**2 + b/(2*h)
elif lbda >= 2:       # schéma décentré amont : monotone si lambda > -1
    schema = "décentré amont"
    sous, diag, sur = -nu/h**2 - b/h, 2*nu/h**2 + b/h, -nu/h**2
else:                 # lambda <= -2, schéma décentré aval : monotone si lambda < 1
    schema = "décentré aval"
    sous, diag, sur = -nu/h**2, 2*nu/h**2 - b/h, -nu/h**2 + b/h
print(f"lambda = b h / nu = {lbda:.3e} : on choisit le schéma {schema}")


# ---- 4. Le système linéaire A_h V_h = F_h (question 1) ---------------------

# Python numérote à partir de 0 : la ligne j du schéma (1 <= j <= J)
# est la ligne j - 1 de la matrice A et du vecteur F.
x_int = x[1:J+1]                              # noeuds intérieurs x_1, ..., x_J
A = (np.diag(diag + np.array([c(s) for s in x_int]))  # diagonale
     + np.diag(sous * np.ones(J - 1), -1)             # sous-diagonale
     + np.diag(sur * np.ones(J - 1), 1))              # sur-diagonale
F = np.array([f(s) for s in x_int])
# v_0 = u0 et v_{J+1} = u1 sont connus : on les passe dans le second membre
F[0] -= sous * u0
F[J-1] -= sur * u1

V = np.linalg.solve(A, F)                     # V = (v_1, ..., v_J)
v = np.concatenate(([u0], V, [u1]))           # v = (v_0, v_1, ..., v_{J+1})


# ---- 5. Comparaison avec la solution exacte --------------------------------

# Cette partie n'est valable que pour c = 1 et f = 0 : supprimez-la si vous
# changez c ou f. La solution exacte est alors
#     u(x) = K1 exp(r1 (x - 1)) + K2 exp(r2 x),
# où r1 > 0 et r2 < 0 sont les racines de nu r^2 - b r - 1 = 0 ; on écrit
# exp(r1 (x - 1)) plutôt que exp(r1 x) pour éviter de calculer exp(r1),
# qui est très grand quand b l'est. u(0) = u0 et u(1) = u1 donnent K1, K2.
r1 = (b + np.sqrt(b**2 + 4*nu)) / (2*nu)
r2 = (b - np.sqrt(b**2 + 4*nu)) / (2*nu)
K1, K2 = np.linalg.solve([[np.exp(-r1), 1], [1, np.exp(r2)]], [u0, u1])


def u_exacte(s):
    return K1 * np.exp(r1 * (s - 1)) + K2 * np.exp(r2 * s)


print(f"max |v_j - u(x_j)| = {np.abs(v - u_exacte(x)).max():.2e}")


# ---- 6. La figure ----------------------------------------------------------

plt.rcParams.update({"font.size": 9, "legend.fontsize": 8})   # tailles du texte
fig, ax = plt.subplots(figsize=(4.7, 2.6))
s = np.linspace(0, 1, 1001)                   # 1001 points de [0, 1]
ax.plot(s, u_exacte(s), color="0.6", lw=1.6, label="$u(x)$")
ax.plot(x, v, "o", color="tab:red", ms=2, label=f"$v_j$ ($J = {J}$)")
ax.set(xlabel="$x$", ylabel="$u$",
       title=rf"$\nu = {nu:g}$, $b = {b:g}$, $c = 1$, $f = 0$")
ax.legend(frameon=False, loc="lower left")
# un fond transparent permet d'insérer l'image dans n'importe quelle page
fig.savefig("chap6-ex2-solution-u.png", dpi=300, bbox_inches="tight",
            transparent=True)
plt.show()                                    # ouvre une fenêtre avec la figure
