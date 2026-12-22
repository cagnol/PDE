# Chapitre 5 : programmes FEniCSx

Programmes et notebooks du chapitre 5 du livret d'exercices d'EDP (CentraleSupélec, édition 2026-2027), écrits pour FEniCSx (DOLFINx 0.10 ou plus récent).

Les scripts `Chapter_V_FEniCS_*.py`, à la racine du dépôt, sont les versions utilisées dans les vidéos du cours. Ils sont écrits pour l'ancienne version de FEniCS et ne tournent pas avec FEniCSx.

| Fichier | Exercice |
|---|---|
| `chap5-ex2.py` | II : test de l'installation, −u″ = 1 sur ]0,1[, u(0) = u(1) = 0 |
| `chap5-ex4.py` | IV : −Δu = f sur ]0,6[², u = 0 au bord |
| `chap5-ex8.py` | VIII : −u″ = 12x² sur ]0,1[, u(0) = 1, u(1) = 2 ; comparaison avec l'exercice V et la solution exacte |
| `chap5-ex11.py` | XI : température d'une plaque chauffée, sur des maillages de plus en plus fins |
| `chap5-ex12.py` | XII : −Δu + u = f sur ]0,6[² (Dirichlet, puis Neumann), puis sur un disque maillé avec gmsh |
| `schrodinger_sphere.py` | XIII : valeurs propres du laplacien dans la boule unité (gmsh et SLEPc) |
| `Chap5-fr-1.ipynb`, `Chap5-en-1.ipynb` | Corrigé des exercices I, V, VII et VIII |
| `Chap5-fr-2.ipynb`, `Chap5-en-2.ipynb` | Corrigé des exercices III et XI |
| `Chap5-Exo12.ipynb` | Corrigé de l'exercice XII |

## Installation

Sous Linux ou macOS (sous Windows, passer par WSL2 avec Ubuntu) :

```bash
conda create -n fenicsx -c conda-forge fenics-dolfinx mpich \
      python-gmsh scipy matplotlib jupyter
conda activate fenicsx
```

Cette commande installe aussi gmsh et SLEPc, dont se servent `chap5-ex12.py` et `schrodinger_sphere.py`.

---

# Chapter 5: FEniCSx programs

Programs and notebooks of Chapter 5 of the PDE exercise booklet (CentraleSupélec, 2026-2027 edition), written for FEniCSx (DOLFINx 0.10 or later). The `Chapter_V_FEniCS_*.py` scripts at the root of this repository are the versions used in the video lectures: they are written for legacy FEniCS and do not run with FEniCSx.

The table above gives the exercise solved by each file; the `-fr-` notebooks are in French and the `-en-` notebooks in English. Install FEniCSx with the conda command above (on Windows, use WSL2 with Ubuntu).
