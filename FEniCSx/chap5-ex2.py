# CE SCRIPT EST AUSSI DISPONIBLE ICI : https://github.com/cagnol/PDE/blob/main/FEniCSx/chap5-ex2.py
"""
Chapter 5, Exercise II: -u'' = 1 on ]0,1[, u(0) = u(1) = 0,
solved with P1 finite elements and FEniCSx (DOLFINx 0.10 or later).
Revised in 2026 with the help of Claude (Anthropic)
"""

from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem
from ufl import dx, grad, dot, TrialFunction, TestFunction
import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
import basix.ufl

# Création du maillage 1D
domain = mesh.create_interval(MPI.COMM_WORLD, 20, [0.0, 1.0])

# Création de l'espace de fonctions
element = basix.ufl.element("P", domain.basix_cell(), 1)
V = fem.functionspace(domain, element)

# Conditions aux limites
def boundary(x):
    return np.logical_or(np.isclose(x[0], 0.0), np.isclose(x[0], 1.0))

dofs = fem.locate_dofs_geometrical(V, boundary)
bc = fem.dirichletbc(0.0, dofs, V)

# Formulation variationnelle
u = TrialFunction(V)
v = TestFunction(V)
f = fem.Constant(domain, 1.0)
a = dot(grad(u), grad(v)) * dx
L = f * v * dx

# Résolution
problem = LinearProblem(a, L, bcs=[bc], petsc_options={"ksp_type": "preonly", "pc_type": "lu"}, petsc_options_prefix="my_problem_")

uh = problem.solve()

# Coordonnées des noeuds et valeurs de la solution, triées par abscisse croissante
# (FEniCSx ne range pas forcément les degrés de liberté dans l'ordre des abscisses)
x = V.tabulate_dof_coordinates()[:, 0]
order = np.argsort(x)
x, values = x[order], uh.x.array[order]

# Visualisation 1D avec matplotlib
plt.figure()
plt.plot(x, values, 'b-', label="$u_h$")
plt.xlabel("$x$")
plt.ylabel("$u$")
plt.title("$-u''=1$, $u(0)=u(1)=0$")
plt.legend()
plt.grid()
plt.show()
