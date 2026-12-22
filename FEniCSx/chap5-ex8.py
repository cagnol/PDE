"""
Chapter 5, Exercise VIII: -u'' = 12 x^2 on ]0,1[, u(0) = 1, u(1) = 2, solved with
FEniCSx (DOLFINx 0.10 or later), then compared with the solution of Exercise V
(the same P1 method written by hand, with the same step h) and with the exact
solution u(x) = -x^4 + 2x + 1.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from mpi4py import MPI
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem


# ---- 1. FEniCSx (the program of the booklet)

# Mesh of [0,1] with J+1 intervals: same step h = 1/(J+1) as in Exercise V
J = 5
domain = mesh.create_interval(MPI.COMM_WORLD, J+1, [0.0, 1.0])
V = fem.functionspace(domain, ("Lagrange", 1))

# Boundary conditions u(0) = 1 and u(1) = 2
dofs_0 = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 0.0))
dofs_1 = fem.locate_dofs_geometrical(V, lambda x: np.isclose(x[0], 1.0))
bcs = [fem.dirichletbc(1.0, dofs_0, V), fem.dirichletbc(2.0, dofs_1, V)]

# Variational problem with f(x) = 12 x^2
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
X = ufl.SpatialCoordinate(domain)
a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
l = 12 * X[0]**2 * v * ufl.dx

# Solve the linear system (LU factorization)
problem = LinearProblem(a, l, bcs=bcs, petsc_options_prefix="ex8_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
uh = problem.solve()

# Nodal values, sorted by increasing abscissa
x_fenicsx = V.tabulate_dof_coordinates()[:, 0]
order = np.argsort(x_fenicsx)
x_fenicsx, u_fenicsx = x_fenicsx[order], uh.x.array[order]


# ---- 2. Exercise V: the same method written by hand (code of Exercises I and V)

h = 1/(J+1)

def phi(x,j):
    if x<(j-1)*h:
        return 0
    elif x<j*h:
        return 1+(x-j*h)/h
    elif x<(j+1)*h:
        return 1-(x-j*h)/h
    else: # x>(j+1)*h
        return 0

def phi_prime(x,j):
    if x<(j-1)*h:
        return 0
    elif x<j*h:
        return 1/h
    elif x<(j+1)*h:
        return -1/h
    else: # x>(j+1)*h
        return 0

def phi_prime_phi_prime(x,i,j):
    # Returns phi_i'(x)*phi_j'(x)
    return phi_prime(x,i)*phi_prime(x,j)

Ah = np.zeros((J, J), float)

for i in range(J):
    for j in range(J):
        integral , erreur = quad(phi_prime_phi_prime, 0, 1, args=(i+1,j+1))
        Ah[i,j] = integral

def f(x):
    return 12*x*x

def f_times_phi(x,j):
    return f(x)*phi(x,j)

Fh = np.zeros((J), float)

for i in range(J):
    j = i+1
    integrale , erreur = quad(f_times_phi, 0, 1, args=(j,))
    Fh[i] = integrale

Uh = np.linalg.solve(Ah,Fh)

def u_lifted(x): # u_tilde
    val = 0
    for j in range(1,J+1):
        val = val + Uh[j-1]*phi(x,j)
    return(val)

def u0(x):
    alpha = 1
    beta = 2
    return (alpha+(beta-alpha)*x)

def u_unlifted(x):
    return u_lifted(x) + u0(x)

Nx = 200
x = np.linspace(0.0, 1.0, Nx)
y = np.array([u_unlifted(t) for t in x])


# ---- 3. Exact solution and the three graphs

z = -x**4 + 2*x + 1

plt.plot(x_fenicsx, u_fenicsx, label="FEniCSx solution", color="green", lw=4)
plt.plot(x, y, label="Solution from Exercise V", color="red")
plt.plot(x, z, label="Exact solution", color="blue")
plt.legend()
plt.show()

# The two finite element solutions are the same, and they are exact at the nodes
nodes = np.linspace(0.0, 1.0, J+2)
print("FEniCSx - Exercise V, at the nodes:",
      np.max(np.abs(u_fenicsx - np.array([u_unlifted(t) for t in nodes]))))
print("FEniCSx - exact solution, at the nodes:",
      np.max(np.abs(u_fenicsx - (-nodes**4 + 2*nodes + 1))))
