"""
Chapter 5, Exercise IV: -Laplace(u) = f on ]0,6[x]0,6[, u = 0 on the boundary,
with f(x,y) = cos(x) cos(y), solved with FEniCSx (DOLFINx 0.10 or later)
on the mesh of Exercise III.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpi4py import MPI
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem

# Mesh: (Jx+1) x (Jy+1) squares, each one cut along the diagonal
# from (x_j, y_i) to (x_{j+1}, y_{i+1}), as in Exercise III
Lx, Ly = 6.0, 6.0
Jx, Jy = 5, 5
domain = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [Lx, Ly]],
    [Jx+1, Jy+1], cell_type=mesh.CellType.triangle,
    diagonal=mesh.DiagonalType.right)
V = fem.functionspace(domain, ("Lagrange", 1))

# Boundary condition u = 0 on the whole boundary
tdim = domain.topology.dim
domain.topology.create_connectivity(tdim-1, tdim)
boundary_facets = mesh.exterior_facet_indices(domain.topology)
boundary_dofs = fem.locate_dofs_topological(V, tdim-1, boundary_facets)
bc = fem.dirichletbc(0.0, boundary_dofs, V)

# Variational problem: find u such that a(u,v) = l(v) for all v
u = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
x = ufl.SpatialCoordinate(domain)
f = ufl.cos(x[0]) * ufl.cos(x[1])
a = ufl.dot(ufl.grad(u), ufl.grad(v)) * ufl.dx
l = f * v * ufl.dx

# Solve the linear system (LU factorization)
problem = LinearProblem(a, l, bcs=[bc], petsc_options_prefix="ex4_",
    petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
uh = problem.solve()

# Plot: uh is linear on each triangle
xy = V.tabulate_dof_coordinates()
triangulation = tri.Triangulation(xy[:, 0], xy[:, 1], V.dofmap.list)
c = plt.tricontourf(triangulation, uh.x.array, levels=20)
plt.colorbar(c)
if Jx < 10 and Jy < 10:
    plt.triplot(triangulation, color="black", linewidth=0.5)
plt.gca().set_aspect("equal")
plt.title("FEniCSx approximation of u")
plt.show()
