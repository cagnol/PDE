"""
Chapter 5, Exercise XI: temperature of a square plate heated by
f(x,y) = sin(pi x) sin(pi y): -Laplace(T) = f on ]0,1[x]0,1[, T = 0 on the boundary,
solved with FEniCSx (DOLFINx 0.10 or later) on finer and finer meshes.
The exact value at the centre is 1/(2 pi^2) = 0.0507.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpi4py import MPI
import ufl
from dolfinx import mesh, fem
from dolfinx.fem.petsc import LinearProblem

for N in [8, 16, 32, 64]:        # N x N squares, each cut into two triangles
    domain = mesh.create_unit_square(MPI.COMM_WORLD, N, N)
    V = fem.functionspace(domain, ("Lagrange", 1))
    tdim = domain.topology.dim
    domain.topology.create_connectivity(tdim-1, tdim)
    boundary_facets = mesh.exterior_facet_indices(domain.topology)
    dofs = fem.locate_dofs_topological(V, tdim-1, boundary_facets)
    bc = fem.dirichletbc(0.0, dofs, V)
    T = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    X = ufl.SpatialCoordinate(domain)
    f = ufl.sin(ufl.pi*X[0]) * ufl.sin(ufl.pi*X[1])
    a = ufl.dot(ufl.grad(T), ufl.grad(v)) * ufl.dx
    l = f * v * ufl.dx
    problem = LinearProblem(a, l, bcs=[bc], petsc_options_prefix=f"ex11_{N}_",
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    Th = problem.solve()
    xy = V.tabulate_dof_coordinates()
    # value at the centre of the plate, which is a node since N is even
    centre = np.argmin((xy[:, 0]-0.5)**2 + (xy[:, 1]-0.5)**2)
    print(N, Th.x.array[centre])

triangulation = tri.Triangulation(xy[:, 0], xy[:, 1], V.dofmap.list)
c = plt.tricontourf(triangulation, Th.x.array, levels=20)
plt.colorbar(c)
plt.gca().set_aspect("equal")
plt.title("Temperature at thermal equilibrium")
plt.show()
