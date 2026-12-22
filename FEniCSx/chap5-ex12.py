"""
Chapter 5, Exercise XII: -Laplace(u) + u = f with f(x,y) = cos(9x) sin(13y),
(1) on the square ]0,6[x]0,6[ with u = 0 on the boundary,
(2) on the same square with the homogeneous Neumann condition,
(3) on the disc of centre (3,3) and radius 3 (mesh made with gmsh), with u = 0 on the boundary.
FEniCSx (DOLFINx 0.10 or later) and gmsh.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as tri
from mpi4py import MPI
import ufl
import gmsh
from dolfinx import mesh, fem
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import LinearProblem


def solve(domain, dirichlet, name):
    """P1 solution of -Laplace(u) + u = f on domain, with u = 0 on the boundary
    if dirichlet is True, and with the Neumann condition du/dn = 0 otherwise."""
    V = fem.functionspace(domain, ("Lagrange", 1))
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(domain)
    f = ufl.cos(9 * x[0]) * ufl.sin(13 * x[1])
    a = (ufl.dot(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    l = f * v * ufl.dx
    bcs = []
    if dirichlet:
        tdim = domain.topology.dim
        domain.topology.create_connectivity(tdim-1, tdim)
        boundary_facets = mesh.exterior_facet_indices(domain.topology)
        dofs = fem.locate_dofs_topological(V, tdim-1, boundary_facets)
        bcs = [fem.dirichletbc(0.0, dofs, V)]
    # Neumann case: nothing to add, the condition is natural (boundary term = 0)
    problem = LinearProblem(a, l, bcs=bcs, petsc_options_prefix=name + "_",
                            petsc_options={"ksp_type": "preonly", "pc_type": "lu"})
    return V, problem.solve()


def plot(V, uh, title):
    xy = V.tabulate_dof_coordinates()
    triangulation = tri.Triangulation(xy[:, 0], xy[:, 1], V.dofmap.list)
    plt.figure()
    c = plt.tricontourf(triangulation, uh.x.array, levels=30, cmap="RdBu_r")
    plt.colorbar(c)
    plt.gca().set_aspect("equal")
    plt.title(title)


# (1) and (2): square ]0,6[x]0,6[; f oscillates (wavelength about 0.5), so the mesh must be fine
square = mesh.create_rectangle(MPI.COMM_WORLD, [[0.0, 0.0], [6.0, 6.0]], [120, 120],
                               cell_type=mesh.CellType.triangle)
V, uh = solve(square, dirichlet=True, name="square_dirichlet")
plot(V, uh, "Square, Dirichlet condition")
V, uh = solve(square, dirichlet=False, name="square_neumann")
plot(V, uh, "Square, Neumann condition")

# (3): disc of centre (xc, yc) and radius r, meshed with gmsh
xc, yc, r, hmax = 3.0, 3.0, 3.0, 0.05
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
disc = gmsh.model.occ.addDisk(xc, yc, 0.0, r, r)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(2, [disc], tag=1)          # the cells of the mesh
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", hmax)
gmsh.model.mesh.generate(2)
disc_mesh = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=2).mesh
gmsh.finalize()
V, uh = solve(disc_mesh, dirichlet=True, name="disc_dirichlet")
plot(V, uh, "Disc, Dirichlet condition")
plt.show()
