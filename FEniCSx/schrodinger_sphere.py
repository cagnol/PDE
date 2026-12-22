"""
Eigenvalues of -Laplace on the unit ball with psi = 0 on the sphere
(stationary Schrodinger equation of a free particle in a spherical box, in suitable units).
The smallest eigenvalue is pi^2 = 9.8696...; the next one, j_{3/2,1}^2 = 20.19..., is triple.
FEniCSx (DOLFINx 0.10 or later), gmsh and SLEPc.
Revised in 2026 with the help of Claude (Anthropic)
"""

import numpy as np
from mpi4py import MPI
import gmsh
import ufl
from petsc4py import PETSc
from slepc4py import SLEPc
from dolfinx import fem, io
from dolfinx.io import gmsh as gmshio
from dolfinx.fem.petsc import assemble_matrix

# 1. Mesh of the unit ball with gmsh
gmsh.initialize()
gmsh.option.setNumber("General.Terminal", 0)
ball = gmsh.model.occ.addSphere(0.0, 0.0, 0.0, 1.0)
gmsh.model.occ.synchronize()
gmsh.model.addPhysicalGroup(3, [ball], tag=1)                  # volume
sphere = [s[1] for s in gmsh.model.getBoundary([(3, ball)], oriented=False)]
gmsh.model.addPhysicalGroup(2, sphere, tag=2)                  # boundary surface
gmsh.option.setNumber("Mesh.CharacteristicLengthMax", 0.15)
gmsh.model.mesh.generate(3)
mesh_data = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, 0, gdim=3)
gmsh.finalize()
domain, facet_tags = mesh_data.mesh, mesh_data.facet_tags

# 2. P1 space and Dirichlet condition psi = 0 on the sphere (tag 2)
V = fem.functionspace(domain, ("Lagrange", 1))
boundary_dofs = fem.locate_dofs_topological(V, domain.topology.dim - 1, facet_tags.find(2))
bc = fem.dirichletbc(PETSc.ScalarType(0), boundary_dofs, V)

# 3. Stiffness and mass matrices; on the boundary rows, A has 1 on the diagonal
#    and M has 0, so that no spurious eigenvalue appears
psi = ufl.TrialFunction(V)
v = ufl.TestFunction(V)
A = assemble_matrix(fem.form(ufl.inner(ufl.grad(psi), ufl.grad(v)) * ufl.dx), bcs=[bc])
A.assemble()
M = assemble_matrix(fem.form(ufl.inner(psi, v) * ufl.dx), bcs=[bc], diag=0.0)
M.assemble()

# 4. Generalized eigenvalue problem A psi = lambda M psi: the 5 smallest eigenvalues
#    (shift-and-invert around 0)
eps = SLEPc.EPS().create(domain.comm)
eps.setOperators(A, M)
eps.setProblemType(SLEPc.EPS.ProblemType.GHEP)
eps.setDimensions(5)
eps.setTarget(0.0)
eps.setWhichEigenpairs(SLEPc.EPS.Which.TARGET_MAGNITUDE)
st = eps.getST()
st.setType(SLEPc.ST.Type.SINVERT)
st.getKSP().setType("preonly")
st.getKSP().getPC().setType("lu")
eps.solve()

if domain.comm.rank == 0:
    print(f"Converged eigenpairs: {eps.getConverged()}")
    for k in range(min(eps.getConverged(), 5)):
        print(f"lambda_{k} = {eps.getEigenvalue(k).real:.4f}")
    print(f"exact: pi^2 = {np.pi**2:.4f}, then 20.1907 (three times)")

# 5. First eigenfunction, for ParaView
psi_h = fem.Function(V)
eps.getEigenvector(0, psi_h.x.petsc_vec)
psi_h.x.scatter_forward()
with io.XDMFFile(domain.comm, "eigenmode.xdmf", "w") as file:
    file.write_mesh(domain)
    file.write_function(psi_h)
