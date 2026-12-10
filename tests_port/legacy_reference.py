"""Compute reference quantities with the LEGACY moby stack (FEniCS 2019 + hIPPYlib).

Run this in the ``dolfin`` conda environment.  It writes ``legacy_reference.npz``,
which ``compare_to_legacy.py`` then reproduces with ``mobyx`` under DOLFINx.

Everything saved here is independent of mesh entity ordering -- integrals,
extrema, and fields resampled onto a fixed Cartesian grid -- so the two stacks
can be compared even though they number cells and dofs differently.
"""

import argparse
import os
import sys

import numpy as np
import dolfin as dl

try:
    import ufl_legacy as ufl
except ImportError:
    import ufl

import hippylib as hp

# hippylib leaves the KSP at PETSc's default rtol=1e-5.  For a meaningful
# comparison against the port we want the *discretisation* compared, not the
# residual left over by a loose solve, so tighten every solver moby creates.
_orig_ksp_solver = hp.PETScKrylovSolver


def _tight_solver(comm, method, preconditioner):
    solver = _orig_ksp_solver(comm, method, preconditioner)
    solver.ksp().setTolerances(rtol=1e-14, atol=1e-50, max_it=100000)
    return solver


hp.PETScKrylovSolver = _tight_solver

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
import moby  # noqa: E402

from make_mesh import build  # noqa: E402

WAVELENGTH = 800.0
IMAGING_TIME = 120.0
SAT_MAP = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}
GRID_N = [24, 24, 30]


def build_mesh(points, cells):
    mesh = dl.Mesh()
    ed = dl.MeshEditor()
    ed.open(mesh, "tetrahedron", 3, 3)
    ed.init_vertices(points.shape[0])
    ed.init_cells(cells.shape[0])
    for i, p in enumerate(points):
        ed.add_vertex(i, p)
    for i, c in enumerate(cells):
        ed.add_cell(i, [int(v) for v in c])
    ed.close()
    mesh.init()
    return mesh


def main(fixtures, out):
    points, cells, h, data = build(os.path.join(fixtures, "phantom_anatomy_0.h5"))
    mesh = build_mesh(points, cells)
    print(f"legacy mesh: {mesh.num_vertices()} vertices, {mesh.num_cells()} cells")

    c_labels = dl.MeshFunction("size_t", mesh, 3)
    hp.numpy2MeshFunction(mesh, h, data.astype(np.uintc), c_labels)

    Vh_phi = dl.FunctionSpace(mesh, "CG", 1)
    Vh_m = dl.FunctionSpace(mesh, "DG", 0)
    Vh_p0 = dl.FunctionSpace(mesh, "DG", 1)
    Vh_vec = dl.VectorFunctionSpace(mesh, "CG", 1)

    tissueComposition = moby.TissueComposition.create()
    time = np.arange(-36.0, 684.01, 0.05)
    pkModel = moby.PKModel(moby.AIF(), time, 0.3 / 60, 0.75 / 60)
    chromophoresDec = moby.ChromophoreDecomposition.fromFile()
    chromophoresDec.setThBConcentration(tissueComposition.c_thb_b)

    femPhantom = moby.FEMPhantom(
        Vh_m, Vh_phi, c_labels, tissueComposition, chromophoresDec, pkModel
    )
    so2 = femPhantom.compute_oxygen_saturation(SAT_MAP)
    mu_sp = femPhantom.compute_mu_sp(WAVELENGTH)
    mu_a = femPhantom.compute_mu_a(WAVELENGTH, IMAGING_TIME, so2)

    # ---- light sources -------------------------------------------------
    bb = np.array(
        [
            [points[:, 0].min(), points[:, 0].max()],
            [points[:, 1].min(), points[:, 1].max()],
            [points[:, 2].min(), points[:, 2].max()],
        ]
    )
    center = 0.5 * (bb[:, 0] + bb[:, 1])
    n_sources, sources_distance, slit_height = 8, 40.0, 20.0
    theta_max = 9.5 * np.pi / 180.0
    intensity = 100.0
    source_mua = chromophoresDec.get_pure_mu_a(WAVELENGTH, [moby.Chromophore.WATER])[
        moby.Chromophore.WATER
    ]
    angles = np.linspace(0, 2.0 * np.pi, n_sources, endpoint=False)

    illumination = dl.CompiledExpression(moby.BoundaryQ0Source(mesh), degree=1)
    single = None
    for i in range(n_sources):
        d = np.array([np.cos(angles[i]), np.sin(angles[i]), 0.0])
        loc = center - sources_distance * d
        S = moby.SlitBeam(3)
        S.set(loc.flatten(), d.flatten(), slit_height, theta_max, intensity, source_mua)
        illumination.append(S)
        if i == 0:
            single = dl.CompiledExpression(S, degree=1)

    # A single beam interpolated onto vector CG1, for a direct formula check.
    S0 = dl.interpolate(single, Vh_vec)

    # ---- diffusion approximation ---------------------------------------
    dx_m = ufl.Measure("dx", domain=mesh)
    ds_m = ufl.Measure("ds", domain=mesh)

    dx_diff = ufl.Measure(
        "dx", domain=mesh, subdomain_data=c_labels, metadata={"quadrature_degree": 0}
    )
    dx_lumped = ufl.dx(
        metadata={"quadrature_degree": 1, "representation": "quadrature"},
        scheme="vertex",
    )
    ds_lumped = ufl.ds(
        metadata={"quadrature_degree": 1, "representation": "quadrature"},
        scheme="vertex",
    )

    D = 1.0 / (3.0 * (mu_a + mu_sp))
    u, v = dl.TrialFunction(Vh_phi), dl.TestFunction(Vh_phi)
    Aform = (
        D * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_diff
        + ufl.inner(mu_a * u, v) * dx_lumped
        + ufl.inner(dl.Constant(0.5) * u, v) * ds_lumped
    )
    bform = ufl.inner(dl.Constant(0.5) * illumination, v) * ds_lumped

    fluence = dl.Function(Vh_phi, name="Fluence")
    A, b = dl.assemble_system(Aform, bform)
    solver = hp.PETScKrylovSolver(mesh.mpi_comm(), "cg", "hypre_amg")
    solver.set_operator(A)
    solver.solve(fluence.vector(), b)

    p0 = dl.project(mu_a * fluence, Vh_p0, solver_type="cg", preconditioner_type="jacobi")

    # ---- the lumped operators, saved for a direct algebraic check -------
    lumped_absorb = dl.assemble(mu_a * v * dx_m).get_local()
    lumped_robin = dl.assemble(dl.Constant(0.5) * v * ds_m).get_local()
    # Diagonal of the vertex-lumped mass matrix, without densifying it.
    M_lumped = dl.assemble(ufl.inner(mu_a * u, v) * dx_lumped)
    M_lumped_diag = dl.as_backend_type(M_lumped).mat().getDiagonal().getArray().copy()

    # ---- resampling onto a fixed grid ----------------------------------
    fov = np.array(
        [[bb[0, 0], bb[0, 1]], [bb[1, 0], bb[1, 1]], [bb[2, 0], bb[2, 1]]]
    )
    resampler_p0 = moby.CartesianGridResampler(Vh_p0, fov, GRID_N, subsampling=1)
    resampler_m = moby.CartesianGridResampler(Vh_m, fov, GRID_N, subsampling=1)
    p0_grid = resampler_p0(p0)
    mua_grid = resampler_m(mu_a)
    tumor_grid = resampler_m(femPhantom.computeIndicatorFunction("tumor"))

    # Absolute orientation check: resample f(x,y,z) = x.  The result must vary
    # along axis 0 and be constant along axis 1.  Comparing the two stacks to
    # each other cannot catch an axis swap they would both share, so each side
    # is pinned against the analytic answer independently.
    xcoord = dl.interpolate(dl.Expression("x[0]", degree=1), Vh_m)
    xcoord_grid = resampler_m(xcoord)

    def stats(f):
        vec = f.vector().get_local()
        return np.array(
            [dl.assemble(f * dx_m), vec.min(), vec.max(), np.linalg.norm(vec)]
        )

    out_arrays = dict(
        vols=np.array(femPhantom.vols),
        so2=stats(so2),
        mu_sp=stats(mu_sp),
        mu_a=stats(mu_a),
        fluence=stats(fluence),
        p0=stats(p0),
        S0_int=np.array(
            [
                dl.assemble(ufl.dot(S0, S0) * dx_m),
                dl.assemble(S0[0] * dx_m),
                dl.assemble(S0[1] * dx_m),
                dl.assemble(S0[2] * dx_m),
            ]
        ),
        Q0_int=np.array(
            [
                dl.assemble(illumination * ds_m),
                dl.assemble(illumination * illumination * ds_m),
            ]
        ),
        lumped_absorb=lumped_absorb,
        lumped_robin=lumped_robin,
        M_lumped_diag=M_lumped_diag,
        p0_grid=p0_grid,
        mua_grid=mua_grid,
        tumor_grid=tumor_grid,
        xcoord_grid=xcoord_grid,
        n_offsets=np.array([len(resampler_m.B)]),
        fov=fov,
        grid_N=np.array(GRID_N),
        n_cells=np.array([mesh.num_cells()]),
        n_vertices=np.array([mesh.num_vertices()]),
    )

    np.savez(out, **out_arrays)
    print(f"wrote {out}")
    for k in ["so2", "mu_sp", "mu_a", "fluence", "p0"]:
        print(f"  {k:10s} int={out_arrays[k][0]:.8e} min={out_arrays[k][1]:.6e} "
              f"max={out_arrays[k][2]:.6e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="fixtures")
    ap.add_argument("-o", "--out", default="fixtures/legacy_reference.npz")
    a = ap.parse_args()
    main(a.fixtures, a.out)
