"""Reproduce ``legacy_reference.npz`` with mobyx under DOLFINx and compare.

Run in the ``dolfinx`` conda environment, after ``legacy_reference.py`` has been
run in the ``dolfin`` one.  Both stacks operate on the identical mesh from
``fixtures/mesh.npz``, so differences here are attributable to the port rather
than to meshing.

Quantities are compared in forms that do not depend on entity ordering:
integrals, and dof-vector extrema/norms (invariant under permutation).
"""

import argparse
import os
import sys

import basix.ufl
import numpy as np
import ufl
from dolfinx import fem, mesh as dmesh
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import mobyx  # noqa: E402

from make_mesh import build  # noqa: E402

WAVELENGTH = 800.0
IMAGING_TIME = 120.0
SAT_MAP = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}
GRID_N = [24, 24, 30]

_results = []
_RANK = MPI.COMM_WORLD.rank


def _relerr(got, want):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    scale = max(np.max(np.abs(want)), 1e-300)
    return np.max(np.abs(got - want)) / scale


def check(name, got, want, rtol, note=""):
    err = _relerr(got, want)
    ok = err <= rtol
    _results.append((ok, name, err, rtol, note))
    if _RANK == 0:
        flag = "PASS" if ok else "FAIL"
        print(f"{flag}  {name:34s} relerr={err:.3e}  (tol {rtol:.0e}) {note}")
    return ok


def check_le(name, value, bound, note=""):
    """Assert an absolute quantity stays under a bound (no reference value)."""
    value = float(value)
    ok = value <= bound
    _results.append((ok, name, value, bound, note))
    if _RANK == 0:
        flag = "PASS" if ok else "FAIL"
        print(f"{flag}  {name:34s} value ={value:.3e}  (max {bound:.0e}) {note}")
    return ok


def report(name, got, want, note=""):
    err = _relerr(got, want)
    if _RANK == 0:
        print(f"INFO  {name:34s} relerr={err:.3e}  {note}")
    return err


def main(fixtures, ref_file):
    comm = MPI.COMM_WORLD
    ref = np.load(ref_file)

    points, cells, h, data = build(os.path.join(fixtures, "phantom_anatomy_0.h5"))

    el = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    # create_mesh expects each rank to contribute a *slice* of the input; the
    # npz holds the whole mesh, so rank 0 supplies it and the others nothing.
    if comm.rank == 0:
        cells_in, points_in = cells, points
    else:
        cells_in = np.empty((0, 4), dtype=np.int64)
        points_in = np.empty((0, 3), dtype=np.float64)
    msh = dmesh.create_mesh(comm, cells_in, ufl.Mesh(el), points_in)
    tdim = msh.topology.dim
    msh.topology.create_connectivity(tdim - 1, tdim)

    n_cells = comm.allreduce(msh.topology.index_map(tdim).size_local, op=MPI.SUM)
    print(f"dolfinx mesh: {n_cells} cells (legacy: {int(ref['n_cells'][0])})")
    check("mesh cell count", [n_cells], ref["n_cells"], 0.0)

    c_labels = mobyx.numpy2MeshTags(msh, h, data)

    Vh_phi = fem.functionspace(msh, ("Lagrange", 1))
    Vh_m = fem.functionspace(msh, ("DG", 0))
    Vh_p0 = fem.functionspace(msh, ("DG", 1))
    Vh_vec = fem.functionspace(msh, ("Lagrange", 1, (3,)))

    dx_m = ufl.Measure("dx", domain=msh)
    ds_m = ufl.Measure("ds", domain=msh)

    tissueComposition = mobyx.TissueComposition.create()
    time = np.arange(-36.0, 684.01, 0.05)
    pkModel = mobyx.PKModel(mobyx.AIF(), time, 0.3 / 60, 0.75 / 60)
    chromophoresDec = mobyx.ChromophoreDecomposition.fromFile()
    chromophoresDec.setThBConcentration(tissueComposition.c_thb_b)

    femPhantom = mobyx.FEMPhantom(
        Vh_m,
        Vh_phi,
        c_labels,
        tissueComposition,
        chromophoresDec,
        pkModel,
        solver_rtol=1e-14,  # legacy_reference.py tightens its solvers to match
    )
    so2 = femPhantom.compute_oxygen_saturation(SAT_MAP)
    mu_sp = femPhantom.compute_mu_sp(WAVELENGTH)
    mu_a = femPhantom.compute_mu_a(WAVELENGTH, IMAGING_TIME, so2)

    # 1e-10, not machine precision: these are MPI sums over ~10^5 cells, so the
    # reduction order (and hence the last couple of digits) depends on rank count.
    check("tissue volumes", femPhantom.vols, ref["vols"], 1e-10)

    def stats(f, space):
        """[integral, min, max, l2norm] over *owned* dofs, reduced globally.

        min/max/norm over a dof vector are invariant under permutation, so they
        are comparable with the legacy values despite different dof numbering.
        """
        n = space.dofmap.index_map.size_local * space.dofmap.bs
        vec = f.x.array[:n]
        integral = comm.allreduce(fem.assemble_scalar(fem.form(f * dx_m)), op=MPI.SUM)
        vmin = comm.allreduce(vec.min() if vec.size else np.inf, op=MPI.MIN)
        vmax = comm.allreduce(vec.max() if vec.size else -np.inf, op=MPI.MAX)
        sq = comm.allreduce(float(np.dot(vec, vec)), op=MPI.SUM)
        return np.array([integral, vmin, vmax, np.sqrt(sq)])

    check("so2 (int, min, max, norm)", stats(so2, Vh_phi), ref["so2"], 1e-8)
    check("mu_sp (int, min, max, norm)", stats(mu_sp, Vh_m), ref["mu_sp"], 1e-12)
    check("mu_a (int, min, max, norm)", stats(mu_a, Vh_m), ref["mu_a"], 1e-8)

    # ---- light sources --------------------------------------------------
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
    source_mua = chromophoresDec.get_pure_mu_a(WAVELENGTH, [mobyx.Chromophore.WATER])[
        mobyx.Chromophore.WATER
    ]
    angles = np.linspace(0, 2.0 * np.pi, n_sources, endpoint=False)

    illumination = mobyx.BoundaryQ0Source(msh)
    beams = []
    for i in range(n_sources):
        d = np.array([np.cos(angles[i]), np.sin(angles[i]), 0.0])
        loc = center - sources_distance * d
        beam = mobyx.SlitBeam(loc, d, slit_height, theta_max, intensity, source_mua)
        beams.append(beam)
        illumination.append(beam)

    # Single beam interpolated onto vector CG1 -- a direct check of the
    # SlitBeam formula against the legacy C++ Expression.
    x = ufl.SpatialCoordinate(msh)
    S0 = fem.Function(Vh_vec)
    S0.interpolate(fem.Expression(beams[0](x), Vh_vec.element.interpolation_points))
    S0.x.scatter_forward()
    S0_int = np.array(
        [
            comm.allreduce(fem.assemble_scalar(fem.form(ufl.dot(S0, S0) * dx_m)), MPI.SUM),
            comm.allreduce(fem.assemble_scalar(fem.form(S0[0] * dx_m)), MPI.SUM),
            comm.allreduce(fem.assemble_scalar(fem.form(S0[1] * dx_m)), MPI.SUM),
            comm.allreduce(fem.assemble_scalar(fem.form(S0[2] * dx_m)), MPI.SUM),
        ]
    )
    check("SlitBeam S0 integrals", S0_int, ref["S0_int"], 1e-9)

    Q0 = illumination()
    Q0_int = np.array(
        [
            comm.allreduce(fem.assemble_scalar(fem.form(Q0 * ds_m)), MPI.SUM),
            comm.allreduce(fem.assemble_scalar(fem.form(Q0 * Q0 * ds_m)), MPI.SUM),
        ]
    )
    # Legacy Q0 used a per-cell "last exterior facet" normal; this one uses the
    # exact facet normal. Reported, not asserted.
    report("Q0 boundary integrals", Q0_int, ref["Q0_int"], "(normal convention differs)")

    # ---- lumping identity -----------------------------------------------
    # Within the legacy data: diag(vertex-lumped mu_a mass) == assemble(mu_a*v*dx)
    check(
        "legacy lumping identity",
        np.sort(ref["M_lumped_diag"]),
        np.sort(ref["lumped_absorb"]),
        1e-12,
        "(within legacy data)",
    )

    phi_trial, phi_test = ufl.TrialFunction(Vh_phi), ufl.TestFunction(Vh_phi)
    half = fem.Constant(msh, PETSc.ScalarType(0.5))

    # FFCx's vertex quadrature rule, the direct equivalent of the legacy
    # dx_lumped / ds_lumped.  Verify it really lumps, and that the resulting
    # diagonal matches what the legacy vertex-scheme assembly produced.
    dx_lump = ufl.Measure(
        "dx", domain=msh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )
    ds_lump = ufl.Measure(
        "ds", domain=msh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )
    n_owned = Vh_phi.dofmap.index_map.size_local

    def lumped_diag(form, label):
        """Assemble, assert the matrix is diagonal, return its diagonal."""
        M = fem_petsc.assemble_matrix(fem.form(form))
        M.assemble()
        d = M.getDiagonal()
        # Off-diagonal mass = (row sums) - (diagonal); zero iff truly lumped.
        rowsum = M.createVecLeft()
        ones = M.createVecRight()
        ones.set(1.0)
        M.mult(ones, rowsum)
        off = np.abs(rowsum.array - d.array).max()
        check_le(f"{label} is diagonal", off, 1e-18, "(vertex rule)")
        out = np.array(d.array[:n_owned], copy=True)
        M.destroy()
        return out

    absorb_diag = lumped_diag(ufl.inner(mu_a * phi_trial, phi_test) * dx_lump,
                              "lumped absorption")
    robin_diag = lumped_diag(ufl.inner(half * phi_trial, phi_test) * ds_lump,
                             "lumped Robin")

    # Gather the owned pieces so the dof multisets can be compared in parallel.
    all_absorb = comm.gather(absorb_diag, root=0)
    all_robin = comm.gather(robin_diag, root=0)
    if comm.rank == 0:
        check(
            "lumped absorption diagonal",
            np.sort(np.concatenate(all_absorb)),
            np.sort(ref["lumped_absorb"]),
            1e-10,
        )
        check(
            "lumped Robin diagonal",
            np.sort(np.concatenate(all_robin)),
            np.sort(ref["lumped_robin"]),
            1e-10,
        )

    # ---- diffusion approximation ----------------------------------------
    dx_diff = ufl.Measure(
        "dx", domain=msh, subdomain_data=c_labels, metadata={"quadrature_degree": 0}
    )
    D = 1.0 / (3.0 * (mu_a + mu_sp))

    A = fem_petsc.assemble_matrix(
        fem.form(
            D * ufl.inner(ufl.grad(phi_trial), ufl.grad(phi_test)) * dx_diff
            + ufl.inner(mu_a * phi_trial, phi_test) * dx_lump
            + ufl.inner(half * phi_trial, phi_test) * ds_lump
        )
    )
    A.assemble()

    b = fem_petsc.assemble_vector(fem.form(half * Q0 * phi_test * ds_m))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    fluence = fem.Function(Vh_phi, name="Fluence")
    solver = mobyx.KrylovSolver(comm, "cg", "hypre_amg", rtol=1e-12)
    solver.set_operator(A)
    solver.solve(fluence.x.petsc_vec, b)
    fluence.x.scatter_forward()

    p0 = fem.Function(Vh_p0, name="p0")
    p0_trial, p0_test = ufl.TrialFunction(Vh_p0), ufl.TestFunction(Vh_p0)
    Mp0 = fem_petsc.assemble_matrix(fem.form(ufl.inner(p0_trial, p0_test) * dx_m))
    Mp0.assemble()
    p0_rhs = fem_petsc.assemble_vector(fem.form(fluence * mu_a * p0_test * dx_m))
    p0_rhs.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    Mp0_solver = mobyx.KrylovSolver(comm, "cg", "jacobi", rtol=1e-14)
    Mp0_solver.set_operator(Mp0)
    Mp0_solver.solve(p0.x.petsc_vec, p0_rhs)
    p0.x.scatter_forward()

    # The boundary source quadrature differs by design, so the fluence is
    # expected to differ slightly: reported, not asserted.
    report("fluence (int, min, max, norm)", stats(fluence, Vh_phi), ref["fluence"],
           "(lumped vs exact boundary RHS)")
    report("p0 (int, min, max, norm)", stats(p0, Vh_p0), ref["p0"],
           "(inherits fluence difference)")

    # ---- resampling -----------------------------------------------------
    fov = ref["fov"]
    resampler_p0 = mobyx.CartesianGridResampler(Vh_p0, fov, GRID_N, subsampling=1)
    resampler_m = mobyx.CartesianGridResampler(Vh_m, fov, GRID_N, subsampling=1)
    mua_grid = resampler_m(mu_a)
    tumor_grid = resampler_m(femPhantom.computeIndicatorFunction("tumor"))
    p0_grid = resampler_p0(p0)

    check("resampler averages 8 offsets", [len(resampler_m._plans)], [8], 0.0)
    check("legacy also averages 8 offsets", ref["n_offsets"], [8], 0.0)

    if comm.rank == 0:
        check("resampled mu_a grid", mua_grid, ref["mua_grid"], 1e-6)
        check("resampled tumor indicator", tumor_grid, ref["tumor_grid"], 1e-6)
        report("resampled p0 grid", p0_grid, ref["p0_grid"],
               "(inherits fluence difference)")

    # ---- absolute axis orientation ---------------------------------------
    # Resample f(x,y,z) = x.  Comparing the two stacks to each other cannot
    # catch an axis swap they would both share, so pin the orientation against
    # the analytic answer: the result must vary along axis 0 and be constant
    # along axes 1 and 2.
    xcoord = fem.Function(Vh_m)
    xcoord.interpolate(lambda X: X[0])
    xcoord.x.scatter_forward()
    xcoord_grid = resampler_m(xcoord)

    # Voxels on the mesh boundary have some of their 8 sample points outside
    # the mesh, which average in as zero and bias the value low.  Resampling
    # the constant 1 gives the covered fraction, so those can be excluded.
    ones = fem.Function(Vh_m)
    ones.x.array[:] = 1.0
    ones.x.scatter_forward()
    coverage = resampler_m(ones)

    if comm.rank == 0:
        nx, ny, _ = GRID_N
        hx = (fov[0, 1] - fov[0, 0]) / nx
        # coverage is a multiple of 1/8, so any threshold in (7/8, 1] selects
        # the fully covered voxels.  Note 1.0 - 1e-9 would NOT work: under
        # NumPy 2 promotion the Python float is cast to the array's float32,
        # where it rounds to exactly 1.0, making the comparison always false.
        mask = coverage > 0.99

        # Mean of f within each slice, taken along each of the first two axes.
        i_idx = [i for i in range(nx) if mask[i].any()]
        mean_i = np.array([xcoord_grid[i][mask[i]].mean() for i in i_idx])
        j_idx = [j for j in range(ny) if mask[:, j, :].any()]
        mean_j = np.array(
            [xcoord_grid[:, j, :][mask[:, j, :]].mean() for j in j_idx]
        )

        # Along axis 0 the slice mean must track the slice's own x coordinate.
        check(
            "x-coordinate tracks axis 0",
            mean_i,
            fov[0, 0] + (np.array(i_idx) + 0.5) * hx,
            2e-2,
        )
        # Along axis 1 it must be essentially flat.  A transposed grid would
        # swap these two profiles, so this is what pins the orientation.
        spread_i = mean_i.max() - mean_i.min()
        spread_j = mean_j.max() - mean_j.min()
        check_le(
            "x-coordinate flat along axis 1",
            spread_j / spread_i,
            0.1,
            f"(spread_y/spread_x = {spread_j / spread_i:.3f})",
        )
        check("legacy axis orientation agrees", xcoord_grid, ref["xcoord_grid"], 1e-6)

    if comm.rank == 0:
        failed = [r for r in _results if not r[0]]
        print()
        print(f"{len(_results) - len(failed)}/{len(_results)} checks passed")
        if failed:
            for _, name, err, tol, _n in failed:
                print(f"  FAILED {name}: {err:.3e} > {tol:.0e}")
        return 1 if failed else 0
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default="fixtures")
    ap.add_argument("--ref", default="fixtures/legacy_reference.npz")
    a = ap.parse_args()
    sys.exit(main(a.fixtures, a.ref))
