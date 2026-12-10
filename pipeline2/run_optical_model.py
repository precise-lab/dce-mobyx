"""Diffusion-approximation optical forward model over a respiratory phase (DOLFINx port).

Port of ``pipeline2/run_optical_model2.py``: for one respiratory phase, solve the
diffusion approximation at every imaging time and store the resampled initial
pressure ``p0`` into a single HDF5 dataset.

Porting notes
-------------
``assemble_system`` / ``hippylib.PETScKrylovSolver``
    Replaced by DOLFINx assembly plus :class:`mobyx.KrylovSolver`.  No Dirichlet
    conditions are involved, so separate matrix/vector assembly is equivalent.

Mass lumping
    The legacy forms used ``metadata={"representation": "quadrature"},
    scheme="vertex"`` to lump the absorption and Robin terms.  FFCx implements
    the same vertex rule -- spelled ``metadata={"quadrature_rule": "vertex",
    "quadrature_degree": 1}`` -- so these terms translate directly.  (FFCx
    ignores the obsolete ``representation`` key, and UFL still maps the
    ``scheme=`` keyword onto ``quadrature_rule``, so the legacy spelling also
    works.)  The resulting matrix is verified diagonal, and equal to the legacy
    assembly, in ``tests_port/``.

Beam model
    The legacy ``SlitBeam`` modelled a diverging line source with a
    ``1/(2 pi s^2)`` falloff and a hard angular cutoff.  That falloff is
    dimensionally wrong for a line source -- a line radiating into 3D falls off
    as ``1/s`` -- and the hard cutoff corresponds to no real illuminator.  It is
    replaced here by :class:`mobyx.SlitDivergentBeam`, which is the beam MCX
    launches as ``srctype="slit"`` and which is validated against it to better
    than 0.5% in ``mcx_validation/``.  The slits keep their number (20), their
    placement (a circle of radius 40 mm about the mesh centre) and their
    orientation (inward, parallel to z); only the beam model changes.

Boundary condition
    The legacy surface terms were ``phi/2`` on the left and ``Q0/2`` on the
    right.  Both are replaced by the index-corrected partial-current condition
    used in ``mcx_validation/run_da.py``,

    .. math::  D\\,\\partial_\\nu\\phi + \\frac{\\phi}{2A}
               = \\frac{2 Q_0}{1 + R_{\\rm eff}},
               \\qquad A = \\frac{1+R_{\\rm eff}}{1-R_{\\rm eff}},

    with ``R_eff`` from Fresnel quadrature over the tissue/water index step
    (:func:`mobyx.robin_coefficient`).  Two things change as a result.  The
    left-hand side picks up the 8% index correction, ``1/2 -> 1/(2A)``.  The
    right-hand side gains a factor ``4/(1+R_eff) ~= 3.8``: the legacy ``Q0/2``
    is a factor of four below the partial-current form, which left the legacy
    fluence low by that factor against a Monte Carlo reference.  The problem is
    linear in the source, so this is a pure change of scale -- no spatial
    feature of ``p0`` moves -- but absolute values are not comparable with
    previously generated data.

Boundary source
    The legacy right-hand side was also vertex-lumped, which required
    evaluating ``Q0`` *at a vertex* -- where the outward normal, and therefore
    ``Q0``, is not single-valued.  The legacy ``BoundaryNormal`` resolved this
    by picking whichever exterior facet of the cell it happened to visit last.
    Here the right-hand side is integrated over facets with ordinary
    quadrature, where ``ufl.FacetNormal`` is exactly the normal of the facet
    being integrated.  This is the one place where the port is deliberately
    *more* accurate than the original rather than equivalent to it.
"""

import argparse
import inspect
import os
import sys
from timeit import default_timer as timer

import basix.ufl
import h5py
import numpy as np
import ufl
from dolfinx import cpp as _cpp
from dolfinx import fem
from dolfinx import mesh as dolfinx_mesh
from dolfinx.mesh import GhostMode
from dolfinx.fem import petsc as fem_petsc
from dolfinx.io import XDMFFile
from mpi4py import MPI
from petsc4py import PETSc

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("MOBYX_BASE_DIR", os.path.join(_HERE, "..")))
import mobyx  # noqa: E402

#: Refractive indices either side of the mouse surface.  Tissue is the usual
#: soft-tissue value and the coupling medium is water; the step between them is
#: what the Robin coefficient corrects for.  Same values as
#: ``mcx_validation/common.py``.
N_TISSUE = 1.37
N_WATER = 1.33


def get_boundingbox(msh):
    """Global bounding box of the mesh as ``[[xmin, xmax], ...]``."""
    comm = msh.comm
    x = msh.geometry.x
    local_min = x.min(axis=0) if x.shape[0] else np.full(3, np.inf)
    local_max = x.max(axis=0) if x.shape[0] else np.full(3, -np.inf)
    gmin = np.empty(3)
    gmax = np.empty(3)
    comm.Allreduce(np.ascontiguousarray(local_min), gmin, op=MPI.MIN)
    comm.Allreduce(np.ascontiguousarray(local_max), gmax, op=MPI.MAX)
    return np.stack([gmin, gmax], axis=1)


def h5_create(fname):
    """Open ``fname`` for writing, creating its parent folder if needed.

    Rank 0 only: the HDF5 output here is serial.
    """
    os.makedirs(os.path.dirname(fname) or ".", exist_ok=True)
    return h5py.File(fname, "w")

def read_mesh_labels(comm, fname, partitioning=None):
    """Read the mesh and its cell labels from ``fname``.

    ``partitioning`` is the per-rank cell destination list returned by an
    earlier call on the same file and communicator, as ``(dest, offsets)``.
    When it is ``None``, the mesh is distributed with the dolfinx default
    partitioner and the partitioning it computed is returned; otherwise that
    partitioning is applied again, so both meshes have the same parallel
    layout.  Either way, the partitioning is returned as the fourth value.
    """
    if partitioning is None:
        default_partitioner = _cpp.mesh.create_cell_partitioner(GhostMode.shared_facet, 2)
        captured = []

        def partitioner(*args):
            dest = default_partitioner(*args)
            captured.append((np.array(dest.array, copy=True), np.array(dest.offsets, copy=True)))
            return dest
    else:
        dest_data, dest_offsets = partitioning

        def partitioner(*args):
            return _cpp.graph.AdjacencyList_int32(dest_data, dest_offsets)

    with XDMFFile(comm, fname, "r") as fid:
        # Same steps as XDMFFile.read_mesh (Lagrange geometry), which takes
        # no partitioner argument.
        cell_shape, cell_degree = fid.read_cell_type(name="mesh")
        cells = fid.read_topology_data(name="mesh")
        x = fid.read_geometry_data(name="mesh")
        coord_el = basix.ufl.element(
            "Lagrange",
            cell_shape.name,
            cell_degree,
            basix.LagrangeVariant.unset,
            shape=(x.shape[1],),
        )
        mesh = dolfinx_mesh.create_mesh(comm, cells, coord_el, x, partitioner=partitioner)
        mesh.name = "mesh"
        geo_dim = mesh.geometry.dim
        mesh.topology.create_connectivity(geo_dim, geo_dim)
        c_labels = fid.read_meshtags(mesh, name="c_labels")

    # Facet connectivity is needed for exterior facet integrals.
    mesh.topology.create_connectivity(geo_dim - 1, geo_dim)

    dx_labels = ufl.Measure("dx", domain=mesh, subdomain_data=c_labels)

    if partitioning is None:
        # The partitioner is not called in serial: every cell stays on rank 0.
        if captured:
            partitioning = captured[0]
        else:
            num_cells = cells.shape[0]
            partitioning = (
                np.zeros(num_cells, dtype=np.int32),
                np.arange(num_cells + 1, dtype=np.int32),
            )

    return mesh, c_labels, dx_labels, partitioning


def check_same_local_ordering(comm, mesh, mesh_ref):
    """Raise if ``mesh`` and ``mesh_ref`` differ in local cell or node order.

    Copying ``x.array`` between DG functions on the two meshes is only valid
    when each rank owns the same cells, in the same local order.
    """
    tdim = mesh.topology.dim
    same = (
        mesh.topology.index_map(tdim).size_local == mesh_ref.topology.index_map(tdim).size_local
        and mesh.topology.index_map(tdim).num_ghosts == mesh_ref.topology.index_map(tdim).num_ghosts
        and np.array_equal(mesh.topology.original_cell_index, mesh_ref.topology.original_cell_index)
        and np.array_equal(mesh.geometry.input_global_indices, mesh_ref.geometry.input_global_indices)
        and np.array_equal(mesh.geometry.x, mesh_ref.geometry.x)
    )
    all_same = comm.allreduce(bool(same), op=MPI.LAND)
    if not all_same:
        raise RuntimeError(
            "mesh and mesh_ref have different local ordering on at least one rank "
            f"(rank {comm.rank}: {'same' if same else 'different'})"
        )

def h5_write_displacement_field(comm, disp, fov, N, resp_phase, number_resp_phases, dt):
    # Resampled on the reference (undeformed) mesh, i.e. before it is moved:
    # shape (Nx, Ny, Nz, 3), the same component layout as the "motion" dataset
    # of the motion-vector file.
    disp_np = mobyx.cartesian_grid_resample(disp, fov, N, subsampling=1)
    if 0 == comm.rank:
        fname = f"disp/disp_{resp_phase:05d}.h5"
        with h5_create(fname) as fid:
            d_set = fid.create_dataset("displacement", data=disp_np, compression="lzf")
            d_set.attrs["units"] = "mm"
            d_set.attrs["spacing"] = (fov[:, 1] - fov[:, 0]) / np.array(N)
            d_set.attrs["spacing_units"] = "mm"
            d_set.attrs["fov"] = fov
            d_set.attrs["phase"] = resp_phase
            d_set.attrs["num_phases"] = number_resp_phases
            d_set.attrs["dt"] = dt
     
def h5_write_indicator(comm, indicator, fov, N, resp_phase, number_resp_phases, dt, ref=False):
    resampler = mobyx.CartesianGridResampler(indicator["artery"].function_space, fov, N, subsampling=1)
    indicator_np = dict((k, resampler(ind)) for k, ind in indicator.items())
    if 0 == comm.rank:
        if ref:
            fname = f"indicator/indicator_{resp_phase:05d}_ref.h5"
        else:
            fname = f"indicator/indicator_{resp_phase:05d}.h5"
        spacing_indicator = (fov[:, 1] - fov[:, 0]) / np.array(N)
        with h5_create(fname) as fid:
            for key in indicator_np:
                i_set = fid.create_dataset(
                    key, data=indicator_np[key], compression="lzf"
                )
                i_set.attrs["spacing"] = spacing_indicator
                i_set.attrs["spacing_units"] = "mm"
                i_set.attrs["fov"] = fov
                i_set.attrs["phase"] = resp_phase
                i_set.attrs["num_phases"] = number_resp_phases
                i_set.attrs["dt"] = dt


def h5_create_p0(comm, imaging_times, fov, N, resp_phase, number_resp_phases, dt, wavelength, ref=False):
    fid = None
    p0_set = None
    if 0 == comm.rank:
        if ref:
            fname = f"p0_ref/p0_{resp_phase:05d}_ref.h5"
        else:
            fname = f"p0/p0_{resp_phase:05d}.h5"
        fid = h5_create(fname)
        spacing = (fov[:, 1] - fov[:, 0]) / np.array(N)
        p0_size = tuple(N) + imaging_times.shape
        p0_chunck_size = tuple([ni // 4 for ni in N]) + (1,)
        print("p0_size", p0_size)
        print("p0_chunck_size", p0_chunck_size)
        p0_set = fid.create_dataset(
            "p0",
            p0_size,
            chunks=p0_chunck_size,
            compression="lzf",
            dtype=np.float32,
        )
        p0_set.attrs["spacing"] = spacing
        p0_set.attrs["spacing_units"] = "mm"
        p0_set.attrs["fov"] = fov
        p0_set.attrs["resp_phase"] = resp_phase
        p0_set.attrs["num_phases"] = number_resp_phases
        p0_set.attrs["dt"] = dt
        p0_set.attrs["wavelength"] = wavelength

        time_set = fid.create_dataset(
            "time", data=imaging_times.astype(np.float32), compression="lzf"
        )
        time_set.attrs["units"] = "s"

    return fid, p0_set


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="test_fluence", fromfile_prefix_chars="@"
    )
    parser.add_argument("-w", "--wavelength", default=800, type=float)
    parser.add_argument("-p", "--phase", default=0, type=int)
    parser.add_argument("-m", "--mesh", default="moby_mesh.xdmf")
    parser.add_argument("-d", "--disp", default="motion_vectors.h5")
    # The grid and time window were hard-coded in the legacy script.  They are
    # exposed here -- with exactly the legacy values as defaults -- so the
    # pipeline can be exercised on a small test phantom.
    parser.add_argument(
        "--fov",
        type=float,
        nargs=6,
        default=[0.0, 37.2, 0.0, 37.2, 26.25, 56.25],
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
    )
    parser.add_argument(
        "-N", "--grid", type=int, nargs=3, default=[248, 248, 200],
        metavar=("NX", "NY", "NZ"),
    )
    parser.add_argument("--start-time", type=float, default=-36.0)
    parser.add_argument("--end-time", type=float, default=684.01)
    # Beam shape and strength.  The default divergence is the one validated
    # against MCX in mcx_validation/; p0 is linear in the power, so its absolute
    # value is a matter of convention and each slit is normalised to 1 W.
    parser.add_argument(
        "--slit-divergence", type=float, default=7.5, metavar="DEG",
        help="angle at which a slit's angular profile falls to 1/e^2 of its "
             "on-axis value, in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--slit-power", type=float, default=1.0, metavar="WATTS",
        help="radiated power per slit (default: %(default)s)",
    )

    args = parser.parse_args()

    comm = MPI.COMM_WORLD

    wavelength = args.wavelength
    resp_phase = args.phase

    fov = np.array(args.fov, dtype=float).reshape(3, 2)
    N = list(args.grid)
    start_time = args.start_time
    end_time = args.end_time

    tissueComposition = mobyx.TissueComposition.create()
    chromophores = [
        mobyx.Chromophore.HB,
        mobyx.Chromophore.HBO2,
        mobyx.Chromophore.WATER,
        mobyx.Chromophore.CA,
    ]

    time = np.arange(-36.0, 684.01, 0.05)
    Ktrans = 0.3 / 60  # 1/seconds
    kep = 0.75 / 60  # 1/seconds
    aif = mobyx.AIF()
    pkModel = mobyx.PKModel(aif, time, Ktrans, kep)
    chromophoresDec = mobyx.ChromophoreDecomposition.fromFile(verbose=(0 == comm.rank))
    chromophoresDec.setThBConcentration(tissueComposition.c_thb_b)

    mesh, c_labels, dx_labels, partitioning = read_mesh_labels(comm, args.mesh)
    mesh_ref, c_labels_ref, dx_labels_ref, _ = read_mesh_labels(comm, args.mesh, partitioning)
    # Before the mesh is moved, so the coordinates must still match.
    check_same_local_ordering(comm, mesh, mesh_ref)

    mover = mobyx.MeshMover(mesh, args.disp, verbose=True)
    dt = mover.dt
    number_resp_phases = mover.nframes

    displacement = mover.compute_displacement(dt * resp_phase, dx_labels)
    h5_write_displacement_field(comm, displacement, fov, N, resp_phase, number_resp_phases, dt)
    mover.move(displacement)

    Vh_phi = fem.functionspace(mesh, ("Lagrange", 1))
    Vh_m = fem.functionspace(mesh, ("DG", 0))
    Vh_p0 = fem.functionspace(mesh, ("DG", 1))

    resampler_p0 = mobyx.CartesianGridResampler(Vh_p0, fov, N, subsampling=1)
    

    Vh_p0_ref = fem.functionspace(mesh_ref, ("DG", 1))
    Vh_m_ref = fem.functionspace(mesh_ref, ("DG", 0))
    resampler_p0_ref = mobyx.CartesianGridResampler(Vh_p0_ref, fov, N, subsampling=1)

    b_box = get_boundingbox(mesh)
    if 0 == comm.rank:
        print("Bounding box: ", b_box)

    center = 0.5 * (b_box[:, 0] + b_box[:, 1])

    # 20 slits on a circle of radius `sources_distance` about the mesh centre,
    # each parallel to z and pointing inwards -- unchanged from the legacy
    # pipeline.  What changed is the beam each one emits: the legacy SlitBeam's
    # 1/(2 pi s^2) falloff and hard angular cutoff are replaced by the Gaussian
    # angular spread of a real slit, which is what MCX's srctype="slit" launches
    # and what mcx_validation/ checks against it.  Neither the legacy cutoff
    # angle nor its `intensity` carries over: the spread is a 1/e^2 angle rather
    # than a cutoff, and a line source has no finite peak irradiance, so the
    # beam is parametrised by its total power instead.
    slit_height = 20
    n_sources = 20
    sources_distance = 40
    sources_angles = np.linspace(0, 2.0 * np.pi, n_sources, endpoint=False)
    slit_divergence = mobyx.SlitDivergentBeam.divergence_from_theta_1e2(
        np.radians(args.slit_divergence)
    )
    source_power = args.slit_power
    source_mua = chromophoresDec.get_pure_mu_a(wavelength, [mobyx.Chromophore.WATER])[
        mobyx.Chromophore.WATER
    ]
    if 0 == comm.rank:
        print("Water mu_a: ", source_mua)
        print(
            f"Slits: {n_sources} x {source_power} W at radius "
            f"{sources_distance} mm, H={slit_height} mm, divergence "
            f"{slit_divergence:.6f} (slope) = {args.slit_divergence} deg at "
            f"1/e^2, spot sigma {slit_divergence * sources_distance:.2f} mm at "
            f"the centre"
        )

    illumination = mobyx.BoundaryQ0Source(mesh)
    for isource in range(n_sources):
        source_direction = np.array(
            [np.cos(sources_angles[isource]), np.sin(sources_angles[isource]), 0.0]
        )
        source_location = center - sources_distance * source_direction
        illumination.append(
            mobyx.SlitDivergentBeam(
                source_location.flatten(),
                source_direction.flatten(),
                slit_height,
                slit_divergence,
                source_power,
                source_mua,
            )
        )
    Q0 = illumination()

    # Partial-current (Robin) boundary condition, corrected for the refractive
    # index step between tissue and the surrounding water.  Identical to
    # mcx_validation/run_da.py:
    #
    #     D dphi/dnu + phi/(2A) = 2 Q0 / (1 + R_eff)
    #
    # The legacy pipeline used phi/2 and Q0/2, i.e. an index-matched surface
    # term and a source four times below the partial-current form.
    A_robin, r_eff = mobyx.robin_coefficient(N_TISSUE, N_WATER)
    if 0 == comm.rank:
        print(
            f"Robin: n_tissue={N_TISSUE} n_water={N_WATER} -> "
            f"R_eff={r_eff:.5f}, A={A_robin:.5f}, "
            f"source gain={2.0 / (1.0 + r_eff):.5f}"
        )

    # Stiffness term: D and the P1 gradients are cell-wise constant, so degree 0
    # quadrature is exact -- as in the legacy dx_diff.
    dx_diff = ufl.Measure(
        "dx", domain=mesh, subdomain_data=c_labels, metadata={"quadrature_degree": 0}
    )

    femPhantom = mobyx.FEMPhantom(
        Vh_m, Vh_phi, c_labels, tissueComposition, chromophoresDec, pkModel
    )
    sat_map = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}
    so2 = femPhantom.compute_oxygen_saturation(sat_map)
    mu_sp = femPhantom.compute_mu_sp(wavelength)

    indicator = {}
    indicator_ref = {}
    for key in ["artery", "tumor", "tumor_core", "liver"]:
        indicator[key] = femPhantom.computeIndicatorFunction(key)
        indicator_ref[key] = fem.Function(Vh_m_ref)
        indicator_ref[key].x.array[:] = indicator[key].x.array
        indicator_ref[key].x.scatter_forward()

    h5_write_indicator(comm, indicator, fov, N, resp_phase, number_resp_phases, dt, ref=False)
    h5_write_indicator(comm, indicator_ref, fov, N, resp_phase, number_resp_phases, dt, ref=True)

    imaging_times = np.arange(
            start_time + resp_phase * dt, end_time, dt * number_resp_phases
        )

    fid, p0_set = h5_create_p0(comm, imaging_times, fov, N, resp_phase, number_resp_phases, dt, wavelength, ref=False)
    fid_ref, p0_ref_set = h5_create_p0(comm, imaging_times, fov, N, resp_phase, number_resp_phases, dt, wavelength, ref=True)

    phi_trial, phi_test = ufl.TrialFunction(Vh_phi), ufl.TestFunction(Vh_phi)
    robin = fem.Constant(mesh, PETSc.ScalarType(1.0 / (2.0 * A_robin)))
    src_gain = fem.Constant(mesh, PETSc.ScalarType(2.0 / (1.0 + r_eff)))

    # Vertex ("lumped") quadrature, the direct equivalent of the legacy
    # dx_lumped / ds_lumped.  FFCx implements this rule precisely because it
    # makes the mass matrix diagonal.
    dx_lump = ufl.Measure(
        "dx",
        domain=mesh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )
    ds_lump = ufl.Measure(
        "ds",
        domain=mesh,
        metadata={"quadrature_rule": "vertex", "quadrature_degree": 1},
    )

    # Fluence solve: preallocate solution and solver.
    fluence = fem.Function(Vh_phi, name="Fluence")
    Asolver = mobyx.KrylovSolver(comm, "cg", "hypre_amg")

    # The boundary source is time-independent, so assemble it once.
    b = fem_petsc.assemble_vector(fem.form(src_gain * Q0 * phi_test * ufl.ds))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    # p0 projection: DG1 mass matrix, assembled once.
    p0 = fem.Function(Vh_p0, name="p0")
    p0_ref = fem.Function(Vh_p0_ref, name="p0")
    p0_trial, p0_test = ufl.TrialFunction(Vh_p0), ufl.TestFunction(Vh_p0)
    Mp0 = fem_petsc.assemble_matrix(fem.form(ufl.inner(p0_trial, p0_test) * ufl.dx))
    Mp0.assemble()
    Mp0_solver = mobyx.KrylovSolver(comm, "cg", "jacobi")
    Mp0_solver.set_operator(Mp0)

    for index, imaging_time in enumerate(imaging_times[:]):
        tic = timer()
        mu_a = femPhantom.compute_mu_a(wavelength, imaging_time, so2)
        D = 1.0 / (3.0 * (mu_a + mu_sp))

        Aform = fem.form(
            D * ufl.inner(ufl.grad(phi_trial), ufl.grad(phi_test)) * dx_diff
            + ufl.inner(mu_a * phi_trial, phi_test) * dx_lump
            + ufl.inner(robin * phi_trial, phi_test) * ds_lump
        )
        A = fem_petsc.assemble_matrix(Aform)
        A.assemble()

        Asolver.set_operator(A)
        Asolver.solve(fluence.x.petsc_vec, b)
        fluence.x.scatter_forward()
        reason = Asolver.converged_reason

        if reason < 0:
            if comm.rank == 0:
                print(
                    f"{__file__}:{inspect.currentframe().f_lineno}: Solver failed "
                    f"to converge! PETSc Reason code: {reason}"
                )
                fid.close()
                fid_ref.close()
            comm.Abort(reason)

        p0_rhs = fem_petsc.assemble_vector(
            fem.form(fluence * mu_a * p0_test * ufl.dx)
        )
        p0_rhs.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
        )
        Mp0_solver.solve(p0.x.petsc_vec, p0_rhs)
        p0.x.scatter_forward()

        p0_np = resampler_p0(p0)
        p0_ref.x.array[:] = p0.x.array[:]
        p0_ref.x.scatter_forward()
        p0_ref_np = resampler_p0_ref(p0_ref)
        toc = timer()
        tictoc = toc - tic

        max_fluence = fluence.x.petsc_vec.norm(PETSc.NormType.NORM_INFINITY)
        if 0 == comm.rank:
            print(
                f"Index: {index}; Time: {imaging_time}; Max fluence: {max_fluence}; "
                f"Elapsed time: {tictoc:.6f}sec"
            )

        if 0 == comm.rank:
            p0_set[:, :, :, index] = p0_np
            fid.flush()
            p0_ref_set[:, :, :, index] = p0_ref_np
            fid_ref.flush()

        A.destroy()
        p0_rhs.destroy()

    if 0 == comm.rank:
        fid.close()
        fid_ref.close()
