"""Diffusion-approximation optical forward model, one HDF5 file per time (DOLFINx port).

Port of ``pipeline2/run_optical_model.py``.  This is the earlier variant of
``run_optical_model2.py``: it uses the mask-based mesh deformation
(:meth:`mobyx.MeshMover.move`) rather than the label-based one, and writes one
``p0`` file per imaging time instead of a single stacked dataset.

See ``run_optical_model2.py`` for the porting notes on mass lumping and the
boundary source; they apply here unchanged.
"""

import argparse
import os
import sys
from timeit import default_timer as timer

import h5py
import numpy as np
import ufl
from dolfinx import fem, la
from dolfinx.fem import petsc as fem_petsc
from dolfinx.io import XDMFFile
from mpi4py import MPI
from petsc4py import PETSc

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("MOBYX_BASE_DIR", os.path.join(_HERE, "..")))
import mobyx  # noqa: E402

from run_optical_model2 import get_boundingbox  # noqa: E402


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="test_fluence", fromfile_prefix_chars="@"
    )
    parser.add_argument("-w", "--wavelength", default=800, type=float)
    parser.add_argument("-p", "--phase", default=0, type=int)
    parser.add_argument("-m", "--mesh", default="moby_mesh.xdmf")
    parser.add_argument("-d", "--disp", default="motion_vectors.h5")
    # Hard-coded in the legacy script; exposed here with the legacy values as
    # defaults so the pipeline can be exercised on a small test phantom.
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

    with XDMFFile(comm, args.mesh, "r") as fid:
        mesh = fid.read_mesh(name="mesh")
        geo_dim = mesh.geometry.dim
        mesh.topology.create_connectivity(geo_dim, geo_dim)
        c_labels = fid.read_meshtags(mesh, name="c_labels")

    mesh.topology.create_connectivity(geo_dim - 1, geo_dim)

    mover = mobyx.MeshMover(mesh, args.disp, verbose=True)
    dt = mover.dt
    number_resp_phases = mover.nframes

    if resp_phase > 0:
        mover.move(dt * resp_phase)

    Vh_phi = fem.functionspace(mesh, ("Lagrange", 1))
    Vh_m = fem.functionspace(mesh, ("DG", 0))
    Vh_p0 = fem.functionspace(mesh, ("DG", 1))

    resampler_p0 = mobyx.CartesianGridResampler(Vh_p0, fov, N, subsampling=1)
    resampler_ind = mobyx.CartesianGridResampler(Vh_m, fov, N, subsampling=1)

    b_box = get_boundingbox(mesh)
    if 0 == comm.rank:
        print(b_box)

    center = 0.5 * (b_box[:, 0] + b_box[:, 1])

    slit_height = 20
    n_sources = 20
    sources_distance = 40
    sources_angles = np.linspace(0, 2.0 * np.pi, n_sources, endpoint=False)
    theta_max = 9.5 * np.pi / 180.0
    intensity = 100.0
    source_mua = chromophoresDec.get_pure_mu_a(wavelength, [mobyx.Chromophore.WATER])[
        mobyx.Chromophore.WATER
    ]
    if 0 == comm.rank:
        print("Water mu_a: ", source_mua)

    illumination = mobyx.BoundaryQ0Source(mesh)
    for isource in range(n_sources):
        source_direction = np.array(
            [np.cos(sources_angles[isource]), np.sin(sources_angles[isource]), 0.0]
        )
        source_location = center - sources_distance * source_direction
        illumination.append(
            mobyx.SlitBeam(
                source_location.flatten(),
                source_direction.flatten(),
                slit_height,
                theta_max,
                intensity,
                source_mua,
            )
        )
    Q0 = illumination()

    dx_diff = ufl.Measure(
        "dx", domain=mesh, subdomain_data=c_labels, metadata={"quadrature_degree": 0}
    )

    femPhantom = mobyx.FEMPhantom(
        Vh_m, Vh_phi, c_labels, tissueComposition, chromophoresDec, pkModel
    )
    sat_map = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}
    so2 = femPhantom.compute_oxygen_saturation(sat_map)
    mu_sp = femPhantom.compute_mu_sp(wavelength)

    indicator_np = {}
    for key in ["artery", "tumor", "tumor_core", "liver"]:
        indicator = femPhantom.computeIndicatorFunction(key)
        indicator_np[key] = resampler_ind(indicator)

    if 0 == comm.rank:
        fname = f"indicator/indicator_{resp_phase:05d}.h5"
        spacing_indicator = (fov[:, 1] - fov[:, 0]) / np.array(N)
        with h5py.File(fname, "w") as fid:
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

    phi_trial, phi_test = ufl.TrialFunction(Vh_phi), ufl.TestFunction(Vh_phi)
    half = fem.Constant(mesh, PETSc.ScalarType(0.5))

    fluence = fem.Function(Vh_phi, name="Fluence")
    Asolver = mobyx.KrylovSolver(comm, "cg", "hypre_amg")

    robin_diag = fem.assemble_vector(fem.form(half * phi_test * ufl.ds))
    robin_diag.scatter_reverse(la.InsertMode.add)

    b = fem_petsc.assemble_vector(fem.form(half * Q0 * phi_test * ufl.ds))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    p0 = fem.Function(Vh_p0, name="p0")
    p0_trial, p0_test = ufl.TrialFunction(Vh_p0), ufl.TestFunction(Vh_p0)
    Mp0 = fem_petsc.assemble_matrix(fem.form(ufl.inner(p0_trial, p0_test) * ufl.dx))
    Mp0.assemble()
    Mp0_solver = mobyx.KrylovSolver(comm, "cg", "jacobi")
    Mp0_solver.set_operator(Mp0)

    n_owned_phi = Vh_phi.dofmap.index_map.size_local

    counter = resp_phase

    for imaging_time in np.arange(
        start_time + resp_phase * dt, end_time, dt * number_resp_phases
    ):
        tic = timer()
        mu_a = femPhantom.compute_mu_a(wavelength, imaging_time, so2)
        D = 1.0 / (3.0 * (mu_a + mu_sp))

        A = fem_petsc.assemble_matrix(
            fem.form(D * ufl.inner(ufl.grad(phi_trial), ufl.grad(phi_test)) * dx_diff)
        )
        A.assemble()

        absorb_diag = fem.assemble_vector(fem.form(mu_a * phi_test * ufl.dx))
        absorb_diag.scatter_reverse(la.InsertMode.add)

        diag = A.createVecLeft()
        diag.array[:] = absorb_diag.array[:n_owned_phi] + robin_diag.array[:n_owned_phi]
        A.setDiagonal(diag, addv=PETSc.InsertMode.ADD_VALUES)
        A.assemble()

        Asolver.set_operator(A)
        Asolver.solve(fluence.x.petsc_vec, b)
        fluence.x.scatter_forward()

        max_fluence = fluence.x.petsc_vec.norm(PETSc.NormType.NORM_INFINITY)

        p0_rhs = fem_petsc.assemble_vector(
            fem.form(fluence * mu_a * p0_test * ufl.dx)
        )
        p0_rhs.ghostUpdate(
            addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE
        )
        Mp0_solver.solve(p0.x.petsc_vec, p0_rhs)
        p0.x.scatter_forward()

        p0_np = resampler_p0(p0)
        toc = timer()
        tictoc = toc - tic
        if 0 == comm.rank:
            print(
                f"Counter: {counter}; Time: {imaging_time}; "
                f"Max fluence: {max_fluence}; Elapsed time: {tictoc:.6f}sec"
            )

        if 0 == comm.rank:
            fname = f"p0/p0_{counter:05d}.h5"
            with h5py.File(fname, "w") as fid:
                d_set = fid.create_dataset("p0", data=p0_np, compression="lzf")
                h = (fov[:, 1] - fov[:, 0]) / np.array(N)
                d_set.attrs["spacing"] = h
                d_set.attrs["spacing_units"] = "mm"
                d_set.attrs["fov"] = fov
                d_set.attrs["time"] = imaging_time
                d_set.attrs["wavelength"] = wavelength

        counter = counter + number_resp_phases

        A.destroy()
        p0_rhs.destroy()
        diag.destroy()
