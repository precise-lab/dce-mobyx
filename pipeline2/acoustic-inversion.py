"""PACT acoustic inversion of the optical forward model for one time frame.

For a single imaging time this script

1. solves the diffusion-approximation optical model on the mesh, as
   ``run_optical_model.py`` does, to obtain the initial pressure ``p0``.  The
   mesh is *not* moved: there is no respiratory motion here;
2. resamples ``p0`` on the Cartesian grid ``--fov`` / ``--grid`` with
   :class:`mobyx.CartesianGridResampler`;
3. simulates photoacoustic (PACT) data for a cylindrical aperture with the
   ``PACTOperator`` of caSRT (``SRT_cylindrical_aperture``), on the GPU;
4. adds i.i.d. Gaussian noise;
5. reconstructs ``p0`` with LSQR and a small Tikhonov damping;
6. interpolates the reconstruction back onto the mesh and writes it to XDMF
   for ParaView.

Running
-------
The optical model runs on every MPI rank; the acoustic part (steps 3-5) runs on
rank 0 and its GPU, while the other ranks wait.  CuPy needs the CUDA libraries::

    module load cuda/13.4
    conda activate dolfinx
    mpirun -n 32 python -u acoustic-inversion.py --time-frame 0

caSRT is imported from ``$CASRT_DIR`` (default
``/workspace/uvilla/SRT_cylindrical_aperture``).

Time frames
-----------
Without motion a frame is just an imaging time,
``t = start_time + time_frame * dt``.  With the defaults (-36 s and the 0.05 s
frame duration of ``motion_vectors.h5``) these are the times at which
``run_optical_model.py`` evaluates the model, frame ``j`` belonging to
respiratory phase ``j mod n_phases``.

Geometry
--------
caSRT does not put its origin at the FOV centre: it places voxel ``(i, j, k)``
at ``((i + 1 - Nx//2) h, (j + 1 - Ny//2) h, (k + 1 - Nz/2) h)``.  In the
physical coordinates of the grid, where that voxel's centre is
``fov_min + (index + 1/2) h``, the origin is half a voxel below the FOV centre
(a whole voxel in x and y when the count is odd).  The cylinder axis passes
through it; the transducer heights are shifted so that the aperture is
centred on the FOV in z.  Both positions are printed.  caSRT needs a square
FOV in x-y with ``Nx == Ny``.

Regularization
--------------
LSQR minimises ``||H x - y||^2 + damp^2 ||x||^2``.  ``--tikhonov`` is the
weight ``damp^2`` *relative to* ``||H||_2^2``, so ``damp = sqrt(tikhonov) *
||H||_2``, with ``||H||_2`` estimated by power iteration.  Expressed this way,
the parameter does not depend on the units or the size of the data, which
change with the aperture.  Without damping, LSQR semi-converges on 1 % noise.

Output
------
``--output`` (default ``pact/p0_recon_<frame>.xdmf``) holds the mesh and two P1
fields: ``p0_recon``, the reconstruction, and ``p0_true``, the gridded ``p0``
that generated the data, interpolated onto the mesh in the same way.  Their
difference is therefore the reconstruction error alone.  Both are zero where
the mesh extends beyond the FOV.
"""

import argparse
import importlib
import inspect
import os
import sys
import traceback
from timeit import default_timer as timer

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from dolfinx.io import XDMFFile
from mpi4py import MPI
from petsc4py import PETSc

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.environ.get("MOBYX_BASE_DIR", os.path.join(_HERE, "..")))
import mobyx  # noqa: E402

if _HERE not in sys.path:
    sys.path.append(_HERE)
from run_optical_model import N_TISSUE, N_WATER, get_boundingbox, read_mesh_labels  # noqa: E402

CASRT_DIR = os.environ.get("CASRT_DIR", "/workspace/uvilla/SRT_cylindrical_aperture")

#: Power iterations for ||H||_2.  The estimate is converged to 4 digits after
#: 10 on the default aperture.
POWER_ITERATIONS = 15

#: Time grid of the PK model, as in run_optical_model.py.  Imaging times
#: outside it are clamped by np.interp.
PK_TIME = np.arange(-36.0, 684.01, 0.05)


def print0(comm, *args):
    if comm.rank == 0:
        print(*args, flush=True)


# ----------------------------------------------------------------------------
# Optical model
# ----------------------------------------------------------------------------
def optical_p0(mesh, c_labels, wavelength, imaging_time, slit_divergence_deg, slit_power):
    """Initial pressure ``p0 = mu_a * fluence`` at ``imaging_time``, in DG1.

    The same model, illumination and boundary condition as the time loop of
    ``run_optical_model.py`` -- see its docstring -- evaluated at one time.
    """
    comm = mesh.comm

    tissueComposition = mobyx.TissueComposition.create()
    Ktrans = 0.3 / 60  # 1/seconds
    kep = 0.75 / 60  # 1/seconds
    pkModel = mobyx.PKModel(mobyx.AIF(), PK_TIME, Ktrans, kep)
    chromophoresDec = mobyx.ChromophoreDecomposition.fromFile(verbose=(0 == comm.rank))
    chromophoresDec.setThBConcentration(tissueComposition.c_thb_b)

    Vh_phi = fem.functionspace(mesh, ("Lagrange", 1))
    Vh_m = fem.functionspace(mesh, ("DG", 0))
    Vh_p0 = fem.functionspace(mesh, ("DG", 1))

    b_box = get_boundingbox(mesh)
    print0(comm, "Bounding box: ", b_box)
    center = 0.5 * (b_box[:, 0] + b_box[:, 1])

    # 20 inward slits on a circle of radius 40 mm about the mesh centre.
    slit_height = 20
    n_sources = 20
    sources_distance = 40
    sources_angles = np.linspace(0, 2.0 * np.pi, n_sources, endpoint=False)
    slit_divergence = mobyx.SlitDivergentBeam.divergence_from_theta_1e2(
        np.radians(slit_divergence_deg)
    )
    source_mua = chromophoresDec.get_pure_mu_a(wavelength, [mobyx.Chromophore.WATER])[
        mobyx.Chromophore.WATER
    ]
    print0(
        comm,
        f"Slits: {n_sources} x {slit_power} W at radius {sources_distance} mm, "
        f"H={slit_height} mm, divergence {slit_divergence_deg} deg at 1/e^2",
    )

    illumination = mobyx.BoundaryQ0Source(mesh)
    for angle in sources_angles:
        source_direction = np.array([np.cos(angle), np.sin(angle), 0.0])
        source_location = center - sources_distance * source_direction
        illumination.append(
            mobyx.SlitDivergentBeam(
                source_location.flatten(),
                source_direction.flatten(),
                slit_height,
                slit_divergence,
                slit_power,
                source_mua,
            )
        )
    Q0 = illumination()

    # Index-corrected partial-current (Robin) condition:
    #     D dphi/dnu + phi/(2A) = 2 Q0 / (1 + R_eff)
    A_robin, r_eff = mobyx.robin_coefficient(N_TISSUE, N_WATER)

    femPhantom = mobyx.FEMPhantom(
        Vh_m, Vh_phi, c_labels, tissueComposition, chromophoresDec, pkModel
    )
    sat_map = {"artery": 0.98, "vein": 0.7, "tumor": 0.371, "tumor_core": 0}
    so2 = femPhantom.compute_oxygen_saturation(sat_map)
    mu_sp = femPhantom.compute_mu_sp(wavelength)
    mu_a = femPhantom.compute_mu_a(wavelength, imaging_time, so2)
    D = 1.0 / (3.0 * (mu_a + mu_sp))

    dx_diff = ufl.Measure(
        "dx", domain=mesh, subdomain_data=c_labels, metadata={"quadrature_degree": 0}
    )
    dx_lump = ufl.Measure(
        "dx", domain=mesh, metadata={"quadrature_rule": "vertex", "quadrature_degree": 1}
    )
    ds_lump = ufl.Measure(
        "ds", domain=mesh, metadata={"quadrature_rule": "vertex", "quadrature_degree": 1}
    )
    phi_trial, phi_test = ufl.TrialFunction(Vh_phi), ufl.TestFunction(Vh_phi)
    robin = fem.Constant(mesh, PETSc.ScalarType(1.0 / (2.0 * A_robin)))
    src_gain = fem.Constant(mesh, PETSc.ScalarType(2.0 / (1.0 + r_eff)))

    # Fluence.
    A = fem_petsc.assemble_matrix(
        fem.form(
            D * ufl.inner(ufl.grad(phi_trial), ufl.grad(phi_test)) * dx_diff
            + ufl.inner(mu_a * phi_trial, phi_test) * dx_lump
            + ufl.inner(robin * phi_trial, phi_test) * ds_lump
        )
    )
    A.assemble()
    b = fem_petsc.assemble_vector(fem.form(src_gain * Q0 * phi_test * ufl.ds))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)

    fluence = fem.Function(Vh_phi, name="Fluence")
    Asolver = mobyx.KrylovSolver(comm, "cg", "hypre_amg")
    Asolver.set_operator(A)
    Asolver.solve(fluence.x.petsc_vec, b)
    fluence.x.scatter_forward()
    if Asolver.converged_reason < 0:
        print0(
            comm,
            f"{__file__}:{inspect.currentframe().f_lineno}: Solver failed to "
            f"converge! PETSc Reason code: {Asolver.converged_reason}",
        )
        comm.Abort(Asolver.converged_reason)

    # p0 = mu_a * fluence, L2-projected on DG1.
    p0_trial, p0_test = ufl.TrialFunction(Vh_p0), ufl.TestFunction(Vh_p0)
    Mp0 = fem_petsc.assemble_matrix(fem.form(ufl.inner(p0_trial, p0_test) * ufl.dx))
    Mp0.assemble()
    p0_rhs = fem_petsc.assemble_vector(fem.form(fluence * mu_a * p0_test * ufl.dx))
    p0_rhs.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    p0 = fem.Function(Vh_p0, name="p0")
    Mp0_solver = mobyx.KrylovSolver(comm, "cg", "jacobi")
    Mp0_solver.set_operator(Mp0)
    Mp0_solver.solve(p0.x.petsc_vec, p0_rhs)
    p0.x.scatter_forward()

    max_fluence = fluence.x.petsc_vec.norm(PETSc.NormType.NORM_INFINITY)
    print0(comm, f"Max fluence: {max_fluence}")

    for obj in (A, b, Mp0, p0_rhs):
        obj.destroy()
    return p0


# ----------------------------------------------------------------------------
# Acoustic model (rank 0, GPU)
# ----------------------------------------------------------------------------
def srt_origin(fov, N):
    """Physical coordinates of caSRT's origin (see "Geometry" above)."""
    h = (fov[:, 1] - fov[:, 0]) / N
    return np.array(
        [
            fov[0, 0] + (N[0] // 2 - 0.5) * h[0],
            fov[1, 0] + (N[1] // 2 - 0.5) * h[1],
            fov[2, 0] + (N[2] / 2 - 0.5) * h[2],
        ]
    )


def build_pact_operator(casrt, fov, N, args):
    """PACT operator for the aperture of ``args`` on the grid ``fov`` / ``N``.

    The image ordering is caSRT's, ``(Nz, Ny, Nx)`` -- the transpose of the
    ``(Nx, Ny, Nz)`` volumes of :class:`mobyx.CartesianGridResampler`.
    """
    Nx, Ny, Nz = (int(n) for n in N)
    h = (fov[:, 1] - fov[:, 0]) / N
    L = fov[0, 1] - fov[0, 0]
    H = fov[2, 1] - fov[2, 0]
    height = H if args.aperture_height is None else args.aperture_height

    angles = np.linspace(0.0, 2.0 * np.pi, args.num_views, endpoint=False)
    if args.num_transducers > 1:
        heights = np.linspace(-0.5 * height, 0.5 * height, args.num_transducers)
    else:
        heights = np.zeros(1)
    # caSRT's origin is half a voxel below the FOV centre in z: shift the
    # transducers so that the aperture is centred on the FOV.
    origin = srt_origin(fov, N)
    fov_center = 0.5 * (fov[:, 0] + fov[:, 1])
    heights = heights + (fov_center[2] - origin[2])

    tic = timer()
    Ayx = casrt.CircularRadonTransform(Nx, L, args.aperture_radius, angles=angles, dr=args.dr)
    Azr = casrt.CircularRadonTransform_ZR(
        Nz, H, Ayx.numCircles, Ayx.min_radius, Ayx.max_radius, heights=heights
    )
    im_shape = [Nz, Ny, Nx]
    data_shape = [args.num_views, len(heights), Azr.numCircles]
    srt = casrt.SphericalRadonTransformGPU(im_shape, data_shape, Ayx.tocuda(), Azr.tocuda())
    pact = casrt.PACTOperator(srt, Azr.radii, c0=args.sound_speed)
    toc = timer()

    pitch = height / (len(heights) - 1) if len(heights) > 1 else 0.0
    print(
        f"Aperture: cylinder of radius {args.aperture_radius} mm, axis at "
        f"x={origin[0]:.4f}, y={origin[1]:.4f} mm; {args.num_views} views x "
        f"{len(heights)} transducers over z in "
        f"[{origin[2] + heights[0]:.4f}, {origin[2] + heights[-1]:.4f}] mm "
        f"(pitch {pitch:.4f} mm)",
        flush=True,
    )
    print(
        f"PACT operator: image {tuple(im_shape)} (z, y, x), data "
        f"{tuple(data_shape)} (views, transducers, times); sphere radii "
        f"{Azr.radii[0]:.3f}..{Azr.radii[-1]:.3f} mm, dr={args.dr} mm; times "
        f"{pact.t[0]:.3f}..{pact.t[-1]:.3f} us at c0={args.sound_speed} mm/us; "
        f"nnz {Ayx.A.nnz:.3e} + {Azr.A.nnz:.3e}; built in {toc - tic:.1f} s",
        flush=True,
    )
    return pact


def operator_norm(op, niter, seed):
    """Largest singular value of ``op``, by power iteration on ``op^T op``."""
    import cupy as cp

    rng = cp.random.default_rng(seed)
    v = rng.standard_normal(op.shape[1], dtype=op.dtype)
    v /= cp.linalg.norm(v)
    sigma = 0.0
    for _ in range(niter):
        w = op.rmatvec(op.matvec(v))
        norm_w = float(cp.linalg.norm(w))
        sigma = np.sqrt(norm_w)
        v = w / norm_w
    return sigma


def acoustic_inversion(p0_grid, fov, N, args):
    """Simulate noisy PACT data from ``p0_grid`` and reconstruct it with LSQR.

    ``p0_grid`` has the ``(Nx, Ny, Nz)`` layout of the resampler, and so has
    the returned reconstruction.  Rank 0 only.
    """
    import cupy as cp
    import pylops

    sys.path.append(CASRT_DIR)
    casrt = importlib.import_module("caSRT")

    pact = build_pact_operator(casrt, fov, N, args)
    dtype = pact.dtype

    p0_true = cp.asarray(np.ascontiguousarray(p0_grid.transpose(2, 1, 0)), dtype=dtype)

    tic = timer()
    p_clean = pact.fwd(p0_true)
    max_p = float(cp.abs(p_clean).max())
    sigma = args.noise_level * max_p
    rng = cp.random.default_rng(args.seed)
    p_noisy = p_clean + sigma * rng.standard_normal(p_clean.shape, dtype=dtype)
    snr = float(cp.linalg.norm(p_clean) / cp.linalg.norm(p_noisy - p_clean)) if sigma > 0 else np.inf
    print(
        f"Data: max|p| = {max_p:.4e}; noise sigma = {sigma:.4e} "
        f"({args.noise_level:.2%} of max|p|); ||p_clean|| / ||noise|| = {snr:.3f}; "
        f"{timer() - tic:.1f} s",
        flush=True,
    )
    del p_clean

    if args.tikhonov > 0.0:
        tic = timer()
        h_norm = operator_norm(pact, POWER_ITERATIONS, args.seed + 1)
        damp = np.sqrt(args.tikhonov) * h_norm
        print(
            f"||H||_2 ~ {h_norm:.5e} ({POWER_ITERATIONS} power iterations, "
            f"{timer() - tic:.1f} s); Tikhonov weight {args.tikhonov:g} * ||H||^2 "
            f"= {damp**2:.4e}, LSQR damp = {damp:.4e}",
            flush=True,
        )
    else:
        damp = 0.0
        print("No Tikhonov regularization", flush=True)

    truth = p0_true.ravel()
    truth_norm = float(cp.linalg.norm(truth))
    if truth_norm == 0.0:
        print("Warning: p0 is zero on the whole grid; errors below are absolute", flush=True)
        truth_norm = 1.0
    history = [1.0]

    def callback(x):
        history.append(float(cp.linalg.norm(x - truth)) / truth_norm)
        k = len(history) - 1
        if k % 10 == 0 or k == args.niter:
            print(f"  LSQR iteration {k}: relative error {history[-1]:.4f}", flush=True)

    tic = timer()
    x = pylops.optimization.basic.lsqr(
        pact,
        p_noisy.ravel(),
        cp.zeros(pact.shape[1], dtype=dtype),
        damp=damp,
        niter=args.niter,
        calc_var=False,
        show=False,
        callback=callback,
    )[0]
    print(
        f"LSQR: {len(history) - 1} iterations in {timer() - tic:.1f} s; relative "
        f"error {history[-1]:.4f} (minimum {min(history):.4f} at iteration "
        f"{int(np.argmin(history))})",
        flush=True,
    )

    recon = cp.asnumpy(x.reshape(pact.im_shape)).transpose(2, 1, 0)
    return np.ascontiguousarray(recon, dtype=np.float32)


# ----------------------------------------------------------------------------
def check_arguments(parser, args, fov, N):
    """Reject inputs caSRT cannot handle, before the optical solve."""
    L = fov[:, 1] - fov[:, 0]
    h = L / N
    if np.any(N < 1) or np.any(L <= 0):
        parser.error("--fov must have xmax > xmin etc. and --grid positive counts")
    if N[0] != N[1] or not np.isclose(L[0], L[1]):
        parser.error(
            f"caSRT needs a square FOV in x-y with NX == NY; got "
            f"{L[0]} x {L[1]} mm with {N[0]} x {N[1]} voxels"
        )
    if args.aperture_radius <= L[0] / np.sqrt(2.0):
        parser.error(
            f"--aperture-radius {args.aperture_radius} must exceed the half "
            f"diagonal of the FOV, {L[0] / np.sqrt(2.0):.3f} mm"
        )
    if args.aperture_height is not None and args.aperture_height < 0:
        parser.error("--aperture-height must be non-negative")
    if args.num_views < 1 or args.num_transducers < 1:
        parser.error("--num-views and --num-transducers must be positive")
    if args.dr <= 0 or args.sound_speed <= 0 or args.dt <= 0:
        parser.error("--dr, --sound-speed and --dt must be positive")
    if args.noise_level < 0 or args.tikhonov < 0:
        parser.error("--noise-level and --tikhonov must be non-negative")
    if args.niter < 1:
        parser.error("--niter must be positive")
    if args.time_frame < 0:
        parser.error("--time-frame must be non-negative")
    if not np.isclose(h[0], h[2]) and MPI.COMM_WORLD.rank == 0:
        print(
            f"Warning: anisotropic voxels ({h[0]} mm in x-y, {h[2]} mm in z); "
            "caSRT is documented for isotropic voxels",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="PACT acoustic inversion of the optical model at one time frame",
        fromfile_prefix_chars="@",
    )
    # As in run_optical_model.py.
    parser.add_argument("-w", "--wavelength", default=800, type=float, help="nm (default: %(default)s)")
    parser.add_argument("-m", "--mesh", default="moby_mesh.xdmf", help="mesh with c_labels (default: %(default)s)")
    parser.add_argument(
        "--fov",
        type=float,
        nargs=6,
        default=[0.0, 37.2, 0.0, 37.2, 26.25, 56.25],
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="grid extent, mm (default: %(default)s)",
    )
    parser.add_argument(
        "-N", "--grid", type=int, nargs=3, default=[248, 248, 200],
        metavar=("NX", "NY", "NZ"),
        help="voxels (default: %(default)s)",
    )
    parser.add_argument(
        "--slit-divergence", type=float, default=7.5, metavar="DEG",
        help="angle at which a slit's angular profile falls to 1/e^2, in degrees (default: %(default)s)",
    )
    parser.add_argument(
        "--slit-power", type=float, default=1.0, metavar="WATTS",
        help="radiated power per slit (default: %(default)s)",
    )
    # Time frame.
    parser.add_argument(
        "-t", "--time-frame", "--time_frame", dest="time_frame", type=int, default=0,
        help="frame index; the imaging time is START_TIME + TIME_FRAME * DT (default: %(default)s)",
    )
    parser.add_argument("--start-time", type=float, default=-36.0, help="time of frame 0, s (default: %(default)s)")
    parser.add_argument(
        "--dt", type=float, default=0.05,
        help="frame duration, s; the dt of motion_vectors.h5 (default: %(default)s)",
    )
    # Aperture.
    aperture = parser.add_argument_group("cylindrical aperture")
    aperture.add_argument(
        "--aperture-radius", type=float, default=20.0, metavar="MM",
        help="radius of the cylinder (default: %(default)s)",
    )
    aperture.add_argument(
        "--aperture-height", type=float, default=None, metavar="MM",
        help="z extent of the transducer array, centred on the FOV "
             "(default: the FOV height)",
    )
    aperture.add_argument(
        "--num-views", type=int, default=360,
        help="tomographic views (angular positions of the array) (default: %(default)s)",
    )
    aperture.add_argument(
        "--num-transducers", type=int, default=256, help="transducers per view, along z (default: %(default)s)"
    )
    aperture.add_argument(
        "--dr", type=float, default=0.1, metavar="MM",
        help="distance between the radii of the integration spheres (default: %(default)s)",
    )
    aperture.add_argument(
        "--sound-speed", type=float, default=1.5, metavar="MM_PER_US",
        help="speed of sound; it only sets the time axis (default: %(default)s)",
    )
    # Noise and reconstruction.
    recon = parser.add_argument_group("noise and reconstruction")
    recon.add_argument(
        "--noise-level", type=float, default=0.01,
        help="noise standard deviation as a fraction of the clean max|p| (default: %(default)s)",
    )
    recon.add_argument("--seed", type=int, default=0, help="seed of the noise (default: %(default)s)")
    recon.add_argument(
        "--tikhonov", type=float, default=1e-3,
        help="Tikhonov weight relative to ||H||_2^2 (LSQR damp = "
             "sqrt(TIKHONOV) ||H||_2); 0 for none (default: %(default)s)",
    )
    recon.add_argument("--niter", type=int, default=50, help="LSQR iterations (default: %(default)s)")
    parser.add_argument(
        "-o", "--output", default=None,
        help="XDMF file for ParaView (default: pact/p0_recon_<frame>.xdmf)",
    )

    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    fov = np.array(args.fov, dtype=float).reshape(3, 2)
    N = np.array(args.grid, dtype=np.int64)
    h = (fov[:, 1] - fov[:, 0]) / N
    check_arguments(parser, args, fov, N)

    imaging_time = args.start_time + args.time_frame * args.dt
    print0(comm, f"Time frame {args.time_frame}: imaging time {imaging_time:.4f} s")
    if not PK_TIME[0] <= imaging_time <= PK_TIME[-1]:
        print0(
            comm,
            f"Warning: imaging time outside the PK model window "
            f"[{PK_TIME[0]}, {PK_TIME[-1]:.2f}] s; concentrations are clamped",
        )

    # 1. Optical model on the undeformed mesh.
    tic = timer()
    mesh, c_labels, _, _ = read_mesh_labels(comm, args.mesh)
    p0 = optical_p0(
        mesh, c_labels, args.wavelength, imaging_time, args.slit_divergence, args.slit_power
    )
    print0(comm, f"Optical model: {timer() - tic:.1f} s")

    # 2. p0 on the Cartesian grid (rank 0).
    tic = timer()
    resampler = mobyx.CartesianGridResampler(p0.function_space, fov, N, subsampling=1)
    p0_grid = resampler(p0)
    print0(
        comm,
        f"Resampled p0 on {tuple(N.tolist())} voxels of {h} mm in {timer() - tic:.1f} s; "
        f"{resampler.n_missing} sample points outside the mesh set to 0",
    )

    # 3-5. PACT data and LSQR reconstruction, on rank 0's GPU.
    p0_true_grid = np.empty(tuple(N), dtype=np.float32)
    p0_recon_grid = np.empty(tuple(N), dtype=np.float32)
    if comm.rank == 0:
        try:
            p0_true_grid[...] = p0_grid
            p0_recon_grid[...] = acoustic_inversion(p0_grid, fov, N, args)
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            comm.Abort(1)
    comm.Bcast(p0_true_grid, root=0)
    comm.Bcast(p0_recon_grid, root=0)

    # 6. Back onto the mesh, both through the same trilinear interpolation.
    # The resampler's values sit at voxel centres.
    tic = timer()
    V1 = fem.functionspace(mesh, ("Lagrange", 1))
    offset = fov[:, 0] + 0.5 * h
    p0_true = fem.Function(V1, name="p0_true")
    p0_true.interpolate(mobyx.trilinear_sampler(p0_true_grid, h, offset))
    p0_recon = fem.Function(V1, name="p0_recon")
    p0_recon.interpolate(mobyx.trilinear_sampler(p0_recon_grid, h, offset))

    output = args.output or f"pact/p0_recon_{args.time_frame:05d}.xdmf"
    if comm.rank == 0:
        os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    comm.barrier()
    with XDMFFile(comm, output, "w") as fid:
        fid.write_mesh(mesh)
        fid.write_function(p0_true, imaging_time)
        fid.write_function(p0_recon, imaging_time)
    print0(comm, f"Wrote {output} in {timer() - tic:.1f} s")
