r"""Diagnostic: δ-Eddington against the internal source, on synthetic slabs.

On the phantom, δ-Eddington's deep fluence is 7-8% below the internal source's.
This script asks how much of that gap the two models' physics alone predicts,
and what the geometry adds.  Both models get the same DG1 beam
(:func:`diag_internal_dg.solve_with_dg_beam`), so they differ only in physics,
and the medium is the setup's dominant tissue.

``--geometry 1d``
    An interval at the phantom's resolution, lit by a plane wave at normal
    incidence.  Each model against its own closed form below, and the
    closed-form ratio of the two: the gap the physics alone predicts.
``--geometry flat``
    A 3D voxel slab with a flat face at normal incidence, lit by the
    comparison's divergent slit 80 mm from its centre.
``--geometry tilt45``
    A 3D voxel half-space whose face is a 45° staircase, lit by the same slit.
    Against the 1D closed form at oblique incidence.

Closed form
-----------
A plane wave delivering power ``P`` per unit area of a slab ``0 <= z <= L``,
at angle ``theta`` from the normal (``c = cos theta``), has collimated fluence
``(P/c) exp(-mu z/c)``.  Only the normal component of the δ-Eddington dipole
enters a laterally uniform problem, so with the index-corrected Robin condition
``F_d . nu = phi_d / (2A)`` on both faces,

.. math::
   \phi_d = C e^{-\mu z/c} + B_1 e^{-\kappa z} + B_2 e^{-\kappa(L-z)},
   \qquad
   C = \frac{q + Q\,\mu/c}{\mu_a - D\mu^2/c^2},\quad \kappa^2 = \mu_a/D,

where, per unit ``P``, ``q = mu_s^*/c`` and ``Q = 3 D mu_s^* g^*`` for
δ-Eddington (``mu = mu_t^*``), and ``q = mu_s'/c``, ``Q = 0`` for the internal
source (``mu = mu_t'``).  ``B1, B2`` come from the two boundary conditions.

Not run by ``run_all.sh``.  Needs only ``out/setup`` from ``prepare.py``.

Usage
-----
    python diag_slab.py --geometry 1d
    mpirun -n 16 python diag_slab.py --geometry flat
    mpirun -n 16 python diag_slab.py --geometry tilt45
"""

import argparse
import os
import sys

import numpy as np
import ufl
from dolfinx import mesh as dmesh
from mpi4py import MPI

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

import common  # noqa: E402
import run_dEdd  # noqa: E402
from diag_internal_dg import PHYSICS, solve_with_dg_beam  # noqa: E402

#: Depths (mm) at which the ratio is reported.
DEPTHS = (3.0, 5.0, 7.5, 10.0)


def slab_closed_form(physics, mua, musp, g, A, L, cos_theta=1.0):
    """``phi_d(z)`` on a slab of thickness ``L`` per unit incident power per area.

    See the module docstring.  Returns a function of depth ``z`` (mm).
    """
    mus_star, mut_star, mus_gstar = run_dEdd.delta_eddington(mua, musp, g)
    D = 1.0 / (3.0 * (mua + musp))
    kap = np.sqrt(mua / D)
    c = float(cos_theta)
    if physics == "dEdd":
        mu, q, Q = mut_star / c, mus_star / c, 3.0 * D * mus_gstar
    elif physics == "internal":
        mu, q, Q = (mua + musp) / c, musp / c, 0.0
    else:
        raise ValueError(f"physics must be one of {PHYSICS}, got {physics!r}")

    C = (q + Q * mu) / (mua - D * mu**2)
    r = 1.0 / (2.0 * A)
    e, eL = np.exp(-kap * L), np.exp(-mu * L)
    # z = 0 (outward normal -z):  D phi' - Q(0) = r phi;   z = L:  -D phi' + Q(L) = r phi
    M = np.array([[-D * kap - r, (D * kap - r) * e],
                  [(D * kap - r) * e, -D * kap - r]])
    rhs = np.array([D * mu * C + Q + C * r,
                    -(D * mu * C * eL + Q * eL - C * eL * r)])
    B1, B2 = np.linalg.solve(M, rhs)
    return lambda z: (C * np.exp(-mu * z) + B1 * np.exp(-kap * z)
                      + B2 * np.exp(-kap * (L - z)))


def run_1d(medium, A, h, L=20.0):
    """Each model on an interval against its closed form, at resolution ``h``."""
    comm = MPI.COMM_WORLD
    msh = dmesh.create_interval(comm, int(round(L / h)), [0.0, L])
    msh.topology.create_connectivity(0, 1)
    n = msh.topology.index_map(1).size_local + msh.topology.index_map(1).num_ghosts
    tags = dmesh.meshtags(msh, 1, np.arange(n, dtype=np.int32),
                          np.ones(n, dtype=np.int32))
    beta = ufl.as_vector([1.0])     # plane wave, unit irradiance, along +z
    exact = {}
    for physics in PHYSICS:
        exact[physics] = slab_closed_form(physics, medium["mua"], medium["musp"],
                                          medium["g"], A, L)
        phi_d, _, _ = solve_with_dg_beam(msh, tags, {1: medium}, beta, beta, A,
                                         physics)
        z = phi_d.function_space.tabulate_dof_coordinates()[:, 0]
        deep = (z > 0.25 * L) & (z < 0.75 * L)
        ratio = phi_d.x.array[deep] / exact[physics](z[deep])
        lo = comm.allreduce(ratio.min() if ratio.size else np.inf, op=MPI.MIN)
        hi = comm.allreduce(ratio.max() if ratio.size else -np.inf, op=MPI.MAX)
        if comm.rank == 0:
            print(f"  {physics:9s} FE at h = {h} mm / closed form, "
                  f"{0.25*L:g} < z < {0.75*L:g} mm: [{lo:.5f}, {hi:.5f}]")
    if comm.rank == 0:
        print("\nclosed form, δ-Eddington / internal source, normal incidence:")
        for z in DEPTHS:
            print(f"   depth {z:5.2f} mm: {exact['dEdd'](z) / exact['internal'](z):.4f}")


def slab_geometry(name, h):
    """Labels, face position and the line along the inward normal to sample.

    Returns ``(labels, cos_theta, L, aim, normal)``: the beam is aimed at
    ``aim`` (y, z), and the ratio is sampled from the face point ``p0`` along
    ``normal``.
    """
    if name == "flat":
        size = np.array([30.0, 36.0, 24.0])
        x_face = 6.0
        nx, ny, nz = np.round(size / h).astype(int)
        xs = (np.arange(nx) + 0.5) * h
        labels = np.zeros((nx, ny, nz), np.uint8)
        labels[xs > x_face, :, :] = 1
        p0 = np.array([x_face, 0.5 * size[1], 0.5 * size[2]])
        return labels, 1.0, size[0] - x_face, p0, np.array([1.0, 0.0, 0.0])
    if name == "tilt45":
        size = np.array([40.2, 40.2, 24.0])
        C = 26.0                        # tissue where x + y > C
        nx, ny, nz = np.round(size / h).astype(int)
        X, Y = np.meshgrid((np.arange(nx) + 0.5) * h, (np.arange(ny) + 0.5) * h,
                           indexing="ij")
        labels = np.zeros((nx, ny, nz), np.uint8)
        labels[(X + Y) > C] = 1
        # aim at the middle of the face's extent inside the box
        p0 = np.array([0.5 * C, 0.5 * C, 0.5 * size[2]])
        return labels, np.sqrt(0.5), 30.0, p0, np.array([1.0, 1.0, 0.0]) / np.sqrt(2)
    raise ValueError(f"unknown geometry {name!r}")


def run_3d(name, medium, water, A, h):
    comm = MPI.COMM_WORLD
    labels, cos_t, L, p0, normal = slab_geometry(name, h)
    spacing, origin = np.full(3, h), np.zeros(3)
    media = {1: medium}

    source = common.source_geometry(labels, spacing, origin)
    source["position"][1], source["position"][2] = p0[1], p0[2]
    msh, tags = common.build_mesh(labels, spacing, origin, comm, ghosted=True)
    msh.topology.create_connectivity(2, 3)
    beam = mobyx.SlitDivergentBeam(
        x=source["position"], d=source["direction"], height=source["height"],
        divergence=source["divergence"], power=source["power"], mua=water["mua"],
    )
    x = ufl.SpatialCoordinate(msh)
    beta, S = run_dEdd.ray_direction(beam, x), beam(x)

    fov = np.stack([origin, origin + spacing * np.array(labels.shape)], axis=1)
    grids = {}
    resampler = None
    for physics in PHYSICS:
        phi_d, _, _ = solve_with_dg_beam(msh, tags, media, beta, S, A, physics)
        if resampler is None:
            resampler = mobyx.CartesianGridResampler(
                phi_d.function_space, fov, list(labels.shape), subsampling=0)
        grids[physics] = resampler(phi_d)

    if comm.rank != 0:
        return
    # Walk along the inward normal, and take each voxel's depth from its own
    # centre, which is where the resampler evaluated it.
    t = np.arange(0.0, 15.0 + 1e-9, 0.5 * h)
    pts = p0[None, :] + t[:, None] * normal[None, :]
    idx = np.clip(np.floor(pts / h).astype(int), 0,
                  np.array(labels.shape) - 1)
    line = tuple(idx.T)
    inside = labels[line] > 0
    t = ((idx + 0.5) * h - p0[None, :]) @ normal
    ratio = grids["dEdd"][line] / grids["internal"][line]

    exact = {p: slab_closed_form(p, medium["mua"], medium["musp"], medium["g"],
                                 A, L, cos_t) for p in PHYSICS}
    print(f"{name}: δ-Eddington / internal source, both with the DG1 beam; "
          f"3D voxel slab against the 1D closed form at cos(theta) = {cos_t:.3f}")
    for z in DEPTHS:
        i = int(np.argmin(np.abs(t - z) + np.where(inside, 0.0, np.inf)))
        r1 = exact["dEdd"](t[i]) / exact["internal"](t[i])
        print(f"   depth {t[i]:5.2f} mm: 3D {ratio[i]:.4f}   1D {r1:.4f}   "
              f"3D/1D {ratio[i] / r1:.4f}")


def main(args):
    labels, _, _, cfg = common.load_setup(args.setup)
    label, medium = common.dominant_medium(labels, cfg["media"])
    water = cfg["water"]
    A, _ = mobyx.robin_coefficient(common.N_TISSUE, water["n"])
    if MPI.COMM_WORLD.rank == 0:
        print(f"medium: label {label} ({medium['tissue']}), mua={medium['mua']:.5f}, "
              f"musp={medium['musp']:.4f}, g={medium['g']}; h = {args.h} mm\n")
    if args.geometry == "1d":
        run_1d(medium, A, args.h)
    else:
        run_3d(args.geometry, medium, water, A, args.h)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", default="out/setup")
    ap.add_argument("--geometry", choices=("1d", "flat", "tilt45"), required=True)
    ap.add_argument("--h", type=float, default=0.3, help="voxel / cell size (mm)")
    main(ap.parse_args())
