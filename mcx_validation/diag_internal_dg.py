r"""Diagnostic: the internal-source model with its collimated beam from DG1.

``run_da.py --source internal`` gets its collimated beam from a polar ray trace
on the voxel grid (:func:`common.ballistic_source`); ``run_dEdd.py`` gets its
beam from upwind DG1 on the mesh.  So when the two models disagree, part of the
disagreement could be the beam method rather than the physics.  This script
takes that variable out: it runs the internal-source *physics* --

* extinction by ``mu_t' = mu_a + mu_s'``,
* an isotropic source ``mu_s' phi_c``, no dipole,
* ``phi_c`` not part of the answer --

with the DG1 beam of ``run_dEdd.py``, and reports

* the converted and ballistically absorbed power by both beam methods, and
* DA/MCX by depth for the internal model with either beam and for δ-Eddington,
  for whichever of those results exist next to the setup, plus the ratio
  δ-Eddington / internal (DG1 beam) deeper than 3 mfp.

The answer goes to ``da_internal_dg_fluence.npz``, which ``compare.py`` does not
read: this is a diagnostic, not a fourth model.

:func:`solve_with_dg_beam` is the shared machinery: either model's physics, fed
by a DG1 beam, through ``run_da.diffusion_form``.  ``diag_slab.py`` uses it too.

Not run by ``run_all.sh``.  Needs ``prepare.py`` and, for the depth table,
``run_mcx.py`` to have run.

Usage
-----
    mpirun -n 16 python diag_internal_dg.py [--setup out/setup]
"""

import argparse
import os
import sys

import numpy as np
import ufl
from dolfinx import fem
from dolfinx.fem import petsc as fem_petsc
from mpi4py import MPI
from petsc4py import PETSc

# the repo's mobyx package lives one directory up, next to this one
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mobyx  # noqa: E402

import common  # noqa: E402
import run_dEdd  # noqa: E402
from run_da import diffusion_form, piecewise_constant  # noqa: E402

PHYSICS = ("dEdd", "internal")


def solve_with_dg_beam(msh, tags, media, beta, S, A, physics):
    """Collimated beam (DG1) and the diffuse fluence (P1) it feeds.

    ``physics="dEdd"`` is ``run_dEdd.py``'s: extinction ``mu_t^*``, source
    ``mu_s^* phi_c`` plus the forward dipole.  ``physics="internal"`` is
    ``run_da.py --source internal``'s: extinction ``mu_t'``, isotropic source
    ``mu_s' phi_c``.  The operator is ``run_da.diffusion_form`` either way.

    ``beta`` is the UFL ray direction and ``S`` the UFL flux of the incident
    beam, so the same function serves the slit (``run_dEdd.ray_direction``) and
    a plane wave in 1D.  ``msh`` must be ghosted when run in parallel.

    Returns ``(phi_d, phi_c, info)``; ``info`` carries the power converted into
    the diffuse field, the power absorbed from the beam before it scattered, and
    the iteration counts.
    """
    if physics not in PHYSICS:
        raise ValueError(f"physics must be one of {PHYSICS}, got {physics!r}")
    comm = msh.comm
    V0 = fem.functionspace(msh, ("DG", 0))
    Vc = fem.functionspace(msh, ("DG", 1))
    V = fem.functionspace(msh, ("Lagrange", 1))
    mua, musp, g = (piecewise_constant(V0, tags, media, k)
                    for k in ("mua", "musp", "g"))
    D = 1.0 / (3.0 * (mua + musp))
    dxq = ufl.Measure("dx", domain=msh,
                      metadata={"quadrature_degree": run_dEdd.QDEG})

    if physics == "dEdd":
        mus_star, mu, mus_gstar = run_dEdd.delta_eddington(mua, musp, g)
        scatter = mus_star
    else:
        mu, scatter = mua + musp, musp

    transport = run_dEdd.CollimatedTransport(Vc, beta, mu)
    phi_c, its_c = transport.solve(inflow=S, name="Collimated")
    transport.destroy()

    if physics == "dEdd":
        L = run_dEdd.diffuse_rhs(V, phi_c, beta, D, mus_star, mus_gstar)
    else:
        L = scatter * phi_c * ufl.TestFunction(V) * dxq

    Amat = fem_petsc.assemble_matrix(fem.form(diffusion_form(V, tags, D, mua, A)))
    Amat.assemble()
    b = fem_petsc.assemble_vector(fem.form(L))
    b.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
    phi_d = fem.Function(V, name="Diffuse")
    solver = mobyx.KrylovSolver(comm, "cg", "hypre_amg", rtol=1e-10, max_it=5000)
    solver.set_operator(Amat)
    its = solver.solve(phi_d.x.petsc_vec, b)
    phi_d.x.scatter_forward()
    if solver.converged_reason < 0:
        raise RuntimeError(f"DA solve diverged: PETSc reason {solver.converged_reason}")
    solver.destroy()
    Amat.destroy()
    b.destroy()

    info = dict(
        converted_power=run_dEdd.total(comm, scatter * phi_c * dxq),
        beam_absorbed=run_dEdd.total(comm, mua * phi_c * dxq),
        iterations=its, iterations_collimated=its_c,
    )
    return phi_d, phi_c, info


def depth_table(labels, spacing, cfg, mcx, fields, floor=1e-4):
    """Median DA/MCX by depth below the surface, as ``compare.py`` bins it."""
    import compare

    body = labels > 0
    depth = compare.depth_map(body, spacing)
    musp = np.zeros(labels.shape)
    for lbl, m in cfg["media"].items():
        musp[labels == lbl] = m["musp"]
    mfp = 1.0 / float(np.median(musp[body]))
    resolved = body & (mcx > floor * mcx[body].max())

    edges = [0, 1, 2, 3, 5, 8, np.inf]
    print(f"\n{'depth (mfp)':>12}" + "".join(f"{k:>24}" for k in fields))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = resolved & (depth >= lo * mfp) & (depth < hi * mfp)
        row = [compare.metrics(f, mcx, sel) for f in fields.values()]
        if any(r is None or "median_ratio" not in r for r in row):
            continue
        lbl = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"
        print(f"{lbl:>12}" + "".join(f"{r['median_ratio']:>24.3f}" for r in row))
    return resolved & (depth >= 3 * mfp)


def main(args):
    comm = MPI.COMM_WORLD
    rank0 = comm.rank == 0

    labels, spacing, origin, cfg = common.load_setup(args.setup)
    media, water, source = cfg["media"], cfg["water"], cfg["source"]
    msh, tags = common.build_mesh(labels, spacing, origin, comm, ghosted=True)
    msh.topology.create_connectivity(msh.topology.dim - 1, msh.topology.dim)

    A, _ = mobyx.robin_coefficient(common.N_TISSUE, water["n"])
    beam = mobyx.SlitDivergentBeam(
        x=source["position"], d=source["direction"], height=source["height"],
        divergence=source["divergence"], power=source["power"], mua=water["mua"],
    )
    x = ufl.SpatialCoordinate(msh)
    phi_d, _, info = solve_with_dg_beam(
        msh, tags, media, run_dEdd.ray_direction(beam, x), beam(x), A, "internal")

    fov = np.stack(
        [origin, origin + np.asarray(spacing) * np.array(labels.shape)], axis=1)
    grid = mobyx.CartesianGridResampler(
        phi_d.function_space, fov, list(labels.shape), subsampling=1)(phi_d)

    if not rank0:
        return
    _, ray = common.ballistic_source(labels, spacing, origin, media, water, source)
    print("internal-source physics, beam by:     DG1   ray trace")
    print(f"  converted into diffuse (W)       {info['converted_power']:8.4f} "
          f"{ray['converted_power']:10.4f}")
    print(f"  absorbed before scattering (W)   {info['beam_absorbed']:8.4f} "
          f"{ray['ballistic_absorbed']:10.4f}")

    base = os.path.dirname(args.setup) or "."
    out = os.path.join(base, "da_internal_dg_fluence.npz")
    np.savez_compressed(
        out, fluence=grid.astype(np.float32), spacing=spacing, origin=origin,
        source_model="internal_dg", converted_power=info["converted_power"],
        ballistic_absorbed=info["beam_absorbed"],
        raytrace_converted_power=ray["converted_power"],
        raytrace_ballistic_absorbed=ray["ballistic_absorbed"],
    )
    print(f"wrote {out}")

    mcx_path = os.path.join(base, "mcx_fluence.npz")
    if not os.path.exists(mcx_path):
        print("no mcx_fluence.npz: skipping the comparison against MCX")
        return
    mcx = np.load(mcx_path)["fluence"].astype(np.float64)
    fields = {}
    for name, fname in (("internal (ray trace)", "da_internal_fluence.npz"),
                        ("internal (DG1 beam)", None),
                        ("dEdd (DG1 beam)", "da_dEdd_fluence.npz")):
        if fname is None:
            fields[name] = grid.astype(np.float64)
        elif os.path.exists(os.path.join(base, fname)):
            fields[name] = np.load(os.path.join(base, fname))["fluence"].astype(
                np.float64)
    deep = depth_table(labels, spacing, cfg, mcx, fields)
    if "dEdd (DG1 beam)" in fields:
        r = np.median(fields["dEdd (DG1 beam)"][deep]
                      / fields["internal (DG1 beam)"][deep])
        print(f"\nδ-Eddington / internal, both with the DG1 beam, deeper than "
              f"3 mfp: {r:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--setup", default="out/setup")
    main(ap.parse_args())
